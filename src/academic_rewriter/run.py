"""Train the six-layer academic rewriter or continue a local checkpoint."""
import argparse, hashlib, json, math, random, time
from collections import Counter
from dataclasses import replace
from itertools import islice
from pathlib import Path
import torch
from transformers import AutoTokenizer,PreTrainedTokenizerFast
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,processors,decoders
from .joint_words import checkpoint_word_task, edit_target_weights, word_replacements
from .lexical import read_lexical_training
from .rewrite import generate_predictions, same_alphanumeric_text
from .six_layer import CHECKPOINT_DEPTHS, MIDDLE_BLOCKS, RECURRENT_BLOCKS, SixLayerConfig, SixLayerRewriter
from .span_edits import (BOUNDARY_LOSS_WEIGHT, DELETION_LOSS_WEIGHT, DEFAULT_REWRITE_LEVEL, REWRITE_LEVELS,
                         SPAN_COPY_CONTRAST_WEIGHT, context_weights, edit_labels,
                         exact_edit_metrics, rewrite_level_id, span_boundary_anchors, span_copy_negatives,
                         span_payload_weights)

SPAN_ACTION_LOSS_WEIGHT = .25


def rewrite_batches(groups, size, seed):
    """Cycle through independently shuffled training pools, rotating the extra slots."""
    rng = random.Random(seed)
    orders = [[] for _ in groups]
    cursor = 0
    while True:
        batch_rows = []
        for _ in range(size):
            if not orders[cursor]:
                orders[cursor] = list(groups[cursor])
                rng.shuffle(orders[cursor])
            batch_rows.append(orders[cursor].pop())
            cursor = (cursor + 1) % len(groups)
        rng.shuffle(batch_rows)
        yield batch_rows


def validation_rank(entry):
    """Lower is better. Prefer lower CE for tied edit scores, then keep the earlier step."""
    ce = entry['validation_cross_entropy']
    if 'guarded_exact_edits' in entry:
        if 'selection_range_f05' in entry:
            return (-entry['selection_range_f05'], -entry['guarded_exact_edits']['f05'], ce)
        return (-entry['guarded_exact_edits']['f05'], ce)
    return (ce,)

def read_rows(path): return [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines() if s.strip()]

def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def load_prepared_tokenizer(data):
    manifest = data / 'manifest.json'
    if not manifest.is_file():
        return None
    expected = json.loads(manifest.read_text(encoding='utf8')).get('tokenizer_sha256')
    if expected is None:
        return None
    directory = data / 'tokenizer'
    if not directory.is_dir() or expected != {
            path.name: file_hash(path) for path in directory.iterdir() if path.is_file()}:
        raise ValueError(f'Prepared tokenizer fingerprint changed: {directory}')
    return AutoTokenizer.from_pretrained(directory, local_files_only=True)


def build_tokenizer(rows,out):
    tok=Tokenizer(models.WordLevel(unk_token='[UNK]')); tok.pre_tokenizer=pre_tokenizers.Whitespace()
    tok.train_from_iterator((r[k] for r in rows for k in ['source','target']),trainers.WordLevelTrainer(vocab_size=4000,special_tokens=['[PAD]','[BOS]','[EOS]','[UNK]']))
    tok.post_processor=processors.TemplateProcessing(single='[BOS] $A [EOS]',special_tokens=[('[BOS]',1),('[EOS]',2)])
    result=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='[PAD]',bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
    result.save_pretrained(out); return result

def build_subword_tokenizer(rows,out):
    """Byte-level BPE trained on training text only, including a full byte alphabet."""
    tok=Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tok.train_from_iterator((r[k] for r in rows for k in ['source','target']),
        trainers.BpeTrainer(vocab_size=4096,min_frequency=2,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=['[PAD]','[BOS]','[EOS]','[UNK]']))
    tok.post_processor=processors.TemplateProcessing(single='[BOS] $A [EOS]',special_tokens=[('[BOS]',1),('[EOS]',2)])
    result=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='[PAD]',bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
    result.save_pretrained(out); return result

def _prepare_batch(rows, tokenizer, device, max_length, word_task=None, *, model_config=None,
                   supervise_edits=False, edit_weight=1., span_payload_weight=1.):
    sources = [r['source'] for r in rows]
    span_mode = model_config is not None and model_config.span_edits
    limits = {} if span_mode else dict(truncation=True, max_length=max_length)
    pointer = span_mode and model_config.span_boundary_pointer
    x = tokenizer(sources, padding=True, return_tensors='pt',
                  return_offsets_mapping=word_task is not None or pointer, **limits)
    context = span_mode and model_config.edit_context and supervise_edits
    y = tokenizer([r['target'] for r in rows], padding=True, return_tensors='pt',
                  return_offsets_mapping=edit_weight > 1. or context, **limits)
    labels = y['input_ids'].masked_fill(y['input_ids'] == tokenizer.pad_token_id, -100)
    inputs = {'input_ids':x['input_ids'].to(device),'attention_mask':x['attention_mask'].to(device),
              'labels':labels.to(device)}
    if span_mode:
        if max(x['input_ids'].size(1), labels.size(1)) > max_length:
            raise ValueError('Span editing requires the complete source and reference within max-length')
        programs = edit_labels(rows, tokenizer, model_config, max_length)
        if context:
            inputs['label_weights'] = context_weights(rows, y, tokenizer.eos_token_id).to(device)
        inputs['edit_labels'] = programs.to(device)
        if pointer:
            inputs['boundary_anchors'] = span_boundary_anchors(sources, x, model_config).to(device)
            inputs['edit_special_ids'] = tuple(tokenizer.all_special_ids)
        if model_config.span_conditioned_payload and supervise_edits:
            inputs['span_action_weight'] = SPAN_ACTION_LOSS_WEIGHT
        if model_config.span_copy_contrast and supervise_edits:
            inputs['edit_copy_negatives'] = span_copy_negatives(rows, programs, tokenizer, model_config).to(device)
        if model_config.rewrite_control and supervise_edits:
            inputs['rewrite_ids'] = torch.tensor([rewrite_level_id(r['source'], r['target']) for r in rows],
                                                 device=device)
        if span_payload_weight > 1.:
            inputs['edit_label_weights'] = span_payload_weights(inputs['edit_labels'], model_config, span_payload_weight)
    if edit_weight > 1.:
        inputs['label_weights'] = edit_target_weights(rows, y, edit_weight, tokenizer.eos_token_id).to(device)
    edit_loss = None
    if word_task and supervise_edits and word_task.edit_label is not None:
        inputs['word_guidance'], edit_loss = word_task.supervised_guidance(rows, x)
    elif word_task:
        inputs['word_guidance'] = word_task.guidance(sources, x)
    return inputs, edit_loss


def batch(rows, tokenizer, device, max_length, word_task=None, *, model_config=None):
    return _prepare_batch(rows, tokenizer, device, max_length, word_task, model_config=model_config)[0]


def target_token_count(inputs, depth):
    labels = inputs.get('edit_labels', inputs['labels']) if depth == 'deep' else inputs['labels']
    count = (labels != -100).sum().item()
    # The constrained program loss begins after the forced BOS of each target.
    return count - labels.size(0) if depth == 'deep' and 'boundary_anchors' in inputs else count

def pretrain_language_model(model, tokenizer, device, args, held_out):
    """Run an optional causal language-model phase on local plain text."""
    path = Path(args.pretrain_text)

    def sentences():
        while True:
            usable = 0
            with path.open(encoding='utf-8-sig') as stream:
                for line in stream:
                    text = ' '.join(line.split())
                    if text and text.casefold() not in held_out:
                        usable += 1
                        yield text
            if not usable:
                raise ValueError('Pretraining text contains no usable lines outside the held-out sets')

    digest = hashlib.sha256()
    examples = sentences()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for step in range(1, args.pretrain_steps + 1):
        texts = list(islice(examples, args.batch_size))
        digest.update(('\n'.join(texts) + '\n').encode('utf-8'))
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors='pt')
        loss = model.language_model_loss(tokens['input_ids'].to(device), tokens['attention_mask'].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % args.log_every == 0 or step == args.pretrain_steps:
            print(f'[pretrain {step}/{args.pretrain_steps}] cross_entropy={loss.item():.4f}', flush=True)
    return dict(steps=args.pretrain_steps, lines_seen=args.pretrain_steps * args.batch_size,
                stream_sha256=digest.hexdigest())


def run(args):
    if args.lr is None:
        args.lr = .001 if args.tiny else .0003
    if args.steps < 1 or args.log_every < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('steps, log-every, batch-size and lr must be positive')
    if args.eval_every < 0 or args.lr_patience < 0 or not 0 < args.lr_drop_factor < 1:
        raise ValueError('eval-every and lr-patience must be nonnegative; lr-drop-factor must be between 0 and 1')
    if args.lr_scheduler=='plateau' and (args.eval_every < 1 or not 0 < args.min_lr <= args.lr):
        raise ValueError('plateau requires eval-every > 0 and 0 < min-lr <= lr')
    if args.early_stopping_patience < 0 or (args.early_stopping_patience and not args.eval_every):
        raise ValueError('early stopping requires a positive validation interval and nonnegative patience')
    if not math.isfinite(args.word_loss_weight) or args.word_loss_weight <= 0:
        raise ValueError('word-loss-weight must be finite and positive')
    if not math.isfinite(args.replacement_loss_weight) or args.replacement_loss_weight <= 0:
        raise ValueError('replacement-loss-weight must be finite and positive')
    if args.pretrain_steps < 0 or bool(args.pretrain_steps) != bool(args.pretrain_text):
        raise ValueError('Supply --pretrain-text with positive --pretrain-steps')
    if args.pretrain_text and not Path(args.pretrain_text).is_file():
        raise FileNotFoundError(
            f'Pretraining text file not found: {args.pretrain_text}. '
            'See the pretraining section of docs/LexiFAR_Training.md to prepare it.'
        )
    if not math.isfinite(args.edit_target_weight) or args.edit_target_weight < 1.:
        raise ValueError('edit-target-weight must be finite and at least 1')
    if not math.isfinite(args.span_payload_weight) or args.span_payload_weight < 1.:
        raise ValueError('span-payload-weight must be finite and at least 1')
    grammar_per_batch = args.grammar_pairs_per_batch
    if grammar_per_batch < 0 or bool(args.grammar_data) != bool(grammar_per_batch):
        raise ValueError('Supply --grammar-data with a positive --grammar-pairs-per-batch')
    if grammar_per_batch and args.sampling != 'balanced':
        raise ValueError('Grammar training pairs require balanced sampling')
    torch.manual_seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device=torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    out=Path(args.output)
    if args.init_checkpoint and Path(args.init_checkpoint).resolve()==out.resolve():
        raise ValueError('Continuation output must differ from its parent')
    if (out/'weights.pt').exists() and not args.overwrite:
        raise ValueError('Output already contains weights; use a new directory or explicit --overwrite')
    data_dir = Path(args.data)
    prepared_tokenizer = load_prepared_tokenizer(data_dir)
    out.mkdir(parents=True,exist_ok=True)
    result_path = out/'result.json'
    all_train=read_rows(data_dir/'train.jsonl'); validation=read_rows(data_dir/'validation.jsonl')
    if not all_train or not validation: raise ValueError('Empty training or validation data')
    if any(row.get('synthetic') or row.get('training_only') or row.get('split') == 'train' for row in validation):
        raise ValueError('Sentence validation requires a nonsynthetic held-out split')
    train=all_train[:args.train_limit] if args.train_limit else all_train
    val=validation[:args.val_limit] if args.val_limit else validation
    grammar_rows = []
    if args.grammar_data:
        grammar_rows = read_rows(Path(args.grammar_data))
        if not grammar_rows or any(row.get('split') != 'train' or row.get('synthetic') is not True
                                   for row in grammar_rows):
            raise ValueError('Grammar data must contain only synthetic training rows')
        grammar_rows = [dict(row, grammar_training=True) for row in grammar_rows]
    fixed_rows = train[:args.batch_size]
    if args.sampling == 'balanced':
        real_train = [row for row in train if not row.get('synthetic')]
        synthetic_train = [row for row in train if row.get('synthetic')]
        real_per_batch = (args.batch_size + 1) // 2
        if args.batch_size < 2:
            raise ValueError('Balanced sampling requires a batch size of at least 2')
        synthetic_per_batch = args.batch_size // 2 - grammar_per_batch
        if synthetic_per_batch < 0 or len(grammar_rows) < grammar_per_batch:
            raise ValueError('Grammar pairs must fit in the synthetic half of the batch and the supplied corpus')
        if len(real_train) < real_per_batch or len(synthetic_train) < synthetic_per_batch:
            raise ValueError(f'Balanced sampling needs {real_per_batch} real and '
                             f'{synthetic_per_batch} synthetic training pairs per batch')
        fixed_rows = real_train[:real_per_batch] + synthetic_train[:synthetic_per_batch] + grammar_rows[:grammar_per_batch]
    train = train + grammar_rows
    parent=None
    if args.init_checkpoint:
        parent=Path(args.init_checkpoint)
        if parent.resolve()==out.resolve(): raise ValueError('Continuation output must differ from its parent')
        completed_parent = (parent/'result.json').is_file()
        if not completed_parent and not all((parent/name).is_file() for name in (
                'run_args.json', 'weights.pt', 'validation_progress.jsonl')):
            raise ValueError(f'No saved validation checkpoint to initialize from: {parent}')
        metadata_file = 'result.json' if completed_parent else 'run_args.json'
        parent_meta=json.loads((parent/metadata_file).read_text(encoding='utf8'))
        if not completed_parent and (parent_meta.get('checkpoint_selection') not in ('best-validation', 'best-edit-f05', 'best-range-f05')
                                     or not read_rows(parent/'validation_progress.jsonl')):
            raise ValueError(f'No saved validation checkpoint to initialize from: {parent}')
        if parent_meta['model']!='six_layer':
            raise ValueError('Continuation requires a six-layer checkpoint')
        tokenizer=AutoTokenizer.from_pretrained(parent/'tokenizer',local_files_only=True)
        if (prepared_tokenizer is not None
                and tokenizer.backend_tokenizer.to_str() != prepared_tokenizer.backend_tokenizer.to_str()):
            raise ValueError('Continuation requires the same tokenizer as the prepared dataset')
        six_config=SixLayerConfig.load(parent/'six_layer_config.json')
        if args.depth is not None and args.depth != six_config.depth:
            raise ValueError(f'Continuation requires the saved depth ({six_config.depth})')
        if args.recurrent_block is not None and args.recurrent_block != six_config.recurrent_block:
            raise ValueError(f'Continuation requires the saved recurrent block ({six_config.recurrent_block})')
        if args.middle_block is not None and args.middle_block != six_config.middle_block:
            raise ValueError(f'Continuation requires the saved middle block ({six_config.middle_block})')
        if args.word_guidance is not None and args.word_guidance != six_config.word_guidance:
            raise ValueError(f'Continuation requires the saved word guidance ({six_config.word_guidance})')
        if args.source_copy is not None and args.source_copy != six_config.source_copy:
            raise ValueError('Continuation requires the saved source-copy setting')
        if args.contextual_edits is not None and args.contextual_edits != six_config.contextual_edits:
            raise ValueError('Continuation requires the saved contextual-edit setting')
        if args.span_edits is False and six_config.span_edits:
            raise ValueError('Continue a span-edit checkpoint with span edits enabled')
    depth = six_config.depth if parent else args.depth or 'joint'
    if not parent and depth == 'joint' and args.word_guidance is None:
        args.word_guidance = 'open-vocabulary'
    open_words = six_config.open_vocabulary_words if parent else args.word_guidance == 'open-vocabulary'
    if args.pretrain_text and not open_words:
        raise ValueError('The language-model pretraining phase requires open-vocabulary joint training')
    if args.word_guidance in ('self-conditioned', 'open-vocabulary') and depth != 'joint':
        raise ValueError('The requested word guidance requires joint training')
    if open_words and not parent:
        if args.source_copy is False or args.contextual_edits is False:
            raise ValueError('Open-vocabulary training requires contextual edits and source copying')
        args.source_copy = args.contextual_edits = True
    if open_words:
        args.word_data = None
    edit_context = args.edit_context or (parent is not None and six_config.edit_context)
    if (args.rewrite_control or edit_context) and args.span_edits is False:
        raise ValueError('Rewrite control requires span edits')
    span_mode = edit_context or args.rewrite_control or bool(args.span_edits) or (six_config.span_edits if parent else False)
    select_ranges = args.checkpoint_selection == 'best-range-f05'
    select_edits = select_ranges or args.checkpoint_selection == 'best-edit-f05'
    select_best = args.checkpoint_selection != 'final'
    if select_edits and not span_mode:
        raise ValueError(f'{args.checkpoint_selection} requires span edits')
    controlled = edit_context or args.rewrite_control or (parent is not None and six_config.rewrite_control)
    validation_level = 'extended' if edit_context else DEFAULT_REWRITE_LEVEL
    upgrade_control = parent is not None and controlled and not six_config.rewrite_control
    localization = controlled or args.span_localization or (six_config.span_localization if parent else False)
    if controlled or args.sampling == 'rewrite-balanced':
        groups = [[] for _ in REWRITE_LEVELS]
        for row in train:
            groups[rewrite_level_id(row['source'], row['target'])].append(row)
        if not all(groups):
            raise ValueError('Rewrite control and balanced rewrite sampling require examples of all three levels')
        if args.sampling == 'rewrite-balanced':
            balanced_batches = rewrite_batches(groups, args.batch_size, args.seed)
    upgrade_localization = parent is not None and localization and not six_config.span_localization
    copy_contrast = localization or args.span_copy_contrast or (six_config.span_copy_contrast if parent else False)
    conditioned_payload = (args.span_conditioned_payload or copy_contrast
                           or (six_config.span_conditioned_payload if parent else False))
    pointer_mode = (args.span_boundary_pointer or conditioned_payload
                    or (six_config.span_boundary_pointer if parent else False))
    if pointer_mode and not (span_mode and (six_config.source_copy if parent else args.source_copy)):
        raise ValueError('span-boundary-pointer requires span edits and source copying')
    if args.span_payload_weight != 1. and not span_mode:
        raise ValueError('span-payload-weight requires span edits')
    upgrade_spans = parent is not None and span_mode and not six_config.span_edits
    upgrade_payload = parent is not None and conditioned_payload and not six_config.span_conditioned_payload
    generation_budget = args.max_length + (2 if span_mode else 0)
    if span_mode:
        if depth != 'joint' or (parent and not six_config.fuse_stage_outputs):
            raise ValueError('Span edits require joint training with the fused final head')
        if args.edit_target_weight != 1.:
            raise ValueError('Span edits use edit records as P4 targets and require --edit-target-weight 1')
        if parent and len(tokenizer) != six_config.text_vocab_size:
            raise ValueError('Initialization checkpoint and tokenizer text vocabularies differ')
        if parent and not isinstance(tokenizer.backend_tokenizer.decoder, decoders.ByteLevel):
            raise ValueError('Span-edit continuation requires a byte-level tokenizer')
    if args.source_copy and depth != 'joint':
        raise ValueError('Source copying requires joint training')
    if not parent and args.contextual_edits and not args.source_copy:
        raise ValueError('Contextual edit guidance requires --source-copy')
    if args.edit_target_weight > 1. and depth == 'medium':
        raise ValueError('Edit target weighting requires the final sentence head')
    word_rows = []
    word_hash = None
    replacements = {}
    if depth == 'joint' and not open_words:
        word_rows, word_hash = read_lexical_training(args.word_data)
        replacements = word_replacements(word_rows)
        if parent and replacements != six_config.word_replacements:
            raise ValueError('Continuation requires the saved word replacement vocabulary')
    if parent and args.max_length + generation_budget > six_config.max_positions:
        raise ValueError('Continuation max-length exceeds saved position capacity')
    if args.overwrite:
        # A reader uses result.json to identify a completed checkpoint.
        result_path.unlink(missing_ok=True)
    (out/'run_args.json').write_text(json.dumps(vars(args),indent=2),encoding='utf8')
    if not parent:
        tokenizer = prepared_tokenizer
        if tokenizer is None:
            build = build_tokenizer if args.tiny and not (span_mode or open_words) else build_subword_tokenizer
            tokenizer = build(all_train + word_rows + grammar_rows, out/'tokenizer')
        vocab_size = len(tokenizer) + (args.max_length + 1 if span_mode else 0)
        six_config=SixLayerConfig(vocab_size=vocab_size,d_model=32 if args.tiny else args.d_model,
            attention_heads=args.attention_heads,ffn_dim=64 if args.tiny else args.ffn_dim,
            dropout=0. if args.tiny else args.dropout,max_positions=2*args.max_length+2,
            pad_token_id=tokenizer.pad_token_id,bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,depth=depth,word_replacements=replacements,
            prediction_stages=4 if depth == 'joint' else 3, fuse_stage_outputs=depth == 'joint',
            candidate_guidance=depth == 'joint' and args.word_guidance in (None, 'candidates'),
            self_conditioned_guidance=args.word_guidance == 'self-conditioned', open_vocabulary_words=open_words,
            source_copy=bool(args.source_copy), contextual_edits=bool(args.contextual_edits), span_edits=span_mode,
            recurrent_block=args.recurrent_block or 'rnn', middle_block=args.middle_block or 'transformer',
            span_boundary_pointer=pointer_mode, span_conditioned_payload=conditioned_payload,
            span_copy_contrast=copy_contrast)
    elif upgrade_spans:
        six_config = replace(six_config, span_edits=True, vocab_size=len(tokenizer) + six_config.max_positions // 2,
                             span_boundary_pointer=pointer_mode, span_conditioned_payload=conditioned_payload,
                             span_copy_contrast=copy_contrast)
    elif (upgrade_payload or pointer_mode != six_config.span_boundary_pointer
          or copy_contrast != six_config.span_copy_contrast):
        six_config = replace(six_config, span_boundary_pointer=pointer_mode,
                             span_conditioned_payload=conditioned_payload, span_copy_contrast=copy_contrast)
    if localization and not six_config.span_localization:
        six_config = replace(six_config, span_localization=True)
    if controlled and not six_config.rewrite_control:
        six_config = replace(six_config, rewrite_control=True)
    if edit_context:
        six_config = replace(six_config, edit_context=True)
    if open_words and not isinstance(tokenizer.backend_tokenizer.decoder, decoders.ByteLevel):
        raise ValueError('Open-vocabulary words require a byte-level tokenizer')
    tokenizer.padding_side='right'; tokenizer.save_pretrained(out/'tokenizer')
    six_config.save(out/'six_layer_config.json');model=SixLayerRewriter(six_config)
    if parent:
        weights = torch.load(parent/'weights.pt', map_location='cpu', weights_only=True)
        if upgrade_spans:
            boundaries = model.token_embedding.weight.detach()[six_config.text_vocab_size:]
            weights['token_embedding.weight'] = torch.cat((weights['token_embedding.weight'], boundaries))
        if upgrade_payload:
            weights['span_payload_projection.weight'] = model.span_payload_projection.weight.detach().clone()
        if upgrade_localization:
            for name, value in model.span_start_head.state_dict().items():
                weights['span_start_head.' + name] = value
        if upgrade_control:
            weights['rewrite_embeddings'] = model.rewrite_embeddings.detach().clone()
        model.load_state_dict(weights, strict=True)
    if args.reject_truncation or span_mode:
        for split,rows in [('train',train),('validation',val)]:
            for row in rows:
                for field in ['source','target']:
                    if len(tokenizer(row[field])['input_ids'])>args.max_length:
                        raise ValueError(f'{split} {row["id"]} {field} exceeds max-length; refusing silent truncation')
    model.to(device)
    word_task = checkpoint_word_task(model, tokenizer, device, args.max_length)
    word_examples = word_task.training_examples(train if open_words else word_rows) if word_task else []
    fixed_words = word_examples[:args.batch_size]
    word_rng = random.Random(args.seed + 1)
    pretraining = None
    if args.pretrain_text:
        test_path = data_dir / 'test.jsonl'
        filter_test = test_path.is_file()
        held_out = {' '.join(row[field].split()).casefold()
                    for row in validation + (read_rows(test_path) if filter_test else [])
                    for field in ('source', 'target')}
        pretraining = pretrain_language_model(model, tokenizer, device, args, held_out)
        pretraining['test_split_checked_for_exact_overlap'] = filter_test
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=args.lr_drop_factor,patience=args.lr_patience,threshold=.001,threshold_mode='rel',min_lr=args.min_lr) if args.lr_scheduler=='plateau' else None

    def train_objective(rows, words):
        inputs, edit_loss = _prepare_batch(rows, tokenizer, device, args.max_length, word_task, model_config=six_config,
                                          supervise_edits=True, edit_weight=args.edit_target_weight,
                                          span_payload_weight=args.span_payload_weight)
        sentence = model.sequence_losses(**inputs)
        loss = sum(sentence.values()) / len(sentence)
        terms = {f'{name}_cross_entropy': value for name, value in sentence.items()}
        if six_config.span_conditioned_payload:
            terms['deep_loss'] = terms.pop('deep_cross_entropy')
        if edit_context:
            terms['medium_loss'] = terms.pop('medium_cross_entropy')
        if open_words:
            replacement_loss = word_task.replacement_loss(words)
            if replacement_loss is not None:
                loss = loss + args.replacement_loss_weight * replacement_loss
                terms['replacement_cross_entropy'] = replacement_loss
        elif word_task:
            word_stages = word_task.losses(words)
            word_loss = torch.stack(word_stages).mean()
            loss = loss + args.word_loss_weight * word_loss
            terms['word_cross_entropy'] = word_loss
            terms.update({f'p{index}_word_cross_entropy': value
                          for index, value in enumerate(word_stages, start=1)})
        if edit_loss is not None:
            loss = loss + args.word_loss_weight * edit_loss
            terms['source_edit_cross_entropy'] = edit_loss
        return loss, terms

    @torch.no_grad()
    def fixed_loss():
        model.eval()
        return train_objective(fixed_rows, fixed_words)[0].item()
    @torch.no_grad()
    def validation_losses(*, decode=False):
        model.eval()
        triples = []
        numerators = dict.fromkeys(model.sentence_depths, 0.)
        denominators = dict.fromkeys(model.sentence_depths, 0)
        for i in range(0,len(val),args.batch_size):
            rows = val[i:i+args.batch_size]
            b = batch(rows, tokenizer, device, args.max_length, word_task, model_config=six_config)
            for name, value in model.sequence_losses(**b).items():
                tokens = target_token_count(b, name)
                numerators[name] += value.item()*tokens
                denominators[name] += tokens
            if decode:
                sources = [row['source'] for row in rows]
                outputs = generate_predictions(model, tokenizer, sources, b, generation_budget)
                triples.extend((row['source'], row['target'], result['guarded_prediction'])
                               for row, (result, _) in zip(rows, outputs, strict=True))
        losses = {name: value/denominators[name] for name, value in numerators.items()}
        return losses, triples

    def validation_score(by_depth):
        if six_config.fuse_stage_outputs:
            return by_depth['deep']
        return sum(by_depth.values()) / len(by_depth)

    validation_history=[]; validation_seconds=0.; best_entry=None; unimproved=0
    validation_path=out/'validation_progress.jsonl'
    validation_path.write_text('',encoding='utf8')
    def record_validation(step):
        nonlocal validation_seconds,best_entry,unimproved
        validation_start=time.perf_counter()
        print(f'[validation {step}/{args.steps}] Evaluating {len(val)} pairs', flush=True)
        by_depth, triples = validation_losses(decode=select_edits or controlled)
        value = validation_score(by_depth)
        fixed_value=fixed_loss()
        if not math.isfinite(value): raise RuntimeError('Non-finite validation loss')
        before=optimizer.param_groups[0]['lr']
        if scheduler is not None: scheduler.step(value)
        after=optimizer.param_groups[0]['lr']
        entry={'step':step,'validation_cross_entropy':value,'fixed_train_batch_loss':fixed_value,'learning_rate':before,'next_learning_rate':after}
        entry['validation_cross_entropy_by_depth'] = by_depth
        if triples:
            edits = exact_edit_metrics(triples, detailed=edit_context or select_ranges)
            if select_ranges:
                entry['selection_range_f05'] = edits['range_f05']
                print(f"Guarded range F0.5={edits['range_f05']:.4f} deletions={edits['deletions']}", flush=True)
            if select_edits:
                entry['guarded_exact_edits'] = edits
            if controlled:
                entry['rewrite_validation'] = dict(
                    level=validation_level, exact_edits=edits,
                    copy_rate=sum(s.strip() == p.strip() for s, _, p in triples) / len(triples),
                    alphanumeric_copy_rate=sum(same_alphanumeric_text(s, p) for s, _, p in triples) / len(triples),
                    output_levels=dict(Counter(REWRITE_LEVELS[rewrite_level_id(s, p)] for s, _, p in triples)))
                print(f"Guarded alphanumeric copy rate={entry['rewrite_validation']['alphanumeric_copy_rate']:.2%}",
                      flush=True)
            print(f"Guarded validation edit F0.5={edits['f05']:.4f} starts={edits['matched_starts']} "
                  f"ranges={edits['matched_ranges']} matched={edits['matched']} "
                  f"missed={edits['missed']} extra={edits['extra']}", flush=True)
        validation_history.append(entry)
        if best_entry is None or validation_rank(entry) < validation_rank(best_entry):
            best_entry=entry; unimproved=0
            if select_best: torch.save(model.state_dict(),out/'weights.pt')
        else: unimproved+=1
        with validation_path.open('a',encoding='utf8') as stream: stream.write(json.dumps(entry)+'\n')
        print(f'[validation {step}/{args.steps}] loss={value:.4f} fixed_train_loss={fixed_value:.4f} lr={before:.2e} next_lr={after:.2e}',flush=True)
        validation_seconds+=time.perf_counter()-validation_start
        return entry
    print(f'Training {args.model} on {device}: {len(train)} training pairs, {len(val)} validation pairs, {args.steps} steps',flush=True)
    initial=fixed_loss(); log=[]; start=time.perf_counter()
    print(f'Initial fixed-batch loss: {initial:.4f}',flush=True)
    progress_path=out/'training_progress.jsonl'
    progress_path.write_text('',encoding='utf8')
    if args.eval_every or select_best: record_validation(0)
    order=[]; completed_epochs=0; examples_seen=0
    real_examples_seen = 0
    for step in range(args.steps):
        model.train()
        if args.sampling == 'balanced':
            chosen = random.sample(real_train, real_per_batch)
            chosen.extend(random.sample(synthetic_train, synthetic_per_batch))
            if grammar_per_batch:
                chosen.extend(random.sample(grammar_rows, grammar_per_batch))
            random.shuffle(chosen)
        elif args.sampling == 'rewrite-balanced':
            chosen = next(balanced_batches)
        elif args.sampling=='shuffle-epochs':
            if not order:
                order=list(range(len(train))); random.shuffle(order); completed_epochs+=1
            chosen=[train[index] for index in order[:args.batch_size]]; del order[:args.batch_size]
        else: chosen=random.sample(train,min(args.batch_size,len(train)))
        examples_seen+=len(chosen)
        real_examples_seen += sum(not row.get('synthetic') for row in chosen)
        words = word_rng.sample(word_examples, min(args.batch_size, len(word_examples)))
        optimizer.zero_grad(set_to_none=True)
        loss, terms = train_objective(chosen, words)
        if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
        loss.backward(); grad_norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        learning_rate=optimizer.param_groups[0]['lr']; optimizer.step()
        loss_value=loss.item()
        recent=[entry['train_loss'] for entry in log[-19:]]+[loss_value]
        entry={'step':step+1,'train_loss':loss_value,'train_loss_ma20':sum(recent)/len(recent),'learning_rate':learning_rate,'gradient_norm_before_clip':grad_norm.item()}
        entry.update({name: value.item() for name, value in terms.items()})
        log.append(entry)
        with progress_path.open('a',encoding='utf8') as stream:
            stream.write(json.dumps(entry)+'\n')
            stream.flush()
        if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            progress = (f"[train {step + 1}/{args.steps}] loss={loss_value:.4f} "
                        f"ma20={entry['train_loss_ma20']:.4f}")
            if six_config.fuse_stage_outputs:
                p4_key, p4_label = (('deep_loss', 'p4_loss') if six_config.span_conditioned_payload
                                    else ('deep_cross_entropy', 'p4_ce'))
                medium_key = 'medium_loss' if edit_context else 'medium_cross_entropy'
                progress += (f" p3_loss={entry[medium_key]:.4f}"
                             f" {p4_label}={entry[p4_key]:.4f}")
                if 'word_cross_entropy' in entry:
                    progress += f" word_ce={entry['word_cross_entropy']:.4f}"
                if 'replacement_cross_entropy' in entry:
                    progress += f" replacement_ce={entry['replacement_cross_entropy']:.4f}"
            if 'source_edit_cross_entropy' in entry:
                progress += f" edit_ce={entry['source_edit_cross_entropy']:.4f}"
            print(f'{progress} lr={learning_rate:.2e} elapsed={time.perf_counter() - start:.1f}s', flush=True)
        if args.eval_every and (step+1)%args.eval_every==0: record_validation(step+1)
        if args.early_stopping_patience and unimproved>=args.early_stopping_patience:
            print(f"Early stopping after {step+1} updates; best validation step={best_entry['step']}",flush=True)
            break
    actual_steps=step+1
    if device.type=='cuda': torch.cuda.synchronize()
    elapsed=time.perf_counter()-start-validation_seconds; final=fixed_loss(); model.eval()
    print('Computing validation loss...',flush=True)
    final_validation = (validation_history[-1] if validation_history and validation_history[-1]['step']==actual_steps
                        else record_validation(actual_steps))
    final_vl = final_validation['validation_cross_entropy']
    best_step = best_entry['step']
    best_value = min(entry['validation_cross_entropy'] for entry in validation_history)
    if select_best:
        model.load_state_dict(torch.load(out/'weights.pt',map_location=device,weights_only=True)); final=fixed_loss()
        selected_validation, _ = validation_losses()
        if best_step == 0:
            print('Selected step 0. No optimizer updates are included in the selected weights.', flush=True)
    else: selected_validation = final_validation['validation_cross_entropy_by_depth']
    vl = validation_score(selected_validation)
    print(f'Validation cross-entropy: {vl:.4f}',flush=True)
    with torch.no_grad():
        inp=batch(val[:2],tokenizer,device,args.max_length,word_task,model_config=six_config)
        generated = generate_predictions(model, tokenizer, [row['source'] for row in val[:2]], inp, generation_budget)
    predictions = [dict(id=row['id'], source=row['source'], reference=row['target'], **prediction)
                   for row, (prediction, _) in zip(val[:2], generated, strict=True)]
    result={'model':'six_layer','seed':args.seed,'steps':args.steps,'train_pairs':len(train),'validation_pairs':len(val),'max_length':args.max_length,'batch_size':args.batch_size,'learning_rate':args.lr,'fixed_train_batch_loss_before':initial,'fixed_train_batch_loss_after':final,'validation_cross_entropy':vl,'seconds_training':elapsed,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None,'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'train_truncated_sources':sum(len(tokenizer(r['source'])['input_ids'])>args.max_length for r in train),'train_truncated_targets':sum(len(tokenizer(r['target'])['input_ids'])>args.max_length for r in train),'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,'torch':torch.__version__,'test_set_used':False,'args':vars(args)}
    result.update(steps=actual_steps,requested_steps=args.steps,final_step_validation_cross_entropy=final_vl,
                  checkpoint_selection=args.checkpoint_selection,selected_step=best_step if select_best else actual_steps,
                  best_recorded_validation_cross_entropy=best_value,final_learning_rate=optimizer.param_groups[0]['lr'],
                  lr_scheduler=args.lr_scheduler,seconds_validation=validation_seconds,sampling=args.sampling,
                  examples_seen=examples_seen,dataset_equivalent_passes=examples_seen/len(train),optimizer_reinitialized=True,
                  parent_checkpoint=str(parent) if parent else None,parent_weights_sha256=file_hash(parent/'weights.pt') if parent else None,
                  data_sha256={split:file_hash(Path(args.data)/(split+'.jsonl')) for split in ['train','validation']})
    result.update(initialization=('local checkpoint: '+str(parent)) if parent else 'random six-layer model; training-only tokenizer',
        backend='reference',layer_layout=list(model.layer_layout),sequence_layers=6,
        recurrent_block=six_config.recurrent_block, middle_block=six_config.middle_block,
        rewrite_depth=six_config.depth,active_sequence_layers=model.active_layer_count,
        active_layer_layout=list(model.layer_layout[:model.active_layer_count]),
        conditional_generation='causal source prefix with source copying and target-only token loss'
        if six_config.source_copy else 'causal source prefix; target-only token loss',
        source_copy=six_config.source_copy, contextual_edits=six_config.contextual_edits,
        real_examples_seen=real_examples_seen,
        synthetic_examples_seen=examples_seen-real_examples_seen,
        edit_target_weight=args.edit_target_weight,
        experiment_type=('pipeline smoke test, not a quality comparison' if args.tiny else
                         'six-layer synthetic-augmented exploratory training' if any(row.get('synthetic') for row in train)
                         else 'six-layer real-revision training'),
        cross_entropy_comparability='Compare CE only when tokenization and evaluation protocol match.')
    if not parent:
        result['fresh_input_embedding_std'] = model.input_embedding_init_std
    else:
        result['parent_run_completed'] = completed_parent
    if grammar_rows:
        result.update(grammar_training_pairs=len(grammar_rows), grammar_examples_seen=actual_steps * grammar_per_batch,
                      grammar_data_sha256=file_hash(Path(args.grammar_data)))
    if pretraining is not None:
        result['language_model_pretraining'] = pretraining
        result['test_set_used'] = pretraining['test_split_checked_for_exact_overlap']
    result['validation_cross_entropy_by_depth'] = selected_validation
    if word_task:
        fused = six_config.fuse_stage_outputs
        result.update(word_training_pairs=len(word_examples), word_training_data_sha256=word_hash,
                      rewrite_modes=(['shallow', 'final'] if open_words else ['final'] if fused
                                     else ['shallow', *model.sentence_depths]),
                      fuse_stage_outputs=fused,
                      candidate_guidance=six_config.candidate_guidance,
                      word_guidance=six_config.word_guidance,
                      prediction_stage_layers=list(model.prediction_stage_layers),
                      objective_weights=({'word': args.word_loss_weight, 'aux_sentence': .5, 'final_sentence': .5}
                                         if fused else {'shallow': args.word_loss_weight, 'medium': .5, 'deep': .5}),
                      checkpoint_selection_metric=('Fused final validation cross-entropy' if fused else
                                                   'Mean of medium and deep validation cross-entropies'))
        if six_config.contextual_edits:
            result['objective_weights']['source_edit'] = args.word_loss_weight
        if open_words:
            result['objective_weights'].pop('word')
            result['objective_weights']['replacement'] = args.replacement_loss_weight
            result['word_training_data_sha256'] = file_hash(data_dir / 'train.jsonl')
    manifest=data_dir/'manifest.json'
    if manifest.exists():result['training_data_manifest_sha256']=file_hash(manifest)
    result.update(validation_examples_max_new_tokens=generation_budget, span_edits=six_config.span_edits,
                  added_edit_boundary_embeddings=six_config.edit_position_count if upgrade_spans else 0)
    if span_mode:
        result['span_payload_weight'] = args.span_payload_weight
        result['span_boundary_pointer'] = six_config.span_boundary_pointer
        result['span_conditioned_payload'] = six_config.span_conditioned_payload
        result['span_copy_contrast'] = six_config.span_copy_contrast
        result['span_localization'] = six_config.span_localization
    if controlled or args.sampling == 'rewrite-balanced':
        result['rewrite_training_counts'] = dict(zip(REWRITE_LEVELS, map(len, groups)))
    if controlled:
        result.update(rewrite_control=True, rewrite_level=validation_level,
                      copy_objective='gold-vs-copy-and-retain',
                      selected_rewrite_validation=(best_entry if select_best else final_validation)['rewrite_validation'])
    if edit_context:
        result.update(edit_context=True, boundary_loss_weight=BOUNDARY_LOSS_WEIGHT,
                      deletion_loss_weight=DELETION_LOSS_WEIGHT, context_token_weight=2.)
    if six_config.span_conditioned_payload:
        result['span_action_loss_weight'] = SPAN_ACTION_LOSS_WEIGHT
    if six_config.span_copy_contrast:
        result['span_opening_target'] = 'exact-start-or-eos' if localization else 'edit-or-retain'
        result['span_opening_loss_weight'] = SPAN_ACTION_LOSS_WEIGHT
        result['span_copy_contrast_weight'] = SPAN_COPY_CONTRAST_WEIGHT
    if six_config.span_boundary_pointer:
        result['checkpoint_selection_metric'] = 'Fused final validation cross-entropy over legal continuations after BOS'
        result['cross_entropy_comparability'] = 'Compare P4 CE only within the same tokenizer and span loss protocol.'
    if select_edits:
        result['checkpoint_selection_metric'] = 'Guarded validation exact edit F0.5, then lower P4 cross-entropy'
        result['selected_guarded_exact_edits'] = best_entry['guarded_exact_edits']
        if select_ranges:
            result['checkpoint_selection_metric'] = 'Guarded range F0.5, exact edit F0.5, then lower P4 CE'
    torch.save(model.state_dict(),out/'weights.pt')
    for name, data in [('training_log.json', log), ('validation_log.json', validation_history),
                       ('validation_examples.json', predictions)]:
        (out/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf8')
    pending_result = result_path.with_suffix('.json.tmp')
    pending_result.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    pending_result.replace(result_path)
    print(json.dumps(result,indent=2),flush=True)
    print(f'Training complete. Results: {out.resolve()}',flush=True)
    return result

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['six_layer'],default='six_layer')
    p.add_argument('--tiny',action='store_true',help='Use small model dimensions for pipeline checks')
    p.add_argument('--data',default='data/academic-pairs-v1')
    p.add_argument('--output',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--train-limit',type=int,default=0,help='0 uses the entire training split')
    p.add_argument('--val-limit',type=int,default=0,help='0 uses the entire validation split')
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--max-length',type=int,default=192)
    p.add_argument('--lr',type=float,help='Default: tiny=1e-3, otherwise 3e-4')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device')
    p.add_argument('--log-every', type=int, default=1, help='Print progress every N updates (default: 1)')
    p.add_argument('--depth', choices=CHECKPOINT_DEPTHS,
                   help='New runs default to joint; continuations use the saved depth')
    p.add_argument('--recurrent-block', choices=RECURRENT_BLOCKS,
                   help='First two blocks: single-direction tanh RNN (new-run default) or LSTM; continuations use the saved choice')
    p.add_argument('--middle-block', choices=MIDDLE_BLOCKS,
                   help='Middle two blocks: causal Transformer (default) or tokenwise feed-forward only')
    p.add_argument('--word-data', default='data/word-formality-v1/train.jsonl', help='Word training pairs for the joint model')
    p.add_argument('--word-loss-weight', type=float, default=.25,
                   help='Weight on the edit detector, or legacy word and position losses')
    p.add_argument('--replacement-loss-weight', type=float, default=.25,
                   help='Weight on teacher-forced open-vocabulary replacement loss')
    p.add_argument('--pretrain-text', help='Local UTF-8 English pretraining text, one example per line')
    p.add_argument('--pretrain-steps', type=int, default=0, help='Causal language-model updates before fine-tuning')
    p.add_argument('--grammar-data', help='Optional synthetic grammar pairs for training')
    p.add_argument('--grammar-pairs-per-batch', type=int, default=0, help='Grammar slots within the synthetic half of a balanced batch')
    p.add_argument('--edit-target-weight', type=float, default=1., help='P4 target multiplier at aligned edits and deletion boundaries')
    p.add_argument('--span-payload-weight', type=float, default=1., help='Training-only P4 weight on span replacement text')
    p.add_argument('--word-guidance', choices=['open-vocabulary', 'position', 'candidates', 'self-conditioned'],
                   help='Fresh joint runs default to open-vocabulary; continuations use the saved setting')
    p.add_argument('--source-copy', action=argparse.BooleanOptionalAction,
                   help='Mix source copying into P4. Continuations use the saved setting.')
    p.add_argument('--contextual-edits', action=argparse.BooleanOptionalAction,
                   help='Learn edit positions from real sentence pairs and guide source copying.')
    p.add_argument('--span-edits', action=argparse.BooleanOptionalAction,
                   help='Train P4 to emit ordered whole-word edits. Compatible fused checkpoints can be adapted.')
    p.add_argument('--span-boundary-pointer', action='store_true',
                   help='Score P4 boundaries against source words, with loss over legal continuations after BOS')
    p.add_argument('--span-conditioned-payload', action='store_true',
                   help='Train P4 payloads with selected source context, local copying and edit-action supervision')
    p.add_argument('--span-copy-contrast', action='store_true',
                   help='Train P4 to distinguish required span edits from exact source copies')
    p.add_argument('--span-localization', action='store_true',
                   help='Add local start scoring and exact first-boundary supervision to copy contrast')
    p.add_argument('--rewrite-control', action='store_true',
                   help='Condition P4 on lexical change and rank target decisions above copying')
    p.add_argument('--edit-context', action='store_true',
                   help='Train all edit boundaries, deletion decisions and contextual transitions')
    p.add_argument('--d-model',type=int,default=192,help='Six-layer hidden width')
    p.add_argument('--attention-heads',type=int,default=4,help='Six-layer attention head count')
    p.add_argument('--ffn-dim',type=int,default=768,help='Six-layer Transformer feed-forward width')
    p.add_argument('--dropout',type=float,default=.1,help='Six-layer residual dropout')
    p.add_argument('--eval-every',type=int,default=250,help='Validation interval in optimizer steps; 0 disables intermediate validation')
    p.add_argument('--lr-scheduler',choices=['constant','plateau'],default='constant')
    p.add_argument('--lr-drop-factor',type=float,default=.5)
    p.add_argument('--lr-patience',type=int,default=1,help='Number of unimproved validation checks tolerated before reducing LR')
    p.add_argument('--min-lr',type=float,default=1e-6)
    p.add_argument('--init-checkpoint',help='Initialize matching model, tokenizer and config from local weights; start a new optimizer')
    p.add_argument('--checkpoint-selection', choices=['final', 'best-validation', 'best-edit-f05', 'best-range-f05'],
                   default='best-validation', help='Select by step, CE, exact edits or ranges. Validation includes step 0.')
    p.add_argument('--early-stopping-patience',type=int,default=0,help='Stop after this many unimproved validation checks; 0 disables')
    p.add_argument('--sampling', choices=['random-batches', 'shuffle-epochs', 'balanced', 'rewrite-balanced'],
                   default='shuffle-epochs', help='Balanced batches use half real pairs, rounded up')
    p.add_argument('--reject-truncation',action='store_true')
    p.add_argument('--overwrite',action='store_true',help='Explicitly allow replacing an existing output checkpoint')
    return p
if __name__=='__main__': run(parser().parse_args())
