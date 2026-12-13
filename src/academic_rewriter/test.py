"""Evaluate a local checkpoint on a full held-out split."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
from difflib import SequenceMatcher
import json
from pathlib import Path

import torch
from .evaluate import evaluate
from .joint_words import changed_source_spans, checkpoint_word_task, open_vocabulary_evaluation_example
from .lexical import evaluate_lexical, read_lexical_evaluation
from .rewrite import (add_selective_predictions, generate_predictions, load_checkpoint, resolve_rewrite_level,
                      resolve_span_retry, same_alphanumeric_text)
from .run import batch, file_hash, read_rows, target_token_count
from .six_layer import NEURAL_DEPTHS, WORD_LAYERS
from .span_edits import REWRITE_LEVELS, exact_edit_metrics, rewrite_level_id, word_units


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data', default='data/academic-pairs-v1')
    p.add_argument('--split', choices=['validation', 'test'], default='test')
    p.add_argument('--output', help='Default: CHECKPOINT/evaluation/SPLIT-BUDGET')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='0 evaluates the entire split')
    p.add_argument('--word-test', help='Optional independently reviewed word pairs for the joint checkpoint')
    p.add_argument('--no-word-guidance', action='store_true', help='Disable word guidance for neural sentence rewrites')
    p.add_argument('--max-new-tokens', type=int, default=192, help='Maximum generated tokens per example')
    p.add_argument('--span-copy-scale', type=float, default=1., help='Scale the learned span payload copy gate from 0 to 1')
    p.add_argument('--span-local-copy', action='store_true',
                   help='Let P4 copy payload tokens only from the selected source range')
    p.add_argument('--span-aggregate-start', action='store_true',
                   help='Reproduce the previous summed-boundary opening decision for comparison')
    p.add_argument('--span-retry', action=argparse.BooleanOptionalAction,
                   help='Try other starts for near copies (default on for localization without rewrite control)')
    p.add_argument('--rewrite-level', choices=REWRITE_LEVELS, help='Fixed lexical change level for the entire split')
    p.add_argument('--selective-edits', action='store_true', help='Also report edits reviewed by P3')
    p.add_argument('--device', help='Default: cuda when available, otherwise cpu')
    return p


def evaluation_output_path(args):
    folder = f'{args.split}-{args.max_new_tokens}'
    if args.no_word_guidance:
        folder += '-no-word-guidance'
    if args.span_copy_scale != 1.:
        folder += f'-copy-scale-{args.span_copy_scale:g}'
    if args.span_local_copy:
        folder += '-local-copy'
    if args.span_aggregate_start:
        folder += '-aggregate-start'
    if args.span_retry:
        folder += '-retry'
    if args.rewrite_level:
        folder += f'-{args.rewrite_level}'
    if getattr(args, 'selective_edits', False):
        folder += '-selective'
    return Path(args.output) if args.output else Path(args.checkpoint)/'evaluation'/folder


def generation_diagnostics(sequence, tokenizer, source, reference, max_length, max_new_tokens):
    """Record an observed cap hit, not a claim that every capped output is incomplete."""
    tokens = list(sequence)[1:]  # Exclude the model's initial BOS marker.
    while tokens and tokens[-1] == tokenizer.pad_token_id:
        tokens.pop()
    source_tokens = len(tokenizer(source)['input_ids'])
    reference_tokens = len(tokenizer(reference)['input_ids'])
    return dict(generated_tokens=len(tokens), generation_limit_reached=len(tokens) >= max_new_tokens,
                source_tokens=source_tokens, reference_tokens=reference_tokens,
                input_truncated=source_tokens > max_length, target_truncated=reference_tokens > max_length)


def sentence_metrics(predictions, depth, cross_entropy):
    metrics = evaluate(predictions)
    metrics.update(cross_entropy=cross_entropy, active_sequence_layers=NEURAL_DEPTHS[depth],
                   generation_limit_reached_count=sum(r['generation_limit_reached'] for r in predictions),
                   input_truncated_count=sum(r['input_truncated'] for r in predictions),
                   target_truncated_count=sum(r['target_truncated'] for r in predictions),
                   diagnostic_note='A cap hit means the output used the complete generation budget; '
                                   'it does not prove every such sentence is incomplete.')
    if any('fact_error' in row for row in predictions):
        metrics['fact_error_counts'] = dict(Counter(row['fact_error'] for row in predictions if row.get('fact_error')))
    if predictions and 'edit_status' in predictions[0]:
        edits = [edit for row in predictions for edit in row['edits']]
        reference_operations = Counter(dict(insert=0, delete=0, replace=0))
        matched = missed = extra = 0
        for row in predictions:
            alignment = SequenceMatcher(None, word_units(row['source']), word_units(row['reference']), autojunk=False)
            reference_operations.update(kind for kind, *_ in alignment.get_opcodes() if kind != 'equal')
            reference = changed_source_spans(row['source'], row['reference'])
            predicted = changed_source_spans(row['source'], row['prediction'])
            matched += len(reference & predicted)
            missed += len(reference - predicted)
            extra += len(predicted - reference)
        metrics.update(
            exact_edits=exact_edit_metrics(((r['source'], r['reference'], r['prediction']) for r in predictions),
                                           detailed=True),
            edit_status_counts=dict(Counter(row['edit_status'] for row in predictions)),
            edit_operation_counts=dict(
                insert=sum(not edit['source'] for edit in edits),
                delete=sum(not edit['target'] for edit in edits),
                replace=sum(bool(edit['source']) and bool(edit['target']) for edit in edits),
            ),
            reference_edit_operation_counts=dict(reference_operations),
            deletion_only_count=sum(bool(row['edits']) and all(not edit['target'] for edit in row['edits'])
                                    for row in predictions),
            unchanged_when_reference_changed_count=sum(
                row['prediction'] == row['source'] and row['reference'] != row['source'] for row in predictions
            ),
            source_edit_positions=dict(
                matched=matched, missed=missed, extra=extra,
                precision=matched / (matched + extra) if matched + extra else None,
                recall=matched / (matched + missed) if matched + missed else None,
            ),
        )
    if predictions and all('guarded_prediction' in row for row in predictions):
        for mode in ('guarded', 'selective'):
            field = f'{mode}_prediction'
            if field not in predictions[0]:
                continue
            scores = evaluate([dict(row, prediction=row[field]) for row in predictions])
            scores['exact_edits'] = exact_edit_metrics(
                ((r['source'], r['reference'], r[field]) for r in predictions), detailed=True)
            scores['output_levels'] = dict(Counter(REWRITE_LEVELS[rewrite_level_id(r['source'], r[field])]
                                                   for r in predictions))
            scores['alphanumeric_copy_rate'] = sum(
                same_alphanumeric_text(r['source'], r[field]) for r in predictions) / len(predictions)
            metrics[f'{mode}_rewrite'] = scores
        if 'selective_rewrite' in metrics:
            metrics['selective_rewrite'].update(
                accepted_count=sum(len(r['accepted_edits']) for r in predictions),
                rejected_counts=dict(Counter(e['reason'] for r in predictions for e in r['rejected_edits'])),
                fallback_counts=dict(Counter(r['selective_fallback'] for r in predictions if r['selective_fallback'])))
        metrics['fallback_counts'] = dict(Counter(row['fallback'] for row in predictions if row['fallback']))
        if 'retry_start_rank' in predictions[0]:
            metrics['retry_selected_count'] = sum(r['retry_start_rank'] is not None for r in predictions)
            metrics['greedy_guarded'] = dict(
                copy_rate=sum(r['source'].strip() == r['greedy_guarded_prediction'].strip()
                              for r in predictions) / len(predictions),
                alphanumeric_copy_rate=sum(same_alphanumeric_text(r['source'], r['greedy_guarded_prediction'])
                                           for r in predictions) / len(predictions),
                exact_edits=exact_edit_metrics((r['source'], r['reference'], r['greedy_guarded_prediction'])
                                               for r in predictions))
    return metrics


@torch.no_grad()
def run(args):
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.limit < 0:
        raise ValueError('batch-size and max-new-tokens must be positive; limit must be nonnegative')
    root = Path(args.checkpoint)
    data = Path(args.data)
    split_path = data / f'{args.split}.jsonl'
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.is_file() else {}
    public_corpus = manifest.get('corpus_format') == 'public-revisions-v4'
    if public_corpus and file_hash(split_path) != manifest['data_sha256'][args.split]:
        raise ValueError('Public corpus evaluation split fingerprint changed')
    rows = read_rows(split_path)
    if any(row.get('synthetic') or row.get('training_only') or row.get('split') == 'train' for row in rows):
        raise ValueError('Sentence evaluation requires a nonsynthetic held-out split')
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError('Empty evaluation split')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, tokenizer, meta = load_checkpoint(root, device)
    if args.selective_edits and not model.config.edit_context:
        raise ValueError('selective-edits requires an edit-context checkpoint')
    args.span_retry = resolve_span_retry(model.config, args.span_retry, aggregate=args.span_aggregate_start)
    args.rewrite_level = resolve_rewrite_level(model.config, args.rewrite_level)
    model.validate_span_copy_scale(args.span_copy_scale)
    if args.span_aggregate_start and not model.config.span_edits:
        raise ValueError('span-aggregate-start requires a span editing checkpoint')
    if args.span_local_copy and not model.config.span_boundary_pointer:
        raise ValueError('span-local-copy requires a span boundary pointer checkpoint')
    if model.config.span_edits and args.max_new_tokens < 2:
        raise ValueError('Span edits require a generation budget of at least two tokens')
    max_length = meta['max_length']
    fused = model.config.fuse_stage_outputs
    depths = ('deep',) if fused else model.sentence_depths
    word_task = checkpoint_word_task(model, tokenizer, device, max_length)
    sentence_word_task = None if args.no_word_guidance else word_task
    compare_depths = word_task is not None and not fused
    word_rows = None
    word_options = {'example': open_vocabulary_evaluation_example} if model.config.open_vocabulary_words else {}
    if args.word_test:
        if word_task is None:
            raise ValueError('--word-test requires a joint checkpoint')
        word_rows = read_lexical_evaluation(args.word_test, meta.get('word_training_data_sha256'), **word_options)
    out = evaluation_output_path(args)
    out.mkdir(parents=True, exist_ok=True)
    print(f'Loading {root} on {device}; evaluating {len(rows)} {args.split} pairs', flush=True)
    predictions = {depth: [] for depth in depths}
    shallow_predictions = []
    numerators = dict.fromkeys(depths, 0.)
    denominators = dict.fromkeys(depths, 0)
    columns = (['id', 'source', 'reference', 'shallow_prediction', 'medium_prediction', 'deep_prediction']
               if compare_depths else ['id', 'source', 'prediction', 'reference'])
    if model.config.span_edits:
        columns.extend(('guarded_prediction', 'fallback'))
        if args.selective_edits:
            columns.extend(('selective_prediction', 'selective_fallback'))
        if args.span_retry:
            columns.extend(('greedy_guarded_prediction', 'retry_start_rank'))
    with (
        (out/'predictions.jsonl').open('w', encoding='utf8', newline='\n') as stream,
        (out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as csv_stream,
    ):
        comparison = csv.DictWriter(csv_stream, fieldnames=columns)
        comparison.writeheader()
        for i in range(0, len(rows), args.batch_size):
            chosen = rows[i:i+args.batch_size]
            inputs = batch(chosen, tokenizer, device, max_length, sentence_word_task, model_config=model.config)
            if args.rewrite_level:
                inputs['rewrite_ids'] = torch.full((len(chosen),), REWRITE_LEVELS.index(args.rewrite_level),
                                                   device=device, dtype=torch.long)
            losses = {'deep': model(**inputs).loss} if fused else model.sequence_losses(**inputs)
            for name, loss in losses.items():
                tokens = target_token_count(inputs, name)
                numerators[name] += loss.item()*tokens
                denominators[name] += tokens
            sources = [row['source'] for row in chosen]
            generated = {}
            for depth in depths:
                generated[depth] = generate_predictions(model, tokenizer, sources, inputs, args.max_new_tokens,
                                                        depth=depth, span_copy_scale=args.span_copy_scale,
                                                        span_local_copy=args.span_local_copy,
                                                        span_aggregate_start=args.span_aggregate_start,
                                                        span_retry=args.span_retry)
                if args.selective_edits:
                    add_selective_predictions(model, tokenizer, sources, inputs, generated[depth])
            shallow = word_task.rewrite_many(sources) if compare_depths else None
            for j, row in enumerate(chosen):
                base = dict(id=row['id'], source=row['source'], reference=row['target'])
                if public_corpus:
                    base['source_corpus'] = row['source_corpus']
                result = base.copy()
                for depth in depths:
                    decoded, sequence = generated[depth][j]
                    prediction = decoded['prediction']
                    diagnostics = generation_diagnostics(sequence, tokenizer, row['source'], row['target'],
                                                         max_length, args.max_new_tokens)
                    predictions[depth].append(dict(base, **decoded, **diagnostics))
                    if compare_depths:
                        result[f'{depth}_prediction'] = prediction
                        result[f'{depth}_diagnostics'] = diagnostics
                    else:
                        result.update(decoded, **diagnostics)
                if compare_depths:
                    prediction, edits = shallow[j]
                    shallow_predictions.append(dict(base, prediction=prediction, edit_count=len(edits)))
                    result.update(shallow_prediction=prediction, shallow_word_edits=[asdict(edit) for edit in edits],
                                  prediction=result['deep_prediction'])
                stream.write(json.dumps(result, ensure_ascii=False)+'\n')
                comparison.writerow({field: result[field] for field in columns})
            stream.flush()
            csv_stream.flush()
            loss_by_depth = {name: numerators[name] / denominators[name] for name in depths}
            average = sum(loss_by_depth.values()) / len(loss_by_depth)
            print(f'[{args.split} {i + len(chosen)}/{len(rows)}] cross_entropy={average:.4f}', flush=True)
    by_depth = {depth: sentence_metrics(predictions[depth], depth, loss_by_depth[depth])
                for depth in depths}
    if compare_depths:
        copy = evaluate([dict(row, prediction=row['source']) for row in shallow_predictions])
        shallow_metrics = evaluate(shallow_predictions)
        shallow_metrics.update(active_sequence_layers=WORD_LAYERS,
                               edit_count=sum(row['edit_count'] for row in shallow_predictions))
        metrics = dict(n=len(rows), modes=dict(copy_baseline=copy, shallow=shallow_metrics, **by_depth),
                       prediction_stage_layers=list(model.prediction_stage_layers),
                       word_test=evaluate_lexical(word_task, word_rows, **word_options) if word_rows is not None else None)
    else:
        metrics = by_depth[depths[0]]
        if fused:
            metrics.update(fuse_stage_outputs=True, candidate_guidance=model.config.candidate_guidance,
                           word_guidance=model.config.word_guidance,
                           source_copy=model.config.source_copy, contextual_edits=model.config.contextual_edits,
                           span_edits=model.config.span_edits,
                           prediction_stage_layers=list(model.prediction_stage_layers),
                           copy_baseline=evaluate([dict(row, prediction=row['source']) for row in predictions['deep']]))
            if public_corpus:
                subsets = {}
                for row in predictions['deep']:
                    subsets.setdefault(row['source_corpus'], []).append(row)
                by_source = {}
                for source, subset in subsets.items():
                    scores = sentence_metrics(subset, 'deep', None)
                    scores.pop('cross_entropy')
                    scores['copy_baseline'] = evaluate([dict(row, prediction=row['source']) for row in subset])
                    by_source[source] = scores
                metrics['by_source_corpus'] = by_source
            if word_rows is not None:
                metrics['word_test'] = evaluate_lexical(word_task, word_rows, **word_options)
    metrics.update(checkpoint=str(root.resolve()), split=args.split, device=str(device),
                   recurrent_block=model.config.recurrent_block, middle_block=model.config.middle_block,
                   rewrite_depth='final' if fused else model.config.depth, active_sequence_layers=model.active_layer_count,
                   cross_entropy=average, max_length=max_length,
                   max_new_tokens=args.max_new_tokens, num_beams=1, do_sample=False,
                   word_guidance_enabled=sentence_word_task is not None,
                   test_set_used=args.split=='test')
    if model.config.span_edits:
        metrics['span_copy_scale'] = args.span_copy_scale
        metrics['span_aggregate_start'] = args.span_aggregate_start
        metrics['span_retry'] = args.span_retry
        metrics['rewrite_level'] = args.rewrite_level
        metrics['edit_context'] = model.config.edit_context
        metrics['selective_edits'] = args.selective_edits
        metrics['split_sha256'] = file_hash(split_path)
        metrics['selected_step'] = meta.get('selected_step')
        metrics['checkpoint_selection'] = meta.get('checkpoint_selection')
        metrics['weights_sha256'] = file_hash(root/'weights.pt')
        metrics['span_local_copy'] = args.span_local_copy or model.config.span_conditioned_payload
        metrics['span_conditioned_payload'] = model.config.span_conditioned_payload
        metrics['span_copy_contrast'] = model.config.span_copy_contrast
        metrics['span_localization'] = model.config.span_localization
        metrics['span_boundary_pointer'] = model.config.span_boundary_pointer
        metrics['span_loss_protocol'] = ('legal_continuations_after_bos' if model.config.span_boundary_pointer
                                         else 'full_vocabulary')
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf8', newline='\n')
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    print(f'Evaluation complete. Results: {out.resolve()}', flush=True)
    return metrics


if __name__=='__main__':
    run(parser().parse_args())
