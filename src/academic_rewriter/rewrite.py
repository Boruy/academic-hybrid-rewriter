"""Generate a final sentence rewrite from a local checkpoint."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re

from .lexical import LexicalFormalizer
from .prepare import numbers


_NUMBER_WORDS = frozenset(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen '
    'fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy '
    'eighty ninety hundred thousand million billion trillion dozen'.split()
)
_WORDS = re.compile(r'\w+')
_IDENTIFIERS = re.compile(r'\b(?:[A-Za-z][A-Za-z0-9]*|\d+-?[A-Za-z][A-Za-z0-9]*)(?:-[A-Za-z0-9]+)*\b\+*')
_NEGATION = re.compile(r"\b(?:not|cannot|never|no|neither|nor|without)\b|n['’]t\b")
_NEGATED_TERM = re.compile(r'\bnon(?!etheless\b)(?:[\s‐‑-]+)?([a-z]{3,})\b')
_SURNAME = r"[A-Z][^\W\d_]*(?:[-'’][^\W\d_]+)*"
_AUTHOR_YEAR = re.compile(
    rf'\b({_SURNAME}(?:\s+et\s+al\.?|\s+(?:and|&)\s+{_SURNAME})?)'
    r'(?:,\s*|\s+\(\s*)([12]\d{3}[a-z]?)\b'
)
_REPEATED_WORD = re.compile(
    r"(?<![‐‑'’-])\b([a-z]{3,})\b(?![‐‑'’-])(?=[,\s]+(?:(?:and|or|of)\s+)?\1\b(?![‐‑'’-]))"
)
_GRAMMATICAL_REPEATS = frozenset(('can', 'had', 'have', 'that', 'very', 'will'))
_CLOSING_DELIMITERS = {')': '(', ']': '[', '}': '{'}
_NUMERIC_RELATIONS = re.compile(
    r'\b(?:up\s*to|at\s+(?:least|most)|(?:(?:times|fold)\s+)?'
    r'(?:faster|slower|higher|lower|greater|smaller|more|less|better|worse)\s+than)\b'
)


def _citations(text):
    return Counter(
        (' '.join(author.casefold().rstrip('.').split()).replace(' & ', ' and '), year)
        for author, year in _AUTHOR_YEAR.findall(text)
    )


def _unmatched_delimiters(text):
    unmatched = Counter()
    opened = []
    for char in text:
        if char in '([{':
            opened.append(char)
        elif char in _CLOSING_DELIMITERS:
            if opened and opened[-1] == _CLOSING_DELIMITERS[char]:
                opened.pop()
            else:
                unmatched[char] += 1
    unmatched.update(opened)
    return unmatched


def span_fact_error(source, candidate):
    """Return the first protected expression changed by a span rewrite."""
    if source == candidate:
        return None
    source_numbers, candidate_numbers = numbers(source), numbers(candidate)
    if source_numbers != candidate_numbers:
        return 'changed_numbers'
    source_counts, candidate_counts = (
        Counter(word for word in _WORDS.findall(value.casefold()) if word in _NUMBER_WORDS)
        for value in (source, candidate)
    )
    if source_counts != candidate_counts:
        return 'changed_number_words'
    if source_numbers or source_counts:
        source_relations, candidate_relations = (
            Counter(''.join(phrase.split()) for phrase in _NUMERIC_RELATIONS.findall(value.casefold()))
            for value in (source, candidate)
        )
        if source_relations != candidate_relations:
            return 'changed_numeric_comparison'

    if _citations(source) != _citations(candidate):
        return 'changed_citation'
    source_terms, candidate_terms = _IDENTIFIERS.findall(source), _IDENTIFIERS.findall(candidate)
    protected = {term.casefold() for term in source_terms + candidate_terms
                 if term.endswith('+') or sum(char.isupper() for char in term) >= 2
                 or any(char.isdigit() for char in term)}
    original = Counter(term.casefold() for term in source_terms)
    revised = Counter(term.casefold() for term in candidate_terms)
    if any(original[term] != revised[term] for term in protected):
        return 'changed_technical_identifier'
    source_negation, candidate_negation = (
        Counter('not' if word in ("n't", 'n’t', 'cannot') else word for word in _NEGATION.findall(text.casefold()))
        for text in (source, candidate)
    )
    if source_negation != candidate_negation:
        return 'changed_negation'
    if Counter(_NEGATED_TERM.findall(source.casefold())) != Counter(_NEGATED_TERM.findall(candidate.casefold())):
        return 'changed_negated_term'
    return None


_BROKEN_CONTEXT = re.compile(
    r"\b(?:a|an|the)\s+(?:a|an|the|than|of|by|from|with|and|or)\b"
    r"|\b(?:of|by|from|with)\s+(?:of|by|than)\b"
    r"|\b(?:a|an)\s+(?:promising|important|significant|useful|effective|novel|reliable)\s+(?:of|by)\b"
    r"|\b(?:a|an|the|of|with|from|to)\s*(?=[,;:!?]|\.(?:\s|$)|$)"
)


def context_error(source, candidate):
    """Check newly introduced gaps only. A source may already contain fragments."""
    def gaps(text):
        return Counter(' '.join(match.group().split()) for match in _BROKEN_CONTEXT.finditer(text.casefold()))
    if gaps(candidate) - gaps(source):
        return 'broken_word_context'
    artifacts = r'[✓✔✗✘]|REF_'
    if Counter(re.findall(artifacts, candidate)) - Counter(re.findall(artifacts, source)):
        return 'introduced_artifact'
    return None


def span_quality_error(source, candidate, edits):
    """Identify new surface corruption in a rendered rewrite."""
    if source == candidate:
        return None
    if candidate.count('\ufffd') > source.count('\ufffd'):
        return 'introduced_replacement_character'
    if _unmatched_delimiters(candidate) - _unmatched_delimiters(source):
        return 'unbalanced_delimiters'
    original, revised = (
        Counter(word for word in _REPEATED_WORD.findall(text.casefold()) if word not in _GRAMMATICAL_REPEATS)
        for text in (source, candidate)
    )
    if revised - original:
        return 'new_word_repetition'
    for edit in edits:
        name = edit.source.strip()
        pieces = edit.target.split()
        preceding = source[:edit.start].rstrip()
        if (preceding and preceding[-1] not in '.!?' and name.isalpha() and name.istitle()
                and len(pieces) > 1 and ''.join(pieces).casefold() == name.casefold()):
            return 'split_capitalized_word'
    return None


def load_checkpoint(checkpoint, device):
    import torch
    from tokenizers import decoders
    from transformers import AutoTokenizer

    from .six_layer import SixLayerConfig, SixLayerRewriter

    root = Path(checkpoint)
    meta = json.loads((root/'result.json').read_text(encoding='utf8'))
    if meta['model'] != 'six_layer':
        raise ValueError('A completed six-layer checkpoint is required')

    tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer', local_files_only=True)
    tokenizer.padding_side = 'right'
    model = SixLayerRewriter(SixLayerConfig.load(root/'six_layer_config.json'))
    if model.config.span_edits and len(tokenizer) != model.config.text_vocab_size:
        raise ValueError('Checkpoint and tokenizer text vocabularies differ')
    if model.config.open_vocabulary_words and (len(tokenizer) != model.config.text_vocab_size
                                               or not isinstance(tokenizer.backend_tokenizer.decoder, decoders.ByteLevel)):
        raise ValueError('Open-vocabulary checkpoint requires its matching byte-level tokenizer')
    model.load_state_dict(torch.load(root/'weights.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()
    return model, tokenizer, meta


def resolve_rewrite_level(config, requested, *, shallow=False):
    from .span_edits import DEFAULT_REWRITE_LEVEL, REWRITE_LEVELS

    if not config.rewrite_control or shallow:
        if requested is not None:
            raise ValueError('--rewrite-level requires a final checkpoint trained with --rewrite-control')
        return None
    if requested is not None and requested not in REWRITE_LEVELS:
        raise ValueError(f'Unknown rewrite level: {requested}')
    return requested or ('extended' if config.edit_context else DEFAULT_REWRITE_LEVEL)


def resolve_span_retry(config, requested, *, aggregate=False, shallow=False):
    if requested is None:
        return config.span_localization and not config.rewrite_control and not aggregate and not shallow
    if requested and (not config.span_edits or aggregate or shallow):
        raise ValueError('--span-retry requires sentence-level span edits without --span-aggregate-start')
    return requested


def same_alphanumeric_text(source, prediction):
    """Ignore case, spacing, hyphenation and punctuation when detecting near copies."""
    def normalized(text):
        return ''.join(char for char in text.casefold() if char.isalnum())
    return normalized(source) == normalized(prediction)


_MODALS = frozenset('can could may might must shall should will would'.split())


def _modal_counts(text):
    return Counter(word for word in _WORDS.findall(text.casefold()) if word in _MODALS)


def _eligible_retry(source, row):
    text = row['guarded_prediction']
    if row['fallback'] or same_alphanumeric_text(source, text):
        return False
    original, revised = (Counter(_WORDS.findall(value.casefold())) for value in (source, text))
    if any(original[word] != revised[word] for word in _MODALS):
        return False
    # A deletion alone cannot earn selection by lowering the copy rate.
    return any(any(char.isalpha() for char in word) for word in revised - original)


def generate_predictions(model, tokenizer, sources, inputs, max_new_tokens, *, depth=None, span_copy_scale=1.,
                         span_local_copy=False, span_aggregate_start=False, span_retry=False):
    options = dict(depth=depth, span_copy_scale=span_copy_scale, span_local_copy=span_local_copy,
                   span_aggregate_start=span_aggregate_start)
    if span_retry:
        resolve_span_retry(model.config, True, aggregate=span_aggregate_start)
    results = _generate_once(model, tokenizer, sources, inputs, max_new_tokens, **options)
    if not span_retry:
        return results

    import torch
    from .span_edits import word_units

    # Keep the original greedy decision for comparison. Only re-decode
    # unchanged or surface-only rows, with no labels or reference inputs.
    indices, ranks = [], []
    for index, (row, tokens) in enumerate(results):
        row.update(greedy_guarded_prediction=row['guarded_prediction'], greedy_edit_status=row['edit_status'],
                   greedy_fallback=row['fallback'], retry_start_rank=None)
        if same_alphanumeric_text(sources[index], row['guarded_prediction']):
            first = 0 if tokens[2] == model.config.eos_token_id else 1
            for rank in range(first, min(first + 3, len(word_units(sources[index])) + 1)):
                indices.append(index)
                ranks.append(rank)
    if not indices:
        return results
    device = inputs['input_ids'].device
    selection = torch.tensor(indices, device=device)
    retry_inputs = {key: inputs[key].index_select(0, selection)
                    for key in ('input_ids', 'attention_mask', 'word_guidance', 'boundary_anchors', 'rewrite_ids')
                    if inputs.get(key) is not None}
    alternatives = _generate_once(model, tokenizer, [sources[i] for i in indices], retry_inputs, max_new_tokens,
                                  span_start_rank=torch.tensor(ranks, device=device), **options)
    for index, rank, (row, tokens) in zip(indices, ranks, alternatives, strict=True):
        original = results[index][0]
        if original['retry_start_rank'] is None and _eligible_retry(sources[index], row):
            results[index] = dict(original, **row, retry_start_rank=rank + 1), tokens
    return results


def _generate_once(model, tokenizer, sources, inputs, max_new_tokens, *, depth, span_copy_scale,
                   span_local_copy, span_aggregate_start, span_start_rank=None):
    from .span_edits import apply_edit_program, word_units

    edit_mode = model.config.span_edits
    span_args = {}
    if edit_mode:
        span_args.update(edit_unit_counts=[len(word_units(source)) for source in sources],
                         rewrite_ids=inputs.get('rewrite_ids'),
                         span_aggregate_start=span_aggregate_start, span_start_rank=span_start_rank,
                         edit_special_ids=tokenizer.all_special_ids, boundary_anchors=inputs.get('boundary_anchors'))
    sequences = model.generate(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                               max_new_tokens=max_new_tokens, depth=depth, word_guidance=inputs.get('word_guidance'),
                               span_copy_scale=span_copy_scale, span_local_copy=span_local_copy, **span_args)
    if not edit_mode:
        predictions = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        return [(dict(prediction=text), tokens) for text, tokens in zip(predictions, sequences.tolist(), strict=True)]

    results = []
    for source, tokens in zip(sources, sequences.tolist(), strict=True):
        copied_spans = []
        try:
            prediction, edits = apply_edit_program(source, tokens[1:], tokenizer, model.config,
                                                   copied_spans=copied_spans)
        except ValueError as error:
            result = dict(prediction=source, edits=[], edit_error=str(error), fact_error=None,
                          quality_error=None, edit_status='invalid_program')
        else:
            status = 'edited'
            if prediction == source:
                status = 'retain' if tokens[2] == model.config.eos_token_id else 'noop_edit'
            fact_error = span_fact_error(source, prediction)
            if model.config.rewrite_control and not fact_error and _modal_counts(source) != _modal_counts(prediction):
                fact_error = 'changed_modality'
            result = dict(prediction=prediction, edits=[asdict(edit) for edit in edits],
                          edit_error=None, fact_error=fact_error,
                          quality_error=span_quality_error(source, prediction, edits), edit_status=status)
            if model.config.edit_context and not result['quality_error']:
                result['quality_error'] = context_error(source, prediction)
        if not result['prediction']:
            fallback = 'empty_candidate'
        elif model.config.eos_token_id not in tokens[1:]:
            fallback = 'no_end_token'
        elif result['edit_error']:
            fallback = 'invalid_edit_program'
        else:
            fallback = result['fact_error'] or result['quality_error']
        result.update(guarded_prediction=source if fallback else result['prediction'], fallback=fallback,
                      copied_spans=copied_spans)
        results.append((result, tokens))
    return results


def rewrite_neural(text, depth, checkpoint, device=None, max_new_tokens=None, *, span_copy_scale=1.,
                   span_local_copy=False, span_retry=None, rewrite_level=None):
    import torch

    from .joint_words import checkpoint_word_task
    from .six_layer import NEURAL_DEPTHS, WORD_LAYERS
    from .span_edits import REWRITE_LEVELS, span_boundary_anchors

    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, tokenizer, meta = load_checkpoint(checkpoint, device)
    config = model.config
    model.validate_span_copy_scale(span_copy_scale)
    depth = model.sentence_depths[-1] if depth is None else depth
    span_retry = resolve_span_retry(config, span_retry, shallow=depth == 'shallow')
    rewrite_level = resolve_rewrite_level(config, rewrite_level, shallow=depth == 'shallow')
    if span_local_copy and (depth != 'deep' or not config.span_boundary_pointer):
        raise ValueError('span-local-copy requires a final rewrite with the span boundary pointer')
    if config.fuse_stage_outputs and depth != 'deep' and not (config.open_vocabulary_words and depth == 'shallow'):
        raise ValueError('This checkpoint generates only the fused final rewrite at sentence level. Omit --depth.')
    word_task = checkpoint_word_task(model, tokenizer, device, meta['max_length'])
    if depth == 'shallow':
        if word_task is None:
            raise ValueError('Shallow mode requires a joint checkpoint or a standalone word model')
        prediction, edits = word_task.rewrite(text)
        if config.open_vocabulary_words:
            fallback = span_fact_error(text, prediction) or span_quality_error(text, prediction, edits)
            return dict(source=text, prediction=text if fallback else prediction, depth='shallow',
                        checkpoint=str(checkpoint), active_sequence_layers=NEURAL_DEPTHS['medium'],
                        word_edits=[] if fallback else [asdict(edit) for edit in edits], fallback=fallback)
        return dict(source=text, prediction=prediction, depth=depth, checkpoint=str(checkpoint),
                    active_sequence_layers=WORD_LAYERS, word_edits=[asdict(edit) for edit in edits])
    if depth not in model.sentence_depths:
        raise ValueError(f'{depth} generation is unavailable for a {config.depth} checkpoint')
    inputs = tokenizer(text, return_tensors='pt',
                       return_offsets_mapping=word_task is not None or config.span_boundary_pointer)
    source_length = inputs['input_ids'].size(1)
    if source_length > meta['max_length']:
        raise ValueError(f'Source uses {source_length} tokens and exceeds the checkpoint input limit of {meta["max_length"]}')
    remaining = config.max_positions - source_length
    default_budget = meta['max_length'] + (2 if config.span_edits else 0)
    budget = min(default_budget, remaining) if max_new_tokens is None else max_new_tokens
    if not 1 <= budget <= remaining:
        raise ValueError(f'Generation budget must be between 1 and {remaining} tokens for this input')

    with torch.no_grad():
        model_inputs = dict(input_ids=inputs['input_ids'].to(device),
                            attention_mask=inputs['attention_mask'].to(device),
                            word_guidance=word_task.guidance([text], inputs) if word_task else None)
        if config.span_boundary_pointer:
            model_inputs['boundary_anchors'] = span_boundary_anchors([text], inputs, config).to(device)
        if rewrite_level:
            model_inputs['rewrite_ids'] = torch.tensor([REWRITE_LEVELS.index(rewrite_level)], device=device)
        (generated, tokens), = generate_predictions(model, tokenizer, [text], model_inputs, budget, depth=depth,
                                                    span_copy_scale=span_copy_scale, span_local_copy=span_local_copy,
                                                    span_retry=span_retry)
    candidate = generated['prediction'] if config.span_edits else generated['prediction'].strip()
    if config.span_edits:
        fallback = generated['fallback']
    elif not candidate:
        fallback = 'empty_candidate'
    elif config.eos_token_id not in tokens[1:]:
        fallback = 'no_end_token'
    elif numbers(text) != numbers(candidate):
        fallback = 'changed_numbers'
    else:
        fallback = None
    result = dict(source=text, prediction=text if fallback else candidate,
                  depth='final' if config.fuse_stage_outputs else depth,
                  active_sequence_layers=NEURAL_DEPTHS[depth], checkpoint=str(checkpoint),
                  fallback=fallback)
    if fallback and not config.fuse_stage_outputs:
        result['candidate'] = candidate
    if config.span_edits:
        if rewrite_level:
            result['rewrite_level'] = rewrite_level
        result.update(span_retry=span_retry, edits=[] if fallback else generated['edits'], edit_error=generated['edit_error'],
                      fact_error=generated['fact_error'], quality_error=generated['quality_error'],
                      edit_status=generated['edit_status'], span_copy_scale=span_copy_scale,
                      span_local_copy=span_local_copy or config.span_conditioned_payload,
                      span_conditioned_payload=config.span_conditioned_payload,
                      span_copy_contrast=config.span_copy_contrast, copied_spans=generated['copied_spans'])
        if span_retry:
            result.update({key: generated[key] for key in ('greedy_guarded_prediction', 'greedy_edit_status',
                                                           'greedy_fallback', 'retry_start_rank')})
    return result


def main(argv=None):
    from .span_edits import REWRITE_LEVELS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--depth', choices=['shallow', 'medium', 'deep'],
                        help='Use shallow word edits or select an earlier checkpoint output')
    parser.add_argument('--text', required=True)
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument('--lexical-model', help='Legacy standalone word model JSON')
    model_group.add_argument('--checkpoint', help='Trained checkpoint directory')
    parser.add_argument('--device', help='Neural device, for example cpu or cuda')
    parser.add_argument('--max-new-tokens', type=int, help='Optional neural decoding limit')
    parser.add_argument('--span-copy-scale', type=float, default=1., help='Scale the learned span payload copy gate from 0 to 1')
    parser.add_argument('--span-local-copy', action='store_true',
                        help='Let P4 copy payload tokens only from the selected source range')
    parser.add_argument('--span-retry', action=argparse.BooleanOptionalAction,
                        help='Try other starts for near copies (default on for localization without rewrite control)')
    parser.add_argument('--rewrite-level', choices=REWRITE_LEVELS, help='Requested lexical change for controlled P4')
    args = parser.parse_args(argv)
    if not args.text.strip():
        parser.error('--text must contain a sentence')
    if args.lexical_model and (args.depth not in (None, 'shallow') or args.device is not None):
        parser.error('The standalone --lexical-model is only used with shallow mode on CPU')
    if (args.depth == 'shallow' or args.lexical_model) and args.max_new_tokens is not None:
        parser.error('--max-new-tokens applies to sentence generation only')
    if args.lexical_model and args.span_copy_scale != 1.:
        parser.error('--span-copy-scale requires a span-edit checkpoint')
    if args.lexical_model and args.span_local_copy:
        parser.error('--span-local-copy requires a span boundary pointer checkpoint')
    if args.lexical_model and args.span_retry:
        parser.error('--span-retry requires a span-edit checkpoint')
    if args.lexical_model and args.rewrite_level:
        parser.error('--rewrite-level requires a controlled neural checkpoint')

    try:
        if args.lexical_model:
            prediction, edits = LexicalFormalizer.load(args.lexical_model).rewrite(args.text)
            result = dict(source=args.text, prediction=prediction, depth='shallow',
                          word_edits=[asdict(edit) for edit in edits])
        else:
            result = rewrite_neural(args.text, args.depth, args.checkpoint,
                                    args.device, args.max_new_tokens, span_copy_scale=args.span_copy_scale,
                                    span_local_copy=args.span_local_copy, span_retry=args.span_retry,
                                    rewrite_level=args.rewrite_level)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
