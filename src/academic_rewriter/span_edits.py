"""Encode and apply edits at complete source word boundaries."""
from difflib import SequenceMatcher
from itertools import accumulate
import math
import re

import torch
from torch.nn import functional as F

from .lexical import LexicalEdit


_WORD_UNITS = re.compile(r'\s*\S+|\s+\Z')
_CLOSE_COPIED_SPAN = -2
SPAN_COPY_CONTRAST_WEIGHT = .5
BOUNDARY_LOSS_WEIGHT = .5
DELETION_LOSS_WEIGHT = .25
REWRITE_LEVELS = ('minimal', 'lexical', 'extended')
DEFAULT_REWRITE_LEVEL = 'lexical'
_ENGLISH_WORD = re.compile('[a-z]+')


def rewrite_level_id(source, revised):
    """Training label or output diagnostic. Never infer a requested level from a held-out target."""
    source, revised = source.lower(), revised.lower()
    if ''.join(c for c in source if c.isalnum()) == ''.join(c for c in revised if c.isalnum()):
        return 0
    seen = set(_ENGLISH_WORD.findall(source))
    return min(2, sum(word not in seen for word in _ENGLISH_WORD.findall(revised)))


def word_units(text):
    """Split before whole words, retaining whitespace and attached punctuation."""
    return _WORD_UNITS.findall(text)


def context_weights(rows, encoding, eos_token_id):
    """Emphasize changed words and the first word across each edit in P3."""
    weights = encoding['attention_mask'].float()
    for i, row in enumerate(rows):
        units = list(_WORD_UNITS.finditer(row['target']))
        alignment = SequenceMatcher(None, word_units(row['source']), [m.group() for m in units], autojunk=False)
        left, right = encoding['offset_mapping'][i].unbind(1)
        for kind, _, _, first, last in alignment.get_opcodes():
            if kind == 'equal':
                continue
            if first < len(units):
                begin, end = units[first].start(), units[min(last, len(units) - 1)].end()
                weights[i, (left < end) & (right > begin) & (right > left)] = 2.
            if last == len(units):
                weights[i, encoding['input_ids'][i] == eos_token_id] = 2.
    return weights


def boundary_and_deletion_loss(scores, gold, after_nonempty_stop, config):
    """Condition localization on a boundary action and compare deletion with all legal payloads."""
    base = config.text_vocab_size
    boundaries = gold >= base
    locations = F.cross_entropy(scores[boundaries, base:], gold[boundaries] - base, reduction='sum')
    locations = locations / boundaries.sum().clamp_min(1)
    decisions = scores[after_nonempty_stop]
    labels = gold[after_nonempty_stop]
    closes = torch.arange(config.vocab_size, device=scores.device)
    closes = (closes >= base) | (closes == config.eos_token_id)
    binary = torch.stack((decisions[:, ~closes].logsumexp(1), decisions[:, closes].logsumexp(1)), dim=1)
    deletion = F.cross_entropy(binary, closes[labels].long(), reduction='sum') / max(1, len(labels))
    return BOUNDARY_LOSS_WEIGHT * locations + DELETION_LOSS_WEIGHT * deletion


def exact_edit_metrics(triples, *, detailed=False):
    """Micro-average exact (start, stop, payload) matches within each sentence."""
    def changes(original, text):
        revised = word_units(text)
        alignment = SequenceMatcher(None, original, revised, autojunk=False)
        return {(start, stop, ''.join(revised[first:last]))
                for kind, start, stop, first, last in alignment.get_opcodes() if kind != 'equal'}

    matched_starts = matched_ranges = matched = missed = extra = 0
    removed = expected_removed = correct_removed = 0
    for source, reference, prediction in triples:
        original = word_units(source)
        gold = changes(original, reference)
        proposed = changes(original, prediction)
        matched_starts += len({e[0] for e in gold} & {e[0] for e in proposed})
        matched_ranges += len({e[:2] for e in gold} & {e[:2] for e in proposed})
        matched += len(gold & proposed)
        missed += len(gold - proposed)
        extra += len(proposed - gold)
        if detailed:
            removed += sum(not e[2] for e in proposed)
            expected_removed += sum(not e[2] for e in gold)
            correct_removed += sum(not e[2] for e in proposed & gold)
    denominator = 5 * matched + missed + 4 * extra
    result = dict(matched_starts=matched_starts, matched_ranges=matched_ranges,
                matched=matched, missed=missed, extra=extra,
                precision=matched / (matched + extra) if matched + extra else None,
                recall=matched / (matched + missed) if matched + missed else None,
                f05=5 * matched / denominator if denominator else 0.)
    if detailed:
        result.update(range_f05=5 * matched_ranges / denominator if denominator else 0.,
                      deletions=dict(matched=correct_removed, extra=removed - correct_removed,
                                     missed=expected_removed - correct_removed))
    return result


def span_boundary_anchors(sources, encoding, config):
    """Map each boundary to the last subword on its right, or to source EOS."""
    offsets = encoding['offset_mapping'].tolist()
    lengths = encoding['attention_mask'].sum(1).tolist()
    anchors = torch.full((len(sources), config.edit_position_count), -1, dtype=torch.long)
    for row, (text, spans, length) in enumerate(zip(sources, offsets, lengths, strict=True)):
        units = list(_WORD_UNITS.finditer(text))
        if len(units) >= config.edit_position_count:
            raise ValueError('Source exceeds the edit boundary capacity')
        subwords = [(index, start, end) for index, (start, end) in enumerate(spans[:length]) if end > start]
        for boundary, unit in enumerate(units):
            anchor = max((index for index, start, end in subwords if start < unit.end() and end > unit.start()),
                         default=-1)
            if anchor < 0 and unit.group().strip():
                raise ValueError('Cannot align a source word to byte-level subwords')
            anchors[row, boundary] = anchor if anchor >= 0 else length - 1
        anchors[row, len(units)] = length - 1
    return anchors


def span_payload_copy_mask(anchors, ranges, width):
    """Find the source subwords inside each active half-open edit range."""
    if ranges.ndim == 2:
        ranges = ranges[:, None, :]
    start, stop = ranges.unbind(-1)
    left = anchors.gather(1, (start - 1).clamp_min(0))
    right = anchors.gather(1, (stop - 1).clamp_min(0))
    left = left.masked_fill(start == 0, 0)
    positions = torch.arange(width, device=anchors.device)
    inside = (positions > left[..., None]) & (positions <= right[..., None])
    return inside & (start < stop)[..., None]


def encode_edit_program(source, reference, tokenizer, config, max_length):
    """Return BOS, ordered (start, stop, replacement) records, and EOS."""
    original, revised = word_units(source), word_units(reference)
    if len(original) >= config.edit_position_count:
        raise ValueError('Source exceeds the edit boundary capacity')
    special = set(tokenizer.all_special_ids)

    def record(start, stop, replacement):
        payload = tokenizer.encode(replacement, add_special_tokens=False)
        if special.intersection(payload) or tokenizer.decode(payload, clean_up_tokenization_spaces=False) != replacement:
            raise ValueError('Edit replacement requires lossless byte-level tokenization')
        return [config.text_vocab_size + start, config.text_vocab_size + stop, *payload]

    body = []
    alignment = SequenceMatcher(None, original, revised, autojunk=False)
    for kind, start, stop, first, last in alignment.get_opcodes():
        if kind != 'equal':
            body.extend(record(start, stop, ''.join(revised[first:last])))
    if len(body) > max_length:
        # A full-reference edit requires only two boundary IDs, even for a fragmented alignment.
        body = record(0, len(original), reference)
    if len(body) > max_length:
        raise ValueError('Reference exceeds the edit target budget')
    return [config.bos_token_id, *body, config.eos_token_id]


def edit_labels(rows, tokenizer, config, max_length):
    programs = [encode_edit_program(row['source'], row['target'], tokenizer, config, max_length) for row in rows]
    labels = torch.full((len(programs), max(map(len, programs))), -100, dtype=torch.long)
    for index, program in enumerate(programs):
        labels[index, :len(program)] = torch.tensor(program)
    return labels


def span_copy_negatives(rows, labels, tokenizer, config):
    """Mark the first decision that would reproduce a gold edit's source span."""
    negatives = torch.full_like(labels, -100)
    special_ids = set(tokenizer.all_special_ids)
    base = config.text_vocab_size
    for row, (example, label) in enumerate(zip(rows, labels, strict=True)):
        source = word_units(example['source'])
        program = label[label != -100].tolist()
        if config.rewrite_control and rewrite_level_id(example['source'], example['target']) > 0:
            # Directly compare the annotated opening with immediate retention.
            negatives[row, 1] = config.eos_token_id
        cursor = 1
        while cursor < len(program) - 1:
            start, stop = (token - base for token in program[cursor:cursor + 2])
            cursor += 2
            first = cursor
            while cursor < len(program) - 1 and program[cursor] < base:
                cursor += 1
            if start == stop:
                continue
            original = ''.join(source[start:stop])
            copied = tokenizer.encode(original, add_special_tokens=False)
            if not copied or special_ids.intersection(copied):
                continue
            if tokenizer.decode(copied, clean_up_tokenization_spaces=False) != original:
                continue
            target = program[first:cursor]
            common = next((i for i, (old, new) in enumerate(zip(copied, target)) if old != new),
                          min(len(copied), len(target)))
            if common < len(copied):
                negatives[row, first + common] = copied[common]
            elif common < len(target):
                negatives[row, first + common] = _CLOSE_COPIED_SPAN
    return negatives


def span_payload_weights(labels, config, weight):
    """Emphasize inserted and replacement text in the final edit program."""
    payload = (labels >= 0) & (labels < config.text_vocab_size)
    for control in (config.pad_token_id, config.bos_token_id, config.eos_token_id):
        payload &= labels != control
    return (labels != -100).float() + (weight - 1.) * payload.float()


def apply_edit_program(source, tokens, tokenizer, config, *, copied_spans=None):
    """Validate the complete program before copying source slices and inserting replacements."""
    end = len(tokens)
    while end and tokens[end - 1] == config.pad_token_id:
        end -= 1
    if end < 2 or tokens[0] != config.bos_token_id or tokens[end - 1] != config.eos_token_id:
        raise ValueError('Incomplete edit program')
    offsets = [0, *accumulate(map(len, word_units(source)))]
    base = config.text_vocab_size
    special = set(tokenizer.all_special_ids)
    edits = []
    copied = []
    next_start = 0
    cursor = 1
    while cursor < end - 1:
        if cursor + 1 >= end - 1:
            raise ValueError('Incomplete edit range')
        start, stop = tokens[cursor] - base, tokens[cursor + 1] - base
        if not next_start <= start <= stop < min(len(offsets), config.edit_position_count):
            raise ValueError('Edit ranges overlap or exceed the source')
        next_start = max(stop, start + 1)
        cursor += 2
        first = cursor
        while cursor < end - 1 and tokens[cursor] < base:
            cursor += 1
        payload = tokens[first:cursor]
        if any(token < 0 or token in special for token in payload):
            raise ValueError('Unexpected control token inside an edit')
        replacement = tokenizer.decode(payload, clean_up_tokenization_spaces=False)
        left, right = offsets[start], offsets[stop]
        if replacement != source[left:right]:
            edits.append(LexicalEdit(left, right, source[left:right], replacement))
        elif copied_spans is not None and left != right:
            copied.append(dict(start=left, end=right))

    parts = []
    offset = 0
    for edit in edits:
        parts.extend((source[offset:edit.start], edit.target))
        offset = edit.end
    parts.append(source[offset:])
    pieces = [part for part in parts if part]
    if any(not (left[-1].isspace() or right[0].isspace()) for left, right in zip(pieces, pieces[1:])):
        raise ValueError('Edit would join text across a word boundary')
    prediction = ''.join(pieces)
    if source.strip() and not prediction.strip():
        raise ValueError('Edit program produced an empty sentence')
    if copied_spans is not None:
        copied_spans.extend(copied)
    return prediction, edits


def payload_vocabulary(config, special_ids, device):
    mask = torch.ones(config.text_vocab_size, dtype=torch.bool, device=device)
    excluded = {*special_ids, config.pad_token_id, config.bos_token_id, config.eos_token_id}
    mask[[token for token in excluded if 0 <= token < config.text_vocab_size]] = False
    return mask


def _allowed_edit_tokens(config, payload_ids, counts, minimum, await_stop, in_payload, needs_payload,
                         *, remaining=None):
    allow_text = in_payload[:, None] & payload_ids
    allow_text[:, config.eos_token_id] = ~(await_stop | needs_payload)
    boundaries = torch.arange(config.edit_position_count, device=counts.device)
    maximum = counts
    if remaining is not None:
        if remaining < 4:
            # A start at the final boundary requires at least one inserted token.
            maximum = counts - (~await_stop).long()
        if remaining < 3:
            minimum = minimum + await_stop.long()
    allow_range = (boundaries >= minimum[:, None]) & (boundaries <= maximum[:, None]) & ~needs_payload[:, None]
    if remaining is not None and remaining < 3:
        allow_range &= await_stop[:, None]
    return torch.cat((allow_text, allow_range), dim=-1)


def _prefix_edit_state(prefix, config):
    # The latest boundary represents the proposed start while a stop is pending.
    is_boundary = prefix >= config.text_vocab_size
    boundary_count = is_boundary.cumsum(1)
    indices = torch.arange(prefix.size(1), device=prefix.device).expand_as(prefix)
    latest = indices.masked_fill(~is_boundary, 0).cummax(1).values
    previous = F.pad(latest[:, :-1], (1, 0)).gather(1, latest)
    stop = prefix.gather(1, latest) - config.text_vocab_size
    start = prefix.gather(1, previous) - config.text_vocab_size
    await_stop = boundary_count.remainder(2).bool()
    in_payload = (boundary_count > 0) & ~await_stop
    return start, stop, await_stop, in_payload, is_boundary


def span_program_payload_ranges(prefix, config):
    """Return the active range after each teacher-forced prefix token."""
    start, stop, _, in_payload, _ = _prefix_edit_state(prefix, config)
    return torch.stack((start, stop), dim=-1).masked_fill(~in_payload[..., None], -1)


def constrained_edit_loss(logits, prefix, targets, counts, config, special_ids=(), weights=None, *, action_weight=0.,
                          copy_negatives=None):
    """Train legal edit tokens, edit actions, and departures from an exact source copy."""
    selected = (targets != -100) & (targets != config.bos_token_id)
    start, stop, await_stop, in_payload, is_boundary = _prefix_edit_state(prefix, config)
    needs_payload = in_payload & is_boundary & (start == stop)
    minimum = torch.where(await_stop, stop, torch.maximum(stop, start + 1)).clamp_min(0)
    allowed = _allowed_edit_tokens(config, payload_vocabulary(config, special_ids, prefix.device),
                                   counts[:, None].expand_as(prefix)[selected], minimum[selected],
                                   await_stop[selected], in_payload[selected], needs_payload[selected])
    scores = logits[selected].masked_fill(~allowed, -torch.inf)
    gold = targets[selected]
    if weights is None:
        loss = F.cross_entropy(scores, gold)
    else:
        weights = weights[selected]
        losses = F.cross_entropy(scores, gold, reduction='none')
        loss = (losses * weights).sum() / weights.sum()
    if action_weight:
        # An empty stop starts an insertion. EOS and another range can close a deletion.
        vocab = torch.arange(config.vocab_size, device=prefix.device)
        base = config.text_vocab_size
        current_start = (stop[selected] + base)[:, None]
        awaiting_stop = await_stop[selected][:, None]
        is_insert_stop = awaiting_stop & (vocab == current_start)
        gold_is_insert = awaiting_stop & (gold[:, None] == current_start)
        same_boundary_action = (vocab >= base) & (is_insert_stop == gold_is_insert)
        ends_program = vocab == config.eos_token_id
        same_text_action = (vocab < base) & (ends_program == (gold == config.eos_token_id)[:, None])
        same_action = torch.where((gold >= base)[:, None], same_boundary_action, same_text_action)
        action_scores = scores.masked_fill(~same_action, -torch.inf)
        action_losses = scores.logsumexp(-1) - action_scores.logsumexp(-1)
        action_loss = action_losses.mean()
        if copy_negatives is not None:
            opening = prefix[selected] == config.bos_token_id
            # A grouped opening is indifferent to which start wins. Supervise the
            # actual first boundary (or EOS on unchanged examples) in localization mode.
            if config.span_localization:
                opening_loss = F.cross_entropy(scores[opening], gold[opening], reduction='sum')
            else:
                opening_loss = action_losses.masked_fill(~opening, 0.).sum()
            opening_loss = opening_loss / opening.sum().clamp_min(1)
            action_loss = action_loss + opening_loss
        loss = loss + action_weight * action_loss
        if config.edit_context:
            decision = in_payload & is_boundary & (stop > start)
            loss = loss + boundary_and_deletion_loss(scores, gold, decision[selected], config)
    if copy_negatives is not None:
        negative = copy_negatives[selected]
        has_negative = negative != -100
        negative = negative[has_negative]
        edit_scores = scores[has_negative]
        vocab = torch.arange(config.vocab_size, device=prefix.device)
        ends_span = (vocab >= config.text_vocab_size) | (vocab == config.eos_token_id)
        reproduces_source = (vocab == negative[:, None]) | ((negative[:, None] == _CLOSE_COPIED_SPAN) & ends_span)
        if config.rewrite_control:
            # Rank the actual reference token above copying. A third, unrelated
            # token cannot satisfy this objective by absorbing probability.
            copy_score = edit_scores.masked_fill(~reproduces_source, -torch.inf).logsumexp(-1)
            gold_score = edit_scores.gather(1, gold[has_negative].unsqueeze(1)).squeeze(1)
            contrast = F.softplus(copy_score - gold_score).sum() / max(1, len(negative))
        else:
            alternatives = edit_scores.masked_fill(reproduces_source, -torch.inf)
            contrast = (edit_scores.logsumexp(-1) - alternatives.logsumexp(-1)).sum() / max(1, len(negative))
        loss = loss + SPAN_COPY_CONTRAST_WEIGHT * contrast
    return loss


class EditProgramDecoder:
    """Mask the output vocabulary to enforce ordered, nonoverlapping edit records."""

    def __init__(self, config, counts, device, *, special_ids=()):
        self.config = config
        self.counts = torch.as_tensor(counts, dtype=torch.long, device=device)
        self.payload_ids = payload_vocabulary(config, special_ids, device)
        self.start = torch.zeros_like(self.counts)
        self.stop = torch.zeros_like(self.counts)
        self.next_start = torch.zeros_like(self.counts)
        self.await_stop = torch.zeros_like(self.counts, dtype=torch.bool)
        self.in_payload = torch.zeros_like(self.await_stop)
        self.needs_payload = torch.zeros_like(self.await_stop)
        self.deletion_decision = torch.zeros_like(self.await_stop)

    def payload_ranges(self):
        return torch.stack((self.start, self.stop), dim=1).masked_fill(~self.in_payload[:, None], -1)

    def choose(self, logits, *, first, remaining, aggregate_start=False, start_rank=None):
        if first:
            return torch.full_like(self.counts, self.config.bos_token_id)
        minimum = torch.where(self.await_stop, self.start, self.next_start)
        allowed = _allowed_edit_tokens(self.config, self.payload_ids, self.counts, minimum, self.await_stop,
                                       self.in_payload, self.needs_payload, remaining=remaining)
        scores = logits.masked_fill(~allowed, -torch.inf)
        if self.config.edit_context and remaining >= 2:
            # Only the first continuation of a nonempty range can delete.
            # Compare action masses before letting a single EOS beat diffuse text.
            base = self.config.text_vocab_size
            eos = self.config.eos_token_id
            text_mass = scores[:, :base].masked_fill(~self.payload_ids, -torch.inf).logsumexp(1)
            close_mass = torch.logaddexp(scores[:, eos], scores[:, base:].logsumexp(1))
            require_text = self.deletion_decision & (text_mass > close_mass)
            scores[:, eos].masked_fill_(require_text, -torch.inf)
            scores[:, base:].masked_fill_(require_text[:, None], -torch.inf)
        if start_rank is not None:
            # Rank only legal first boundaries. Abstain on diffuse, low-mass
            # alternatives or rows where the budget leaves no such boundary.
            starts = scores[:, self.config.text_vocab_size:]
            order = starts.argsort(dim=1, descending=True, stable=True)
            selected = order.gather(1, start_rank[:, None])
            score = starts.gather(1, selected).squeeze(1)
            supported = (score >= starts.amax(1) - math.log(10)) & score.isfinite()
            supported &= starts.logsumexp(1) > scores[:, self.config.eos_token_id]
            token = torch.where(supported, selected.squeeze(1) + self.config.text_vocab_size,
                                self.config.eos_token_id)
        elif aggregate_start:
            # Match the grouped start/retain decision used by the action loss.
            starts = scores[:, self.config.text_vocab_size:]
            eos = scores[:, self.config.eos_token_id]
            token = torch.where(starts.logsumexp(-1) > eos,
                                starts.argmax(-1) + self.config.text_vocab_size, self.config.eos_token_id)
        else:
            token = scores.argmax(-1)

        boundary = token - self.config.text_vocab_size
        is_boundary = boundary >= 0
        finishes_range = is_boundary & self.await_stop
        starts_range = is_boundary & ~self.await_stop
        self.needs_payload = finishes_range & (boundary == self.start)
        self.deletion_decision = finishes_range & (boundary > self.start)
        self.next_start = torch.where(finishes_range, torch.maximum(boundary, self.start + 1), self.next_start)
        self.stop = torch.where(finishes_range, boundary, self.stop)
        self.start = torch.where(starts_range, boundary, self.start)
        self.await_stop = torch.where(is_boundary, starts_range, self.await_stop)
        self.in_payload = torch.where(is_boundary, finishes_range, self.in_payload)
        return token
