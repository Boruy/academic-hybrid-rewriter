"""Word supervision and source-position guidance for the joint six-layer model."""
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

import torch
from torch.nn import functional as F

from .lexical import LexicalEdit, _TOKEN, _WORD, _example, _replace_case, apply_word_edits
from .six_layer import word_boundary_guide


def word_replacements(rows):
    """Build candidate words from positive labels in the training split."""
    replacements = defaultdict(set)
    for row in rows:
        tokens, index, target = _example(row)
        source = tokens[index].group().lower()
        if source != target:
            replacements[source].add(target)
    if not replacements:
        raise ValueError('Joint training requires at least one single-word replacement')
    return {word: sorted(choices) for word, choices in sorted(replacements.items())}


@dataclass(frozen=True)
class WordContext:
    tokens: list[int]
    focus_start: int
    focus_end: int
    choices: tuple[int, ...]
    label: int | None = None


def align_spans(offsets, starts, ends):
    token_start, token_end = offsets.unbind(-1)
    aligned = (token_start < ends) & (token_end > starts) & (token_end > token_start)
    complete = (aligned & (token_start <= starts)).any(-1) & (aligned & (token_end >= ends)).any(-1)
    return aligned, complete


def revision_alignment(source, reference):
    original = list(_TOKEN.finditer(source))
    revised = list(_TOKEN.finditer(reference))
    aligner = SequenceMatcher(None, [span.group() for span in original],
                              [span.group() for span in revised], autojunk=False)
    return original, revised, aligner.get_opcodes()


@lru_cache(maxsize=2048)
def revision_regions(source, reference):
    """Align revisions and mark changed spans plus the target continuation after deletions."""
    original, revised, opcodes = revision_alignment(source, reference)
    source_spans, target_spans = set(), set()
    edited_end = False
    for kind, start, stop, target_start, target_stop in opcodes:
        if kind == 'equal':
            continue
        source_spans.update(span.span() for span in original[start:stop])
        target_spans.update(span.span() for span in revised[target_start:target_stop])
        if kind == 'delete':
            if target_start < len(revised):
                target_spans.add(revised[target_start].span())
            else:
                edited_end = True
    return frozenset(source_spans), frozenset(target_spans), edited_end


def changed_source_spans(source, reference):
    return revision_regions(source, reference)[0]


def has_edit_supervision(row):
    return not row.get('synthetic') or row.get('grammar_training') is True


def source_edit_loss(rows, candidates, outputs):
    edits_by_row = {index: changed_source_spans(row['source'], row['target'])
                    for index, row in enumerate(rows) if has_edit_supervision(row)}
    labeled = [(index, span.span() in edits_by_row[row])
               for index, (row, span) in enumerate(candidates) if row in edits_by_row]
    if not labeled:
        return None
    indices, edits = zip(*labeled)
    selected = torch.tensor(indices, device=outputs[0].device)
    logits = torch.stack([stage.index_select(0, selected) for stage in outputs])
    edit_logits = logits[..., 1:].logsumexp(-1) - logits[..., 0]
    targets = edit_logits.new_tensor(edits)
    return F.binary_cross_entropy_with_logits(edit_logits, targets.expand_as(edit_logits))


def edit_target_weights(rows, encoding, multiplier, eos_token_id):
    """Give all subwords of selected reference spans the configured training weight."""
    weights = encoding['attention_mask'].float()
    for index, row in enumerate(rows):
        if not has_edit_supervision(row):
            continue
        _, spans, edited_end = revision_regions(row['source'], row['target'])
        if spans:
            starts, ends = torch.tensor(sorted(spans)).unbind(-1)
            aligned, complete = align_spans(encoding['offset_mapping'][index], starts[:, None], ends[:, None])
            weights[index, aligned[complete].any(0)] = multiplier
        if edited_end:
            end = int(encoding['attention_mask'][index].sum()) - 1
            if encoding['input_ids'][index, end] == eos_token_id:
                weights[index, end] = multiplier
    return weights


class WordTask:
    def __init__(self, model, tokenizer, device, max_length):
        if model.word_head is None:
            raise ValueError('Shallow word prediction requires a joint checkpoint')
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = min(max_length, model.config.max_positions)
        self.four_stage = model.config.prediction_stages == 4
        self.labels = model.config.word_labels
        self.edit_label = len(self.labels) - 1 if model.config.contextual_edits else None
        self.label_ids = {word: index for index, word in enumerate(self.labels)}
        self.choices = {
            word: (0, *(self.label_ids[target] for target in replacements))
            for word, replacements in model.config.word_replacements.items()
        }

    def _context(self, sentence, span, label=None):
        start, end = span.span()
        choices = self.choices.get(span.group().lower(), (0,))
        if self.four_stage:
            encoded = self.tokenizer(sentence, truncation=True, max_length=self.max_length,
                                     return_offsets_mapping=True)
            aligned, complete = align_spans(torch.tensor(encoded['offset_mapping']), start, end)
            if not complete.item():
                raise ValueError(f'Word {span.group()!r} is outside the input token budget')
            positions = aligned.nonzero().flatten().tolist()
            return WordContext(encoded['input_ids'], positions[0], positions[-1] + 1, choices, label)

        left, word, right = self.tokenizer([sentence[:start], span.group(), sentence[end:]],
                                           add_special_tokens=False)['input_ids']
        remaining = self.max_length - len(word) - 2  # Reserve BOS and EOS.
        if not word or remaining < 0:
            raise ValueError(f'Word {span.group()!r} cannot fit in the input token budget')
        left_count = min(len(left), (remaining + 1) // 2)
        right_count = min(len(right), remaining - left_count)
        left_count = min(len(left), remaining - right_count)
        focus_start = 1 + left_count
        tokens = [self.model.config.bos_token_id, *left[len(left) - left_count:], *word,
                  *right[:right_count], self.model.config.eos_token_id]
        return WordContext(tokens, focus_start, focus_start + len(word), choices, label)

    def training_examples(self, rows):
        examples = []
        for row in rows:
            tokens, index, target = _example(row)
            span = tokens[index]
            label = 0 if span.group().lower() == target else self.label_ids[target]
            context = self._context(row['source'], span, label)
            if label not in context.choices:
                raise ValueError(f'Unexpected word target {target!r} for {span.group()!r}')
            examples.append(context)
        return examples

    def _allowed(self, choices):
        allowed = torch.zeros((len(choices), len(self.labels)), dtype=torch.bool)
        for index, options in enumerate(choices):
            allowed[index, list(options)] = True
        return allowed.to(self.device)

    def _logits(self, examples, *, refine=True):
        shape = (len(examples), max(len(example.tokens) for example in examples))
        tokens = torch.full(shape, self.model.config.pad_token_id, dtype=torch.long)
        mask = torch.zeros(shape, dtype=torch.long)
        segments = torch.zeros_like(mask)
        for index, example in enumerate(examples):
            length = len(example.tokens)
            tokens[index, :length] = torch.tensor(example.tokens)
            mask[index, :length] = 1
            segments[index, example.focus_start:example.focus_end] = 1
        allowed = self._allowed([example.choices for example in examples])
        tokens, mask, segments = (value.to(self.device) for value in (tokens, mask, segments))
        if self.four_stage:
            rows = torch.arange(len(examples), device=self.device)
            positions = torch.arange(tokens.size(1), device=self.device)
            text_mask = (positions > 0) & (positions < mask.sum(1, keepdim=True) - 1)
            logits, _ = self.model.source_word_stages(tokens, mask, rows, segments.bool(), allowed, text_mask)
            return logits
        focus = torch.tensor([example.focus_end - 1 for example in examples], device=self.device)
        return self.model.word_logits(tokens, mask, segments, focus, allowed, refine=refine)

    def losses(self, examples):
        labels = torch.tensor([example.label for example in examples], device=self.device)
        return [F.cross_entropy(logits, labels) for logits in self._logits(examples)]

    def _replacement_choices(self, word):
        if _WORD.fullmatch(word) and (word.islower() or word.istitle()):
            return self.choices.get(word.lower(), (0,))
        return (0,)

    def _candidates(self, texts, *, include_unlisted=False):
        for index, text in enumerate(texts):
            for span in _TOKEN.finditer(text):
                if include_unlisted or self._replacement_choices(span.group()) != (0,):
                    yield index, span

    def _source_predictions(self, texts, encoding, *, shallow=False):
        offsets = encoding['offset_mapping']
        contextual = self.edit_label is not None and not shallow
        candidates = list(self._candidates(texts, include_unlisted=contextual))
        if not candidates:
            return [], [], None
        rows = torch.tensor([index for index, _ in candidates], dtype=torch.long)
        starts = torch.tensor([span.start() for _, span in candidates]).unsqueeze(-1)
        ends = torch.tensor([span.end() for _, span in candidates]).unsqueeze(-1)
        aligned, complete = align_spans(offsets[rows], starts, ends)
        text_mask = (offsets[..., 1] > offsets[..., 0]).to(self.device)
        if self.four_stage:
            candidates = [candidates[index] for index in complete.nonzero().flatten().tolist()]
            if not candidates:
                return [], [], None
            choices = [self._replacement_choices(span.group()) for _, span in candidates]
            if contextual:
                choices = [(*options, self.edit_label) for options in choices]
            allowed = self._allowed(choices)
            logits, guides = self.model.source_word_stages(
                encoding['input_ids'].to(self.device), encoding['attention_mask'].to(self.device),
                rows[complete].to(self.device), aligned[complete].to(self.device), allowed, text_mask,
                shallow=shallow)
            return candidates, logits, guides

        examples = [self._context(texts[index], span) for index, span in candidates]
        logits = self._logits(examples)
        rows, aligned = rows.to(self.device), aligned.to(self.device)
        guides = torch.stack([word_boundary_guide(1 - output.softmax(-1)[:, 0], rows, aligned, text_mask)
                              for output in logits], dim=-1)
        return candidates, logits, guides

    def guidance(self, texts, encoding):
        """Build source-only boundary guides and aligned candidate vectors for the saved layout."""
        return self._source_predictions(texts, encoding)[2]

    def supervised_guidance(self, rows, encoding):
        """Build source-only guides and supervise edit positions on labeled sentence pairs."""
        candidates, outputs, guides = self._source_predictions([row['source'] for row in rows], encoding)
        return guides, source_edit_loss(rows, candidates, outputs)

    @torch.no_grad()
    def rewrite_many(self, texts):
        if not texts:
            return []
        edits = [[] for _ in texts]
        if self.four_stage:
            encoding = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length,
                                      return_tensors='pt', return_offsets_mapping=True)
            candidates, outputs, _ = self._source_predictions(texts, encoding, shallow=True)
            predictions = outputs[-1].argmax(-1).tolist() if outputs else []
        else:
            candidates = list(self._candidates(texts))
            predictions = []
            for start in range(0, len(candidates), 32):
                group = candidates[start:start + 32]
                examples = [self._context(texts[index], span) for index, span in group]
                (shallow,) = self._logits(examples, refine=False)
                predictions.extend(shallow.argmax(-1).tolist())
        for (index, span), prediction in zip(candidates, predictions, strict=True):
            if prediction:
                target = _replace_case(span.group(), self.labels[prediction])
                edits[index].append(LexicalEdit(span.start(), span.end(), span.group(), target))
        return [(apply_word_edits(text, changes), changes)
                for text, changes in zip(texts, edits, strict=True)]

    def rewrite(self, text):
        return self.rewrite_many([text])[0]


@dataclass(frozen=True)
class ReplacementExample:
    source: str
    start: int
    stop: int
    tokens: tuple[int, ...]


def replacement_spans(source, reference):
    """Get unambiguous one-source-word edits, including multiword replacements."""
    original, revised, opcodes = revision_alignment(source, reference)
    for kind, start, stop, first, last in opcodes:
        if kind == 'replace' and stop == start + 1 and any(char.isalpha() for char in original[start].group()):
            yield original[start], reference[revised[first].start():revised[last - 1].end()]


def open_vocabulary_evaluation_example(row):
    source, target = row.get('source'), row.get('target')
    if not isinstance(source, str) or not isinstance(target, str) or source == target:
        return _example(row)
    for span, replacement in replacement_spans(source, target):
        if source[:span.start()] + replacement + source[span.end():] == target:
            tokens = list(_TOKEN.finditer(source))
            index = next(index for index, token in enumerate(tokens) if token.start() == span.start())
            return tokens, index, replacement.lower()
    raise ValueError('Open-vocabulary evaluation expects a single source word replaced by nonempty text')


class OpenVocabularyWordTask:
    def __init__(self, model, tokenizer, device, max_length):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.edit_label = 1
        self.special_ids = set(tokenizer.all_special_ids)

    def _offsets(self, encoding):
        offsets = encoding['offset_mapping']
        text_mask = offsets[..., 1] > offsets[..., 0]
        for token in self.special_ids:
            text_mask &= encoding['input_ids'] != token
        return offsets.masked_fill(~text_mask.unsqueeze(-1), 0), text_mask

    def _encode(self, texts, *, truncate=True):
        limits = dict(truncation=True, max_length=self.max_length) if truncate else {}
        return self.tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors='pt', **limits)

    def _source_predictions(self, texts, encoding):
        candidates = [(row, span) for row, text in enumerate(texts) for span in _TOKEN.finditer(text)]
        if not candidates:
            return [], [], None, None
        rows = torch.tensor([row for row, _ in candidates])
        spans = torch.tensor([span.span() for _, span in candidates]).unsqueeze(-1)
        offsets, text_mask = self._offsets(encoding)
        aligned, complete = align_spans(offsets[rows], *spans.unbind(1))
        if not complete.any():
            return [], [], None, None
        candidates = [candidates[index] for index in complete.nonzero().flatten().tolist()]
        focus = aligned[complete]
        logits, guides = self.model.source_word_stages(
            encoding['input_ids'].to(self.device), encoding['attention_mask'].to(self.device),
            rows[complete].to(self.device), focus.to(self.device), None, text_mask.to(self.device))
        return candidates, logits, guides, focus

    def guidance(self, texts, encoding):
        return self._source_predictions(texts, encoding)[2]

    def supervised_guidance(self, rows, encoding):
        candidates, logits, guides, _ = self._source_predictions([row['source'] for row in rows], encoding)
        return guides, source_edit_loss(rows, candidates, logits)

    def training_examples(self, rows):
        examples = []
        for row in rows:
            if not has_edit_supervision(row):
                continue
            source = row['source']
            for span, replacement in replacement_spans(source, row['target']):
                tokens = self.tokenizer.encode(replacement, add_special_tokens=False)
                if (tokens and len(tokens) <= self.max_length and not self.special_ids.intersection(tokens)
                        and self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False) == replacement):
                    examples.append(ReplacementExample(source, *span.span(), tuple(tokens)))
        if not examples:
            raise ValueError('Open-vocabulary training requires an eligible replacement in the sentence training split')
        return examples

    def replacement_loss(self, examples):
        encoding = self._encode([example.source for example in examples])
        offsets, _ = self._offsets(encoding)
        spans = torch.tensor([(example.start, example.stop) for example in examples]).unsqueeze(-1)
        focus, complete = align_spans(offsets, *spans.unbind(1))
        if not complete.any():
            return None
        examples = [examples[index] for index in complete.nonzero().flatten().tolist()]
        labels = torch.full((len(examples), max(len(example.tokens) for example in examples) + 2), -100)
        for label, example in zip(labels, examples, strict=True):
            target = [self.model.config.bos_token_id, *example.tokens, self.model.config.eos_token_id]
            label[:len(target)] = torch.tensor(target)
        return self.model.replacement_loss(encoding['input_ids'][complete].to(self.device),
                                           encoding['attention_mask'][complete].to(self.device),
                                           focus[complete].to(self.device), labels.to(self.device))

    @torch.no_grad()
    def rewrite_many(self, texts):
        if not texts:
            return []
        encoding = self._encode(texts, truncate=False)
        if encoding['input_ids'].size(1) > self.max_length:
            raise ValueError('Source exceeds the checkpoint input token limit')
        candidates, logits, _, focus = self._source_predictions(texts, encoding)
        edits = [[] for _ in texts]
        if logits:
            decisions = logits[-1].argmax(-1).tolist()
            selected = [index for index, (_, span) in enumerate(candidates)
                        if decisions[index] == self.edit_label and any(char.isalpha() for char in span.group())]
            for start in range(0, len(selected), 16):
                chosen = selected[start:start + 16]
                rows = [candidates[index][0] for index in chosen]
                tokens = encoding['input_ids'][rows].to(self.device)
                mask = encoding['attention_mask'][rows].to(self.device)
                budget = min(self.max_length + 1, self.model.config.max_positions - int(mask.sum(1).max()) - 1)
                sequences = self.model.generate(tokens, mask, max_new_tokens=budget,
                                                source_focus=focus[chosen].to(self.device),
                                                edit_special_ids=self.special_ids)
                eos = self.model.config.eos_token_id
                for index, sequence in zip(chosen, sequences.tolist(), strict=True):
                    if eos not in sequence:
                        continue
                    payload = sequence[1:sequence.index(eos)]
                    if self.special_ids.intersection(payload):
                        continue
                    replacement = self.tokenizer.decode(payload, clean_up_tokenization_spaces=False).strip()
                    row, span = candidates[index]
                    if replacement and '\ufffd' not in replacement and replacement != span.group():
                        edits[row].append(LexicalEdit(*span.span(), span.group(), replacement))
        return [(apply_word_edits(text, changes), changes) for text, changes in zip(texts, edits, strict=True)]

    def rewrite(self, text):
        return self.rewrite_many([text])[0]


def checkpoint_word_task(model, tokenizer, device, max_length):
    task = OpenVocabularyWordTask if model.config.open_vocabulary_words else WordTask
    return task(model, tokenizer, device, max_length) if model.word_head is not None else None
