"""Build the isolated v4 sentence corpus from four public research releases."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from urllib.request import urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from academic_rewriter.joint_words import word_replacements
from academic_rewriter.lexical import _TOKEN, _WORD, _example
from academic_rewriter.rewrite import span_fact_error
from academic_rewriter.run import build_subword_tokenizer, file_hash
from academic_rewriter.six_layer import SixLayerConfig
from academic_rewriter.span_edits import encode_edit_program


ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path('.cache/academic-pairs-v4')
CHECKPOINT = 'runs/six_layer_joint_v8_v4_self_conditioned'
CORPUS_FORMAT = 'public-revisions-v4'
TETRA_SHA256 = '013e2613a6d4917ff7ebc6e749145237fa63fd79f3ebf2759ce663867f86df7a'
CASIMIR_REVISION = 'e6134f9fabce709425e3c43d7b677a2f5a7d81e4'
CASIMIR_URL = f'https://huggingface.co/datasets/taln-ls2n/CASIMIR/resolve/{CASIMIR_REVISION}/article_pairs_train.jsonl'
MAX_LENGTH = 192
WORD = re.compile(r"[\w]+(?:[’'-][\w]+)*")
SENTENCE_END = re.compile(r'[.!?][”\"\')]*\s+(?=[\"“(]*[A-Z0-9])')
ABBREVIATION = re.compile(r'(?i)(?:\b(?:et al|dr|mr|mrs|ms|prof|fig|eq|ref|no|e\.g|i\.e|vs)\.|\b[A-Z]\.)$')
PROTECTED = re.compile(r"(?i)\b(?:no|not|never|neither|nor|cannot|may|might|could|must|should|possibly|perhaps|likely|unlikely)\b|n[’']t\b")
PLACEHOLDER = re.compile(r'(?i)\[(?:equation|table|figure|citation|reference)\]|_(?:math|ref|cite|table|figure)[\w]*')


def tidy(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def text_key(text):
    return ' '.join(WORD.findall(unicodedata.normalize('NFKC', text).casefold()))


def sha_text(text):
    return sha256(text.encode('utf8')).hexdigest()


def screen(source, target, *, allow_identity=False):
    before, after = text_key(source).split(), text_key(target).split()
    if not (5 <= len(before) <= 100 and 5 <= len(after) <= 100):
        return False
    if before == after:
        return allow_identity and source == target
    return (SequenceMatcher(None, before, after, autojunk=False).ratio() >= .75
            and Counter(PROTECTED.findall(source.casefold())) == Counter(PROTECTED.findall(target.casefold()))
            and Counter(PLACEHOLDER.findall(source)) == Counter(PLACEHOLDER.findall(target))
            and span_fact_error(source, target) is None
            and not any('\ufffd' in text or '\\' in text for text in (source, target)))


def sentence_parts(paragraph):
    start = 0
    for match in SENTENCE_END.finditer(paragraph):
        prefix = paragraph[start:match.end()].rstrip()
        if not ABBREVIATION.search(prefix):
            yield prefix
            start = match.end()
    if paragraph[start:]:
        yield paragraph[start:]


def aligned(source, target):
    before, after = list(sentence_parts(source)), list(sentence_parts(target))
    if len(before) == len(after):
        yield from ((index, left, right) for index, (left, right)
                    in enumerate(zip(before, after, strict=True)) if screen(left, right))


def row(corpus, origin, split, document, identifier, source, target):
    return dict(id=f'{corpus.lower()}-{sha_text(identifier)[:24]}', source=source, target=target,
                source_corpus=corpus, reference_origin=origin, group_id=f'{corpus}:{document}',
                upstream_id=identifier, split=split, synthetic=False, training_only=split == 'train',
                human_verified=False)


def tetra_rows(archive, malformed):
    with ZipFile(archive) as zipped:
        for name in sorted(zipped.namelist()):
            if '/original/' not in name or not name.endswith('.xml'):
                continue
            try:
                doc = ET.fromstring(zipped.read(name))
            except ET.ParseError:
                malformed.append(Path(name).name)
                continue
            document, editor = Path(name).stem.rsplit('-', 1)
            for section in doc:
                if section.tag not in {'abstract', 'introduction'}:
                    continue
                before, after = [], []
                for item in section:
                    original = ''.join(item.itertext())
                    before.append(original)
                    after.append(item.attrib['crr'] if item.tag == 'edit' else original)
                source, target = (re.sub(r'\s+([,.;:!?])', r'\1', tidy(' '.join(parts))) for parts in (before, after))
                for index, left, right in aligned(source, target):
                    identifier = f'{document}:{editor}:{section.tag}:{index}'
                    yield row('TETRA', 'professional_edit', 'test', document, identifier, left, right)


def doolittle_rows(directory, split):
    upstream = 'dev' if split == 'validation' else 'test'
    paths = [directory / f'paragraph_native_{upstream}.{index}' for index in (0, 1)]
    before, after = (path.read_text(encoding='utf-8-sig').splitlines() for path in paths)
    if len(before) != len(after):
        raise ValueError(f'Doolittle {upstream}: expected parallel files with equal line counts')
    for sequence, (source, target) in enumerate(zip(before, after, strict=True), start=1):
        source, target = tidy(source), tidy(target)
        for index, left, right in aligned(source, target):
            identifier = f'{upstream}:{sequence}:{index}'
            yield row('Doolittle', 'human_rewrite', split, sha_text(text_key(source)), identifier, left, right)


def edited_text(element, omit):
    pieces = [element.text or '']
    for child in element:
        if child.tag != omit:
            pieces.append(edited_text(child, omit))
        pieces.append(child.tail or '')
    return ''.join(pieces)


def aesw_rows(path):
    stream = gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')
    paragraph = ''
    with stream:
        for event, element in ET.iterparse(stream, events=('start', 'end')):
            if event == 'start' and element.tag == 'par':
                paragraph = element.attrib.get('pid', '')
            if event != 'end' or element.tag not in {'sentence', 'par'}:
                continue
            if element.tag == 'sentence':
                source = tidy(edited_text(element, 'ins'))
                target = tidy(edited_text(element, 'del'))
                if screen(source, target, allow_identity=True):
                    yield row('AESW', 'professional_edit', 'train', paragraph, element.attrib['sid'], source, target)
            element.clear()


def casimir_rows(stream, scanned_hash, counts, scan_limit):
    accepted = {'language', 'improve-grammar-typo'}
    for line in islice(stream, scan_limit):
        scanned_hash.update(line)
        counts['scanned_rows'] += 1
        entry = json.loads(line)
        source, target = (entry.get(f'text-sentence-{index}') for index in (1, 2))
        edits = entry.get('edits-combination') or []
        if isinstance(edits, dict):
            edits = edits.values()
        labels = {str(edit.get('intention')).casefold() for edit in edits if edit is not None}
        if not (labels and labels <= accepted and source and target):
            continue
        source, target = tidy(source), tidy(target)
        if screen(source, target):
            example = row('CASIMIR', 'automatically_screened_author_edit', 'train', entry['id_version_1'],
                          entry['sentence_pair_id'], source, target)
            yield dict(example, upstream_intents=sorted(labels))


def held_out_rows(rows, blocked):
    selected = []
    seen_source = set()
    for item in rows:
        source, target = text_key(item['source']), text_key(item['target'])
        if source not in seen_source and not blocked.intersection((source, target)):
            selected.append(item)
            seen_source.add(source)
    return selected


def training_rows(rows, blocked, seen, limit, keep_limit=0):
    selected, amended, kept = [], 0, 0
    for item in rows:
        source, target = text_key(item['source']), text_key(item['target'])
        if source in seen or blocked.intersection((source, target)):
            continue
        if source == target:
            if kept >= keep_limit:
                continue
            kept += 1
        else:
            if amended >= limit:
                continue
            amended += 1
        selected.append(item)
        seen.add(source)
        if amended >= limit and kept >= keep_limit:
            break
    return selected


def lexical_rows(rows):
    positives = []
    counts = Counter()
    candidates = set()
    for item in rows:
        if item['source'] == item['target']:
            continue
        try:
            tokens, index, target = _example(item)
        except ValueError:
            continue
        word = tokens[index].group().lower()
        if counts[word, target] < 4:
            counts[word, target] += 1
            positives.append(item)
            candidates.add(word)
        if len(positives) == 1024:
            break
    if not positives:
        raise ValueError('AESW training set yielded no eligible single-word replacements')
    retains = []
    for item in rows:
        if item['source'] != item['target']:
            continue
        for match in _TOKEN.finditer(item['source']):
            focus = match.group()
            if _WORD.fullmatch(focus) and focus.lower() in candidates:
                retains.append(dict(item, focus=focus, focus_start=match.start()))
                break
        if len(retains) == len(positives):
            break
    return positives + retains


def keys(rows):
    return {text_key(item[field]) for item in rows for field in ('source', 'target')}


def dump(path, data, *, lines=False):
    content = (''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in data) if lines else
               json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    path.write_text(content, encoding='utf-8', newline='\n')


def build(args):
    output = ROOT / CORPUS
    if output.exists():
        raise FileExistsError(f'{output} is already published')
    required = [args.aesw, args.tetra, *(args.doolittle / f'paragraph_native_{part}.{index}'
                for part in ('dev', 'test') for index in (0, 1))]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing upstream input files: ' + ', '.join(missing))
    if file_hash(args.tetra) != TETRA_SHA256:
        raise ValueError('TETRA archive does not match the pinned release')
    malformed_tetra = []
    test = held_out_rows([*tetra_rows(args.tetra, malformed_tetra), *doolittle_rows(args.doolittle, 'test')], set())
    validation = held_out_rows(doolittle_rows(args.doolittle, 'validation'), keys(test))
    if not validation or {item['source_corpus'] for item in test} != {'Doolittle', 'TETRA'}:
        raise ValueError('No eligible held-out sentences from at least one required source')
    blocked = keys(test) | keys(validation)
    for split in ('validation', 'test'):
        frozen = ROOT / 'data/processed' / f'{split}.jsonl'
        blocked.update(keys(json.loads(line) for line in frozen.read_text(encoding='utf8').splitlines()))
    seen = set()
    aesw = training_rows(aesw_rows(args.aesw), blocked, seen, args.train_pairs_per_source,
                         keep_limit=args.train_pairs_per_source // 5)
    if not aesw:
        raise ValueError('No eligible AESW training pairs')
    scanned_hash, scan_counts = sha256(), Counter()
    casimir_input = args.casimir.open('rb') if args.casimir else urlopen(CASIMIR_URL, timeout=60)
    with casimir_input as stream:
        casimir = training_rows(casimir_rows(stream, scanned_hash, scan_counts, args.casimir_scan_limit),
                                blocked, seen, args.train_pairs_per_source)
    if not casimir:
        raise ValueError('No eligible CASIMIR training pairs within the scan limit')

    # Publish the prepared tokenizer and complete manifest together.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.public-v4-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'corpus'
        stage.mkdir()
        train = aesw + casimir
        tokenizer = build_subword_tokenizer(train, stage / 'tokenizer')
        config = SixLayerConfig(vocab_size=len(tokenizer) + MAX_LENGTH + 1, max_positions=2 * MAX_LENGTH + 2,
                                depth='joint', prediction_stages=4, fuse_stage_outputs=True, span_edits=True,
                                word_replacements=word_replacements(lexical_rows(aesw)))
        original = dict(train=train, validation=validation, test=test)
        splits = {}
        for name, examples in original.items():
            usable = []
            for item in examples:
                if any(len(tokenizer(item[field])['input_ids']) > MAX_LENGTH for field in ('source', 'target')):
                    continue
                try:
                    encode_edit_program(item['source'], item['target'], tokenizer, config, MAX_LENGTH)
                except ValueError:
                    continue
                usable.append(item)
            splits[name] = usable
        counts = {split: dict(Counter(item['source_corpus'] for item in examples))
                  for split, examples in splits.items()}
        expected = dict(train={'AESW', 'CASIMIR'}, validation={'Doolittle'}, test={'Doolittle', 'TETRA'})
        for name, sources in expected.items():
            if set(counts[name]) != sources:
                raise ValueError(f'{name}: missing a required source after filtering or tokenization')
        words = lexical_rows([item for item in splits['train'] if item['source_corpus'] == 'AESW'])
        for name, examples in splits.items():
            dump(stage / f'{name}.jsonl', examples, lines=True)
        dump(stage / 'word_train.jsonl', words, lines=True)
        word_hash = file_hash(stage / 'word_train.jsonl')
        settings = dict(depth='joint', recurrent_block='rnn', middle_block='transformer', word_guidance='self-conditioned',
                        word_data=(CORPUS / 'word_train.jsonl').as_posix(), source_copy=True, contextual_edits=True,
                        span_edits=True, sampling='shuffle-epochs', max_length=MAX_LENGTH, seed=42, steps=2000,
                        span_payload_weight=2.0, checkpoint_selection='best-validation', reject_truncation=True)
        dump(stage / 'experiment.json', dict(study=CORPUS_FORMAT, corpus_format=CORPUS_FORMAT, model='six_layer',
             data=CORPUS.as_posix(), output=CHECKPOINT, word_data_sha256=word_hash, settings=settings))
        dump(stage / 'manifest.json', dict(corpus_format=CORPUS_FORMAT, builder_sha256=file_hash(Path(__file__)),
             input_sha256={path.name: file_hash(path) for path in required},
             casimir=dict(source=args.casimir.name if args.casimir else CASIMIR_URL,
                          scanned_bytes_sha256=scanned_hash.hexdigest(), scan_limit=args.casimir_scan_limit, **scan_counts),
             train_pairs_per_source=args.train_pairs_per_source, counts=counts,
             skipped_tetra_malformed_files=malformed_tetra,
             rejected_by_encoding={name: len(examples) - len(splits[name]) for name, examples in original.items()},
             word_training_pairs=len(words), word_data_sha256=word_hash,
             experiment_sha256=file_hash(stage / 'experiment.json'),
             data_sha256={name: file_hash(stage / f'{name}.jsonl') for name in splits},
             tokenizer_sha256={path.name: file_hash(path) for path in sorted((stage / 'tokenizer').iterdir())}))
        stage.rename(output)
    print(json.dumps(counts, indent=2))
    print(f'Published {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aesw', type=Path, required=True, help='Official AESW v1.2 training XML or XML.GZ')
    parser.add_argument('--doolittle', type=Path, required=True, help='Directory with the four parallel dev/test files')
    parser.add_argument('--tetra', type=Path, default=Path('.cache/public-revisions-v4/tetra-054ba8b.zip'))
    parser.add_argument('--casimir', type=Path, help='Optional local CASIMIR article_pairs_train.jsonl')
    parser.add_argument('--train-pairs-per-source', type=int, default=6000)
    parser.add_argument('--casimir-scan-limit', type=int, default=250000)
    args = parser.parse_args()
    if min(args.train_pairs_per_source, args.casimir_scan_limit) < 1:
        parser.error('Training quota and CASIMIR scan limit must be positive')
    build(args)


if __name__ == '__main__':
    main()
