"""Evaluate the fixed LexiFAR report checkpoint on one verified TETRA split."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from transformers import AutoTokenizer

from academic_rewriter.run import file_hash
from academic_rewriter.six_layer import SixLayerConfig
from academic_rewriter.span_edits import encode_edit_program
from academic_rewriter.test import parser, run
from build_public_revision_corpus import (CORPUS, CORPUS_FORMAT, MAX_LENGTH, ROOT, TETRA_SHA256,
                                          dump, tetra_rows, tetra_splits)


CHECKPOINT = ROOT / 'runs/six_layer_joint_v11_v4_edit_context'
FILES = {
    'weights.pt': '4825234750b5d8d9c467f94ce98be5029c550135c184e718f4449c2db2d160d4',
    'six_layer_config.json': '5082ce1a9b9b238e4979d28826ed87c93b9aa83a3bdcfc54b15660c35a1c5ee5',
    'tokenizer/tokenizer.json': '0df72ad21a6eb6a79b7c2d37bf6c8ae86fe06e8463ac2e6c64c173450dcf32c9',
    'tokenizer/tokenizer_config.json': '3b100963f45202be4dd2d9b779b10c1bad521aec544be16b3ed39850febbd822',
    'tokenizer/special_tokens_map.json': '3bfaf180e2ed5f92f43cdb88546b82cf2b47e9b06c28aac08d35eba9954fee06',
}
SPLITS = {
    'validation': 'd74835549d7ed157aa54abc5e53fd9b57d3f631f4981294db8dde68cdc29a69a',
    'test': '894c66c29d1809e2303a11ed7af80e3256cdffc22429503e4d22fea05ae74dfb',
}


def require_hash(path, expected):
    if not path.is_file() or file_hash(path) != expected:
        raise ValueError(f'Missing or changed report input: {path}')


def prepare_split(archive, split, folder):
    """Recreate one evaluation file without the training corpora or a tokenizer refit."""
    require_hash(archive, TETRA_SHA256)
    validation, test = tetra_splits(tetra_rows(archive, []))
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT / 'tokenizer', local_files_only=True)
    config = SixLayerConfig.load(CHECKPOINT / 'six_layer_config.json')
    usable = []
    for row in (validation if split == 'validation' else test):
        if any(len(tokenizer(row[key])['input_ids']) > MAX_LENGTH for key in ('source', 'target')):
            continue
        try:
            encode_edit_program(row['source'], row['target'], tokenizer, config, MAX_LENGTH)
        except ValueError:
            continue
        usable.append(row)
    dump(folder / f'{split}.jsonl', usable, lines=True)
    dump(folder / 'manifest.json', dict(corpus_format=CORPUS_FORMAT, data_sha256={split: SPLITS[split]}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--split', choices=SPLITS, required=True)
    cli.add_argument('--tetra', type=Path, help='Reconstruct from the pinned public ZIP instead of prepared v4')
    args = cli.parse_args()
    for name, expected in FILES.items():
        require_hash(CHECKPOINT / name, expected)
    meta = json.loads((CHECKPOINT / 'result.json').read_text(encoding='utf8'))
    if meta['selected_step'] != 200 or meta['max_length'] != MAX_LENGTH:
        raise ValueError('Expected the selected step 200 checkpoint with length 192')
    cache = ROOT / '.cache'
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix='report-eval-') as temporary:
        folder = ROOT / CORPUS
        if args.tetra:
            folder = Path(temporary)
            prepare_split(args.tetra, args.split, folder)
        require_hash(folder / f'{args.split}.jsonl', SPLITS[args.split])
        evaluation = CHECKPOINT / 'evaluation'
        evaluation.mkdir(exist_ok=True)
        output = mkdtemp(dir=evaluation, prefix=f'final-{args.split}-')
        options = parser().parse_args([
            '--checkpoint', str(CHECKPOINT), '--output', output, '--data', str(folder), '--split', args.split,
            '--batch-size', '8', '--max-new-tokens', '194', '--rewrite-level', 'extended', '--no-span-retry',
            '--selective-edits'])
        metrics = run(options)
        for mode in ('guarded_rewrite', 'selective_rewrite'):
            result = metrics[mode]
            edits = result['exact_edits']
            print(f"{mode}: copy={result['copy_rate']:.2%}, range F0.5={edits['range_f05']:.2%}, "
                  f"exact F0.5={edits['f05']:.2%}, deletions={edits['deletions']}")
        print(f'Output: {output}')


if __name__ == '__main__':
    main()
