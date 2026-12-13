"""Launch the versioned six-layer experiment after verifying its data manifest."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_CONFIG = '.cache/academic-pairs-v4/experiment.json'
OPEN_VOCABULARY_OUTPUT = 'runs/six_layer_joint_v9_v4_open_vocabulary'
BOUNDARY_POINTER_OUTPUT = 'runs/six_layer_joint_v9_v4_span_boundary_pointer'
SPAN_CONDITIONED_OUTPUT = 'runs/six_layer_joint_v9_v4_span_conditioned'
SPAN_COPY_CONTRAST_OUTPUT = 'runs/six_layer_joint_v9_v4_span_copy_contrast'
SPAN_LOCALIZATION_OUTPUT = 'runs/six_layer_joint_v9_v4_span_localization'
REWRITE_CONTROL_OUTPUT = 'runs/six_layer_joint_v10_v4_rewrite_control'
EDIT_CONTEXT_OUTPUT = 'runs/six_layer_joint_v11_v4_edit_context'


def verify_corpus(config_path, config, data, manifest):
    corpus_format = manifest.get('corpus_format')
    if corpus_format != config.get('corpus_format') or corpus_format not in (None, 'public-revisions-v4'):
        raise ValueError('Experiment and corpus formats must match')
    if corpus_format:
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != manifest['experiment_sha256']:
            raise ValueError('Public corpus experiment fingerprint changed')
        expected = dict(train={'AESW', 'CASIMIR'}, validation={'TETRA'}, test={'TETRA'})
    elif manifest['generator_code_sha256'] != hashlib.sha256(
            (ROOT/'src/academic_rewriter/synthetic.py').read_bytes()).hexdigest():
        raise ValueError('Generator code changed; use a new versioned study')
    for split in ('train', 'validation', 'test'):
        path = data / f'{split}.jsonl'
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest['data_sha256'][split]:
            raise ValueError('Prepared split fingerprint changed')
        if corpus_format:
            rows = [json.loads(line) for line in content.splitlines()]
            if (any(row.get('synthetic') or row.get('split') != split or
                    (split != 'train' and row.get('training_only')) for row in rows)
                    or {row.get('source_corpus') for row in rows} != expected[split]):
                raise ValueError(f'{split}: public corpus sources or split labels changed')
        elif split != 'train':
            if content != (ROOT/'data/processed'/path.name).read_bytes():
                raise ValueError('Original real held-out bytes must be preserved')
            if any(json.loads(line).get('synthetic') for line in content.splitlines()):
                raise ValueError('Synthetic data cannot enter held-out sets')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', help='Explicit experiment config. Defaults to open-vocabulary training on v4')
    parser.add_argument('--output', help='Checkpoint directory (overwritten with the default config)')
    parser.add_argument('--init-checkpoint', help='Override the initial checkpoint in the experiment config')
    parser.add_argument('--depth', choices=['joint', 'medium', 'deep'],
                        help='Default is joint; medium and deep train a single output')
    parser.add_argument('--recurrent-block', choices=['rnn', 'lstm'],
                        help='Override the first two blocks; new runs default to tanh RNN and continuations use the saved choice')
    parser.add_argument('--middle-block', choices=['transformer', 'ffn'],
                        help='Override the middle two blocks for the self-attention comparison')
    parser.add_argument('--word-guidance', choices=['open-vocabulary', 'position', 'candidates', 'self-conditioned'],
                        help='Override the joint word guidance in the experiment config')
    parser.add_argument('--word-loss-weight', type=float, help='Weight for the word-level edit detector')
    parser.add_argument('--replacement-loss-weight', type=float, help='Weight for open-vocabulary replacement generation')
    parser.add_argument('--pretrain-text', type=Path, help='Local UTF-8 English pretraining text')
    parser.add_argument('--pretrain-steps', type=int, help='Language-model updates before fine-tuning')
    parser.add_argument('--log-every', type=int, help='Print progress every N updates')
    parser.add_argument('--steps', type=int, help='Override the optimizer update budget')
    parser.add_argument('--lr', type=float, help='Override the initial learning rate')
    parser.add_argument('--eval-every', type=int, help='Validation interval in optimizer updates')
    parser.add_argument('--seed', type=int, help='Override the training and sampling seed')
    parser.add_argument('--span-payload-weight', type=float, help='Override the training-only span replacement token weight')
    parser.add_argument('--span-boundary-pointer', action='store_true',
                        help='Train P4 to locate whole-word edit boundaries using source attention')
    parser.add_argument('--span-conditioned-payload', action='store_true',
                        help='Train P4 with source-span conditioning, local copying and edit-action supervision')
    parser.add_argument('--span-copy-contrast', action='store_true',
                        help='Train P4 with an opening action loss and exact-copy negatives')
    parser.add_argument('--span-localization', action='store_true',
                        help='Train P4 with local boundary features and an exact opening target')
    parser.add_argument('--rewrite-control', action='store_true',
                        help='Train P4 with lexical change levels and reference-versus-copy ranking')
    parser.add_argument('--sampling', choices=['shuffle-epochs', 'rewrite-balanced'],
                        help='Override sentence sampling for the rewrite control comparison')
    parser.add_argument('--edit-context', action='store_true',
                        help='Prioritize exact ranges, deletion calibration and context at edit boundaries')
    parser.add_argument('--checkpoint-selection', choices=['final', 'best-validation', 'best-edit-f05', 'best-range-f05'],
                        help='Override how the checkpoint is chosen')
    parser.add_argument('--early-stopping-patience', type=int,
                        help='Stop after this many unimproved validation checks (0 disables stopping)')
    parser.add_argument('--print-command', action='store_true')
    args = parser.parse_args()
    if args.log_every is not None and args.log_every < 1:
        parser.error('--log-every must be positive')
    if args.steps is not None and args.steps < 1:
        parser.error('--steps must be positive')
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error('--lr must be positive and finite')
    if args.eval_every is not None and args.eval_every < 0:
        parser.error('--eval-every must be nonnegative')
    if args.span_payload_weight is not None and (not math.isfinite(args.span_payload_weight) or args.span_payload_weight < 1.):
        parser.error('--span-payload-weight must be finite and at least 1')
    if args.early_stopping_patience is not None and args.early_stopping_patience < 0:
        parser.error('--early-stopping-patience must be nonnegative')
    config_path = ROOT / (args.config or PUBLIC_CONFIG)
    if not config_path.is_file():
        parser.error(f'Experiment config not found: {config_path}. See docs/LexiFAR_Training.md.')
    config = json.loads(config_path.read_text(encoding='utf8'))
    if args.output:
        config['output'] = args.output
    data = ROOT/config['data']
    manifest = json.loads((data/'manifest.json').read_text(encoding='utf8'))
    verify_corpus(config_path, config, data, manifest)
    settings = dict(config['settings'], model=config['model'], data=config['data'], output=config['output'])
    if args.init_checkpoint:
        settings['init_checkpoint'] = args.init_checkpoint
    if args.depth:
        settings['depth'] = args.depth
        if args.depth != 'joint':
            settings.pop('source_copy', None)
            settings.pop('contextual_edits', None)
            settings.pop('span_edits', None)
            settings.pop('span_payload_weight', None)
            settings.pop('word_guidance', None)
    if args.recurrent_block:
        settings['recurrent_block'] = args.recurrent_block
    if args.middle_block:
        settings['middle_block'] = args.middle_block
    if args.word_guidance:
        settings['word_guidance'] = args.word_guidance
    elif args.config is None and settings.get('depth', 'joint') == 'joint':
        settings['word_guidance'] = 'open-vocabulary'
    if args.span_conditioned_payload:
        settings['span_conditioned_payload'] = True
    if args.span_copy_contrast:
        settings['span_copy_contrast'] = True
    if args.span_localization:
        settings['span_localization'] = True
    if args.rewrite_control:
        settings['rewrite_control'] = True
    if args.edit_context:
        settings['edit_context'] = True
    if args.sampling:
        settings['sampling'] = args.sampling
    if settings.get('word_guidance') == 'open-vocabulary':
        settings.pop('word_data', None)
        if args.output is None and config.get('corpus_format') == 'public-revisions-v4':
            if settings.get('edit_context'):
                settings['output'] = EDIT_CONTEXT_OUTPUT
            elif settings.get('rewrite_control'):
                settings['output'] = REWRITE_CONTROL_OUTPUT
            elif settings.get('span_localization'):
                settings['output'] = SPAN_LOCALIZATION_OUTPUT
            elif settings.get('span_copy_contrast'):
                settings['output'] = SPAN_COPY_CONTRAST_OUTPUT
            elif settings.get('span_conditioned_payload'):
                settings['output'] = SPAN_CONDITIONED_OUTPUT
            else:
                settings['output'] = BOUNDARY_POINTER_OUTPUT if args.span_boundary_pointer else OPEN_VOCABULARY_OUTPUT
    if args.span_boundary_pointer:
        settings['span_boundary_pointer'] = True
    if args.word_loss_weight is not None:
        settings['word_loss_weight'] = args.word_loss_weight
    if args.replacement_loss_weight is not None:
        settings['replacement_loss_weight'] = args.replacement_loss_weight
    if args.pretrain_text is not None:
        settings['pretrain_text'] = str(args.pretrain_text.resolve())
    if args.pretrain_steps is not None:
        settings['pretrain_steps'] = args.pretrain_steps
    if args.log_every is not None:
        settings['log_every'] = args.log_every
    if args.steps is not None:
        settings['steps'] = args.steps
    if args.lr is not None:
        settings['lr'] = args.lr
    if args.eval_every is not None:
        settings['eval_every'] = args.eval_every
    if args.seed is not None:
        settings['seed'] = args.seed
    if args.span_payload_weight is not None:
        settings['span_payload_weight'] = args.span_payload_weight
    if args.checkpoint_selection:
        settings['checkpoint_selection'] = args.checkpoint_selection
    if args.early_stopping_patience is not None:
        settings['early_stopping_patience'] = args.early_stopping_patience
    if settings.get('depth', 'joint') == 'joint' and 'word_data' in settings and 'word_data_sha256' in config:
        word_path = ROOT/settings['word_data']
        if hashlib.sha256(word_path.read_bytes()).hexdigest() != config['word_data_sha256']:
            raise ValueError('Word training fingerprint changed; use a new versioned study')
    if settings.get('grammar_data'):
        grammar_path = ROOT/settings['grammar_data']
        if hashlib.sha256(grammar_path.read_bytes()).hexdigest() != config.get('grammar_data_sha256'):
            raise ValueError('Grammar training fingerprint changed; use a new versioned supplement')
    command = [sys.executable, '-m', 'academic_rewriter.run']
    for key, value in settings.items():
        flag = '--'+key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend([flag, str(value)])
    print(subprocess.list2cmdline(command), flush=True)
    if args.print_command:
        return 0
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == '__main__':
    raise SystemExit(main())
