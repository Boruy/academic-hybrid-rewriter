# LexiFAR v8 training and testing

## Current model

Train the six-layer whole-word editing model from random weights. The backbone uses two unidirectional tanh RNN blocks, two causal Transformer blocks and two Mamba blocks. The joint model uses `self-conditioned` word guidance at P1–P3 and predicts a whole-word edit program with source copying at P4. [Model architecture](LexiFAR_Architecture.md)

Use the prepared v3 author revision corpus and its byte-level BPE tokenizer. The v3 corpus contains 10,264 real and 12,000 synthetic training pairs, with 98 validation pairs and 87 test pairs. [Prepare the v3 corpus](Dataset_Card.md#author-revision-expansion)

## Train with self-conditioned word guidance

Run this in PowerShell after installing the environment and preparing the v3 corpus. Training runs for 2,000 updates with seed 42. It doubles the P4 loss weight for insertion and replacement text and selects the checkpoint with the lowest unweighted P4 cross-entropy on the 98 validation pairs. [Environment setup](Environment_Setup.md)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $config = '.cache/academic-pairs-v3/experiment.json'
    $checkpoint = 'runs/six_layer_joint_v8_v3_word_guidance/self-conditioned'
    if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
        throw 'Prepare the v3 corpus using docs/Dataset_Card.md first.'
    }
    $trainArgs = @(
        '--config', $config, '--output', $checkpoint,
        '--recurrent-block', 'rnn', '--middle-block', 'transformer',
        '--word-guidance', 'self-conditioned', '--steps', '2000', '--seed', '42',
        '--span-payload-weight', '2.0', '--checkpoint-selection', 'best-validation',
        '--early-stopping-patience', '0'
    )
    & $python scripts/train_six_layer.py @trainArgs
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

The completed checkpoint directory contains the selected `weights.pt`, the saved tokenizer and `six_layer_config.json`. `result.json` records the selected step and the word guidance mode.

## Test the selected checkpoint

Evaluate all 87 frozen test pairs after training completes. The command writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to `evaluation/test-194/` inside the checkpoint directory.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v8_v3_word_guidance/self-conditioned'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete the self-conditioned v8 training run first.'
    }
    $testArgs = @(
        '--checkpoint', $checkpoint, '--data', '.cache/academic-pairs-v3',
        '--split', 'test', '--limit', '0', '--batch-size', '8',
        '--max-new-tokens', '194', '--span-copy-scale', '1.0'
    )
    & $python -m academic_rewriter.test @testArgs
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
