# LexiFAR v8 training and testing

## Current model

Train the six-layer whole-word editing model from random weights. The backbone uses two unidirectional tanh RNN blocks, two causal Transformer blocks and two Mamba blocks. The joint model uses `self-conditioned` word guidance at P1–P3 and predicts a whole-word edit program with source copying at P4. [Model architecture](LexiFAR_Architecture.md)

Use the prepared v4 corpus and its training-only byte-level BPE tokenizer. AESW and CASIMIR supply training, Doolittle supplies validation, and Doolittle and TETRA supply separate test subsets. The v4 build requires the official AESW and Doolittle files locally. [Prepare the v4 corpus](Dataset_Card.md#public-revision-corpus-v4)

## Train with self-conditioned word guidance

Run this in PowerShell after installing the environment and preparing the v4 corpus. Training runs for 2,000 updates with seed 42. It doubles the P4 loss weight for insertion and replacement text and selects the checkpoint with the lowest unweighted P4 cross-entropy on the Doolittle validation subset. [Environment setup](Environment_Setup.md)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $config = '.cache/academic-pairs-v4/experiment.json'
    if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
        throw 'Prepare the v4 corpus using docs/Dataset_Card.md first.'
    }
    & $python scripts/train_six_layer.py --config $config
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

The completed run under `runs/six_layer_joint_v8_v4_self_conditioned` contains the selected `weights.pt`, the saved tokenizer and `six_layer_config.json`. `result.json` records the selected step and the word guidance mode.

## Test the selected checkpoint

Evaluate the full v4 test split after training completes. The command writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to `evaluation/test-194/` inside the checkpoint directory. `metrics.json` reports Doolittle and TETRA separately under `by_source_corpus`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v8_v4_self_conditioned'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete the v4 training run first.'
    }
    $testArgs = @(
        '--checkpoint', $checkpoint, '--data', '.cache/academic-pairs-v4',
        '--split', 'test', '--limit', '0', '--batch-size', '8',
        '--max-new-tokens', '194', '--span-copy-scale', '1.0'
    )
    & $python -m academic_rewriter.test @testArgs
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
