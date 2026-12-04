# LexiFAR v9 training and testing

## Current model

The backbone uses two unidirectional tanh RNN blocks, two causal Transformer blocks and two Mamba blocks. P1–P3 share a binary KEEP/EDIT detector. A focus-conditioned decoder generates replacement text over the byte-level BPE vocabulary. P4 predicts a whole-word edit program with source copying. [Model architecture](LexiFAR_Architecture.md)

Use the prepared v4 corpus and its training-only byte-level BPE tokenizer. AESW and CASIMIR supply training. TETRA supplies validation and test, with separate papers in each split. [Prepare the v4 corpus](Dataset_Card.md#public-revision-corpus-v4)

## Train with open-vocabulary word guidance

Run this in PowerShell after installing the environment and preparing the v4 corpus. Training runs for 2,000 updates with seed 42. It doubles the P4 loss weight for insertion and replacement text and selects the checkpoint with the lowest unweighted P4 cross-entropy on the TETRA validation split. [Environment setup](Environment_Setup.md)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $config = '.cache/academic-pairs-v4/experiment.json'
    if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
        throw 'Prepare the v4 corpus using docs/Dataset_Card.md first.'
    }
    & $python scripts/train_six_layer.py
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

The completed run under `runs/six_layer_joint_v9_v4_open_vocabulary` contains the selected `weights.pt`, the saved tokenizer and `six_layer_config.json`. `result.json` records the selected step and the word guidance mode. The default detector and replacement loss weights are both 0.25. Set `--word-loss-weight` and `--replacement-loss-weight` to change them.

### Pretraining before fine-tuning

The default command starts with random weights. To train the six-layer backbone on general English first, supply local UTF-8 text with one example per line. The first phase uses next-subword cross-entropy and the v4 tokenizer. Fine-tuning starts with the resulting weights and a fresh optimizer. Whitespace-normalized case-insensitive matches to v4 held-out sentences are skipped. `result.json` records the pretraining update count and the text stream fingerprint.

```powershell
Set-Location -LiteralPath 'P:\MLProject'
& .\.venv\Scripts\python.exe scripts/train_six_layer.py `
    --pretrain-text .cache/general-english/train.txt --pretrain-steps 2000 `
    --output runs/six_layer_joint_v9_v4_open_vocabulary_pretrained
```

## Test the selected checkpoint

Evaluate the full TETRA test split after training completes. The command writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to `evaluation/test-194/` inside the checkpoint directory. `metrics.json` includes the TETRA result and copy-input baseline under `by_source_corpus`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_open_vocabulary'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete the v9 training run first.'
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
