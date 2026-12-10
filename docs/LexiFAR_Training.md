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

The v4 corpus builder prepares the revision pairs separately. For a reproducible general English input, download the [WikiText-2 training text distributed by PyTorch](https://github.com/pytorch/examples/tree/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2) into the local cache once. This version contains tokenized Wikipedia prose, including headings and unknown-word markers. The trainer treats each nonblank line as an example and cycles through the file as needed.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $text = '.cache/general-english/train.txt'
    $hash = '9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f'
    if (-not (Test-Path -LiteralPath $text)) {
        New-Item -ItemType Directory -Force -Path '.cache/general-english' -ErrorAction Stop | Out-Null
        $uri = 'https://api.github.com/repos/pytorch/examples/git/blobs/2d84b35af79e411d73ea7cae83c73964c6ac83b4'
        & curl.exe -L --fail -H 'Accept: application/vnd.github.raw+json' $uri -o "$text.download"
        if ($LASTEXITCODE -ne 0) { throw 'WikiText-2 download failed.' }
        if ((Get-FileHash -LiteralPath "$text.download" -ErrorAction Stop).Hash -ne $hash) { throw 'WikiText-2 fingerprint mismatch.' }
        Move-Item -LiteralPath "$text.download" -Destination $text -ErrorAction Stop
    }
    if ((Get-FileHash -LiteralPath $text -ErrorAction Stop).Hash -ne $hash) { throw 'The existing file differs from the WikiText-2 training text.' }
}
```

Run both training phases with the prepared file. A failed first launch that saved only the tokenizer and configuration can reuse the same output directory.

```powershell
Set-Location -LiteralPath 'P:\MLProject'
& .\.venv\Scripts\python.exe scripts/train_six_layer.py `
    --pretrain-text .cache/general-english/train.txt --pretrain-steps 2000 `
    --output runs/six_layer_joint_v9_v4_open_vocabulary_pretrained
```

### Restart fine-tuning from saved validation weights

With best-validation selection, validation step 0 saves `weights.pt` after pretraining and before the first fine-tuning update. If fine-tuning stopped at its first progress message and `validation_progress.jsonl` contains only step 0, start a fresh fine-tuning run from those weights. Use a separate output directory. The new run initializes its optimizer and runs the full fine-tuning budget. Its result records the parent path, weight hash and completion status.

If the fine-tuning destination already contains `result.json` and `weights.pt`, use that checkpoint in the test command below. A repeat launch into a directory containing weights is rejected. The launcher passes through the training process's exit status and leaves its error visible in the console.

```powershell
Set-Location -LiteralPath 'P:\MLProject'
& .\.venv\Scripts\python.exe scripts/train_six_layer.py `
    --init-checkpoint runs/six_layer_joint_v9_v4_open_vocabulary_pretrained `
    --output runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune
```

## Fine-tune with source-conditioned edit boundaries

The saved v9 test run produced 393 one-unit replacements and no insertions or deletions across 460 TETRA sentences. Whole-word alignment of the references found 167 insertions and 94 deletions. Source edit-position recall was 3.0%. The boundary pointer gives P4 direct access to a representation of each possible source boundary, and the constrained loss trains it on the continuations available at decoding time. [Boundary selection](LexiFAR_Architecture.md#source-conditioned-boundary-selection)

Start a new run from the completed v9 fine-tuning checkpoint. The command uses the prepared v4 corpus, seed 42 and 2,000 optimizer updates. It selects the checkpoint by unweighted P4 validation cross-entropy over legal continuations after BOS. Compare that loss across runs using the same loss protocol. Use the paired validation outputs to compare raw edit-position precision and recall, insertion and deletion counts, guarded output and the copy-input baseline.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune'
    $updated = 'runs/six_layer_joint_v9_v4_span_boundary_pointer'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'Complete the v9 fine-tuning run first.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-boundary-pointer --output $updated --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Boundary pointer fine-tuning failed. See the output above.' }
    foreach ($checkpoint in @($parent, $updated)) {
        & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
            --split validation --batch-size 8 --max-new-tokens 194 `
            --output "$checkpoint/evaluation/validation-194-boundary-comparison"
        if ($LASTEXITCODE -ne 0) { throw "Validation failed for $checkpoint. See the output above." }
    }
}
```

Fine-tuning and validation comparison are pending. The comparison measures the effect of the adapted checkpoint as a whole, including the additional updates. The existing TETRA test run has been inspected and can be used for diagnostics.

## Test the selected checkpoint

Evaluate the full TETRA test split after training completes. The command writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to `evaluation/test-194/` inside the checkpoint directory. `metrics.json` includes the TETRA result and copy-input baseline under `by_source_corpus`.

The command below evaluates the run initialized from saved pretraining weights. Set `$checkpoint` to `runs/six_layer_joint_v9_v4_span_boundary_pointer` to evaluate the boundary pointer after validation, or to `runs/six_layer_joint_v9_v4_open_vocabulary` to evaluate the standard run from random weights. Use a separate `--output` directory to retain a previous evaluation of the same checkpoint.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune'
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
