# LexiFAR v11 training and testing

Run PowerShell from the project root after [environment setup](Environment_Setup.md). If you already have the selected v11 checkpoint, skip to [testing](#test-v11).

## Train v11

Fine-tuning requires the [prepared v4 corpus](Dataset_Card.md#public-revision-corpus-v4) and the initialization checkpoint below. The trainer selects the best guarded range F0.5 on validation. Save each run in a new directory to preserve existing weights.

```powershell
& {
    $parent = 'runs/six_layer_joint_v10_v4_rewrite_control'
    $run = 'runs/six_layer_joint_v11_v4_edit_context_replication'
    if (Test-Path -LiteralPath $run) { throw 'Choose a fresh run directory.' }
    & '.\.venv\Scripts\python.exe' scripts/train_six_layer.py --init-checkpoint $parent `
        --edit-context --sampling rewrite-balanced --checkpoint-selection best-range-f05 `
        --steps 300 --lr 0.00002 --eval-every 50 --log-every 25 --seed 42 --output $run
    if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
}
```

## Test v11

Run validation on 93 pairs first. Once the settings are fixed, run the 460-pair test. Earlier experiments inspected the test split, so treat its scores as diagnostic.

**Selected checkpoint (step 200).** These commands verify the original files in `runs/six_layer_joint_v11_v4_edit_context` and write each evaluation to a fresh directory.

```powershell
& '.\.venv\Scripts\python.exe' scripts/evaluate_final.py --split validation
```

```powershell
& '.\.venv\Scripts\python.exe' scripts/evaluate_final.py --split test
```

If the prepared v4 corpus is unavailable, save the [pinned TETRA ZIP](https://codeload.github.com/chemicaltree/tetra/zip/054ba8b308b7ed5a3a2aca9619427bc8f8fbd405) as `.cache/tetra-054ba8b.zip` and append `--tetra .cache/tetra-054ba8b.zip` to each command.

**Newly trained checkpoint.** Use the training output directory below. Run the block with `validation`, then change `$split` to `'test'` and run it again.

```powershell
& {
    $run = 'runs/six_layer_joint_v11_v4_edit_context_replication'
    $split = 'validation'
    $out = "$run/evaluation/$split-$(Get-Date -Format 'yyyyMMdd-HHmmss-fff')"
    & '.\.venv\Scripts\python.exe' -m academic_rewriter.test --checkpoint $run `
        --data .cache/academic-pairs-v4 --split $split --batch-size 8 --max-new-tokens 194 `
        --rewrite-level extended --no-span-retry --selective-edits --output $out
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $split." }
}
```

Under the checkpoint’s `evaluation/` directory, compare `guarded_rewrite` and `selective_rewrite` in `metrics.json` for exact edits, deletion counts and copy rates. Review sentences in `predictions.csv` and individual edit decisions in `predictions.jsonl`.
