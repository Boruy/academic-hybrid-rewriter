# LexiFAR v9 training and testing

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Train the latest model

Fine-tune the copy-contrast model from the completed span-conditioned checkpoint. The v4 recipe runs 2,000 updates with seed 42. The training objective emphasizes opening the right edits and penalizes recreating a source span where the reference calls for a change.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_conditioned'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_copy_contrast'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'The completed span-conditioned initialization checkpoint is required.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-copy-contrast --output $checkpoint --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

## Test the selected checkpoint

Use the newly fine-tuned checkpoint to evaluate all 460 TETRA test sentences. The evaluator writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to the new checkpoint's `evaluation/test-194/` directory. Match sentence IDs against the parent checkpoint's `evaluation/test-194/predictions.jsonl`. Inspect the raw `prediction`, `copied_spans`, `edit_status` and `guarded_prediction` before judging whether an unchanged sentence missed a needed edit.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_copy_contrast'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete copy-contrast fine-tuning before testing.'
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split test --limit 0 --batch-size 8 --max-new-tokens 194 --span-copy-scale 1.0
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
