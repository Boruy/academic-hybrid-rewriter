# LexiFAR v9 training and testing

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Train the latest model

Fine-tune the span-conditioned P4 model from the completed boundary-pointer checkpoint. The v4 recipe runs 2,000 updates with seed 42. Training learns the new payload projection and adds an edit-action loss derived from the reference edit programs.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_boundary_pointer'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_conditioned'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'The completed boundary-pointer initialization checkpoint is required.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-conditioned-payload --output $checkpoint --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

## Test the selected checkpoint

Use the newly fine-tuned checkpoint to evaluate all 460 TETRA test sentences. It applies span conditioning and local copying during generation. The evaluator writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to the new checkpoint's `evaluation/test-194/` directory. Compare `prediction` and `guarded_prediction` by sentence ID with the parent checkpoint's `evaluation/test-194-local-copy/predictions.jsonl`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_conditioned'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete span-conditioned fine-tuning before testing.'
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split test --limit 0 --batch-size 8 --max-new-tokens 194 --span-copy-scale 1.0
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
