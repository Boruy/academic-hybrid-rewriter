# LexiFAR v9 training and testing

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Train the latest model

Fine-tune the source-conditioned boundary model from the saved v9 checkpoint. The v4 recipe runs 2,000 updates with seed 42 and selects the weights with the lowest unweighted P4 loss on the TETRA validation split.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_boundary_pointer'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'The completed v9 initialization checkpoint is required.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-boundary-pointer --output $checkpoint --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

## Test the selected checkpoint

Use the completed boundary-pointer checkpoint to evaluate all 460 TETRA test sentences with span-local copying. The evaluator writes `predictions.csv`, `predictions.jsonl` and `metrics.json` under `evaluation/test-194-local-copy/`. Compare the source, reference, raw `prediction` and `guarded_prediction` by sentence ID with the existing files under `evaluation/test-194/`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_boundary_pointer'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete boundary-pointer training before testing.'
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split test --limit 0 --batch-size 8 --max-new-tokens 194 --span-copy-scale 1.0 --span-local-copy
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
