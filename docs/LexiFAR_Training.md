# LexiFAR v9 training and testing

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Check the existing weights first

The December 11 copy-contrast run selected step 0. Its weights match the span-conditioned parent. Compare both opening rules with identical weights and guards. The following commands keep the original evaluation files intact.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed.' }
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_copy_contrast'
    $options = @('--checkpoint', $checkpoint, '--data', '.cache/academic-pairs-v4',
                 '--split', 'test', '--limit', '0', '--batch-size', '8', '--max-new-tokens', '194')
    & $python -m academic_rewriter.test @options --output "$checkpoint/evaluation/test-194-best-start"
    if ($LASTEXITCODE -ne 0) { throw 'Best-start evaluation failed.' }
    & $python -m academic_rewriter.test @options --span-aggregate-start
    if ($LASTEXITCODE -ne 0) { throw 'Aggregate-start evaluation failed.' }
}
```

Compare `test-194-best-start` and `test-194-aggregate-start` by ID. The latter reproduces the old opening rule with current guards. Keep these inspected test results diagnostic. Use validation for checkpoint selection.

## Train the latest model

Start from the completed span-conditioned checkpoint. This v4 trial uses seed 42, a lower learning rate of 0.00003 and 2,000 updates. Every 100 updates and at step 0, decode the 93 validation sentences and rank by guarded exact edit F0.5. Lower P4 validation CE breaks ties. Check `selected_step` and `selected_guarded_exact_edits` in `result.json`. If step 0 wins, the selected weights contain no updates from this run.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_conditioned'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_edit_f05'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'The completed span-conditioned initialization checkpoint is required.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-copy-contrast `
        --checkpoint-selection best-edit-f05 --lr 0.00003 --eval-every 100 --output $checkpoint --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

## Test the selected checkpoint

Evaluate all 460 TETRA test sentences. The evaluator writes `predictions.csv`, `predictions.jsonl` and `metrics.json` to the new checkpoint's `evaluation/test-194/` directory. Compare `exact_edits` and `guarded_rewrite.exact_edits` against the fixed-weight best-start run. Check `matched`, `missed`, `extra` and `f05`, then inspect changes by ID. A single reference can miss valid alternatives.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_edit_f05'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete copy-contrast fine-tuning before testing.'
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split test --limit 0 --batch-size 8 --max-new-tokens 194 --span-copy-scale 1.0
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
