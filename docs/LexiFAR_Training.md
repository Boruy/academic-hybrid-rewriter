# LexiFAR v9 training and testing

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Train and compare rewrite levels

This v10 pilot starts from the completed v9 localization checkpoint. Use a fresh output directory. The frozen v4 files stay intact. The training pools contain 8,287 minimal, 3,446 lexical and 1,467 extended examples under the [level definitions](LexiFAR_Architecture.md#learned-rewrite-levels). The sampler shuffles each pool, takes turns across pools and reshuffles an exhausted pool. At batch size 16, 600 steps expose the model to 3,200 examples per level, including repeats. The fixed final step measures an updated model even if the initial checkpoint has the highest validation F0.5. This is a pilot budget, not an optimal step estimate.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_localization'
    $checkpoint = 'runs/six_layer_joint_v10_v4_rewrite_control'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed.' }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --rewrite-control `
        --sampling rewrite-balanced --checkpoint-selection final --steps 600 --lr 0.00003 `
        --eval-every 100 --log-every 50 --seed 42 --output $checkpoint
    if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
}
```

Compare the same 93 validation inputs across the parent and three requested levels. The evaluation folders include the level name. For a single sentence, the same `--rewrite-level` flag is available in `academic_rewriter.rewrite`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_localization'
    $checkpoint = 'runs/six_layer_joint_v10_v4_rewrite_control'
    $options = @('--data', '.cache/academic-pairs-v4', '--split', 'validation',
                 '--max-new-tokens', '194', '--batch-size', '8', '--no-span-retry')
    & $python -m academic_rewriter.test @options --checkpoint $parent --output "$checkpoint/evaluation/validation-parent"
    if ($LASTEXITCODE -ne 0) { throw 'Parent evaluation failed.' }
    foreach ($level in @('minimal', 'lexical', 'extended')) {
        & $python -m academic_rewriter.test @options --checkpoint $checkpoint --rewrite-level $level
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $level." }
    }
}
```

Inspect `rewrite_validation` at step 0 and later steps in `validation_progress.jsonl`. In each evaluation compare raw and guarded copy rates, `guarded_rewrite.alphanumeric_copy_rate`, `output_levels`, precise edit matches, extra edits and fallbacks. The controlled model additionally checks modality, so use raw outputs and step 0 to distinguish guard effects. Review changed sentences for meaning, terminology and fluency. Reject lower overlap obtained by corrupting text. To isolate sampling, repeat the same pilot with `--sampling shuffle-epochs` in a different directory. For a sampling-only control, keep the localized parent, remove `--rewrite-control` and specify a separate output. Keep test data out of level selection.

## Compare retries with greedy decoding

For a completed localization checkpoint, run this comparison before further training. Both modes use the same weights. The retry pass sees only the source and its model features. Validation during training still uses one greedy program per sentence.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_localization'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed.' }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split validation --batch-size 8 --max-new-tokens 194 --span-retry
    if ($LASTEXITCODE -ne 0) { throw 'Validation failed.' }
    & $python -m academic_rewriter.rewrite --checkpoint $checkpoint --span-retry `
        --text 'We may get better results by using more training examples.'
}
```

In `evaluation/validation-194-retry/metrics.json`, compare `greedy_guarded` with `guarded_rewrite`. Check `copy_rate`, `alphanumeric_copy_rate` (ignoring case and non-alphanumeric characters), and `exact_edits`, especially `extra` and `f05`. Inspect the rows with a nonempty `retry_start_rank` in the CSV for fluency and meaning. Changing a word can still introduce errors. The retry batch can be up to three times the original size. Reduce `--batch-size` if needed.

V9 localization checkpoints enable retries for final sentence output by default. Use `--no-span-retry` for the previous greedy behavior. Other span checkpoints can opt in with `--span-retry`. The aggregate-start comparison runs separately.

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

## Train the v9 localization baseline

The [localization trial](LexiFAR_Architecture.md#localizing-the-edit-start) uses the same completed span-conditioned parent, seed 42, learning rate 0.00003 and 2,000 updates as the `span_edit_f05` control. It adds a start scorer and exact opening supervision. The new output directory keeps the control intact. Every 100 updates and at step 0, decode all 93 validation sentences. Rank by guarded exact edit F0.5 and break ties with lower P4 validation CE. Check `selected_step` and `selected_guarded_exact_edits` in `result.json`. A step 0 selection contains no optimizer updates.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v9_v4_span_conditioned'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_localization'
    if (-not (Test-Path -LiteralPath "$parent/result.json" -PathType Leaf)) {
        throw 'The completed span-conditioned initialization checkpoint is required.'
    }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --span-localization `
        --checkpoint-selection best-edit-f05 --lr 0.00003 --eval-every 100 --output $checkpoint --log-every 50
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the output above.' }
}
```

## Test the selected checkpoint

Evaluate all 460 TETRA test sentences. The evaluator writes `predictions.csv`, `predictions.jsonl` and `metrics.json` under `evaluation/test-194-retry/`. To evaluate the earlier control, change only the checkpoint to `runs/six_layer_joint_v9_v4_span_edit_f05` after that run completes. Use a fresh `--output` path if previous results should be kept.

Compare `exact_edits` and `guarded_rewrite.exact_edits` between runs. The nested counts `matched_starts`, `matched_ranges` and `matched` require the same start, both boundaries and the entire edit respectively. They come from realigning rendered text, so a copied span adds no edit. Check `missed`, `extra` and `f05` alongside these counts. A single reference can miss valid alternatives.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_span_localization'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf)) {
        throw 'Complete the selected run before testing.'
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' `
        --split test --limit 0 --batch-size 8 --max-new-tokens 194 --span-copy-scale 1.0 --span-retry
    if ($LASTEXITCODE -ne 0) { throw 'Test evaluation failed. See the output above.' }
}
```
