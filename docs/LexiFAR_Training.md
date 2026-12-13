# LexiFAR training and evaluation

Run the commands in PowerShell from an installed checkout with the prepared v4 corpus. Adjust `P:\MLProject` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Prepare v4](Dataset_Card.md#public-revision-corpus-v4)

## Reproduce the final report

Use the selected checkpoint in `runs/six_layer_joint_v11_v4_edit_context`. Weights stay outside Git. With the original v4 data, run the following from the project root. Each evaluation checks the checkpoint and split hashes and creates a fresh `evaluation/final-SPLIT-*` directory. The report uses the guarded output of step 200 with extended decoding, a 194-token budget, batch size 8 and no retries.

```powershell
& {
    $python = '.\.venv\Scripts\python.exe'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed.' }
    & $python scripts/evaluate_final.py --split validation
    if ($LASTEXITCODE -ne 0) { throw 'Validation failed.' }
}
```

With a separate checkpoint copy and no prepared v4 data, download the pinned [TETRA release](https://github.com/chemicaltree/tetra/tree/054ba8b308b7ed5a3a2aca9619427bc8f8fbd405) instead. The evaluation command reconstructs only the requested split in temporary storage with the supplied tokenizer and verifies its bytes against the frozen v4 fingerprint. It leaves the published corpus intact.

```powershell
& {
    New-Item -ItemType Directory -Path '.cache' -Force | Out-Null
    $zip = '.cache/tetra-054ba8b.zip'
    if (-not (Test-Path -LiteralPath $zip)) {
        Invoke-WebRequest -UseBasicParsing -ErrorAction Stop -OutFile $zip -Uri 'https://codeload.github.com/chemicaltree/tetra/zip/054ba8b308b7ed5a3a2aca9619427bc8f8fbd405'
    }
    & '.\.venv\Scripts\python.exe' scripts/evaluate_final.py --split validation --tetra $zip
    if ($LASTEXITCODE -ne 0) { throw 'Validation failed.' }
}
```

Compare `guarded_rewrite` and `selective_rewrite` in `metrics.json`. Inspect the corresponding CSV columns and the rejected edits in `predictions.jsonl`. Check exact matches, deletion counts, copy rates and the sentences themselves. The existing validation log shows 31 guarded copies, 12 range hits, one exact hit and 77 extra edits. No test score or selective score has been recorded for this checkpoint. After freezing the protocol, use the same evaluation command with `--split test`. The 460 test pairs were inspected in earlier work, so report this as a diagnostic.

### Optional per-edit review

Both `academic_rewriter.rewrite` and `academic_rewriter.test` accept `--selective-edits` for edit-context checkpoints. The evaluator keeps raw, guarded and selective outputs. Single-sentence generation returns the selective sentence in `prediction` when requested. A complete program can contribute valid edits even if another edit triggered a sentence fallback. Invalid or incomplete programs are never partially applied.

Review proceeds in source order. Each candidate must pass the protection and grammar checks in combination with earlier retained edits. Deletion is limited to articles or consecutive duplicates with exceptions for plausible repetition. Other checks reject content replaced solely by function words, unsupported phrase changes, word fragments and newly introduced slashes. A hyphen exchanged for an internal space may pass directly. For other single-word spans with word guidance, a positive P3 edit probability below both adjacent words triggers rejection. The comparison uses the maximum undilated probability within each word. For remaining changes, P3 predicts both continuations given the original source. The `edit_decisions` field in the JSON output records the reason and any measured context gain. The edit must reduce mean token negative log likelihood over the affected text and the next word or sentence end. This comparison uses no reference and adds no parameters. It can favor common words, increase copying and reject valid paraphrases. Evaluate it separately from the reported results.

## Evaluate edit context

The [edit context trial](LexiFAR_Architecture.md#edit-context-experiment) fine-tunes the completed v10 checkpoint in a separate directory. Keep the existing v10 results intact. The following pilot uses 300 updates, learning rate 0.00002 and the same sampling, seed and extended decoding for the comparison. Run these commands manually.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $parent = 'runs/six_layer_joint_v10_v4_rewrite_control'
    $trial = 'runs/six_layer_joint_v11_v4_edit_context_replication'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression checks failed.' }
    & $python scripts/train_six_layer.py --init-checkpoint $parent --edit-context `
        --sampling rewrite-balanced --checkpoint-selection best-range-f05 --output $trial `
        --steps 300 --lr 0.00002 --eval-every 50 --log-every 25 --seed 42
    if ($LASTEXITCODE -ne 0) { throw 'Context training failed.' }
    $common = @('--data', '.cache/academic-pairs-v4', '--split', 'validation', '--batch-size', '8',
                '--max-new-tokens', '194', '--rewrite-level', 'extended', '--no-span-retry')
    & $python -m academic_rewriter.test @common --checkpoint $parent --output "$trial/evaluation/v10-comparison"
    if ($LASTEXITCODE -ne 0) { throw 'Parent comparison failed.' }
    & $python -m academic_rewriter.test @common --checkpoint $trial
    if ($LASTEXITCODE -ne 0) { throw 'Trial evaluation failed.' }
}
```

Compare `v10-comparison` and `validation-194-extended` under the trial's evaluation folder. Check raw and guarded `exact_edits` for matched starts, ranges, exact replacements, and matched, missed and extra deletions. The deletion counts come from re-aligning sentences, so they can differ from raw program counts. Check `fallback_counts`, copy rate and the changed sentences alongside them. The selection score is guarded range F0.5, computed as five times matching ranges divided by four times the proposed edit count plus reference edit count. Ties favor exact edit F0.5 and then lower P4 CE. Step 0 is eligible and uses the new decoder and guards before any training. A win at step 0 gives no evidence of a training gain.

## Train and compare rewrite levels

This v10 pilot starts from the completed v9 localization checkpoint. Use a fresh output directory. The frozen v4 files stay intact. The completed run records 8,196 minimal, 3,494 lexical and 1,510 extended examples under the [level definitions](LexiFAR_Architecture.md#learned-rewrite-levels). The sampler shuffles each pool, takes turns across pools and reshuffles an exhausted pool. At batch size 16, 600 steps expose the model to 3,200 examples per level, including repeats. The fixed final step measures an updated model even if the initial checkpoint has the highest validation F0.5.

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
