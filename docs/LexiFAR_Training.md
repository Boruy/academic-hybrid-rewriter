# LexiFAR model and training

See the [LexiFAR architecture](LexiFAR_Architecture.md) for the four stages, word feedback and final fusion.

The default backbone contains exactly **six sequence layers**.

| Layer | Module | Function |
| --- | --- | --- |
| 1 | Unidirectional tanh RNN | Local sequential features and recurrent memory |
| 2 | Unidirectional tanh RNN | Further recurrent composition |
| 3 | Transformer block | Causal multi-head self-attention and feed-forward network |
| 4 | Transformer block | Further contextual interaction |
| 5 | Mamba block | Selective state-space sequence mixing |
| 6 | Mamba block | Final selective sequence mixing |

Each block has normalization and a residual path. Token, position and source/target segment embeddings precede the blocks. The joint model has prediction projections after blocks 1, 2, 4 and 6. A shared word edit head supplies boundary weights and probability-weighted replacement vectors for the three transitions. For the final prediction, the four projected features are concatenated at the same token position and projected back to the hidden width. The result uses a vocabulary projection tied to the token embeddings. There is no pretrained encoder or decoder.

## Conditional generation

Sentence training uses `[BOS] source [EOS] [BOS] target [EOS]`. P3 predicts the full reference and P4 predicts the edit program. Only target positions contribute to each shifted loss. The word loss comes from a separate batch of contextual word labels in the same optimizer step. Source-only word guidance is fused before the second recurrent block and before blocks 3 and 5. Attention is causal, and the recurrent blocks are unidirectional. Right padding is masked from the loss and recurrent state updates.

With `source_copy` enabled, the fused prediction learns a per-token gate between the vocabulary distribution and attention over preceding or current source tokens. The copy distribution sums mass at repeated token IDs and excludes sentence markers, padding and target tokens. P4 minimizes the negative log probability of the reference token under the mixture.

`contextual_edits` adds a generic edit decision to the shared word head so it can score spans throughout the source. Training aligns each real source and reference at word and punctuation boundaries. Replaced or deleted spans supervise `EDIT` and matched spans supervise `KEEP`. These automatic labels use the frozen real training pairs. The guides use the source at training and inference. P4 subtracts the unexpanded E3 edit weight from each source position's copy attention logit. This keeps the copy bias local to the predicted word positions.

Generation consumes the source prefix and greedily predicts target tokens. The cache stores the recurrent and Mamba states, past normalized states for Transformer attention and source positions for the copy head. The returned sequence begins with an initial BOS marker that is excluded from generated-token counts.

The Mamba module is the plain-PyTorch Mamba-1 reference recurrence, not an optimized official CUDA kernel. No speed or numerical-parity claim is made. Transformer attention remains quadratic.

## Data and tokenizer

The frozen v1 corpus supplies the original 12,000 synthetic and 491 real training pairs. The active v3 study appends author revisions. Both use the same 98 validation and 87 test pairs from `data/processed`.

Synthetic examples use 48 authored semantic frames across 24 technical domains, with shared facts, hypothetical quantities and protected terms. Records retain generator IDs, slots, hashes and the flags `synthetic=true`, `human_verified=false`, `split=train`. Automated quantity, negation, scope and uncertainty guards do not establish independent semantic validity. Synthetic examples never enter validation or test.

The byte-level BPE tokenizer is fitted to sentence and word training text with a full byte alphabet and a 4,096-token vocabulary limit. The default model starts from random weights. `--tiny` uses smaller model dimensions for pipeline checks. Tiny plain sentence models use a word-level tokenizer and span-edit models use byte-level BPE. Cross-entropy is comparable only when the tokenizer, target representation and evaluation protocol match.

Fresh training initializes the token, absolute-position and source/target segment embeddings at a standard deviation of 0.02 before adding them together. The padding token starts at zero. A fresh run records `fresh_input_embedding_std` in `result.json`. Loading a checkpoint or continuing training restores all three learned tables from its saved weights.

The [dataset card](Dataset_Card.md) documents real-data provenance and preserved curation references. The frozen arXivEdits partition and source hashes are retained; those references are not active training data or independently approved examples.

## Whole-word span editing

The v8 final head predicts ordered edit records. Each record selects a complete word range and supplies replacement text, a deletion or an insertion. Unselected text, including whitespace and punctuation, is copied verbatim. The renderer checks the edit ranges and records `edit_error` when the program fails. The JSONL export includes applied edits and their source character offsets.

The single-sentence command returns the source when an edit changes a protected quantity, cardinal number word, recognized numeric comparison or technical identifier. Batch evaluation exports raw predictions with `edit_status` and `fact_error`. See the [single-sentence command](LexiFAR_Architecture.md#generate-a-final-rewrite).

## Train on the author revision expansion

Train v8 with the default two tanh RNN blocks from random weights with `.cache/academic-pairs-v3`. Each sentence batch draws eight real pairs, six original synthetic pairs and two grammar pairs. The launcher verifies the corpus and loads the saved v1-trained byte-level BPE tokenizer. The command explicitly selects `--recurrent-block rnn` so previously prepared experiment configs also use the new front end. It writes to a separate RNN run directory; existing corpora, tokenizers and LSTM checkpoints are preserved. Training and evaluation of the new default are pending manual execution.

The current recipe gives P4 insertion and replacement tokens twice the weight of its edit boundaries and control tokens. Checkpoint selection uses unweighted P4 validation cross-entropy. The run uses seed 42 and up to 2,000 updates, checks validation every 250 updates and stops after four consecutive checks without improvement. The selected checkpoint and validation exports go under `runs/six_layer_joint_v8_academic_pairs_v3_rnn_payload_2_best`.

Run the PowerShell blocks from an installed checkout. Adjust the first `Set-Location` if your checkout is elsewhere. The training block builds v3 if needed and the pinned alignment is cached. [Environment setup](Environment_Setup.md) ? [Complete alignment download and v3 build commands](Dataset_Card.md#author-revision-expansion)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $alignment = '.cache/arxivedits/train_alignment.json'
    $data = '.cache/academic-pairs-v3'
    $config = "$data/experiment.json"
    $run = 'runs/six_layer_joint_v8_academic_pairs_v3_rnn_payload_2_best'
    & $python -m unittest discover -s tests -p 'test_academic_pair_expansion.py' -v
    if ($LASTEXITCODE -ne 0) { throw 'Expansion regression test failed. See the output above.' }
    & $python -m unittest discover -s tests -p 'test_span_edits.py' -v
    if ($LASTEXITCODE -ne 0) { throw 'Span editing regression test failed. See the output above.' }
    if (-not (Test-Path -LiteralPath $config -PathType Leaf -ErrorAction Stop)) {
        if (-not (Test-Path -LiteralPath $alignment -PathType Leaf -ErrorAction Stop)) {
            throw "Download the training alignment to $alignment using docs/Dataset_Card.md."
        }
        & $python scripts/expand_academic_pairs.py --version 3 --author-revisions $alignment
        if ($LASTEXITCODE -ne 0) { throw 'v3 dataset build failed. See the output above.' }
    }
    & $python scripts/train_six_layer.py --config $config --output $run --recurrent-block rnn --steps 2000 --seed 42 --span-payload-weight 2.0 --checkpoint-selection best-validation --early-stopping-patience 4
    if ($LASTEXITCODE -ne 0) { throw 'v3 training failed. See the output above.' }
    & $python -m academic_rewriter.test --checkpoint $run --data $data --split validation --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale 1.0 --output "$run/evaluation/validation-194"
    if ($LASTEXITCODE -ne 0) { throw 'v3 validation failed. See the output above.' }
}
```

The completed run records `selected_step` in `result.json` and saves the selected model in `weights.pt`. Check needed edits, malformed replacements and protected-expression changes alongside the copy baseline in `evaluation/validation-194`.

## Train with self-conditioned word guidance

Use `--word-guidance self-conditioned` to project the full masked word-class distribution between stages. `candidates` remains the default for new joint runs. Start from random weights to switch modes. A continuation uses the word guidance saved in its checkpoint. Training results and validation metrics record the mode as `word_guidance`.

The following commands assume the prepared v3 corpus is available. They train both feedback modes with the same seed, data, backbone and fixed update budget, then evaluate all 98 validation sentences. Each mode writes to a separate checkpoint directory. [Build the v3 corpus](Dataset_Card.md#author-revision-expansion)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $data = '.cache/academic-pairs-v3'
    $config = "$data/experiment.json"
    if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
        throw 'Build the v3 dataset using docs/Dataset_Card.md first.'
    }
    & $python -m unittest discover -s tests -p 'test_joint_rewriter.py' -v
    if ($LASTEXITCODE -ne 0) { throw 'Joint rewriter regression checks failed.' }
    foreach ($mode in @('candidates', 'self-conditioned')) {
        $run = "runs/six_layer_joint_v8_v3_word_guidance/$mode"
        & $python scripts/train_six_layer.py --config $config --output $run --recurrent-block rnn --middle-block transformer --word-guidance $mode --steps 2000 --seed 42 --span-payload-weight 2.0 --checkpoint-selection best-validation --early-stopping-patience 0
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $mode." }
        & $python -m academic_rewriter.test --checkpoint $run --data $data --split validation --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale 1.0
        if ($LASTEXITCODE -ne 0) { throw "Validation failed for $mode." }
    }
}
```

## Compare LSTM and tanh RNN front ends

New runs default to a unidirectional tanh RNN at each of the first two positions. Use `--recurrent-block lstm` for the LSTM comparison. Use `--middle-block ffn` to run the third and fourth blocks with their tokenwise feed-forward sublayers alone. P1–P4 read layers 1, 2, 4 and 6 in every run. All runs use the same word feedback, source copy head and whole-word edit decoder. Checkpoints save both block choices and use them for evaluation and continuation. Earlier checkpoint configs without a recurrent block field load with LSTM and Transformer blocks. Continuing an LSTM checkpoint keeps its LSTM blocks; start a fresh run to use RNN. The historical `configs/six_layer_grammar_edits.json` remains a continuation recipe for its saved LSTM parent.

The block below uses the prepared v3 corpus and tokenizer. Run the v3 build procedure if the experiment config is missing. It trains each layout from scratch for 2,000 updates with seed 42, uses the same P4 weights and selects the lowest P4 validation loss. Use `$middleBlocks = @('transformer')` for the two-run recurrent comparison. Include `ffn` to measure the contribution of middle self-attention for each recurrent choice. [Build the v3 corpus](Dataset_Card.md#author-revision-expansion)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $data = '.cache/academic-pairs-v3'
    $config = "$data/experiment.json"
    $study = 'runs/six_layer_joint_v8_v3_recurrent_ablation'
    $recurrentBlocks = @('lstm', 'rnn')
    $middleBlocks = @('transformer', 'ffn')
    if (-not (Test-Path -LiteralPath $config -PathType Leaf -ErrorAction Stop)) {
        throw 'Build v3 using the author revision expansion commands in docs/Dataset_Card.md.'
    }
    foreach ($middle in $middleBlocks) {
        foreach ($recurrent in $recurrentBlocks) {
            $run = "$study/$recurrent-$middle"
            & $python scripts/train_six_layer.py --config $config --output $run --recurrent-block $recurrent --middle-block $middle --steps 2000 --seed 42 --span-payload-weight 2.0 --checkpoint-selection best-validation --early-stopping-patience 0
            if ($LASTEXITCODE -ne 0) { throw "Training failed for $recurrent-$middle." }
            & $python -m academic_rewriter.test --checkpoint $run --data $data --split validation --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale 1.0
            if ($LASTEXITCODE -ne 0) { throw "Validation failed for $recurrent-$middle." }
        }
    }
}
```

Compare the Transformer runs for the effect of changing the recurrent block. For each recurrent choice, subtract the FFN run's validation ROUGE-L from the corresponding Transformer run's ROUGE-L to measure the attention gain on that diagnostic. Also compare P4 cross-entropy, edit accuracy and protected-expression changes. `result.json` records the actual layer layout and parameter counts. These layouts have different parameter counts at the same width.

In `evaluation/validation-194/metrics.json`, `source_edit_positions` counts source word or punctuation spans changed in both outputs (`matched`), only in the reference (`missed`), or only in the prediction (`extra`). It also reports micro precision and recall. Use the aligned predictions to judge whether each replacement is correct. Pure insertions contribute to the insertion count in `edit_operation_counts`. Use the independent word evaluation for P2 replacement accuracy when reviewed word pairs are available. [Word evaluation](LexiFAR_Architecture.md#test-the-fused-rewrite)

## Evaluate the entire split

Run this after selecting the current checkpoint on validation. It evaluates all 87 frozen test sentences and writes `predictions.csv`, `predictions.jsonl` and `metrics.json` under `evaluation/test-194`.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $data = '.cache/academic-pairs-v3'
    $run = 'runs/six_layer_joint_v8_academic_pairs_v3_rnn_payload_2_best'
    if (-not (Test-Path -LiteralPath "$run/result.json" -PathType Leaf -ErrorAction Stop)) {
        throw "Complete the v3 training run at $run before evaluating the test split."
    }
    & $python -m academic_rewriter.test --checkpoint $run --data $data --split test --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale 1.0 --output "$run/evaluation/test-194"
    if ($LASTEXITCODE -ne 0) { throw 'v3 test evaluation failed. See the output above.' }
}
```

### Export validation predictions from the selected checkpoint

Use this block to export the full validation split from a trained checkpoint.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $data = '.cache/academic-pairs-v3'
    $run = 'runs/six_layer_joint_v8_academic_pairs_v3_rnn_payload_2_best'
    if (-not (Test-Path -LiteralPath "$run/result.json" -PathType Leaf -ErrorAction Stop)) {
        throw "Complete the v3 training run at $run before evaluating the validation split."
    }
    & $python -m academic_rewriter.test --checkpoint $run --data $data --split validation --batch-size 8 --max-new-tokens 194 --limit 0 --output "$run/evaluation/validation-194"
    if ($LASTEXITCODE -ne 0) { throw 'v3 validation failed. See the output above.' }
}
```

### Compare source-copy settings on the selected checkpoint

Run validation with copy scales 1.0 and 0.5 on the same checkpoint. Each scale writes to a separate output directory.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $data = '.cache/academic-pairs-v3'
    $run = 'runs/six_layer_joint_v8_academic_pairs_v3_rnn_payload_2_best'
    if (-not (Test-Path -LiteralPath "$run/result.json" -PathType Leaf -ErrorAction Stop)) {
        throw "Complete the v3 training run at $run before comparing copy settings."
    }
    foreach ($scale in @('1.0', '0.5')) {
        $evaluation = "$run/evaluation/validation-194-copy-scale-$scale"
        & $python -m academic_rewriter.test --checkpoint $run --data $data --split validation --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale $scale --output $evaluation
        if ($LASTEXITCODE -ne 0) { throw "v3 validation failed at copy scale $scale. See the output above." }
        $metrics = Get-Content -LiteralPath "$evaluation/metrics.json" -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
        [pscustomobject]@{
            CopyScale = $metrics.span_copy_scale
            CopyRate = $metrics.copy_rate
            Retained = [int]$metrics.edit_status_counts.retain
            UnchangedEdit = [int]$metrics.edit_status_counts.noop_edit
            DeletionOnly = $metrics.deletion_only_count
            Insertions = $metrics.edit_operation_counts.insert
            RougeL = $metrics.whitespace_rouge_l_f1
        }
    }
}
```

`edit_status` distinguishes a deliberate retain, an edit that renders the same text, an invalid program and a changed sentence. Compare the same validation IDs for correct replacements, missed edits and `fact_error` alongside these counts. The decoding scale redistributes pointer probability to the vocabulary distribution. The reported cross-entropy still uses the trained model distribution.

## Data reproduction and checks

The generator command creates a separate local study at `.cache/academic-pairs-synthetic-v2` using the frozen IteraTeR splits as input. It uses a new path to preserve the published v1 data.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $study = '.cache/academic-pairs-synthetic-v2'
    if (Test-Path -LiteralPath $study -ErrorAction Stop) {
        throw "Use a new versioned study path. $study already exists."
    }
    & $python -m academic_rewriter.synthetic --original 'data/processed' --output $study --count 12000 --seed 42
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic dataset generation failed. See the output above.' }
}
```

For a changed corpus, use a new configuration and output directory that point to its new manifest.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed. See the output above.' }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'scripts/verify_integrity.ps1'
    if ($LASTEXITCODE -ne 0) { throw 'Repository integrity check failed. See the output above.' }
}
```

Tests cover causal isolation, source copy probabilities, edit alignment and gradients, cached/full-logit agreement, padding, balanced sampling, target-only loss, checkpoint reload and continuation, full prediction exports and synthetic-data isolation. Run the tests and study commands manually.
