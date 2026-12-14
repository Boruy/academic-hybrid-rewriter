# LexiFAR

[Project overview in Chinese](docs/Project_Overview_ZH.md)

[CS 1675 final presentation and Slidev instructions](docs/final-presentation/README.md)

**LexiFAR** (Lexically Guided Feature Fusion for Academic Rewriting) revises English research sentences. A shared KEEP/EDIT detector passes edit probabilities between stages, and a focus-conditioned decoder generates open-vocabulary replacements. Features from all four stages fuse into the final sentence rewriter. See the [LexiFAR architecture](docs/LexiFAR_Architecture.md).

The default backbone has **2 unidirectional tanh RNN + 2 Transformer + 2 Mamba** sequence blocks. LSTM remains available for earlier checkpoints and recurrent ablations.

This repository contains the datasets and their provenance, the six-layer model, training and full-split evaluation code, and the supporting configuration and checks. Checkpoints, prediction files and generated reports stay local in ignored directories. Historical baseline implementations, presentations and report pipelines have been removed.

## Project files

| Path | Purpose |
| --- | --- |
| `data/academic-pairs-v1/` | Ready-to-use training, validation and test splits with a frozen manifest |
| `data/word-formality-v1/` | Single-word replacements and retain cases for earlier checkpoints |
| `data/grammar-edits-v1/` | Training-only synthetic preposition edits and retain examples |
| `data/raw/`, `data/processed/` | Original IteraTeR release, source hashes and real revision splits |
| `data/curation/` | Preserved audit records and frozen arXivEdits references; not an approved training corpus |
| `docs/` | Model, dataset and environment documentation |
| `configs/six_layer_span_edits.json` | v8 settings used to generate the v3 experiment config |
| `src/academic_rewriter/` | Six-layer model, data preparation, training and evaluation |
| `scripts/` | Setup, pinned data download, training launcher and integrity check |
| `tests/` | Model, data-isolation, checkpoint and generation regression checks |

## Installation

Use Python 3.10 or later. Run the blocks yourself in PowerShell. Each block sets the checkout path to `P:\MLProject`. Change that first path if your checkout is elsewhere.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'scripts/setup.ps1'
    if ($LASTEXITCODE -ne 0) { throw 'Installation failed. See the output above.' }
}
```

For an existing offline environment, run the offline setup block. To add SacreBLEU to the recorded metrics, use the optional evaluation installation block. [Offline and optional evaluation commands](docs/Environment_Setup.md)

## Train and test the latest model

[Train v11](docs/LexiFAR_Training.md#train-v11) · [Validate and test v11](docs/LexiFAR_Training.md#test-v11)

The [two-page final report](docs/LexiFAR_Final_Report.html) uses the step 200 checkpoint selected on 93 TETRA validation sentences. On the 460-sentence diagnostic test, the sentence guard reproduced 4 of 809 reference edits and made 442 extra edits. Per-edit review reproduced 2 and made 16 extra edits. Earlier experiments inspected this split.

### Reproducing the report

To check Table 1 without weights, run this PowerShell block from any directory. It uses the published counts. Each proposal is either an exact match or an extra edit. The copy baseline has no proposals, so its precision is undefined.

```powershell
$references = 809
@(
    @{ Method = 'Copy input';      Hits = 0; Extra = 0 }
    @{ Method = 'Sentence guard';  Hits = 4; Extra = 442 }
    @{ Method = 'Per-edit review'; Hits = 2; Extra = 16 }
) | ForEach-Object {
    $proposals = $_.Hits + $_.Extra
    [pscustomobject]@{
        Method = $_.Method
        PrecisionPct = $(if ($proposals) { [math]::Round(100 * $_.Hits / $proposals, 2) })
        RecallPct = [math]::Round(100 * $_.Hits / $references, 2)
        ExactF05Pct = [math]::Round(500 * $_.Hits / (4 * $proposals + $references), 2)
    }
}
```

To generate predictions, follow the [v4 corpus instructions](docs/Dataset_Card.md#public-revision-corpus-v4) and [v11 run instructions](docs/LexiFAR_Training.md). The repository does not distribute the local v10 initialization weights or the selected v11 weights. The count check above cannot reproduce model outputs or ROUGE-L.

Open the [offline results viewer](docs/results/index.html) in a local browser and select the completed run directory. It reads the training and validation logs plus each pair of `evaluation/<group>/metrics.json` and `predictions.jsonl` files. Switch between evaluation groups, search by ID or sentence, and compare the source, human reference and raw prediction with word-level highlighting. The training view plots the 20-step moving average and the fused validation cross-entropy. The viewer skips evaluation files that predate the current completion record or weights.

## Checks

Execution remains user-controlled. The agent provides commands and does not run training, inference, data generators, tests or project scripts without an explicit execution request.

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

## Data and evidence

See the [dataset card](docs/Dataset_Card.md), [paired-data README](data/academic-pairs-v1/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md). The synthetic generator and frozen data bytes are preserved. New study versions must use new paths. The arXivEdits references are not independent human approvals or ready-to-train examples.

The Mamba blocks use a sequential PyTorch reference recurrence. Official-kernel parity and optimized speedups are unverified. The Transformer blocks retain quadratic attention. The real validation/test sets have already been inspected and are diagnostic; lower loss or preserved numbers do not establish useful academic rewriting.

`SHA256SUMS.txt` covers the actual bytes of tracked project files. Environments, caches and user-run artifacts are excluded. Project changes follow the commit-and-push workflow in [AGENTS.md](AGENTS.md).
