# Academic revision datasets

The [word formality corpus](../data/word-formality-v1/README.md) supervises the word module during the same run as sentence-pair training. Its 76 synthetic examples are training only. Use separate, independently reviewed real word pairs for the optional word test.

All original dataset files, frozen splits, source hashes and curation records are retained. Dataset code is in `academic_rewriter.prepare` and `academic_rewriter.synthetic`. A changed study must use a new versioned path rather than replace frozen data.

Run the PowerShell blocks with the project environment installed. Each block sets the checkout path to `P:\MLProject`. Adjust that first path if your checkout is elsewhere. [Environment setup](Environment_Setup.md)

## Frozen base corpus

`data/academic-pairs-v1` contains:

| Split | Real pairs | Synthetic pairs | Total |
| --- | ---: | ---: | ---: |
| Training | 491 | 12,000 | 12,491 |
| Validation | 98 | 0 | 98 |
| Test | 87 | 0 | 87 |

The 12,000 synthetic pairs use 48 authored semantic frames across 24 technical domains. Source and target share semantic slots and describe hypothetical results. Records include provenance, hashes, protected terms and explicit synthetic/unverified training-only flags.

This is template-generated weak supervision. Shared slots and automatic guards do not establish independent semantic equivalence or academic quality. Variations in quantities and terms are not independent naturally occurring writing examples. The 491 real revisions are mixed-intent supervision rather than uniformly academic-style positives.

The corpus manifest records composition, the exact generator hash and both original and prepared split hashes. Validation and test files are byte-for-byte copies of `data/processed`. See the [corpus README](../data/academic-pairs-v1/README.md).

## Original IteraTeR data

Source: Wanyu Du et al., Understanding Iterative Revision from Human-Written Text (ACL 2022). The pinned `wanyu/IteraTeR_human_sent` release is revision `e22e0371dac444239b944f9293f5b491d62b73f0`. Source bytes and hashes are retained in `data/raw/` and `data/raw/manifest.json`; attribution and the upstream license are retained in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and `data/IteraTeR_LICENSE.txt`.

The downloaded human sentence release has 3,254 train, 400 dev and 364 test records (4,018 total). Processing selects arXiv documents and style, clarity or fluency intents; normalizes Unicode and whitespace; removes identities and duplicates; requires 5-100 words per side and a target/source ratio of 0.5-2.0; and rejects changed numeric multisets.

The retained 676 pairs are split by connected document groups with seed 42. Groups connect revisions of a document and documents sharing an exact normalized source or target. This differs from the upstream sentence splits.

| Split | Pairs | Documents | Clarity | Fluency | Style |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 491 | 76 | 355 | 123 | 13 |
| Validation | 98 | 9 | 69 | 26 | 3 |
| Test | 87 | 10 | 67 | 12 | 8 |

Recorded cross-split document and exact-text overlaps are zero. This does not exclude semantic near duplicates or paper-family overlap. Intent labels and unchanged numbers do not certify academic tone or factual equivalence. The already inspected validation/test sets are diagnostics, not unseen confirmatory evidence.

## Preserved curation records

`data/curation/iterater_audit_100.jsonl` retains the preliminary audit. `data/curation/arxivedits/` retains source references, hashes, the frozen partition, AI triage and a summary. The arXivEdits source revision is `113913d68522c1c8428d8e191d5c9bed633da6ce`.

These records do not add new paper text to the public repository. Original paper text and private reviewer mappings remain in ignored `.cache` locations. Paper-specific licenses still apply. The public records report zero independently human-verified new pairs; upstream intent signals and AI triage are not independent human approvals. The historical report and curation interfaces have been removed, but the frozen references and provenance remain intact.

## Reviewed training expansion

The first expansion uses the **118** screened candidates from the frozen arXivEdits training partition. Preliminary AI triage shortlisted 19 of them for human review. The two local training packets currently have zero recorded human decisions.

Each independent reviewer opens their own packet in `.cache/academic-refinement/review-v2/train/`, `curator_1.html` or `curator_2.html`. Review whether the source needs academic refinement and whether the edit improves the expression while retaining the facts, methods, quantities, qualifiers and scope. Both reviewers must select Academic Style, score meaning preservation and target fluency at least 4/5, mark the source as needing revision and the target as suitable, and report zero major factual errors.

Use **Download my reviews** in each packet. Place the exports `train_curator_1.jsonl` and `train_curator_2.jsonl` in the same local review directory. Partial exports are supported, and a pair enters training when both reviews are complete and pass the criteria.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $reviews = '.cache/academic-refinement/review-v2/train'
    $firstReview = "$reviews/train_curator_1.jsonl"
    $secondReview = "$reviews/train_curator_2.jsonl"
    foreach ($review in @($firstReview, $secondReview)) {
        if (-not (Test-Path -LiteralPath $review -PathType Leaf -ErrorAction Stop)) {
            throw "Place the completed curator export at $review."
        }
    }
    & $python scripts/expand_academic_pairs.py --version 2 --reviews $firstReview $secondReview
    if ($LASTEXITCODE -ne 0) { throw 'v2 dataset build failed. See the output above.' }
}
```

The builder binds reviewed text to the frozen references, checks for duplicate pairs and overlap with protected documents and held-out text, and writes `.cache/academic-pairs-v2` once it has at least one jointly approved pair. It appends approved real pairs to the v1 training bytes and copies the original 98 validation and 87 test pairs byte for byte. The local manifest records review, source and dataset fingerprints and counts. The local experiment config records the study and its dedicated run directory. Choose an unused version number for a later expansion of the review pool.

## Author revision expansion

The v3 experiment adds actual author revisions from the pinned [arXivEdits training alignment file](https://github.com/chaojiang06/arXivEdits/blob/113913d68522c1c8428d8e191d5c9bed633da6ce/data/sentence_alignment/train.json). The cached input is `.cache/arxivedits/train_alignment.json`. Its SHA-256 must match the entry in `data/curation/arxivedits/frozen_partition.json`.

The builder takes one-to-one sentence alignments between successive paper versions, with at least 75% word-order similarity. It checks length, numbers, selected negation and qualifier words, acronyms, equation and citation placeholders, and the two version license records. It includes qualifying punctuation and case changes, excludes duplicate pairs and protected papers or text, and records the source sentence IDs and hashes. New rows are training-only and carry `human_verified: false`. Their quality supervision comes from the authors' revisions and the automated screen.

A read-only inventory of the pinned input counted 9,786 screened revisions from 434 papers, including 8,331 word changes and 1,455 punctuation or case changes. The v1 real pairs bring the count to 10,277 before v8 encoding checks. The completed local v3 manifest records 10,264 real and 12,000 synthetic training pairs. The block below downloads the pinned alignment when the file is absent, verifies its SHA-256 and builds the dataset if needed. It prints the counts from the local manifest.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $cache = '.cache/arxivedits'
    $alignment = "$cache/train_alignment.json"
    $alignmentUrl = 'https://raw.githubusercontent.com/chaojiang06/arXivEdits/113913d68522c1c8428d8e191d5c9bed633da6ce/data/sentence_alignment/train.json'
    $expectedHash = '6ee44429681edb7eab39a90d9272aa28e79473458d8d5b94cb99394c173ad184'
    $data = '.cache/academic-pairs-v3'

    if (-not (Test-Path -LiteralPath $alignment -PathType Leaf -ErrorAction Stop)) {
        New-Item -Path $cache -ItemType Directory -Force -ErrorAction Stop | Out-Null
        $download = "$alignment.download"
        Invoke-WebRequest -Uri $alignmentUrl -UseBasicParsing -OutFile $download -TimeoutSec 180 -ErrorAction Stop
        if ((Get-FileHash -LiteralPath $download -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expectedHash) {
            throw 'The downloaded arXivEdits training alignment has an unexpected SHA-256.'
        }
        Move-Item -LiteralPath $download -Destination $alignment -ErrorAction Stop
    }
    if ((Get-FileHash -LiteralPath $alignment -Algorithm SHA256 -ErrorAction Stop).Hash -ne $expectedHash) {
        throw 'The cached arXivEdits training alignment has an unexpected SHA-256.'
    }
    if (-not (Test-Path -LiteralPath "$data/experiment.json" -PathType Leaf -ErrorAction Stop)) {
        & $python scripts/expand_academic_pairs.py --version 3 --author-revisions $alignment
        if ($LASTEXITCODE -ne 0) { throw 'v3 dataset build failed. See the output above.' }
    }
    $manifest = Get-Content -LiteralPath "$data/manifest.json" -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
    $manifest.counts | Format-List
}
```

The builder fits the v8 byte-level BPE tokenizer on the frozen v1 sentence training corpus and its word and grammar supplements. It checks that the frozen pairs fit the 192-token limit and edit encoding, then removes new pairs that fail those checks. The study requires at least **10,000 real training pairs** including the original 491. Its validation and test files are byte-for-byte copies of v1. The builder publishes `.cache/academic-pairs-v3` with the checked tokenizer and records its fingerprints in the manifest. Training verifies and uses those files.

## Public revision corpus v4

The current training recipe uses `.cache/academic-pairs-v4`. The builder publishes the tokenizer, splits, lexical examples and manifest together. The existing v1–v3 split files remain available for their published experiments.

| Source | Role in v4 | Input |
| --- | --- | --- |
| AESW 2016 | Professional sentence edits and keep cases for training. Eligible one-word replacements and keep cases also supervise P1–P3. | Official v1.2 training XML, extracted or gzip-compressed. Obtain it through the [shared task organizers](https://www.aclweb.org/portal/node/2429). |
| CASIMIR | Author-edit training. All upstream edit labels for an included sentence must be `Language` or `Improve-grammar-Typo`. | The builder streams the pinned official training JSONL. Supply `--casimir` for an official local copy or a prefix of that file. [Dataset release](https://huggingface.co/datasets/taln-ls2n/CASIMIR/tree/e6134f9fabce709425e3c43d7b677a2f5a7d81e4) |
| TETRA | Professional edits from abstracts and introductions supply validation and test, separated by paper. | Download the pinned CC BY 4.0 ZIP below. [Dataset release](https://github.com/chemicaltree/tetra/tree/054ba8b308b7ed5a3a2aca9619427bc8f8fbd405) |

For TETRA, v4 keeps conservative one-to-one sentence alignments and skips malformed XML files, recording their names. Eligible paper IDs are ordered by SHA-256. The first 20% of papers, rounded to the nearest whole paper, go to validation, and the rest go to test. All edits from the same paper enter the same split. The builder retains one reference per normalized source sentence and excludes validation rows whose normalized source or target occurs anywhere in the test split.

The builder checks word overlap, numbers, protected comparisons, identifiers, negation, selected modality terms and placeholders. It excludes normalized source and target text from the new and legacy held-out splits when selecting training rows. Cross-corpus document identity is limited by the upstream metadata. CASIMIR labels remain automatic, and the manifest records observed sentence and TETRA paper counts after filtering and encoding.

The verified build contains 13,200 training pairs (7,200 AESW and 6,000 CASIMIR), 93 validation pairs from 13 TETRA papers, and 460 test pairs from 51 TETRA papers. The AESW training split also supplies 1,786 word-level examples. One malformed TETRA XML file was skipped and recorded in the manifest.

The commands below assume the official AESW training XML is already available locally. Keep raw article text and generated outputs under ignored `.cache` and follow the terms of each release. CASIMIR's full training file is about 11.5 GB. The default build reads a bounded prefix, records the bytes read and takes up to 6,000 edited sentence pairs per training source, plus up to 1,200 AESW keep cases. The retained counts depend on screening and the 192-token budget.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $inputRoot = '.cache/public-revisions-v4'
    $aesw = "$inputRoot/AESW/train.xml"
    $tetra = "$inputRoot/tetra-054ba8b.zip"
    $casimir = "$inputRoot/casimir-train-prefix.jsonl"
    if (-not (Test-Path -LiteralPath $aesw -PathType Leaf)) {
        throw 'Place the official AESW training XML at the path above.'
    }
    if (-not (Test-Path -LiteralPath $tetra -PathType Leaf)) {
        $url = 'https://codeload.github.com/chemicaltree/tetra/zip/054ba8b308b7ed5a3a2aca9619427bc8f8fbd405'
        Invoke-WebRequest -Uri $url -UseBasicParsing -OutFile "$tetra.download" -TimeoutSec 90 -ErrorAction Stop
        Move-Item -LiteralPath "$tetra.download" -Destination $tetra -ErrorAction Stop
    }
    $casimirArgs = @()
    if (Test-Path -LiteralPath $casimir -PathType Leaf) {
        $casimirArgs = @('--casimir', $casimir)
    }
    & $python scripts/build_public_revision_corpus.py --aesw $aesw --tetra $tetra @casimirArgs
    if ($LASTEXITCODE -ne 0) { throw 'v4 corpus build failed. See the output above.' }
}
```

The v4 checkpoint uses a byte-level BPE tokenizer fitted on training data. Its test report gives metrics for the held-out TETRA sentence subset. The results describe these sentence-level edits from abstracts and introductions. [Current training and testing](LexiFAR_Training.md)

## Loading and tokenization

Sentence training, validation and test records use `id`, `source` and `target`. The joint six-layer tokenizer is fitted to sentence and word training text only. Source and target receive BOS/EOS tokens, dynamic right padding uses attention masks, and target padding is ignored by cross-entropy. The versioned launcher verifies data hashes and rejects source/target truncation.

Use the included prepared files for normal training. Pinned raw downloading and data preparation are retained for provenance and creation of separately versioned studies; neither needs to run before using the existing corpus.
