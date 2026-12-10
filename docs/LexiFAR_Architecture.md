# LexiFAR architecture

LexiFAR v9 trains a word-level KEEP/EDIT detector, a focus-conditioned replacement decoder and a sentence-level rewriter on a shared six-block backbone.

| Prediction | Model | Role |
| --- | --- | --- |
| P1 | After the first tanh RNN | Predicts a binary edit probability and sends E1 to the second RNN. |
| P2 | After the second tanh RNN | Updates the edit probability and sends E2 to the first Transformer. |
| P3 | After the two Transformers | Sends E3 to Mamba and predicts an auxiliary reference-sentence target. |
| P4 | After the two Mamba blocks | Fuses features from all four stages and predicts the edit program for the final rewrite. |

## Architecture and loss

```mermaid
flowchart LR
    Source["Source sentence"] --> RNN["Two tanh RNN blocks"]
    RNN --> Transformer["Two Transformer blocks"]
    Transformer --> Mamba["Two Mamba blocks"]
    RNN --> Detector["Shared KEEP/EDIT detector"]
    Transformer --> Detector
    Detector --> Focus["Word position selected for replacement"]
    Focus --> Decoder["Focus-conditioned BPE decoder"]
    RNN --> Fusion["P4 feature fusion"]
    Transformer --> Fusion
    Mamba --> Fusion
    Fusion --> Program["Whole-word edit program"]
```

The shared detector concatenates the projected final subword of the source span with the projected sentence-end representation. Layer normalization and a linear layer produce two logits. Source spans are aligned by character offsets in the BPE tokenizer. The probability of EDIT is scattered over the span, and a three-token dilation-minus-erosion operation emphasizes its boundary. The resulting weight scales a learned residual before the next stage. P4 subtracts the unexpanded P3 edit probability from each source position's copy attention logit.

The replacement decoder adds a learned focus vector to the aligned source subwords and primes the four-block causal decoder with BOS after the full source prefix. It reuses the RNN and Transformer blocks, the auxiliary text projection, and the tied token embedding. The decoder predicts one byte-level BPE token at a time through EOS. It uses the full text vocabulary and a finite token budget. A replacement can contain several words. In shallow inference, P3 selects the edited positions and the decoder generates their replacements. In final inference, P4 uses the differentiable edit-position feedback and generates its own program.

Each optimizer update uses a sentence batch and a sampled batch of single-source-word replacement examples derived from v4 sentence pairs. The detector learns KEEP for unchanged source positions and EDIT for replaced or deleted positions. One-source-word changes aligned to nonempty replacement text supply the replacement objective. The replacement cross-entropy uses teacher forcing over the payload and EOS. Insertions and multi-source-word operations are supervised through the sentence edit program.

The default objective sums 0.5 times P3 reference-sentence CE, 0.5 times P4 edit-program CE, 0.25 times edit-detector BCE averaged over P1–P3, and 0.25 times replacement CE. P4 gives replacement and insertion payload tokens twice the weight of control and boundary tokens during training. Checkpoint selection uses unweighted P4 cross-entropy on the TETRA validation split. [Training commands](LexiFAR_Training.md#train-with-open-vocabulary-word-guidance)

## Whole-word final edits

With `span_edits` enabled, P3 keeps the auxiliary sentence target and P4 predicts an ordered program of half-open source ranges and their replacement text. The source is divided into whitespace-delimited units, with preceding whitespace and attached punctuation carried with each word. A range with equal boundaries inserts text. A nonempty range with an empty replacement deletes text. An empty program retains the entire source.

The supervised program aligns the source and reference at these unit boundaries. The model reserves IDs for source boundaries after its byte-level text vocabulary. E1–E3 continue to guide the backbone, and the P4 decoder selects the final ranges in source order. The renderer validates the complete program, copies unselected source slices literally, and rejects edit programs that join neighboring words across a slice boundary. Replacement text within a selected range still uses subword generation.

### Source-conditioned boundary selection

Training with `--span-boundary-pointer` anchors each boundary before a source unit to that unit's final subword. The final boundary uses the source EOS representation. P4 reuses the copy head's query and key projections to add a source-dependent score to each boundary logit. Training and cached decoding use the same scores, and each position can only attend to anchors already in its prefix. Existing fused span checkpoints can initialize this mode with their saved weights. [Fine-tuning command](LexiFAR_Training.md#fine-tune-with-source-conditioned-edit-boundaries)

The constrained P4 loss normalizes over the continuation tokens allowed by the current program state. It starts after the forced BOS and retains the training weight on payload tokens. A start boundary must be followed by a valid stop boundary. An insertion must generate text before it can end its record. The decoding budget reserves room for those required tokens, and tokenizer special IDs are excluded from payloads. An unfinished program still triggers source fallback.

## Generate a final rewrite

Run this from an installed checkout after training the current checkpoint. Adjust the first `Set-Location` if your checkout is elsewhere. [Environment setup](Environment_Setup.md) · [Current training command](LexiFAR_Training.md#train-with-open-vocabulary-word-guidance)

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_open_vocabulary_pretrained_finetune'
    $sentence = 'The proposed method gets better results than the baseline.'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf -ErrorAction Stop)) {
        throw 'Complete the current v9 training workflow before rewriting.'
    }
    & $python -m academic_rewriter.rewrite --checkpoint $checkpoint --text $sentence --max-new-tokens 194 --span-copy-scale 1.0
    if ($LASTEXITCODE -ne 0) { throw 'Single-sentence rewriting failed. See the output above.' }
}
```

V9 checkpoints record their open-vocabulary mode, stage layout and optional boundary pointer in `six_layer_config.json`. The single-sentence command returns the source and reports the fallback reason when an edit program fails or changes a protected expression, including explicit negation markers. To run the word detector and replacement decoder directly, add `--depth shallow` and omit `--max-new-tokens` and `--span-copy-scale`.

## Test the fused rewrite

Training selects the checkpoint on the TETRA validation split. The test command evaluates the selected checkpoint on the disjoint TETRA test split. CSV and JSONL align each raw prediction and guarded output with the source and reference. JSONL includes token and edit diagnostics. `metrics.json` reports the result for raw and guarded output, reference edit counts and the copy-input baseline. [Full test command](LexiFAR_Training.md#test-the-selected-checkpoint)

To audit internal word decisions, first place distinct, independently reviewed real cases at `.cache/reviewed_word_pairs.jsonl`. Each row needs `source` and `target`. A positive case replaces a single source word with nonempty text, which can contain multiple words. For retain cases, include `focus` and, for repeated words, `focus_start`. The result provides focused replacement accuracy, unnecessary edit rate and exact sentence accuracy.

```powershell
& {
    Set-Location -LiteralPath 'P:\MLProject' -ErrorAction Stop
    $python = '.\.venv\Scripts\python.exe'
    $checkpoint = 'runs/six_layer_joint_v9_v4_open_vocabulary'
    $wordTest = '.cache/reviewed_word_pairs.jsonl'
    if (-not (Test-Path -LiteralPath "$checkpoint/result.json" -PathType Leaf -ErrorAction Stop)) {
        throw 'Complete the current v9 training workflow before evaluating.'
    }
    if (-not (Test-Path -LiteralPath $wordTest -PathType Leaf -ErrorAction Stop)) {
        throw "Place the independently reviewed word pairs at $wordTest."
    }
    & $python -m academic_rewriter.test --checkpoint $checkpoint --data '.cache/academic-pairs-v4' --split test --batch-size 8 --max-new-tokens 194 --limit 0 --span-copy-scale 1.0 --word-test $wordTest --output "$checkpoint/evaluation/test-194-word-test"
    if ($LASTEXITCODE -ne 0) { throw 'Word evaluation failed. See the output above.' }
}
```

## Evaluation and loss informed by Doolittle

Diao et al. evaluate paragraph-level academic formalization with several measures. Apply the same dimensions to this project's sentence-level task and report them separately. Paragraph scores from the original benchmark are specific to its data and evaluation models. See [Doolittle, Sections 4.1 and 6.2](https://aclanthology.org/2023.emnlp-main.809.pdf).

| Dimension | Doolittle measure | Use for the final rewrite |
| --- | --- | --- |
| Academic formality and edits | CoLA and AESW RoBERTa acceptability classifiers (`ACC-cola`, `ACC-aesw`), plus SARI and GLEU | Prioritize change in formality from input to output. Use AESW as a scientific-writing proxy and CoLA as a grammatical acceptability check. SARI and GLEU complement review when human rewrites are available. |
| Fluency | Perplexity (`PPL`) under GPT-2 Large tuned on formal academic writing | Use the same external language model for source and output. Report lower PPL as better under that model. |
| Meaning preservation | Subword embedding similarity to input (`SIM-input`) and human rewrite (`SIM-gold`) | Report both. A copy can score highly against its input. Review numbers, units, negation, uncertainty and claims separately. |
| Conditional generation quality | BARTScore (`BARTS`) | Record the scoring direction and fixed scorer checkpoint. Treat the score as a supplementary diagnostic. |

The current evaluator provides ROUGE-L, optional BLEU, copy rate and number preservation as diagnostics. The external Doolittle measures above describe a proposed comparison. Pin scorer checkpoints, tokenization and score direction for any experiment using them. Report the original input as a copy baseline.

Use two independent reviewers with system names hidden to assess the final rewrite. Rate academic formality by precision and register, fluency by grammar and coherence, and meaning preservation by comparing output with input. Use a 1–5 scale for each dimension and log changed facts separately. Score input formality and fluency too, include already acceptable inputs, and tag expected edit scope before inspecting outputs. Doolittle used GPT-4 for separate 1–5 judgments on a test subset. Report any such scores separately from independent human judgments. See [Doolittle, Section 6.2 and Appendix E](https://aclanthology.org/2023.emnlp-main.809.pdf).

The joint supervised checkpoint is the baseline for this comparison. Validation cross-entropy measures prediction of reference tokens. External PPL and formality scores measure properties of the generated text.

Doolittle applies **metric-oriented reinforcement learning (MORL)** after preparing a rewriting policy. Its reward combines the AESW positive-class logit, output PPL, SIM-input and BARTScore. PPO updates the policy using this reward on generated rewrites and uses a KL penalty relative to the pre-RL policy. For example, with AESW as the classifier, the published Galactica notebook computes `0.01 * BARTScore(input, output) - PPL(output) / 200 + 0.01 * SIM(input, output) + 0.01 * AESW_logit(output)`. This formula describes the example implementation. See [Doolittle, Section 5 and Appendix B](https://aclanthology.org/2023.emnlp-main.809.pdf) and the [authors' Galactica notebook](https://github.com/shizhediao/Doolittle/blob/main/MORL-Galactica.ipynb).

Use the metrics first to compare the supervised checkpoints. A separate MORL experiment can start from the supervised fused checkpoint, compare against that starting checkpoint, and choose reward scales and checkpoints on validation data. Use the final test split after selection. Report each score and factual-error rate alongside the reward so a fluency or formality gain remains visible alongside any loss of meaning. A fresh confirmatory comparison requires separately versioned, independently reviewed data.
