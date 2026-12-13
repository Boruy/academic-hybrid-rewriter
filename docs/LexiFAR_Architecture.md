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
    Fusion --> Starts["Local edit start scores"]
    Starts --> Program
    Fusion --> Program["Whole-word edit program"]
```

The shared detector concatenates the projected final subword of the source span with the projected sentence-end representation. Layer normalization and a linear layer produce two logits. Source spans are aligned by character offsets in the BPE tokenizer. The probability of EDIT is scattered over the span, and a three-token dilation-minus-erosion operation emphasizes its boundary. The resulting weight scales a learned residual before the next stage. P4 subtracts the unexpanded P3 edit probability from each source position's copy attention logit.

The replacement decoder adds a learned focus vector to the aligned source subwords and primes the four-block causal decoder with BOS after the full source prefix. It reuses the RNN and Transformer blocks, the auxiliary text projection, and the tied token embedding. The decoder predicts one byte-level BPE token at a time through EOS. It uses the full text vocabulary and a finite token budget. A replacement can contain several words. In shallow inference, P3 selects the edited positions and the decoder generates their replacements. In final inference, P4 uses the differentiable edit-position feedback and generates its own program.

Each optimizer update uses a sentence batch and a sampled batch of single-source-word replacement examples derived from v4 sentence pairs. The detector learns KEEP for unchanged source positions and EDIT for replaced or deleted positions. One-source-word changes aligned to nonempty replacement text supply the replacement objective. The replacement cross-entropy uses teacher forcing over the payload and EOS. Insertions and multi-source-word operations are supervised through the sentence edit program.

The default objective sums 0.5 times P3 reference-sentence CE, 0.5 times P4 edit-program CE, 0.25 times edit-detector BCE averaged over P1–P3, and 0.25 times replacement CE. P4 gives replacement and insertion payload tokens twice the weight of control and boundary tokens during training. The v9 localization recipe selects checkpoints using guarded validation edits. [Training command](LexiFAR_Training.md#train-the-v9-localization-baseline)

## Whole-word final edits

With `span_edits` enabled, P3 keeps the auxiliary sentence target and P4 predicts an ordered program of half-open source ranges and their replacement text. The source is divided into whitespace-delimited units, with preceding whitespace and attached punctuation carried with each word. A range with equal boundaries inserts text. A nonempty range with an empty replacement deletes text. An empty program retains the entire source.

The supervised program aligns the source and reference at these unit boundaries. The model reserves IDs for source boundaries after its byte-level text vocabulary. E1–E3 continue to guide the backbone, and the P4 decoder selects the final ranges in source order. The renderer validates the complete program, copies unselected source slices literally, and rejects edit programs that join neighboring words across a slice boundary. Replacement text within a selected range still uses subword generation.

### Source-conditioned boundary selection

The boundary pointer anchors each boundary before a source unit to that unit's final subword. The final boundary uses the source EOS representation. P4 reuses the copy head's query and key projections to add a source-dependent score to each boundary logit. Training and cached decoding use the same scores, and each position can only attend to anchors already in its prefix.

The constrained P4 loss normalizes over the continuation tokens allowed by the current program state. It starts after the forced BOS and retains the training weight on payload tokens. A start boundary must be followed by a valid stop boundary. An insertion must generate text before it can end its record. The decoding budget reserves room for those required tokens, and tokenizer special IDs are excluded from payloads. An unfinished program still triggers source fallback.

### Span-conditioned payload and edit actions

After P4 selects a stop boundary, it reads the mean of the selected source subword keys and the keys immediately before and after the range. A learned projection adds this context to the features used by the text vocabulary. An insertion uses the neighboring keys at its zero-width range. Boundary prediction keeps using the fused source-conditioned features. Local copying applies during both training and cached generation, and any copy probability outside the range goes to text generation.

The reference edit program supplies an auxiliary action target. The loss sums probability over tokens that implement the reference decision, such as opening a range, choosing an insertion stop, emitting text or ending the program. Ending a nonempty range before emitting any payload represents a deletion. The action loss has weight 0.25 inside the training P4 objective. The original span-conditioned run initialized the new context projection to zero when adapting the boundary-pointer checkpoint.

### Copy contrast and opening decision

The reference program identifies each nonempty source range that needs a change. Copy-contrast training penalizes the first token that would diverge from the reference to reproduce the source range. When the source range is a prefix of the intended replacement, the penalty applies to ending the record at that prefix. Shared tokens remain valid up to the divergence. The copy-contrast loss has weight 0.5, and the opening action receives an additional per-sentence weight of 0.25. The existing AESW retain examples supervise EOS at the opening decision.

By default, a specific legal start must beat EOS to open an edit, including for existing copy-contrast checkpoints. Evaluation with `--span-aggregate-start` restores the previous summed probability decision, which can open an edit even when every individual start is weaker than EOS.

### Localizing the edit start

`--span-localization` enables copy contrast and adds a small scoring head to P4. For each source boundary the head concatenates the previous, current and following source keys from the fused copy head. The current anchor represents the word on the right of the boundary. BOS supplies the left context at the beginning and EOS fills missing right context at the end. Layer normalization, a 576-to-48 linear projection, GELU and a bias-free scalar projection add 28,896 parameters at width 192. The scalar projection starts at zero. The six sequence blocks stay unchanged.

The head subtracts the mean score over valid source boundaries. These offsets adjust the boundary log probabilities after the copy mixture whenever the decoder can open a record. The adjustment preserves the relative odds of payload tokens and leaves stop selection unchanged. The decoder caches the offsets once the source has been read. Source processing skips unused vocabulary predictions when the target starts with a forced BOS.

The main P4 objective still trains every legal continuation. The grouped action term retains weight 0.25. In localization mode the additional 0.25 opening term uses cross-entropy for the precise first boundary or EOS. Earlier copy-contrast runs used a grouped edit-or-retain target for this extra term. The copy penalty retains weight 0.5.

With `--checkpoint-selection best-edit-f05`, validation decodes the source, applies the same guards as inference and aligns the returned sentence and the reference separately to the source. Each match requires the same whole-word range and replacement string in the same sentence. Counts are summed across sentences. F0.5 equals `5 × matched / (5 × matched + missed + 4 × extra)`, with zero for an empty denominator. Ties favor lower unweighted P4 validation cross-entropy, then the earlier step. The original `best-validation` option still ranks by loss alone.

## Learned rewrite levels

The v10 experiment adapts two ideas from prior work. [QCPG, ACL 2022, Tables 1–2](https://aclanthology.org/2022.acl-long.45.pdf) conditions paraphrase generation on multiple quality dimensions. On WikiAnswers its Self-BLEU fell from 23.4 to 21.4 while the semantic similarity score rose from 46.6 to 48.5. [Selective paraphrasing, EACL 2021, Sections 2.1–2.2](https://aclanthology.org/2021.eacl-main.307.pdf) combines marked spans to preserve with a diversity objective. LexiFAR implements its own lexical control and pairwise loss. The published results concern other models and corpora.

With `--rewrite-control`, three trainable vectors of width 192 add 576 parameters. They start at zero when adapting a localization checkpoint. Add the selected vector to each P4 target input embedding from BOS onward, in both full and cached decoding. The source prefix, P3 sentence task and focused word decoder receive no vector.

Training assigns levels using the target. Lowercase both texts and assign `minimal` if their alphanumeric sequences match. Otherwise count occurrences of target words matching `[a-z]+` absent from the source word set. Zero, one and at least two occurrences map to `minimal`, `lexical` and `extended`. This proxy can count articles and spelling changes. It cannot measure semantic equivalence or syntactic restructuring. Validation and inference request one fixed level independently of the reference. Training-time validation uses `lexical`.

At the first divergence from an exact span copy, replace the previous penalty on total copy probability with `softplus(log p(copy) − log p(gold))`. When closing a copied prefix would reproduce the source, sum the probabilities of legal closing actions for the negative. On lexical and extended pairs also compare immediate EOS with the gold first boundary. Average over marked decisions and retain the 0.5 coefficient within P4. This term is training-only. Unchanged pairs contribute no negatives. P4 validation CE still uses legal continuations without these auxiliary terms.

## Edit context experiment

The [v11 trial](LexiFAR_Training.md#evaluate-edit-context) keeps the v10 parameters and six blocks. At every gold start and stop, an auxiliary cross-entropy compares the correct boundary with other legal boundaries. This separates location errors from the choice to emit text. The mean boundary loss has weight 0.5 within P4.

Immediately after the stop of a nonempty range, EOS or a new start would delete the range. A text token would begin its replacement. A second cross-entropy compares the log-summed scores for these two actions, with weight 0.25 within P4. Insertions and later payload tokens skip this decision. During decoding, when there is room for text and EOS, deletion is blocked if legal payload tokens collectively outweigh all closing actions. Otherwise the decoder keeps its greedy choice. The extra losses run during training only.

P3 gives double weight to changed target words and the first following word, including the word after a deletion. Sentence-final edits emphasize EOS. This teaches the shared layers to model how the revised text rejoins its context. The final guard also rejects newly introduced article and preposition gaps, a short list of orphaned modifiers and stray check marks or reference placeholders. These English heuristics can miss errors and reject valid phrases. They do not parse syntax or replace human review.

## Inference and evaluation

V10 defaults to `lexical` and v11 to `extended`. Both use single-pass decoding and guard against changed counts of common modal verbs. Explicit `--span-retry` keeps the requested level across attempts. The [validation protocol](LexiFAR_Training.md#train-and-compare-rewrite-levels) reports changes in lexical overlap and exact reference matches separately.

V9 checkpoints record their open-vocabulary mode, stage layout, boundary pointer and span-conditioning settings in `six_layer_config.json`. Span-conditioned checkpoints use local copying automatically. The decoder still conditions on the full source prefix.

Each program passes through the same guards. A failed program, changed protected expression or detected corruption produces the source and a fallback reason. Checks cover author–year citations, numeric compounds, identifiers with trailing plus signs, negated terms, new word repetition, split capitalized words, unmatched delimiters and introduced Unicode replacement characters.

With [retries](LexiFAR_Training.md#compare-retries-with-greedy-decoding), compare the guarded greedy result and source after case folding and removing non-alphanumeric characters. If equal, try up to three other legal first boundaries in descending score order. Start at rank one after immediate EOS or rank two after a greedy edit. The total legal start probability must exceed EOS and each attempted start must have at least one tenth of the best start's probability. Complete each program greedily. Select the first guarded candidate that changes the normalized text, increases the count of at least one word containing a letter, and preserves counts of common modal verbs. Otherwise keep the original result. These heuristics cannot establish semantic equivalence.

The selected program supplies the raw and guarded outputs, edits and token counts. JSONL also records the initial `greedy_guarded_prediction`, `greedy_edit_status`, `greedy_fallback` and the one-based `retry_start_rank` (null when the original decision survives).

CSV and JSONL align the raw prediction and guarded output with the source and reference. JSONL records `copied_spans` as character ranges for attempted edits that reproduce their source text exactly. It also includes token and edit diagnostics with `fact_error` and `quality_error`. `metrics.json` reports raw and guarded sentence metrics, reference edit counts and the copy-input baseline. [Full test command](LexiFAR_Training.md#test-the-selected-checkpoint)

Independent word audits use separately reviewed real examples to measure focused replacement accuracy, unnecessary edit rate and exact sentence accuracy.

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
