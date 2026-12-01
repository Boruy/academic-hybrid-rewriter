---
theme: default
title: LexiFAR | CS 1675 Final Presentation
layout: none
colorSchema: light
canvasWidth: 1120
aspectRatio: 16/9
fonts:
  provider: none
transition: fade
---

<div class="frame cover">
  <div class="cover-copy">
    <p class="eyebrow">CS 1675 / PROJECT PRESENTATION IV</p>
    <h1>LexiFAR</h1>
    <p class="cover-sub">Learning to revise<br>academic sentences</p>
    <p class="team">Borui Ning · Lichen Wang<br>Haoxiang Ning · Lingfeng Lu</p>
  </div>
  <div class="cover-art">
    <p class="eyebrow">ILLUSTRATIVE EDIT</p>
    <div class="cover-line">We <span :class="{ 'cover-delete': $clicks >= 1 }">get</span> access to<br>7,000 records.</div>
    <div v-click="1" class="edit-arrow">↓</div>
    <div v-click="2" class="cover-line">We <ins>gain</ins> access to<br>7,000 records.</div>
  </div>
</div>

<!--
Borui Ning · 25 seconds

Ask what a model should change when just one word needs changing.
[click] Mark “get”. [click] Show the replacement and point out that 7,000 survives.
This sentence is an illustration of the task. The measured results come later.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">THE TASK</p>
  <h1>Which words should the model change?</h1>
  <p class="lead">Given one academic sentence, predict a revised version that preserves its claim.</p>
  <div class="editor">
    <div class="editor-row"><span class="label">INPUT</span><span>The method <span :class="{ 'focus-word': $clicks >= 1 }">gets</span> <span class="protected">82%</span> accuracy on the held-out set.</span></div>
    <div v-click="2" class="editor-row"><span class="label">TARGET</span><span>The method <ins>achieves</ins> <span class="protected">82%</span> accuracy on the held-out set.</span></div>
    <div v-click="3" class="editor-row"><span class="label">COPY BASELINE</span><span>Return the input verbatim.</span></div>
  </div>
  <p v-click="3" class="callout">A useful edit must improve the wording enough to justify changing it.</p>
  <div class="folio">02</div>
</div>

<!--
Borui Ning · 40 seconds

[click] Locate the informal verb. [click] Replace it while keeping the score and the split.
[click] Introduce the copy baseline. It already preserves every fact and often shares most words with the reference.
Sentence pair is illustrative. The copy baseline is the evaluator's actual comparison.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">DATA</p>
  <h1>Training grew while both evaluation splits stayed fixed</h1>
  <div class="data-layout">
    <section>
      <h2>Sentence training pairs</h2>
      <div class="ledger-row"><span>Original IteraTeR revisions</span><strong>491</strong></div>
      <div v-click="1" class="ledger-row"><span>Screened arXivEdits author revisions</span><strong>+9,773</strong></div>
      <div v-click="2" class="ledger-row"><span>Synthetic pairs</span><strong>+12,000</strong></div>
      <div v-click="3" class="ledger-row total"><span>v3 training corpus</span><strong>22,264</strong></div>
      <p v-click="3" class="small">The balanced recipe also uses 64 supplemental grammar pairs.</p>
    </section>
    <section class="holdouts">
      <h2>Frozen real revisions</h2>
      <div class="holdout"><strong>98</strong><span>Validation<br><small>Checkpoint selection and ablations</small></span></div>
      <div class="holdout"><strong>87</strong><span>Test<br><small>Final evaluation after selection</small></span></div>
      <p v-click="2" class="small">Synthetic data stays in training.</p>
    </section>
  </div>
  <div class="folio">03</div>
</div>

<!--
Lichen Wang · 55 seconds

[click] Explain how screened sentence alignments between successive arXiv versions supply naturally occurring edits. Screening checked overlap, protected expressions and duplicates, among other criteria. These revisions did not receive independent approval.
[click] Synthetic examples expose the model to controlled wording changes. [click] Sum the corpus and distinguish the separate grammar supplement.
Source: Dataset Card, Author revision expansion, and the local v3 manifest. The ablation logs record 22,328 sentence training pairs including grammar.
-->

---
layout: none
---

<div class="frame dark model">
  <p class="eyebrow">MODEL</p>
  <h1>Six causal blocks, four prediction stages</h1>
  <p class="lead">A sentence prefix enters a model trained from random weights.</p>
  <div class="model-input">Token + position + segment embeddings</div>
  <div class="model-flow">
    <div v-click="1" class="stage recurrent" :class="{ current: $clicks === 1 }"><small>LAYER 1</small><b>tanh RNN</b><span>P1 · edit location</span></div>
    <div v-click="2" class="guide-arrow"><small>E1</small>→</div>
    <div v-click="2" class="stage recurrent" :class="{ current: $clicks === 2 }"><small>LAYER 2</small><b>tanh RNN</b><span>P2 · word choice</span></div>
    <div v-click="3" class="guide-arrow"><small>E2</small>→</div>
    <div v-click="3" class="stage attention" :class="{ current: $clicks === 3 }"><small>LAYERS 3–4</small><b>Transformer ×2</b><span>P3 · auxiliary rewrite</span></div>
    <div v-click="4" class="guide-arrow"><small>E3</small>→</div>
    <div v-click="4" class="stage state-space" :class="{ current: $clicks === 4 }"><small>LAYERS 5–6</small><b>Mamba ×2</b><span>F4 · deep features</span></div>
  </div>
  <div v-click="5" class="fusion">
    <div class="fusion-rail"><span>F1</span><span>F2</span><span>F3</span><span>F4</span></div>
    <div class="fusion-out"><span>Concatenate and project</span><strong>P4 · edit program</strong></div>
  </div>
  <div class="folio">04</div>
</div>

<!--
Borui Ning · 80 seconds

[click] RNN 1 reads left to right and P1 locates likely edits.
[click] E1 feeds the second RNN, where P2 refines replacement scores.
[click] Two Transformer blocks use causal self-attention. P3 predicts the reference as an auxiliary task and sends a third word guide.
[click] The two Mamba blocks continue sequence mixing through a selective state-space recurrence.
[click] F1–F4 are per-position projections. P4 concatenates them, projects back to model width and mixes vocabulary generation and source copying. Only P4 supplies the final edit program.
Source: LexiFAR Architecture, Architecture and loss, and six_layer.py. Appendix covers guide and copy details.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">WORD GUIDANCE</p>
  <h1>Word predictions feed the next stage</h1>
  <p class="lead">The same word head runs at P1, P2 and P3. These example scores are illustrative.</p>
  <div class="guide-layout">
    <section class="guide-sentence">
      <span class="label">SOURCE SPAN</span>
      <div>We <mark>get</mark> access.</div>
      <p>The head reads the span’s final subword and the sentence-end representation.</p>
    </section>
    <section v-click="1" class="probabilities">
      <div><span>KEEP</span><i style="--prob:20%"></i><b>0.20</b></div>
      <div><span>gain</span><i style="--prob:55%"></i><b>0.55</b></div>
      <div><span>obtain</span><i style="--prob:25%"></i><b>0.25</b></div>
    </section>
  </div>
  <div class="guide-streams">
    <div v-click="2"><h2>Where to edit</h2><p>1 − P(KEEP) = <b>0.80</b></p><small>Map to source subwords and emphasize nearby boundaries.</small></div>
    <div v-click="3"><h2>What might fit</h2><p>0.55 × v<sub>gain</sub> + 0.25 × v<sub>obtain</sub></p><small>Add the weighted replacement vectors as a residual.</small></div>
  </div>
  <div class="folio">05</div>
</div>

<!--
Borui Ning · 55 seconds

[click] The head scores the word's candidates. The real head can also express a generic EDIT, omitted from this toy distribution.
[click] Map the edit probability to source positions. Dilation minus erosion emphasizes local boundaries for the feature residual.
[click] Add a weighted mixture of candidate embeddings. KEEP and generic EDIT contribute zero to this mixture. The sentence prefix still contains “get”.
Source: LexiFAR Architecture and six_layer.py.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">JOINT TRAINING</p>
  <h1>One update learns the sentence and its edits</h1>
  <div class="train-layout">
    <section>
      <h2>Sentence batch</h2>
      <div class="batch">
        <span class="real">8 real</span><span class="synthetic">6 synthetic</span><span class="grammar">2</span>
      </div>
      <p class="small">2 grammar pairs per batch, plus a separate batch of word pairs</p>
      <div v-click="1" class="training-example">
        <span class="label">CONDITIONING PREFIX</span>
        <code>[BOS] source [EOS]</code>
        <span class="label">SHIFTED SUPERVISION</span>
        <code>[BOS] target [EOS]</code>
      </div>
    </section>
    <section class="loss-list">
      <div v-click="1"><b>0.50</b><span>P3 · reference sentence</span></div>
      <div v-click="2"><b>0.50</b><span>P4 · whole-word edit program</span></div>
      <div v-click="3"><b>0.25</b><span>P1–P3 · word replacement</span></div>
      <div v-click="3"><b>0.25</b><span>P1–P3 · source edit location</span></div>
    </section>
  </div>
  <p v-click="4" class="callout">P4 gives replacement and insertion text 2× training weight. Checkpoint selection uses unweighted P4 validation loss.</p>
  <div class="folio">06</div>
</div>

<!--
Haoxiang Ning · 55 seconds

Each batch combines data types deliberately rather than following corpus proportions.
[click] P3 predicts next tokens of the sentence reference under teacher forcing. Only target positions contribute.
[click] P4 predicts an edit program aligned from the source and reference.
[click] The shared head learns the word replacement and location losses, averaged over P1–P3.
[click] Double the weight of P4 payload tokens during training. Select the checkpoint on unweighted validation cross-entropy. The four coefficients weight loss terms and need not sum to one.
Source: LexiFAR Architecture and rnn-transformer result.json.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">INFERENCE WALKTHROUGH</p>
  <h1>P4 edits a word range and keeps the rest</h1>
  <p class="lead">Illustrative edit program for a sentence containing a protected quantity</p>
  <div class="word-tape">
    <div><small>0</small><span>We</span></div>
    <div :class="{ selected: $clicks >= 1 }"><small>1</small><span>get</span></div>
    <div><small>2</small><span>access</span></div>
    <div><small>3</small><span>to</span></div>
    <div :class="{ checked: $clicks >= 4 }"><small>4</small><span>7,000</span></div>
    <div><small>5</small><span>records.</span></div>
  </div>
  <div v-click="1" class="program">
    <span>START <b>1</b></span><span>STOP <b>2</b></span><span v-click="2">PAYLOAD <b>“ gain”</b></span>
  </div>
  <div v-click="3" class="rendered">
    We <ins>gain</ins> access to <span class="protected">7,000</span> records.
  </div>
  <p v-click="4" class="callout">The single-sentence entry point checks protected expressions before returning a candidate.</p>
  <div class="folio">07</div>
</div>

<!--
Lingfeng Lu · 60 seconds

[click] Bracket the half-open interval [1, 2) around the second word.
[click] The payload includes the leading space because the selected unit carries that space. The payload is generated in subword tokens.
[click] The renderer validates the edit program and splices it into the original string. Unselected text is copied verbatim.
[click] Point out that 7,000 is still present. If a protected expression changes, single-sentence mode returns the input. Batch evaluation retains and flags raw candidates for diagnosis.
The sentence and edit are illustrative. Source: span_edits.py and LexiFAR Architecture.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">DIFFICULTIES</p>
  <h1>Generation errors changed how we designed the model</h1>
  <div class="history">
    <div><b>Early generation</b><span>Outputs repeated punctuation and changed quantities.</span><strong v-click="1">Rescale input embeddings and add a source-copy head.</strong></div>
    <div v-click="2"><b>Subword rewrites</b><span>Outputs could break words and miss small grammatical changes.</span><strong>Decode whole-word edits and preserve unselected text.</strong></div>
    <div v-click="3"><b>Whole-word editing</b><span>Deletion remained easier than useful insertion or replacement.</span><strong>Expand real training data and give payload tokens more weight.</strong></div>
  </div>
  <p v-click="4" class="callout">Loss, surface overlap and edit quality each expose different failure modes.</p>
  <div class="folio">08</div>
</div>

<!--
Lingfeng Lu · 55 seconds

[click] Describe how the early embedding tables used different initialization scales. We also needed the model to copy source text when appropriate.
[click] Explain why switching the output format can prevent some forms of corruption even when the model still chooses the wrong edit.
[click] Whole-word edits can still have bad payloads. The new data and weighting address a supply and supervision problem. The next slides show what remained.
[click] Transition to controlled comparisons and concrete examples.
Source: Project Overview, historical error analysis, and Week 13 presentation.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">VALIDATION / 98 FROZEN SENTENCES</p>
  <h1>Copying the input still leads on ROUGE-L</h1>
  <p class="lead">Single-seed ablation with the same data, tokenizer and 2,000-update budget</p>
  <div class="results" role="table" aria-label="Validation metrics for four block layouts and the copy baseline">
    <div class="results-head" role="row"><span role="columnheader">Layout</span><span role="columnheader">Whitespace ROUGE-L F1 ↑</span><span role="columnheader">P4 cross-entropy ↓</span></div>
    <div class="result-row baseline" role="row">
      <b role="cell">Copy input</b><div class="dot-track" role="cell"><span style="--x:82.61%"><b>0.8230</b></span></div><span role="cell">—</span>
    </div>
    <div class="result-row main-result" v-click="1" role="row">
      <b role="cell">RNN + Transformer</b><div class="dot-track" role="cell"><span style="--x:21.50%"><b>0.7986</b></span></div><span role="cell">4.833</span>
    </div>
    <div class="result-row" v-click="2" role="row">
      <b role="cell">LSTM + Transformer</b><div class="dot-track" role="cell"><span style="--x:13.28%"><b>0.7953</b></span></div><span role="cell">4.867</span>
    </div>
    <div class="result-row" v-click="3" role="row">
      <b role="cell">RNN + FFN</b><div class="dot-track" role="cell"><span style="--x:23.21%"><b>0.7993</b></span></div><span role="cell">4.671</span>
    </div>
    <div class="result-row" v-click="3" role="row">
      <b role="cell">LSTM + FFN</b><div class="dot-track" role="cell"><span style="--x:15.55%"><b>0.7962</b></span></div><span role="cell">4.698</span>
    </div>
    <div class="results-axis" aria-hidden="true"><span></span><div><span>0.790</span><span>0.800</span><span>0.810</span><span>0.820</span><span>0.830</span></div><span></span></div>
  </div>
  <p v-click="4" class="callout">The FFN controls slightly lead their Transformer counterparts on this split. Held-out test evaluation for the current model is pending.</p>
  <div class="folio">09</div>
</div>

<!--
Haoxiang Ning · 70 seconds

The horizontal axis shows 0.790–0.830 to make close scores readable. Begin with the copy baseline.
[click] Show the current default block layout. [click] Hold the Transformer middle fixed and compare recurrent choices.
[click] The FFN controls keep the tokenwise feed-forward sublayers and remove middle self-attention. Both show lower P4 CE and slightly higher ROUGE-L in this run. The layouts differ in parameter count.
[click] Interpret each metric at its scope. Cross-entropy measures reference-program prediction. ROUGE-L measures ordered overlap and often rewards copying. A one-seed validation comparison cannot establish a general architecture ranking or a gain in academic style.
Sources: each saved ablation's evaluation/validation-194/metrics.json and result.json. Greedy decoding, copy scale 1.0 and a 194-token cap were shared.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">ERROR ANALYSIS / RNN + TRANSFORMER</p>
  <h1>The model missed a small but necessary edit</h1>
  <div class="editor compact">
    <div class="editor-row"><span class="label">SOURCE</span><span>… incorporate the style information of words <mark>in</mark> LayoutLM.</span></div>
    <div v-click="1" class="editor-row"><span class="label">REFERENCE</span><span>… incorporate the style information of words <ins>into</ins> LayoutLM.</span></div>
    <div v-click="2" class="editor-row"><span class="label">MODEL</span><span>… incorporate the style <del>information</del> of words <mark>in</mark> LayoutLM.</span></div>
  </div>
  <div v-click="3" class="audit">
    <div><strong>23 / 681</strong><span>reference edit positions matched</span></div>
    <div><strong>36 / 98</strong><span>outputs with deletions only</span></div>
    <div><strong>3 / 98</strong><span>technical identifier flags</span></div>
  </div>
  <div class="folio">10</div>
</div>

<!--
Lingfeng Lu · 65 seconds

[click] The reference changes a preposition. [click] The raw model output leaves the preposition and removes “information”. The deletion is shown in strike-through to locate it. This example illustrates a missed edit and an extra edit in the same output.
[click] Define edit-position recall as 23 divided by 23 matched + 658 missed. A matched position can still have a wrong payload. Whole-word rendering can preserve untouched tokens even when a chosen edit is unhelpful. Three raw outputs triggered the protected-identifier check. These rules do not cover every possible meaning change.
Source: frozen IteraTeR validation example 00a677997fbda9ac and rnn-transformer saved validation metrics.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">REPRODUCIBILITY</p>
  <h1>The six-layer model trained on a laptop GPU</h1>
  <div class="audit resources">
    <div><strong>2.99M</strong><span>parameters</span></div>
    <div><strong>25.2 min</strong><span>logged training time</span></div>
    <div><strong>1.54 GiB</strong><span>peak PyTorch CUDA allocation</span></div>
  </div>
  <ol class="reproduce">
    <li v-click="1">Verify the pinned alignment and build v3 with the saved training tokenizer.</li>
    <li v-click="2">Train from scratch and select the checkpoint on the 98 validation examples.</li>
    <li v-click="3">Evaluate the selected checkpoint once on all 87 held-out test samples.</li>
  </ol>
  <p class="small">Observed for the RNN + Transformer run on an RTX 4060 Laptop GPU, seed 42.</p>
  <div class="folio">11</div>
</div>

<!--
Haoxiang Ning · 45 seconds

The hardware numbers come from the saved run, not a Colab extrapolation. Peak allocation is PyTorch's reported CUDA allocation.
[click] The dataset card pins input hashes and explains how to rebuild the local corpus.
[click] The training guide records the architecture, run options and selection rule.
[click] The final protocol uses the frozen test split after selection. A clean checkout run and held-out evaluation for the current layout remain pending.
Sources: rnn-transformer result.json, Dataset Card and LexiFAR Training Guide.
-->

---
layout: none
---

<div class="frame dark close">
  <p class="eyebrow">WHAT WE LEARNED</p>
  <h1>Choosing the right edit remains the bottleneck</h1>
  <div class="lessons">
    <p v-click="1">Whole-word operations make edits easier to inspect and keep unselected text intact.</p>
    <p v-click="2">The copy baseline and edit-position audit tell us more together than either metric alone.</p>
    <p v-click="3">A style improvement needs evidence from independent judgments of formality and meaning.</p>
  </div>
  <div class="close-bottom"><strong>Questions?</strong><a href="https://github.com/Boruy/academic-hybrid-rewriter">Project repository ↗</a></div>
  <div class="folio">12</div>
</div>

<!--
Lingfeng Lu · 45 seconds

[click] Explain what we gained by changing the prediction target from a sentence to an edit program.
[click] Connect the strongest baseline to the missed edits we saw. A low validation loss does not guarantee useful revisions.
[click] If asked what constitutes confirmation, explain the held-out test protocol and independent review of formality, fluency and meaning preservation.
Open the appendix if asked about source copying, the three edit operations or the measurement protocol.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">APPENDIX / DECODING</p>
  <h1>How the final head builds a rewrite</h1>
  <div class="appendix-grid">
    <section>
      <h2>Vocabulary and source copy</h2>
      <p>A learned gate mixes vocabulary probabilities with copy probabilities from source attention. Repeated token IDs accumulate copy mass.</p>
      <p v-click="1">E3 subtracts a local edit penalty from the copy logit at a source position. The P4 decoder applies valid boundary and token constraints.</p>
    </section>
    <section>
      <h2>Half-open edit ranges</h2>
      <dl class="operation-list">
        <div><dt>Replace</dt><dd>Nonempty range and text</dd></div>
        <div><dt>Delete</dt><dd>Nonempty range and empty payload</dd></div>
        <div><dt>Insert</dt><dd>Equal boundaries and text</dd></div>
        <div><dt>Retain</dt><dd>Empty edit program</dd></div>
      </dl>
    </section>
  </div>
  <p v-click="2" class="callout">The renderer checks source order and word boundaries before applying an edit program.</p>
  <div class="folio">A1</div>
</div>

<!--
For Q&A. [click] The residual word guide uses a boundary-enhanced signal. P4's copy penalty instead uses the unexpanded position weights, so a likely edit does not bias nearby positions through that penalty.
[click] Insertion can occur at the end of the source. Invalid transitions, invalid ranges or joins that merge neighboring words are handled by the decoder or renderer.
Source: LexiFAR Architecture and span_edits.py.
-->

---
layout: none
---

<div class="frame">
  <p class="eyebrow">APPENDIX / PROTOCOL AND SOURCES</p>
  <h1>Training, evaluation and team responsibilities</h1>
  <div class="appendix-grid">
    <section>
      <h2>Replication references</h2>
      <ul class="reference-list">
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/main/docs/Dataset_Card.md">Dataset card and pinned v3 build</a></li>
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/main/docs/LexiFAR_Architecture.md">Architecture and inference</a></li>
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/main/docs/LexiFAR_Training.md">Training, ablation and held-out test commands</a></li>
      </ul>
      <p class="small">Validation evidence: four saved checkpoints, matching frozen split, seed 42.</p>
    </section>
    <section>
      <h2>Team</h2>
      <dl class="operation-list team-list">
        <div><dt>Borui Ning</dt><dd>Architecture and integration</dd></div>
        <div><dt>Lichen Wang</dt><dd>Data and splits</dd></div>
        <div><dt>Haoxiang Ning</dt><dd>Training and evaluation</dd></div>
        <div><dt>Lingfeng Lu</dt><dd>Inference and output review</dd></div>
      </dl>
    </section>
  </div>
  <div class="folio">A2</div>
</div>

<!--
For Q&A. The validation study used shared corpus fingerprints, best-validation checkpoint selection, and greedy decoding with the same generation limit. The test remains held out for the current model. Independent ratings need at least two reviewers with system names hidden.
Course source: Course Introduction & Syllabus, pages 10 and 26–27. Team names and roles follow the Week 13 presentation.
-->
