---
theme: default
title: LexiFAR | CS 1675 Academic Final Presentation
layout: editorial
colorSchema: light
canvasWidth: 1120
aspectRatio: 16/9
fonts:
  provider: none
transition: fade
wakeLock: false
---

<div class="frame cover">
  <div class="cover-copy">
    <p class="eyebrow">CS 1675 <i></i> PROJECT PRESENTATION IV</p>
    <h1>LexiFAR</h1>
    <p class="cover-sub">Lexically Guided Feature Fusion<br>for Academic Rewriting</p>
    <p class="cover-purpose">A causal editing model for single-sentence revision with an explicit word-range program.</p>
    <div class="cover-meta">
      <div><span class="label">Instructor</span><strong>Dr. Weizhi Tang</strong></div>
      <div><span class="label">Team</span><strong>Borui Ning, Lichen Wang<br>Haoxiang Ning, Lingfeng Lu</strong></div>
    </div>
  </div>
  <div class="cover-art">
    <p class="plate-label">Whole-word editing</p>
    <p class="cover-symbol">x &nbsp;→&nbsp; P₄(x) &nbsp;→&nbsp; render(x, P₄(x))</p>
    <div class="cover-flow"><span>Source</span><b>→</b><span>Six blocks</span><b>→</b><span>P4 edit program</span></div>
    <svg class="cover-drawing" viewBox="0 0 390 108" role="img" aria-label="Schematic flow: retain the source context, then emit one edited word">
      <defs><marker id="cover-tip" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7z" fill="#d8873b"/></marker></defs>
      <path d="M37 90 Q72 3 189 83 M87 91 Q126 26 189 83 M142 91 Q163 60 189 83" fill="none" stroke="#77aa9b" stroke-width="2"/>
      <path d="M190 84 H315" fill="none" stroke="#d8873b" stroke-width="2" marker-end="url(#cover-tip)"/>
      <g font-family="Arial,sans-serif" font-size="12" font-weight="700" fill="#37685d"><text x="20" y="105">context</text><text x="154" y="105">source span</text><text x="323" y="89" fill="#8f511f">edit</text></g>
    </svg>
    <p class="cover-proof">We <mark :class="{ struck: $clicks >= 1 }">get</mark> <ins v-click="2">gain</ins> access to <span class="protected">7,000</span> records.</p>
    <p class="caption">Illustration: change one word and retain the quantity.</p>
  </div>
  <div class="folio">1 / 18</div>
</div>

<!--
Borui Ning · 25 seconds

Ask what a model should change when just one word needs changing.
[click] Mark “get”. [click] Show the replacement and point out that 7,000 survives.
The edit on the cover is an illustration. We explain v9, then show the measured v8 errors that motivated it and the v9 checkpoint record.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION I · PROBLEM AND DATA</p>
  <h1>Which words should the model change?</h1>
  <p class="lead">Given one academic sentence, predict a revised version that preserves its claim.</p>
  <div class="split-plate">
    <section>
      <p class="plate-label ochre">Task definition</p>
      <ol class="theory-list">
        <li><b>01</b><span><strong>Input</strong><br>One scientific sentence.</span></li>
        <li><b>02</b><span><strong>Output</strong><br>An ordered program of changes to whole-word ranges.</span></li>
        <li><b>03</b><span><strong>Control</strong><br>Compare against returning the source unchanged.</span></li>
      </ol>
      <p v-click="3" class="callout">An edit must improve wording enough to justify the change.</p>
    </section>
    <section>
      <p class="plate-label">Illustrative revision</p>
      <div class="editor">
        <div class="editor-row"><span class="label">Source</span><span>The method <span :class="{ 'focus-word': $clicks >= 1 }">gets</span> <span class="protected">82%</span> accuracy on the held-out set.</span></div>
        <div v-click="2" class="editor-row"><span class="label">Target</span><span>The method <ins>achieves</ins> <span class="protected">82%</span> accuracy on the held-out set.</span></div>
        <div v-click="3" class="editor-row"><span class="label">Copy</span><span>Return the input verbatim.</span></div>
      </div>
      <p class="caption">The 82% and the held-out scope stay fixed.</p>
    </section>
  </div>
  <div class="folio">2 / 18</div>
</div>

<!--
Borui Ning · 40 seconds

[click] Locate the informal verb. [click] Replace it while keeping the score and the split.
[click] Introduce the copy baseline. It already preserves every fact and often shares most words with the reference.
Sentence pair is illustrative. The copy baseline is the evaluator's actual comparison.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION I · PROBLEM AND DATA</p>
  <h1>Two corpora, two evaluation questions</h1>
  <p class="lead">v4 supports the current model; v3 provides a separate historical comparison of block layouts.</p>
  <div class="data-layout">
    <section>
      <h2>Current model: v9 on v4</h2>
      <div class="ledger-row"><span>AESW training pairs</span><strong>7,200</strong></div>
      <div class="ledger-row"><span>CASIMIR training pairs</span><strong>6,000</strong></div>
      <div v-click="1" class="ledger-row total"><span>Sentence training total</span><strong>13,200</strong></div>
      <p v-click="1" class="small">TETRA uses separate papers for validation (93 pairs) and test (460 pairs).</p>
    </section>
    <section class="holdouts" v-click="2">
      <h2>Earlier model: v8 on v3</h2>
      <div class="holdout"><strong>98</strong><span>Validation<br><small>Four layout runs and output audit</small></span></div>
      <div class="holdout"><strong>87</strong><span>Test<br><small>No v8 layout test result shown</small></span></div>
      <p class="small">The split, training data and tokenizer differ from v4.</p>
    </section>
  </div>
  <div class="folio">3 / 18</div>
</div>

<!--
Lichen Wang · 45 seconds

[click] Explain that v4 uses AESW and CASIMIR for training, with 1,786 additional AESW word-level training examples. TETRA supplies validation and test; no paper appears in both split inventories.
[click] The earlier ablation used v3, with frozen IteraTeR validation and test sets. Compare v8 model layouts within v3. Do not compare their scores directly with v9 on TETRA.
Sources: Dataset Card, Public revision corpus v4 and Author revision expansion; Chinese Project Overview, Data.
-->

---
layout: editorial
clicks: 12
---

<div class="frame model-plate">
  <p class="eyebrow">SECTION II · V9 ARCHITECTURE</p>
  <h1>LexiFAR v9 forward pass</h1>
  <p class="lead">Three word-edit signals guide a six-block backbone. P4 fuses four readouts to generate the final edit program.</p>
  <ForwardPass :step="$clicks" />
  <div class="folio">4 / 18</div>
</div>

<!--
Borui Ning · 80 seconds

Use Play for a continuous pass, or advance with the arrow keys. The left column shows the execution order and feature taps; the right column tracks a single illustrative source span.
The displayed pieces, edit and internal motion are schematic. This is not a checkpoint output.
[click] Split the source. Point out how a quantity can span several pieces.
[click] Sum three embeddings per position. Each small strip stands for a vector; its marks are schematic.
[click] RNN 1 reads left to right. P1 identifies a possible edit.
[click] E1 carries the position signal to RNN 2. P2 updates the KEEP/EDIT estimate.
[click] Follow E2 into causal self-attention. At the position of “get”, the visible prefix includes BOS, “We” and “ get”.
[click] The second Transformer gives F3. P3 also learns an auxiliary sentence target.
[click] E3 guides the input to the first Mamba block.
[click] The second Mamba block yields the deepest readout, F4.
[click] Trace all four readout paths together. The projection fuses features at each position.
[click] P4 decodes the example program one symbol at a time. Each target token is fed through the cached backbone to predict the next one. The displayed 1 and 2 are word-boundary indexes.
[click] Apply [1, 2) to the original word units and insert the payload “ gain”.
[click] Compare input and output. The quantity and surrounding text survive. Slide 14 shows an actual saved v8 validation output.
Source: LexiFAR Architecture, Architecture and loss. The paths illustrate the computation rather than measured activations.
-->

---
layout: editorial
clicks: 2
---

<div class="frame lab">
  <p class="eyebrow">SECTION II · INPUT REPRESENTATION</p>
  <h1>One token ID selects one embedding row</h1>
  <p class="lead">Short source: “We get access.” BPE yields an int64 ID tensor [1, 6]. Each ID selects a row in the token table. ␠ marks a space.</p>
  <TensorLookup :step="$clicks" />
  <p class="lab-note">One sentence × six positions × 192 channels. IDs come from the v4 vocabulary. The three visible coordinates use teaching values. All six positions have mask 1.</p>
  <div class="folio">5 / 18</div>
</div>

<!--
Start at We. Read the token ID vertically and the three embedding coordinates horizontally.
[click] At get, add [3, −2, 1], [1, 2, −1] and [−1, 0, 1] to obtain [3, 0, 1]. The ID selects a row of a learned table.
[click] At access, the source segment stays fixed while the token row and the position row change. The input stage applies dropout during training and zeros padded positions. Dimensions use the default model configuration.
-->

---
layout: editorial
clicks: 2
---

<div class="frame lab">
  <p class="eyebrow">SECTION II · BLOCKS 1–4</p>
  <h1>How does “get” read its prefix?</h1>
  <div class="lab-pair">
    <section><h2>RNN · carry a state</h2>
      <div class="lab-path"><span>BOS</span> → <span>We</span> → <strong>get</strong></div>
      <p>At each position, combine the normalized input with the previous state, then apply tanh.</p>
      <div class="lab-eq">rₜ = tanh(Wₓ LN(xₜ) + Wᵣ rₜ₋₁ + b)</div>
      <div v-click="1" class="lab-detail"><b>One state coordinate</b><br>Input term 0.60 + history term 0.20 + bias 0.00 gives tanh(0.80) ≈ <strong>0.664</strong>.</div>
      <p class="lab-note">Each RNN adds the update to its input. E1 guides block 2 and E2 guides block 3.</p>
    </section>
    <section><h2>Attention · weight past values</h2>
      <CausalWeights :query="$clicks >= 2 ? 2 : 1" />
      <p>One head, four positions. The shaded triangle excludes future keys before softmax.</p>
      <div v-click="2" class="lab-detail"><b>Query at “get”</b><br>Scaled scores [0, 1, 2, −∞] give 0.09 V<sub>BOS</sub> + 0.24 V<sub>We</sub> + 0.67 V<sub>get</sub>.</div>
    </section>
  </div>
  <p class="lab-note">Illustrative scores. Each Transformer uses four 48-channel heads, an output projection and a 192 → 768 → 192 feed-forward network. Both updates have residual connections.</p>
  <div class="folio">6 / 18</div>
</div>

<!--
Trace a single state coordinate through the tanh recurrence. The numerical terms include the learned input and recurrent projections.
[click] Add the three terms, then apply tanh. RNN 2 repeats the recurrence with its own parameters.
[click] Read across the get query row. The attention scores are QKᵀ divided by √48. Row weights are rounded. Both Transformer blocks perform masked self-attention followed by a GELU feed-forward network.
-->

---
layout: editorial
clicks: 2
---

<div class="frame lab">
  <p class="eyebrow">SECTION II · BLOCKS 5–6</p>
  <h1>What survives a Mamba state update?</h1>
  <p class="lead">E3 guides the input to block 5. Each Mamba block keeps its own convolution history and state.</p>
  <div class="lab-path wide"><span>Normalize &amp; project</span> → <span>Causal conv + SiLU</span> → <strong>Selective scan</strong> → <span>Gate &amp; project</span></div>
  <div class="lab-pair">
    <section><h2>One channel, one state coordinate</h2>
      <div class="lab-eq">sₜ = exp(Δₜ A) sₜ₋₁ + Δₜ Bₜ xₜ</div>
      <div class="mass"><label>Previous state</label><i style="--amount:80%"></i><b>0.80</b></div>
      <div v-click="1" class="mass"><label>Retain 50%</label><i style="--amount:40%"></i><b>0.40</b></div>
      <div v-click="1" class="mass warm"><label>New input term</label><i style="--amount:30%"></i><b>0.30</b></div>
      <div v-click="2" class="mass total"><label>Updated state</label><i style="--amount:70%"></i><b>0.70</b></div>
    </section>
    <section><h2>Read the state back out</h2>
      <div class="lab-eq">yₜ = Cₜ · sₜ + D xₜ</div>
      <p>The dot product sums over state coordinates. A skip term carries the local input into the readout.</p>
      <div v-click="2" class="lab-detail">Multiply by the SiLU gate, project to <b>192 channels</b>, then add the block input. Block 6 repeats the update and supplies F4.</div>
    </section>
  </div>
  <p class="lab-note">Illustrative scalar update. Δ, B and C depend on the current convolved input. During decoding, the new state is cached for the following token.</p>
  <div class="folio">7 / 18</div>
</div>

<!--
Split the input projection into a local signal and a gate. The causal convolution processes the local signal.
[click] Show the retained contribution and the write from the current token.
[click] Sum to 0.70. Across the full state, C reads out the coordinates, D adds the local skip and the gate controls the output. In training, dropout also applies on the residual branch.
-->

---
layout: editorial
clicks: 2
---

<div class="frame lab">
  <p class="eyebrow">SECTION II · FINAL READOUT</p>
  <h1>Four layer readouts predict one program token</h1>
  <p class="lead">Follow a single sequence position across depth. Each colored strip represents 192 channels.</p>
  <div class="feature-band"><b>F1 · RNN 1</b><b>F2 · RNN 2</b><b>F3 · Transformer 2</b><b>F4 · Mamba 2</b></div>
  <div class="lab-eq fusion">Concatenate [1, T, 768] → Linear(768, 192) → LayerNorm → [1, T, 192]</div>
  <div class="lab-pair">
    <section v-click="1"><h2>Mix two ways to emit a token</h2>
      <div class="lab-eq">p(k) = (1 − g) pᵥ(k) + g p꜀(k)</div>
      <p>Vocabulary scores use the embedding table. The pointer sums attention over copyable source positions carrying ID k.</p>
      <div class="lab-detail">Example: g = 0.4, pᵥ(k) = 0.2 and p꜀(k) = 0.5 give <b>p(k) = 0.32</b>.</div>
    </section>
    <section v-click="2"><h2>Constrain, emit and repeat</h2>
      <div class="lab-path"><span>Start 1</span> → <span>Stop 2</span> → <strong>␠gain</strong></div>
      <p>The decoder selects a legal next symbol and feeds it through the cached backbone. Once the program ends, the renderer replaces word range [1, 2).</p>
      <div class="lab-detail">We <strong>gain</strong> access to 7,000 records.</div>
    </section>
  </div>
  <div class="folio">8 / 18</div>
</div>

<!--
The readout at each tap adds a learned projection to that layer's hidden tensor. Concatenation joins channels at matching positions.
[click] The two illustrative probabilities refer to the same token. The copy mass adds across repeated source IDs.
[click] The program above omits serialization markers for clarity. The renderer applies it to the original word units. The next slide returns to the detector that supplies E1–E3.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION II · WORD GUIDANCE</p>
  <h1>The detector marks where to edit</h1>
  <p class="lead">P1 through P3 share a binary detector. The scores below are illustrative.</p>
  <div class="guide-layout">
    <section class="guide-sentence">
      <span class="label">SOURCE SPAN</span>
      <div>We <mark>get</mark> access.</div>
      <p>The head reads the last subword of the span and the sentence-end representation.</p>
    </section>
    <section v-click="1" class="probabilities">
      <div><span>KEEP</span><i style="--prob:20%"></i><b>0.20</b></div>
      <div><span>EDIT</span><i style="--prob:80%"></i><b>0.80</b></div>
    </section>
  </div>
  <div class="guide-streams">
    <div v-click="2"><h2>Feedback to the backbone</h2><p>Map <b>P(EDIT)</b> back to the source span.</p><small>A boundary-weighted residual guides the next block.</small></div>
    <div v-click="3"><h2>Shallow replacement path</h2><p>Focus on the marked span.</p><small>A BPE decoder generates text without a fixed replacement list.</small></div>
  </div>
  <div class="folio">9 / 18</div>
</div>

<!--
Borui Ning · 55 seconds

[click] Point to the binary outputs. V8 assigned probability to named candidates and fed their embeddings forward. V9 passes the edit position instead.
[click] Map the score to the word's subwords. A dilation-minus-erosion operation emphasizes its boundary.
[click] In shallow rewriting, the focus-conditioned decoder reuses the first four blocks to generate text up to EOS. Final rewriting uses P4, which generates its own edit program; it does not simply insert the shallow decoder's text.
Sources: LexiFAR Architecture, Architecture and loss; six_layer.py and rewrite.py in the v9 code.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION II · TRAINING</p>
  <h1>Joint training objectives</h1>
  <p class="lead">Pretraining learns next-subword prediction. Fine-tuning adds sentence, program and word-level supervision.</p>
  <div class="train-layout">
    <section>
      <h2>Two training stages</h2>
      <div class="ledger-row"><span>WikiText-2 pretraining</span><strong>2,000</strong></div>
      <div class="ledger-row"><span>v4 fine-tuning</span><strong>2,000</strong></div>
      <p class="small">Updates per stage in the documented run. Fine-tuning starts with a fresh optimizer.</p>
      <div v-click="1" class="training-example">
        <span class="label">CONDITION ON</span><code>[BOS] source [EOS]</code>
        <span class="label">SUPERVISE</span><code>reference and edit program</code>
      </div>
    </section>
    <section class="loss-list">
      <div v-click="1"><b>0.50</b><span>P3 reference sentence</span></div>
      <div v-click="2"><b>0.50</b><span>P4 whole-word edit program</span></div>
      <div v-click="3"><b>0.25</b><span>Binary word-edit detection</span></div>
      <div v-click="3"><b>0.25</b><span>Focused BPE replacement</span></div>
    </section>
  </div>
  <p v-click="4" class="callout">Replacement and insertion payloads get 2× weight in the P4 training loss.</p>
  <div class="folio">10 / 18</div>
</div>

<!--
Haoxiang Ning · 55 seconds

The reported fine-tuning run restarted from the saved pretrained weights, with a fresh optimizer. The default training guide also supports random initialization.
[click] P3 predicts the reference sentence with teacher forcing; only target positions enter that loss.
[click] P4 predicts the aligned edit program.
[click] The detector learns where to edit, and the separate decoder learns replacements for selected source words.
[click] Weighted payload loss is for training. Checkpoint selection uses unweighted P4 cross-entropy on validation.
Sources: LexiFAR Training, Pretraining and Restart Fine-tuning; LexiFAR Architecture, Architecture and loss.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION II · EDIT DECODING</p>
  <h1>P4 edits a word range and keeps the rest</h1>
  <p class="lead">A half-open range identifies the source words to replace. The renderer copies unselected slices verbatim.</p>
  <div class="split-plate">
    <section>
      <p class="plate-label ochre">Program and rendering</p>
      <div class="eq-row"><b>(a, b, p)</b> Start index, end index and text payload.</div>
      <div class="eq-row"><b>a &lt; b</b> Replace the range with text, or delete it with an empty payload.</div>
      <div class="eq-row"><b>a = b</b> Insert text at a boundary. Empty programs keep the source.</div>
    </section>
    <section>
      <p class="plate-label">Illustrative edit with a protected quantity</p>
      <div class="word-tape">
        <div><small>0</small><span>We</span></div>
        <div :class="{ selected: $clicks >= 1 }"><small>1</small><span>get</span></div>
        <div><small>2</small><span>access</span></div>
        <div><small>3</small><span>to</span></div>
        <div :class="{ checked: $clicks >= 4 }"><small>4</small><span>7,000</span></div>
        <div><small>5</small><span>records.</span></div>
      </div>
      <div v-click="1" class="program"><span>START <b>1</b></span><span>STOP <b>2</b></span><span v-click="2">PAYLOAD <b>“ gain”</b></span></div>
      <div v-click="3" class="rendered">We <ins>gain</ins> access to <span class="protected">7,000</span> records.</div>
      <p v-click="4" class="callout">The single-sentence entry point checks protected expressions before return.</p>
    </section>
  </div>
  <div class="folio">11 / 18</div>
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
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION III · DEVELOPMENT</p>
  <h1>Three failures shaped the edit decoder</h1>
  <p class="lead">The project moved from rewriting every token to decoding edits over explicit word boundaries.</p>
  <div class="history">
    <div><b>Early generation</b><span>Outputs repeated punctuation and changed quantities.</span><strong v-click="1">Rescale input embeddings and add a source-copy head.</strong></div>
    <div v-click="2"><b>Subword rewrites</b><span>Outputs could break words and miss small grammatical changes.</span><strong>Decode whole-word edits and preserve unselected text.</strong></div>
    <div v-click="3"><b>Whole-word editing</b><span>Deletion remained easier than useful insertion or replacement.</span><strong>Expand real training data and give payload tokens more weight.</strong></div>
  </div>
  <p v-click="4" class="callout">Loss, surface overlap and edit quality each expose different failure modes.</p>
  <div class="folio">12 / 18</div>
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
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION III · HISTORICAL V8 RESULTS</p>
  <h1>The copy baseline led the v8 comparison</h1>
  <p class="lead">Single-seed v8 comparison on 98 v3 validation sentences, with a shared tokenizer and 2,000-update budget.</p>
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
    <div class="results-axis" aria-hidden="true"><span></span><div><span style="--tick:0%">0.790</span><span style="--tick:25%">0.800</span><span style="--tick:50%">0.810</span><span style="--tick:75%">0.820</span><span style="--tick:100%">0.830</span></div><span></span></div>
  </div>
  <p v-click="4" class="callout">Copy led RNN + Transformer by 0.0244 ROUGE-L on validation. Both FFN controls narrowly lead their Transformer counterparts.</p>
  <div class="folio">13 / 18</div>
</div>

<!--
Haoxiang Ning · 70 seconds

The horizontal axis shows 0.790–0.830 to make close scores readable. Begin with the copy baseline.
[click] Show the RNN + Transformer layout used in the saved v8 comparison. [click] Hold the Transformer middle fixed and compare recurrent choices.
[click] The FFN controls keep the tokenwise feed-forward sublayers and remove middle self-attention. Both show lower P4 CE and slightly higher ROUGE-L in this run. The layouts differ in parameter count.
[click] Interpret each metric at its scope. Cross-entropy measures reference-program prediction. ROUGE-L measures ordered overlap and often rewards copying. A one-seed validation comparison cannot establish a general architecture ranking or a gain in academic style.
Sources: each saved ablation's evaluation/validation-194/metrics.json and result.json. Greedy decoding, copy scale 1.0 and a 194-token cap were shared.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION III · HISTORICAL V8 RESULTS</p>
  <h1>A missed preposition, an extra deletion</h1>
  <p class="lead">Saved v8 / v3 validation excerpt from the RNN + Transformer checkpoint.</p>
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
  <div class="folio">14 / 18</div>
</div>

<!--
Lingfeng Lu · 65 seconds

[click] The reference changes a preposition. [click] The raw model output leaves the preposition and removes “information”. The deletion is shown in strike-through to locate it. This example illustrates a missed edit and an extra edit in the same output.
[click] Define edit-position recall as 23 divided by 23 matched + 658 missed. A matched position can still have a wrong payload. Whole-word rendering can preserve untouched tokens even when a chosen edit is unhelpful. Three raw outputs triggered the protected-identifier check. These rules do not cover every possible meaning change.
Source: frozen IteraTeR validation example 00a677997fbda9ac and rnn-transformer saved validation metrics.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">SECTION III · DOCUMENTED V9 RESULTS</p>
  <h1>V9 checkpoint selection</h1>
  <p class="lead">The documented v9 / v4 run selected the checkpoint using unweighted P4 cross-entropy on 93 TETRA validation pairs.</p>
  <div class="audit resources">
    <div v-click="1"><strong>3.0946</strong><span>best validation loss, step 1,500</span></div>
    <div v-click="2"><strong>3.1205</strong><span>final validation loss, step 2,000</span></div>
    <div v-click="3"><strong>460</strong><span>test pairs awaiting a verified result</span></div>
  </div>
  <p v-click="3" class="callout">Cross-entropy scores the reference program. Judge style and meaning from actual rewrites.</p>
  <div class="folio">15 / 18</div>
</div>

<!--
Haoxiang Ning · 50 seconds

[click] The repository's run record reports the lowest unweighted P4 validation cross-entropy at step 1,500. This is the selected checkpoint for the v9 run initialized from WikiText-2 weights.
[click] The last step has a slightly higher validation loss. These are two reported checkpoint points, not an interpolated learning curve or a comparison to v8.
[click] We do not have the checkpoint's held-out predictions here. Run the archived baseline and revised pipeline on the same split before attributing any difference.
Source: Chinese Project Overview, Current training and test commands, commit e8232a7. Values are documented local results, not reproduced for this presentation.
-->

---
layout: editorial
---

<div class="frame close">
  <p class="eyebrow">SECTION IV · REVISION AND VALIDATION</p>
  <h1>Validate the edit program</h1>
  <p class="lead">The new checks address invalid operations and insertion coverage. They do not establish a rewrite quality gain.</p>
  <div class="guide-streams">
    <div v-click="1">
      <h2>Reject malformed edits</h2><p><code>[3, 3) + ""</code> is invalid</p>
      <small>A zero-width edit needs text. An empty program still keeps the source. The decoder also checks payload IDs and UTF-8.</small>
    </div>
    <div v-click="2">
      <h2>Measure missed insertions</h2><p><code>[3, 3)</code> covers no source word</p>
      <small>Count matching insertion boundaries separately. Their training weight is optional.</small>
    </div>
  </div>
  <p v-click="3" class="callout">Next: compare a fixed v9 checkpoint against the copy baseline using actual rewrites.</p>
  <div class="close-bottom"><strong>Questions?</strong><a href="https://github.com/Boruy/academic-hybrid-rewriter">Project repository</a></div>
  <div class="folio">16 / 18</div>
</div>

<!--
Lingfeng Lu · 55 seconds

[click] A zero-width range needs nonempty text. Deletion uses a nonempty source range. The empty program remains a valid copy. Mask special IDs during payload generation and reject malformed UTF-8 before rendering.
[click] A gold insertion at [3,3) covers no source word, so it needs a separate boundary metric. The optional insertion-boundary loss weight defaults to 1.0. Test a higher weight separately after establishing the fixed-checkpoint comparison.
[click] These are code and measurement changes, not measured style gains. Compare within v4, include invalid generations and inspect actual outputs for grammar, formality and meaning.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">APPENDIX / DECODING</p>
  <h1>Final decoding and rendering</h1>
  <p class="lead">P4 assigns probability to generated text and to words copied from the source.</p>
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
  <div class="folio">17 / 18</div>
</div>

<!--
For Q&A. [click] The residual word guide uses a boundary-enhanced signal. P4's copy penalty instead uses the unexpanded position weights, so a likely edit does not bias nearby positions through that penalty.
[click] Insertion can occur at the end of the source. Invalid transitions, invalid ranges or joins that merge neighboring words are handled by the decoder or renderer.
Source: LexiFAR Architecture and span_edits.py.
-->

---
layout: editorial
---

<div class="frame">
  <p class="eyebrow">APPENDIX / PROTOCOL AND SOURCES</p>
  <h1>Reproduction and team roles</h1>
  <p class="lead">Keep the v8/v3 comparison separate from the v9/v4 training and test protocol.</p>
  <div class="appendix-grid">
    <section>
      <h2>Replication references</h2>
      <ul class="reference-list">
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/f0ae2b75fca10b419e8d74af0bfad7ee02bed540/docs/Dataset_Card.md#author-revision-expansion">Archived v3 data</a> and <a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/f0ae2b75fca10b419e8d74af0bfad7ee02bed540/docs/LexiFAR_Training.md#compare-lstm-and-tanh-rnn-front-ends">v8 ablation recipe</a></li>
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/main/docs/LexiFAR_Architecture.md">v9 architecture and inference</a></li>
        <li><a href="https://github.com/Boruy/academic-hybrid-rewriter/blob/main/docs/LexiFAR_Training.md">v9 training and TETRA test protocol</a></li>
      </ul>
      <p class="small">v8 validation: four saved checkpoints, matching frozen split, seed 42.</p>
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
  <div class="folio">18 / 18</div>
</div>

<!--
For Q&A. The validation study used shared corpus fingerprints, best-validation checkpoint selection, and greedy decoding with the same generation limit. Slides 13 and 14 use v8/v3. Slide 15 uses the documented v9/v4 run. These protocols do not isolate the effect of dropping the closed candidate list. Independent ratings need at least two reviewers with system names hidden.
Course source: Course Introduction & Syllabus, pages 10 and 26–27. Team names and roles follow the Week 13 presentation.
-->
