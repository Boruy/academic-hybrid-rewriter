---
theme: default
title: LexiFAR | Learning where to edit academic prose
layout: editorial
colorSchema: light
canvasWidth: 1120
aspectRatio: 16/9
fonts:
  provider: none
transition: fade
duration: 5min
---

<div class="frame opening">
  <p class="kicker">CS 1675 · Final project · v11</p>
  <h1>LexiFAR</h1>
  <p class="subtitle">Lexically guided feature fusion for academic rewriting</p>
  <div class="proof"><div><small>Source sentence</small>We <em>get</em> access.</div><span aria-hidden="true">→</span><div><small>Illustrative edit</small>We <em>gain</em> access.</div></div>
  <p class="question">Can a model find the one word that needs changing and preserve the rest?</p>
  <footer>Dr. Weizhi Tang · Borui Ning, Lichen Wang, Haoxiang Ning and Lingfeng Lu</footer>
</div>

<!--
Borui · 0:00–0:20
Imagine an editor replacing get with gain. We wanted a model that could make a change that small without damaging the rest of a research sentence. We will trace one illustrative edit, then see how the model behaved on real papers.
-->

---
layout: editorial
clicks: 1
title: Six layers and four predictions
---

<div class="model-map" :class="{ 'show-fusion': $clicks > 0 }">
  <img src="/LexiFAR_Architecture.svg" alt="LexiFAR v11. Six layers feed four projections. The first three guide editing and P4 predicts a whole-word edit program." />
</div>

<!--
Borui · 0:20–0:45
Read down the left side. Two recurrent blocks, two Transformers and two Mamba blocks give us six layers.
[click] The central panel shows four places where we read the features. The first three also flag words for editing. Follow the purple lines into the fourth stage. That is where the model decides which words to change. Lichen will start with the input.
-->

---
layout: editorial
clicks: 3
---

<div class="frame">
  <p class="kicker">Input · byte-level BPE</p>
  <h1>How does “get” become a vector?</h1>
  <p class="deck">One sentence gives six IDs, including the start and end symbols. Follow position 2.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Find the token","␠get includes its leading space. Its vocabulary ID, 1570, is an address in the token table."],["Read three rows","Look up token 1570, position 2 and source segment 0. Each row has 192 coordinates."],["Add column by column","The first coordinate is 3 + 1 − 1 = 3. The same addition gives 0 and 1 in the next two channels."],["Write one row","The values land at H[0, 2, :]. Repeat at every position to form the input to RNN 1."]]' v-slot="{ step }">
    <TensorLookup :step="step" />
  </ForwardPass>
  <span class="legend">Worked example · v4 vocabulary IDs and illustrative embedding values</span><span class="folio">3 / 9</span>
</div>

<!--
Lichen · 0:45–1:10
The space before get belongs to its token. ID 1570 tells us which row to read.
[click] We also look up its position and source segment.
[click] Add each column. Three plus one minus one gives three.
[click] This row has 192 coordinates. The IDs are real. The small numbers illustrate the calculation.
-->

---
layout: editorial
clicks: 3
---

<div class="frame">
  <p class="kicker">Backbone · layers 1–4</p>
  <h1>What can “get” learn from its neighbors?</h1>
  <p class="deck">Two recurrent layers carry history forward. Two attention layers let each position read its prefix.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Carry a state","At get, the normalized input contributes 0.60 and the prior state contributes 0.20 to one tanh coordinate."],["Guide the next layer","P1 and P2 score the word using its final piece and the sentence end. An edit probability weights a residual on the aligned span."],["Mask future keys","In this head, the scaled query–key scores are 0, 1 and 2. The later word access receives −∞ before softmax."],["Mix visible values","Softmax assigns about 9%, 24% and 67%. Their weighted sum is 3.24 for this value coordinate. P3 supplies the guide for layer 5."]]' v-slot="{ step }">
    <CausalWeights :step="step" />
  </ForwardPass>
  <span class="legend">Worked example · illustrative internal values</span><span class="folio">4 / 9</span>
</div>

<!--
Borui · 1:10–1:45
The recurrent block carries information from We to get. Tanh turns the two contributions into a new state.
[click] The detector reads the word end and sentence end together. Its edit score guides the next block.
[click] In the attention calculation on the right, the query at get cannot attend directly to access.
[click] The three visible keys receive weights that sum to one. After two Transformer blocks, P3 guides the Mamba layers.
-->

---
layout: editorial
clicks: 3
---

<div class="frame">
  <p class="kicker">Backbone · layers 5–6 and fusion</p>
  <h1>What should the model carry forward?</h1>
  <p class="deck">The final edit guide enters Mamba. After block 6, P4 combines evidence from four depths.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Read the prior state","The bar represents one coordinate of the previous state. Each Mamba block keeps its own history."],["Retain and write","A decay of 0.50 retains 0.40. The current input contributes another 0.30."],["Update the state","The two segments join at 0.70. Mamba reads across state coordinates, gates the result and projects it back into the residual stream."],["Gather the readouts","At each position, F1–F4 join along the channel axis. A learned projection takes 768 channels back to 192 for P4."]]' v-slot="{ step }">
    <StateFusion :step="step" />
  </ForwardPass>
  <span class="legend">Worked example · illustrative internal values</span><span class="folio">5 / 9</span>
</div>

<!--
Haoxiang · 1:45–2:15
Each Mamba block keeps its own state. Follow one coordinate of the first block.
[click] Half of 0.80 survives. The current input contributes 0.30.
[click] Together they give 0.70. The model reads the new state and gates the result.
[click] At the same position, four readouts of 192 channels give 768. P4 projects these back to 192 to predict the edit.
-->

---
layout: editorial
clicks: 4
---

<div class="frame">
  <p class="kicker">v11 decoder · whole-word edits</p>
  <h1>How does P4 edit just one word?</h1>
  <p class="deck">P4 locates the span, then chooses between generating text and deleting the selected words.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Start the program","BOS is fixed. Each boundary uses the last piece of the word to its right. The final boundary uses source EOS."],["Choose a start","The source raises boundary 1 from 0.6 to 1.8 in this simplified example. The full model also scores neighboring words."],["Choose a stop","With start 1 already emitted, earlier stops are masked. Stop 2 selects [1, 2), covering get alone."],["Generate the payload","Closing now would delete “get”. With room to continue, higher total text probability blocks deletion. The vocabulary supplies ␠gain."],["Apply the edit","EOS closes the program. The renderer splices ␠gain into [1, 2) and copies the untouched source on both sides."]]' v-slot="{ step }">
    <BoundaryEdit :step="step" />
  </ForwardPass>
  <span class="legend">Illustration only · the model can copy replacement tokens from the chosen span</span><span class="folio">6 / 9</span>
</div>

<!--
Lingfeng · 2:15–2:55
P4 predicts word boundaries. The start of access points to its final piece, the period.
[click] Here we isolate the source contribution. The full model also uses neighboring words to score starts.
[click] Boundaries one and two surround get.
[click] For a nonempty span the model compares the probability of text with the probability of closing the edit. Closing immediately deletes the span. Here we generate gain.
[click] We copy the rest. This was a worked example. Now let us look at the trained model.
-->

---
layout: editorial
---

<div class="frame evidence">
  <p class="kicker">Training · 3.12 million parameters · RTX 4060 Laptop GPU</p>
  <h1>Edit location scores peaked at step 200</h1>
  <p class="deck">We selected the checkpoint by validation range F<sub>0.5</sub>. A hit requires both boundaries to match.</p>
  <div class="study">
    <div class="sample-list">
      <h2>13,200 training pairs</h2>
      <p>7,200 AESW and 6,000 CASIMIR revisions</p>
      <h2>300 updates</h2>
      <p>AdamW · learning rate 0.00002 · batch 16<br>Equal sampling across three rewrite levels</p>
      <h2>93 validation pairs</h2>
      <p>TETRA · 13 papers · 146 reference edits<br>Greedy decoding every 50 steps</p>
    </div>
    <div class="curve-box">
      <h2>Guarded range F<sub>0.5</sub> (%)</h2>
      <svg class="training-curve" viewBox="0 0 536 224" role="img" aria-label="Guarded range F0.5 peaks at 13.10 percent on validation after 200 steps.">
      <path d="M28 44H510 M28 84H510 M28 124H510 M28 164H510" stroke="#d6ded4"/>
      <path d="M345 43V188" stroke="#ad6a32" stroke-dasharray="4 5"/>
      <polyline fill="none" stroke="#397363" stroke-width="3.5" points="37,116 114,124 191,84 268,107 345,40 422,153 499,164"/>
      <g transform="translate(37,116)" fill="#245149"><circle r="4.5"/><text y="-13">11.21</text><text y="93" class="tick">0</text></g>
      <g transform="translate(114,124)" fill="#245149"><circle r="4.5"/><text y="-13">11.01</text><text y="85" class="tick">50</text></g>
      <g transform="translate(191,84)" fill="#245149"><circle r="4.5"/><text y="-13">12.01</text><text y="125" class="tick">100</text></g>
      <g transform="translate(268,107)" fill="#245149"><circle r="4.5"/><text y="25">11.42</text><text y="102" class="tick">150</text></g>
      <g transform="translate(345,40)" fill="#984b1d"><circle r="7"/><text y="-13">13.10</text><text y="169" class="tick">200</text></g>
      <g transform="translate(422,153)" fill="#245149"><circle r="4.5"/><text y="25">10.27</text><text y="56" class="tick">250</text></g>
      <g transform="translate(499,164)" fill="#245149"><circle r="4.5"/><text y="-13">10.00</text><text y="45" class="tick">300</text></g>
    </svg>
      <p>Training step</p>
    </div>
  </div>
  <p class="conclusion">At step 200 the model found <b>12 of 146</b> spans. Just <b>one</b> replacement also matched.</p>
  <span class="legend">Extended level · 194-token limit · no retries · validation only</span><span class="folio">7 / 9</span>
</div>

<!--
Haoxiang · 2:55–3:35
Our training data came from two revision corpora. We balanced three levels of change. During fine-tuning we gave extra weight to the edited words and the word where the new phrase rejoins the sentence. We also trained the decoder to locate both boundaries and distinguish deletion from replacement.
On validation we scored locations before asking whether the text was right. At step 200 we found twelve of 146 reference spans. Only one replacement matched as well. Here is that sentence.
-->

---
layout: editorial
---

<div class="frame evidence">
  <p class="kicker">Error analysis · TETRA validation · step 200</p>
  <h1>One correct edit in a damaged sentence</h1>
  <p class="deck">Three excerpts from the same sentence show what each check kept, changed or missed.</p>
  <table class="excerpt">
    <thead><tr><th>Output</th><th>Keep the noun</th><th>Use the singular</th><th>Remove the hyphen</th></tr></thead>
    <tbody>
      <tr><th>Source</th><td>a tweet or</td><td>neural networks</td><td>fully-connected</td></tr>
      <tr><th>Sentence guard</th><td>a <strong class="bad">twent to</strong> or</td><td>neural network<strong class="bad">s</strong></td><td class="good">fully connected</td></tr>
      <tr><th>Per-edit review</th><td>a <strong class="good">tweet</strong> or</td><td>neural network<strong class="bad">s</strong></td><td class="good">fully connected</td></tr>
      <tr><th>Human reference</th><td>a tweet or</td><td>neural network</td><td>fully connected</td></tr>
    </tbody>
  </table>
  <p class="conclusion">Per-edit review rejected “twent to” and kept the spacing change. It left <b>92 of 93</b> validation sentences untouched.</p>
  <span class="legend">Both outputs use the same decoded program. A filter cannot add a missing edit.</span><span class="folio">8 / 9</span>
</div>

<!--
Lichen · 3:35–4:15
These are three excerpts from one validation sentence. The whole-sentence guard allowed a spelling error in tweet along with a correct change to fully connected. It also missed the singular network.
Our second approach reviews each edit. It rejected an unrelated phrase and kept the spacing change. For other candidates, it asks whether P3 predicts the new text and its next word more easily. The result here looks better, but this was the only validation sentence the selective mode changed.
-->

---
layout: editorial
---

<div class="frame evidence">
  <p class="kicker">Diagnostic test · 460 TETRA pairs · 51 papers · 809 reference edits</p>
  <h1>Stricter review left 96% of sentences unchanged</h1>
  <p class="deck">We compared two ways to review the same proposals from the selected checkpoint.</p>
  <div class="comparison">
    <div class="compare-head"><span>Review mode</span><span>Sentences changed</span><span>Exact hits</span><span>Extra edits</span></div>
    <div class="compare-row"><b>Sentence guard</b><div><span>336 / 460</span><i><u style="width:73.04%"></u></i></div><strong>4</strong><strong>442</strong></div>
    <div class="compare-row"><b>Per-edit review</b><div><span>18 / 460</span><i><u style="width:3.91%"></u></i></div><strong>2</strong><strong>16</strong></div>
  </div>
  <p class="tradeoff">Neither mode matched any of the <b>94 reference deletions</b>.</p>
  <p class="conclusion"><b>Our lesson</b> &nbsp; Count missed edits alongside extra ones. Copying the input avoids new errors but leaves the original problems in place.</p>
  <span class="legend">Earlier experiments inspected this test split. Exact hits require matching boundaries and replacement text.</span><span class="folio">9 / 9</span>
</div>

<!--
Lingfeng · 4:15–5:00
We evaluated both approaches with the same weights on 460 test pairs. Earlier experiments had inspected this split, so these are diagnostic results.
Reviewing edits individually cut extra edits from 442 to 16. But it also cut exact matches from four to two and left 442 sentences unchanged. Neither approach matched any of the 94 reference deletions.
We learned to count missed edits alongside unwanted ones. A system can look very precise simply by making almost no changes. We would show suggestions to a human editor. Thank you.
-->
