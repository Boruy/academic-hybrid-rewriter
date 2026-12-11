---
theme: default
title: LexiFAR | From a token to an edit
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
  <p class="kicker">CS 1675 · Final project</p>
  <h1>LexiFAR</h1>
  <p class="subtitle">Lexically guided feature fusion for academic rewriting</p>
  <div class="proof"><span>We <em>get</em> access.</span><small>Source sentence<br>Three word units · one proposed edit</small></div>
  <p class="question">How can a model replace “get” with “gain” and keep the rest?</p>
  <footer>Dr. Weizhi Tang · Borui Ning, Lichen Wang, Haoxiang Ning and Lingfeng Lu</footer>
</div>

<!--
Borui · 0:00–0:25
Read the sentence aloud. Suppose the editor wants to change just one word, from get to gain. Writing the whole sentence again gives a model opportunities to damage text that already works. Our system predicts a location and a replacement. Follow get through the model, then we will check how often the trained system actually found the right locations.
-->

---
layout: editorial
clicks: 3
---

<div class="frame">
  <p class="kicker">Input · byte-level BPE</p>
  <h1>How does “get” become a vector?</h1>
  <p class="deck">One sentence gives six IDs, including the start and end symbols. Follow position 2.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Find the token","␠get includes its leading space. Its vocabulary ID, 1570, is an address in the token table."],["Read three rows","Look up token 1570, position 2 and source segment 0. Each row has 192 coordinates."],["Add column by column","The first coordinate is 3 + 1 − 1 = 3. The same addition gives 0 and 1 in the next two channels."],["Write one tensor row","The values land at H[0, 2, :]. Repeat at every position to form the input to RNN 1."]]' v-slot="{ step }">
    <TensorLookup :step="step" />
  </ForwardPass>
  <span class="legend">Worked example · v4 vocabulary IDs and illustrative embedding values</span><span class="folio">2 / 6</span>
</div>

<!--
Lichen · 0:25–1:15
The period has its own ID. The highlighted piece includes the space before get. Its integer is a lookup address.
[click] Follow that address down to the learned token row. We also look up where the piece sits and whether it belongs to the source or generated program.
[click] Add downward in the first column: three plus one minus one gives three.
[click] Follow the row into the matrix on the right. The three axes count sentences, positions and channels. Here those counts are one, six and 192. The vocabulary IDs are real. The small coordinates let us do the arithmetic by eye.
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
  <span class="legend">Worked example · illustrative internal values</span><span class="folio">3 / 6</span>
</div>

<!--
Borui · 1:15–2:20
The RNN carries the state from We into get. Tanh produces the new state, and the block adds its update back to the input.
[click] A shared detector combines the representation at the end of the word and the representation at the end of the source sentence. Point to the orange bar. A high edit score strengthens feedback around this word before the next block. The second RNN repeats this with its own weights.
[click] Switch to the right. For the query at get, the attention layer masks later keys. Read the three remaining scores left to right.
[click] They become weights that sum to one before rounding. Multiply each value by its weight. This is one head and one coordinate. Both Transformer blocks combine heads and apply a feed-forward update. The fourth layer provides the third readout and edit guide.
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
  <span class="legend">Worked example · illustrative internal values</span><span class="folio">4 / 6</span>
</div>

<!--
Haoxiang · 2:20–3:15
The green bar shows the previous state. The current convolved input helps determine how much of that state survives and how much new information to write.
[click] The retained green segment shrinks to half its old length. The orange piece is the contribution from the current input.
[click] It joins the retained part. The block reads from the updated state, adds a local skip term and gates the output. The second Mamba block follows the same rules with a separate state.
[click] Now follow the four strips. Each comes from the same sequence position but a different depth. Their colors stay in order as they join. Projection and normalization produce the vector P4 reads.
-->
---
layout: editorial
clicks: 4
---

<div class="frame">
  <p class="kicker">Decoder · optional source-conditioned boundary pointer</p>
  <h1>How does P4 edit just one word?</h1>
  <p class="deck">The updated decoder scores word boundaries against their source anchors, then chooses a legal next symbol.</p>
  <ForwardPass :step="$clicks" section="We get access." :cues='[["Start the program","BOS is fixed. Each boundary uses the last piece of the word to its right. The final boundary uses source EOS."],["Choose a start","Add the scaled query–anchor score to each base boundary logit. Boundary 1 rises from 0.6 to 1.8 and wins this example."],["Choose a stop","With start 1 already emitted, earlier stops are masked. Stop 2 selects [1, 2), covering get alone."],["Generate the payload","The head mixes vocabulary and source-copy probabilities. Here ␠gain comes from the vocabulary. Each emitted symbol updates the cache."],["Apply the edit","EOS closes the program. The renderer splices ␠gain into [1, 2) and copies the untouched source on both sides."]]' v-slot="{ step }">
    <BoundaryEdit :step="step" />
  </ForwardPass>
  <span class="legend">Worked example · illustrative internal values</span><span class="folio">5 / 6</span>
</div>

<!--
Lingfeng · 3:15–4:20
The latest implementation can ground each boundary in a specific source piece. Boundary one points to get. Boundary two is anchored at the period because the whole word unit to its right is access with punctuation attached.
[click] Compare the green base scores with the added orange contribution. Evidence from the source moves boundary one into first place among the candidates shown.
[click] Start one and stop two surround exactly one source word.
[click] Now the decoder may emit text. Gain does not occur in this source, so its token gets probability through the vocabulary branch. Each output is fed back before the following decision.
[click] End the program. Keep your eye on the sentence while the selected word changes. This illustrates the new pointer option. Its training loss also masks illegal continuations after BOS.
-->
---
layout: editorial
---

<div class="frame">
  <p class="kicker">Evidence · TETRA validation</p>
  <h1>The pointer recovered one more edit position</h1>
  <p class="deck">Both checkpoints rewrote the same 93 sentences. The references contain 170 edited source positions.</p>
  <div class="results">
    <section><h2>Whitespace ROUGE-L F1</h2>
      <div class="metric"><span>Parent v9</span><i><u style="width:88.06%"></u></i><b>0.8806</b></div>
      <div class="metric"><span>Pointer v9</span><i><u style="width:89.10%"></u></i><b>0.8910</b></div>
      <div class="metric"><span>Copy input</span><i><u style="width:91.71%"></u></i><b>0.9171</b></div>
    </section>
    <section><h2>Reference positions recovered</h2>
      <div class="stat">3 → 4 <small style="font-size:24px">of 170</small></div>
      <p>Extra edited positions fell from <b>73 to 55</b>. The pointer checkpoint still missed 166 reference positions.</p>
    </section>
  </div>
  <p class="conclusion">The updated checkpoint made fewer extra edits. Finding the words that actually need revision remains the main challenge.</p>
  <span class="legend">Same validation split · 2,000 additional fine-tuning updates · selected step 1,500</span><span class="folio">6 / 6</span>
</div>

<!--
Lingfeng · 4:20–5:00
We trained on 13,200 AESW and CASIMIR sentence pairs, with word-level supervision. Here both checkpoints see the same TETRA validation sentences. The updated model had another 2,000 fine-tuning updates. It recovered four of the 170 reference edit positions, up from three, and made eighteen fewer extra edits. Copying the source still scores highest on word overlap. The animation showed how the model can point to a word. These counts show how rarely it points to the right one. Thank you.
Evidence: the two saved validation-194-boundary-comparison/metrics.json files and the boundary-pointer result.json.
-->
