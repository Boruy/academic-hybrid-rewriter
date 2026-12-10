<script setup>
import { computed, ref, watch } from 'vue'
import { useSlideContext } from '@slidev/client/context.ts'

const props = defineProps({ step: { type: Number, default: 0 } })
const pieces = ['[BOS]', 'We', '␠get', '␠access', '␠to', '␠7', ',', '000', '␠records', '.', '[EOS]']
const layers = ['tanh RNN', 'tanh RNN', 'Transformer', 'Transformer', 'Mamba', 'Mamba']
const readouts = [0, 1, 3, 5]
const steps = [
  ['Read the source', 'x = source text', 'The model sees the source prefix. The renderer keeps the original text for copying.'],
  ['Split into byte-level BPE pieces', 'BPE(x) = (x₁, …, xₜ)', '␠ denotes a leading space. These pieces are schematic; the trained v4 tokenizer may split differently.'],
  ['Embed each position', 'hᵢ⁽⁰⁾ = eₜₒₖ(xᵢ) + eₚₒₛ(i) + eₛₑg(sᵢ)', 'Sum token, position and segment embeddings before dropout. Each position has width d.'],
  ['Score a possible edit', 'pᵢ(EDIT) = 1 − pᵢ(KEEP)', 'P1 uses the focused span and the sentence-end features to estimate whether to edit.'],
  ['Pass the edit-position signal', 'H′ = H + s ⊙ Wg LN(H)', 'E1 guides block 2 through a boundary-weighted residual. P2 updates the score.'],
  ['Read the causal prefix', 'mask(i, j) = −∞ if j > i', 'At “get”, block 3 can attend to BOS, “We” and itself, but not to the later pieces.'],
  ['Refine the guide', 'P3 → E3 + auxiliary sentence prediction', 'Block 4 supplies F3. P3 refines E3 and learns an auxiliary sentence target.'],
  ['Update the Mamba state', 'E3 → block 5', 'Block 5 receives the E3-guided features and updates its sequence state.'],
  ['Read the deepest features', 'F₁, F₂, F₃, F₄ ∈ ℝᵀˣᵈ', 'Block 6 supplies F4. Each feature readout has width d.'],
  ['Fuse four views', 'zᵢ = LN(Wf [F₁,ᵢ; F₂,ᵢ; F₃,ᵢ; F₄,ᵢ] + bf)', 'Concatenate all readouts at position i, project from 4d to d, then normalize.'],
  ['Decode an edit program', 'edit = ([1, 2), “␠gain”)', 'P4 mixes vocabulary and source-copy scores and emits an ordered range and replacement text.'],
  ['Splice the source', 'result = source slices + payload', 'Apply the illustrative edit to the original units. Copy the surrounding source slices.'],
  ['Return the candidate', 'check: 7,000 is unchanged', 'This authored edit keeps the protected quantity. It is a walkthrough, not a measured prediction.'],
]
const y = i => 34 + 28*i
const taps = readouts.map((layer, i) => `M 167 ${y(layer)} H ${244 + 19*i} V ${215 + 6*i} H 230`)
const last = steps.length - 1
const active = computed(() => Math.max(0,Math.min(last,props.step)))
const { $nav, $page, $renderContext } = useSlideContext()
const live = computed(() => $nav.value.currentSlideNo === $page.value && ['slide','presenter'].includes($renderContext.value) && $nav.value.isPrintMode === false)
const playing = ref(false)
watch([playing, live, active], ([run, visible, step], _, onCleanup) => {
  if (!visible || step === last) { playing.value = false; return }
  if (!run) return
  const timer = setTimeout(() => {
    if (playing.value && live.value && active.value === step) $nav.value.go($page.value, step+1)
  }, 2400)
  onCleanup(() => clearTimeout(timer))
})
async function toggle(event) {
  if (event?.detail > 0) event.currentTarget?.blur()
  if (active.value === last) await $nav.value.go($page.value,0)
  playing.value = !playing.value
}
function keyStep(event, direction) {
  const target = active.value + direction
  if (target < 0 || target > last) return
  event.preventDefault()
  event.stopPropagation()
  playing.value = false
  $nav.value.go($page.value,target)
}
</script>

<template>
  <div class="academic-trace">
    <figure class="arch">
      <figcaption>Model path and feature taps</figcaption>
      <svg viewBox="0 0 328 284" role="img" :aria-label="'Six causal blocks and four feature readouts. ' + steps[active][0]">
        <text x="104" y="13" text-anchor="middle" class="caption-svg">SOURCE EMBEDDINGS</text>
        <text x="259" y="13" text-anchor="middle" class="caption-svg">READOUTS</text>
        <path d="M104 16 V204" class="flow" />
        <path v-for="(d,i) in taps" :key="d" :d="d" :class="['tap',{read:active>=readouts[i]+3,fused:active>=9}]" />
        <g v-for="(layer,i) in layers" :key="i" :class="['block',layer.toLowerCase(),{reached:active>=i+3,current:active===i+3}]">
          <rect x="42" :y="y(i)-10" width="125" height="21" rx="4"/>
          <text x="51" :y="y(i)+4" class="index">{{ i+1 }}</text>
          <text x="111" :y="y(i)+4" text-anchor="middle">{{ layer }}</text>
        </g>
        <g v-for="(layer,i) in readouts" :key="layer">
          <circle cx="167" :cy="y(layer)" r="2.6" class="anchor"/>
          <text x="173" :y="y(layer)-4" class="feature">F{{ i+1 }}</text>
        </g>
        <g v-for="(layer,i) in [0,1,3]" :key="layer">
          <path :d="`M42 ${y(layer)+7} h-14 v14 h14`" :class="['guide',{read:active>=layer+3}]"/>
          <text x="9" :y="y(layer)+23" class="guide-label">E{{ i+1 }}</text>
        </g>
        <rect x="42" y="204" width="188" height="39" rx="5" :class="['node',{reached:active>=9}]"/>
        <text x="136" y="220" text-anchor="middle" class="node-text">Concatenate F1–F4</text>
        <text x="136" y="234" text-anchor="middle" class="caption-svg">Linear(4d, d) then LayerNorm</text>
        <path d="M136 243 V253" class="flow"/>
        <rect x="42" y="253" width="188" height="24" rx="5" :class="['node','decode',{reached:active>=10}]"/>
        <text x="136" y="269" text-anchor="middle" class="node-text">P4 constrained edit decoder</text>
        <path v-if="active>=3&&active<=8" :key="active" :d="`M104 ${y(active-3)-18} v8`" class="packet"/>
      </svg>
    </figure>
    <div class="worked" role="group" aria-label="Worked example: edit one span">
      <div class="worked-head">
        <span class="worked-label">Worked example: edit one span</span>
        <button v-if="live" type="button" @pointerdown.stop @keydown.space.stop @keydown.enter.stop @keydown.left="keyStep($event,-1)" @keydown.right="keyStep($event,1)" @click.stop="toggle">{{ playing ? 'Pause' : active===last ? 'Replay' : 'Play' }}</button>
      </div>
      <p class="sequence">We <mark>get</mark> access to <strong>7,000</strong> records.</p>
      <div class="token-line" aria-label="Illustrative token sequence">
        <template v-if="active>=1"><span v-for="(piece,i) in pieces" :key="i" :class="{focus:i===2,quantity:i>=5&&i<=7,seen:active===5&&i<=2}"><b>{{ piece }}</b><i v-if="active>=2" :class="{scan:active>=3&&active<=8}" :style="{'--i':i}"/></span></template>
        <small v-else>Input sentence</small>
      </div>
      <div class="method" :key="active" aria-live="polite">
        <div class="phase"><span>{{ String(active).padStart(2,'0') }} / {{ last }}</span><b>{{ steps[active][0] }}</b></div>
        <div class="formula">{{ steps[active][1] }}</div>
        <p>{{ steps[active][2] }}</p>
      </div>
      <div v-if="active>=10" class="edit-panel">
        <span>{{ active===10 ? 'EDIT PROGRAM' : 'RENDERED OUTPUT' }}</span>
        <code v-if="active===10">[1, 2) + ␠gain</code>
        <div v-else>We <mark>gain</mark> access to <strong>7,000</strong> records.</div>
        <small v-if="active===12">quantity kept</small>
      </div>
      <div v-else class="trace-progress" aria-hidden="true"><i v-for="n in last" :key="n" :class="{done:n<=active}"/></div>
    </div>
    <div class="trace-foot"><span><i/>Source and feature flow</span><span><i/>Edit signals and payload</span><small>Operations and token pieces are schematic. No measured activations shown.</small></div>
  </div>
</template>

<style scoped>
.academic-trace{display:grid;grid-template-columns:355px 1fr;gap:8px 23px;margin-top:18px}
.arch,.worked{margin:0;min-width:0}
.worked{border-left:1px dashed #b7cbc4;padding-left:22px}
figcaption,.worked-label{color:#1f6e63;font:750 11px/1.25 Arial,sans-serif;letter-spacing:.10em;text-transform:uppercase}
.arch figcaption,.worked-label{color:#98531d;margin-bottom:7px}
.arch svg{width:100%;height:308px;display:block;border:1px solid #cddcd2;background:linear-gradient(#fbfaf7,#f0f5ef);border-radius:3px}
.flow,.tap,.guide,.packet{fill:none;stroke-width:1.25}
.flow{stroke:#6d9c8d}.tap{stroke:#c1d7ce}.tap.read{stroke:#78a69a}.tap.fused{stroke:#246c61;stroke-width:1.9}
.anchor{fill:#589485}.caption-svg{fill:#588276;font:9px Arial,sans-serif}
.block rect{fill:#fbfdf9;stroke:#a8c6bb}.block.reached rect{fill:#eaf3ec;stroke:#81ac9e}.block.current rect{fill:#bfdfd4;stroke:#1f6e63;stroke-width:1.55}
.block text,.node-text{fill:#264d44;font:700 11px Arial,sans-serif}.block .index{font:9px monospace;fill:#67887e}
.feature,.guide-label{font:700 9px monospace;fill:#24776b}.guide-label{fill:#985622}.guide{stroke:#e2c2a7}.guide.read{stroke:#c17837;stroke-width:1.65}
.node{fill:#edf3eb;stroke:#9ebfb2}.node.reached{fill:#dbece3;stroke:#5d9485}.decode{fill:#f7efe2;stroke:#dfb78f}.decode.reached{fill:#fae9d3;stroke:#c28449}
.packet{stroke:#1f6e63;stroke-width:2.5;stroke-dasharray:3 8;animation:travel .6s linear infinite}
@keyframes travel{to{stroke-dashoffset:-11}}
.worked-head{display:flex;justify-content:space-between;align-items:center;height:22px}
button{border:1px solid #9ab9ae;background:#edf5ef;color:#235c51;font:700 12px/1.2 Arial,sans-serif;padding:3px 10px;border-radius:4px;cursor:pointer}
button:focus-visible{outline:2px solid #c47938}
.sequence{font:23px/1.35 Georgia,serif;margin:7px 0!important}
strong{color:#205f53;background:#e3f0e9;border-bottom:1px solid #7aaa9a;padding:0 .1em}
.token-line{display:flex;gap:3px;align-items:flex-start;min-height:45px;white-space:nowrap}
.token-line span{padding:4px;min-width:21px;border:1px solid #c9ddd3;border-radius:4px;background:#eff5ee;text-align:center;color:#285a51;font:12px/1.2 monospace}
.token-line span b{font-weight:600}.token-line span.focus{background:#f8ead9;border-color:#d6a275;color:#8c501c}.token-line span.quantity{border-bottom-color:#74a995}
.token-line span.seen{box-shadow:0 0 0 1px #3e8e79 inset}
.token-line i{display:block;height:4px;margin-top:3px;background:repeating-linear-gradient(90deg,#669c8e 0 2px,#bad3c6 2px 4px)}
.token-line .focus i{background:repeating-linear-gradient(90deg,#c88d53 0 2px,#e3caa8 2px 4px)}
.token-line i.scan{animation:read .55s both;animation-delay:calc(var(--i) * 45ms)}
@keyframes read{50%{opacity:.3}}
.token-line small{color:#586c64;font-size:13px}
.method{padding:11px 12px;border:1px solid #c2d8cf;border-radius:4px;min-height:121px;background:#eff5ed}
.phase{display:flex;align-items:baseline;gap:12px}.phase span{font:700 13px monospace;color:#8f5021}.phase b{font-size:17px;color:#254d42}
.formula{font:italic 17px/1.2 "Palatino Linotype",Palatino,Georgia,serif;color:#225e54;margin:7px 0}
.method p{font:14.5px/1.38 Arial,sans-serif;color:#43534f;}
.edit-panel{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:10px;padding:6px 8px;border-left:2px solid #c88647;background:#faf0e1}
.edit-panel>span{font:700 9px Arial,sans-serif;color:#94501c;letter-spacing:.07em}
.edit-panel div{font:17px Georgia,serif}.edit-panel code{font:13px monospace;color:#8f592c}
.edit-panel small{font:11px Arial,sans-serif;color:#2b766a}
.trace-progress{display:flex;gap:4px;margin-top:13px}.trace-progress i{display:block;width:15px;height:4px;background:#d4e2db}.trace-progress i.done{background:#6c9f91}
.trace-foot{grid-column:1/-1;display:flex;gap:13px;align-items:center;color:#5b6d65;font:11px Arial,sans-serif}
.trace-foot span{display:inline-flex;gap:5px;align-items:center}.trace-foot small{margin-left:auto;font:italic 11px Arial,sans-serif}
.trace-foot i{height:6px;width:8px;background:#77a69a}.trace-foot span:nth-child(2) i{background:#d1975e}
.block.transformer rect{fill:#f6eee1;stroke:#c09d6f}
.block.transformer.current rect{fill:#f2d3a6;stroke:#9e662e}
.block.mamba rect{fill:#efecf4;stroke:#aa9ebc}
.block.mamba.current rect{fill:#d9d0e7;stroke:#77658b}
@media print{button{display:none}}
@media(prefers-reduced-motion:reduce){.packet,.token-line i.scan{animation:none}}
</style>
