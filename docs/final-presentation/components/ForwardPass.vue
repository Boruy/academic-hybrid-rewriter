<script setup>
import { computed, ref, watch } from 'vue'
import { useSlideContext } from '@slidev/client/context.ts'

const props = defineProps({ step: { type: Number, default: 0 } })
const layers = ['tanh RNN', 'tanh RNN', 'Transformer', 'Transformer', 'Mamba', 'Mamba']
// Source tokenization from the frozen v3 byte-level BPE. A visible space
// marks the leading byte-level space in the tokenizer's printed pieces.
const pieces = [
  ['[BOS]', 1], ['We', 281], ['␠get', 1944], ['␠access', 2364],
  ['␠to', 303], ['␠7', 537], [',', 15], ['000', 2672],
  ['␠records', 3975], ['.', 17], ['[EOS]', 2],
]
const center = index => 94 + 160 * index
const features = [0, 1, 3, 5]
const lanes = [370, 395, 420, 445]
const descriptions = [
  ['Read the source', 'Follow one illustrative edit. The source sentence stays available to the renderer.'],
  ['Split into byte-level BPE pieces', 'The v3 tokenizer returns 11 IDs, including BOS and EOS. ␠ indicates a leading space.'],
  ['Embed each position', 'Token, position and source-segment embeddings sum to one 192-dimensional vector per ID.'],
  ['Locate a possible edit', 'P1 reads the first recurrent features and scores “get” as a possible edit.'],
  ['Pass a word-choice signal', 'E1 guides the second recurrent layer. P2 weighs candidates such as “gain”.'],
  ['Read the prefix', 'E2 enters the first Transformer. Each position attends to its prefix.'],
  ['Refine the guide', 'The second Transformer supplies F3. P3 refines the word guide E3 and has an auxiliary sentence target during training.'],
  ['Update the sequence state', 'The first Mamba block takes the E3-guided features and updates its state across positions.'],
  ['Read the deepest features', 'The second Mamba block produces the sequence features used to compute F4.'],
  ['Fuse four views', 'At each position, concatenate F1–F4 and project from 4d to d.'],
  ['Decode an edit program', 'P4 mixes vocabulary and source-copy probabilities. Greedy decoding selects valid boundaries and payload tokens in sequence.'],
  ['Splice the source', 'The range [1, 2) selects the second whole word, including its leading space. Copy the untouched slices around the replacement.'],
  ['Return the candidate', 'The quantity 7,000 survives the protected-expression check in this example. Single-sentence inference returns the rendered sentence.'],
]
const featurePaths = features.map((layer, i) =>
  `M ${center(layer)} 116 C ${center(layer)} 162 ${lanes[i]} 151 ${lanes[i]} 203`)
const hops = layers.map((_, i) => i === 0 ? 'M 94 4 H 18 V 93 H 31' :
  `M ${center(i - 1) + 63} 93 H ${center(i) - 63}`)
const exitPath = 'M 515 226 H 594'
const last = descriptions.length - 1
const active = computed(() => Math.max(0, Math.min(last, props.step)))
const moving = computed(() => {
  if (active.value === 9) return featurePaths
  if (active.value === 10) return [exitPath]
  if (active.value >= 3 && active.value <= 8) return [hops[active.value - 3]]
  return []
})

// Drive the same click state as the arrow keys and presenter view.
const { $nav, $page, $renderContext } = useSlideContext()
const live = computed(() => $nav.value.currentSlideNo === $page.value
  && ['slide', 'presenter'].includes($renderContext.value) && $nav.value.isPrintMode === false)
const playing = ref(false)
watch([playing, live, active], ([run, visible, step], _, onCleanup) => {
  if (!visible || step === last) {
    playing.value = false
    return
  }
  if (!run) return
  const timer = setTimeout(() => {
    if (playing.value && live.value && active.value === step)
      $nav.value.go($page.value, step + 1)
  }, 2400)
  onCleanup(() => clearTimeout(timer))
})
async function togglePlayback() {
  if (active.value === last) await $nav.value.go($page.value, 0)
  playing.value = !playing.value
}
</script>

<template>
  <div class="trace">
    <div class="input-line"><span class="kicker">INPUT</span><b>We <em>get</em> access to 7,000 records.</b>
      <button v-if="live" type="button" @pointerdown.stop @keydown.space.stop @keydown.enter.stop @click.stop="togglePlayback">{{ playing ? 'Pause' : active === last ? 'Replay' : '▶ Play' }}</button>
    </div>
    <div class="prefix" aria-label="Source representation">
      <span class="kicker">{{ active < 1 ? 'TEXT' : active < 2 ? 'BPE / ID' : 'VECTORS' }}</span>
      <div v-if="active === 0" class="words"><span v-for="word in ['We', 'get', 'access', 'to', '7,000', 'records.']" :key="word">{{ word }}</span></div>
      <div v-else class="pieces">
        <div v-for="([piece, id], i) in pieces" :key="id" :class="{ focus: i === 2 }" :style="{ '--i': i }">
          <b>{{ piece }}</b><small>{{ id }}</small>
          <i v-if="active >= 2" :key="active" aria-hidden="true"
            :class="{ scan: [3, 4, 7, 8].includes(active), prefixKey: [5, 6].includes(active) && i <= 2 }" />
        </div>
      </div>
    </div>
    <svg viewBox="0 0 990 260" role="img" :aria-label="descriptions[active].join('. ')">
      <text x="112" y="24" class="caption">{{ active < 2 ? 'SOURCE PREFIX' : active < 9 ? '11 POSITIONS × 192 FEATURES' : 'FOUR READOUTS PER POSITION · 768 → 192' }}</text>
      <path v-for="(path, i) in hops" :key="path" :d="path" class="wire" :class="{ sent: active >= i + 3 }" />
      <path v-for="(path, i) in featurePaths" :key="path" :d="path" class="wire" :class="{ fused: active >= 9 }" />
      <path :d="exitPath" class="wire" :class="{ sent: active >= 10 }" />
      <g v-for="(name, i) in layers" :key="i" :class="['layer', 'family-' + Math.floor(i / 2)]" :transform="`translate(${center(i)}, 93)`">
        <text y="-31" text-anchor="middle" class="caption">LAYER {{ i + 1 }}</text>
        <rect x="-63" y="-23" width="126" height="46" rx="7" :class="['block', { visited: active >= i + 3, current: active === i + 3 }]" />
        <path d="M -45 -23 H 45" class="family-line" />
        <text y="6" text-anchor="middle" class="node" :class="{ lit: active >= i + 3 }">{{ name }}</text>
      </g>
      <g v-for="(layer, i) in features" :key="layer">
        <text :x="center(layer) + (i > 1 ? 10 : -12)" y="144" class="feature" :class="{ collected: active >= layer + 3 }">F{{ i + 1 }}</text>
      </g>
      <g v-for="(layer, i) in [0, 1, 3]" :key="layer">
        <text :x="center(layer) + 80" y="80" text-anchor="middle" class="guide">E{{ i + 1 }}</text>
      </g>
      <rect x="325" y="203" width="190" height="46" rx="7" class="block" :class="{ current: active >= 9 }" />
      <text x="420" y="232" text-anchor="middle" class="node" :class="{ lit: active >= 9 }">Fusion → P4</text>
      <text v-if="active >= 10" x="775" y="190" text-anchor="middle" class="guide">{{ active === 12 ? 'PROTECTED QUANTITY   7,000   ✓' : active === 11 ? 'RENDERED SENTENCE' : 'WHOLE-WORD EDIT PROGRAM' }}</text>
      <rect x="594" y="203" width="362" height="46" rx="7" class="block" :class="{ current: active >= 10 }" />
      <text x="775" y="232" text-anchor="middle" class="node" :class="{ lit: active >= 10 }">
        <template v-if="active >= 11">We <tspan class="replacement">gain</tspan> access to <tspan :class="{ verified: active === 12 }">7,000</tspan> records.</template>
        <template v-else-if="active === 10"><tspan v-for="(part, i) in ['BOS', ' · 1', ' · 2', ' · ␠gain', ' · EOS']" :key="part" class="program-piece" :style="{ '--i': i }">{{ part }}</tspan></template>
        <template v-else>Constrained edit decoder</template>
      </text>
      <g :key="active" aria-hidden="true">
        <path v-for="path in moving" :key="path" :d="path" pathLength="100" class="packet" />
      </g>
    </svg>
    <div class="detail" aria-live="polite">
      <div class="progress"><span class="step">{{ String(active).padStart(2, '0') }} / {{ last }}</span>
        <div class="ticks" aria-hidden="true"><i v-for="n in last" :key="n" :class="{ done: n <= active }" /></div>
      </div>
      <div><strong>{{ descriptions[active][0] }}</strong><p>{{ descriptions[active][1] }}</p></div>
    </div>
  </div>
</template>

<style scoped>
.trace { margin-top: 13px; }
.input-line, .prefix { display: flex; align-items: center; gap: 14px; }
.input-line { min-height: 38px; }
.input-line b { font: 24px Georgia, serif; }
.input-line em { color: #ffd4b4; }
.input-line button { margin-left: auto; border: 1px solid #aa8898; border-radius: 20px; padding: 4px 15px; font: 600 15px/1.4 "Segoe UI", sans-serif; color: #fff0db; background: #493541; cursor: pointer; }
.input-line button:focus-visible { outline: 2px solid #ffe4a8; }
.prefix { min-height: 71px; margin: 1px 0 5px; }
.kicker { flex: 0 0 78px; color: #e1b9ad; font: 650 13px Consolas, monospace; }
.words, .pieces { display: flex; gap: 6px; align-items: center; }
.words span { padding: 5px 10px; border-bottom: 1px solid #987a85; font: 22px Georgia, serif; }
.pieces > div { position: relative; padding: 4px 8px; min-width: 40px; background: #453542; border: 1px solid #705968; border-radius: 4px; text-align: center; animation: arrive .32s both; animation-delay: calc(var(--i) * 35ms); }
.pieces b, .pieces small { display: block; font: 15px/1.22 Consolas, monospace; }
.pieces small { font-size: 12px; color: #e0cdd3; }
.pieces .focus { border-color: #ffc7a2; color: #ffc7a2; }
.pieces i { display: block; height: 5px; margin: 3px 0 0; background: repeating-linear-gradient(90deg,#aecfc1 0 3px, transparent 3px 5px); animation: arrive .4s both; animation-delay: calc(var(--i) * 35ms); }
@keyframes arrive { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: none; } }
.pieces i.scan { animation: scan .5s ease both; animation-delay: calc(var(--i) * 90ms); }
@keyframes scan { 0%, 100% { opacity: .6; } 50% { box-shadow: 0 0 6px 2px #f7c6a9; opacity: 1; } }
.pieces i.prefixKey { background: #cbc0fa; }
.program-piece { animation: decoded .25s both; animation-delay: calc(var(--i) * 220ms); }
@keyframes decoded { from { opacity: 0; } to { opacity: 1; } }
.replacement { fill: #6e2036; font-weight: 800; animation: decoded .5s both; }
.verified { text-decoration: underline; font-weight: 800; }
@media print { .input-line button { display: none; } }
svg { display: block; width: 100%; background-color: #302733; background-image: radial-gradient(#52434f .8px, transparent .8px); background-size: 14px 14px; border: 1px solid #77616d; border-radius: 8px; }
.family-0 { --family: #fbbe99; }
.family-1 { --family: #cbc0fa; }
.family-2 { --family: #9bd9c8; }
.family-line { stroke: var(--family); stroke-width: 3; }

.caption, .guide, .feature, .step { font: 650 13px Consolas, monospace; letter-spacing: .06em; }
.caption { fill: #d9cbd0; }
.node { font-size: 17px; font-weight: 620; fill: #eaf5ef; }
.wire, .packet { fill: none; stroke-linecap: round; }
.wire { stroke: #806f80; stroke-width: 2; }
.wire.sent { stroke: #8ecda9; }
.wire.fused { stroke: #c1b4ee; }
.guide { fill: #a4e5bd; }
.feature { fill: #c3b1c2; }
.feature.collected { fill: #e1d1ff; font-weight: 800; }
.block { fill: #3d3542; stroke: #8f7c89; }
.block.visited { fill: #544652; }
.block.current { fill: var(--family, #f2c5ab); stroke: #fff1db; }
.current ~ .node.lit { fill: #2e2330; }
.packet { stroke: #fff1a8; stroke-width: 5; stroke-dasharray: 7 101; animation: transmit 1.3s ease-in-out both; }
@keyframes transmit { from { stroke-dashoffset: 7; } to { stroke-dashoffset: -99; } }
.detail { display: grid; grid-template-columns: 100px 1fr; gap: 16px; align-items: baseline; margin-top: 10px; }
.step { color: #f7c6a9; font-size: 16px; }
.ticks { display: flex; gap: 3px; margin-top: 9px; }
.ticks i { width: 5px; height: 4px; background: #725f6c; }
.ticks .done { background: #f7c6a9; }
.detail strong { font: 30px/1.1 Georgia, serif; color: #fff0db; }
.detail p { color: #dfcfce; font-size: 19px; }
@media (prefers-reduced-motion: reduce) {
  .packet { display: none; }
  .pieces > div, .pieces i, .pieces i.scan, .program-piece, .replacement { animation: none; }
}
</style>
