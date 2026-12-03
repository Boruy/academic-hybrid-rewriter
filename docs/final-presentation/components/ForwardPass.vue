<script setup>
import { computed } from 'vue'

const props = defineProps({ step: { type: Number, default: 0 } })
const layers = ['tanh RNN', 'tanh RNN', 'Transformer', 'Transformer', 'Mamba', 'Mamba']
const center = index => 94 + 160 * index
const features = [0, 1, 3, 5]
const lanes = [370, 395, 420, 445]
const descriptions = [
  ['Embed the source', 'Add token, position and segment embeddings at each input position.'],
  ['Locate a possible edit', 'P1 reads the first recurrent features and scores “get” as a possible edit.'],
  ['Pass a word-choice signal', 'E1 guides the second recurrent layer. P2 weighs candidates such as “gain”.'],
  ['Read the prefix', 'E2 enters the first Transformer. Each position attends to its prefix.'],
  ['Refine the guide', 'The second Transformer supplies F3. P3 predicts an auxiliary rewrite and produces E3.'],
  ['Update the sequence state', 'The first Mamba block takes the E3-guided features and updates its state across positions.'],
  ['Read the deepest features', 'The second Mamba block produces the sequence features used to compute F4.'],
  ['Fuse four views', 'At each position, concatenate F1–F4 and project from 4d to d.'],
  ['Apply the edit', 'P4 decodes a range and payload. The renderer replaces “get” with “gain” and copies the rest.'],
]
const featurePaths = features.map((layer, i) =>
  `M ${center(layer)} 116 C ${center(layer)} 162 ${lanes[i]} 151 ${lanes[i]} 203`)
const hops = layers.map((_, i) => i === 0 ? 'M 94 37 H 18 V 93 H 31' :
  `M ${center(i - 1) + 63} 93 H ${center(i) - 63}`)
const exitPath = 'M 515 226 H 594'
const active = computed(() => Math.max(0, Math.min(8, props.step)))
const moving = computed(() => active.value === 7 ? featurePaths :
  active.value === 8 ? [exitPath] : active.value ? [hops[active.value - 1]] : [])
</script>

<template>
  <div class="trace">
    <svg viewBox="0 0 990 269" role="img" :aria-label="descriptions[active].join('. ')">
      <text x="31" y="27" class="caption">SOURCE</text>
      <text x="113" y="28" class="source">We <tspan class="word">get</tspan> access to 7,000 records.</text>
      <path v-for="(path, i) in hops" :key="path" :d="path" class="wire" :class="{ sent: active >= i + 1 }" />
      <path v-for="(path, i) in featurePaths" :key="path" :d="path" class="wire" :class="{ fused: active >= 7 }" />
      <path :d="exitPath" class="wire" :class="{ sent: active >= 8 }" />
      <g v-for="(name, i) in layers" :key="i" :class="['layer', 'family-' + Math.floor(i / 2)]" :transform="`translate(${center(i)}, 93)`">
        <text y="-34" text-anchor="middle" class="caption">LAYER {{ i + 1 }}</text>
        <rect x="-63" y="-23" width="126" height="46" rx="7" :class="['block', { visited: active > i, current: active === i + 1 }]" />
        <path d="M -45 -23 H 45" class="family-line" />
        <text y="6" text-anchor="middle" class="node" :class="{ lit: active > i }">{{ name }}</text>
      </g>
      <g v-for="(layer, i) in features" :key="layer">
        <text :x="center(layer) + (i > 1 ? 10 : -12)" y="144" class="feature">F{{ i + 1 }}</text>
      </g>
      <g v-for="(layer, i) in [0, 1, 3]" :key="layer">
        <text :x="center(layer) + 80" y="80" text-anchor="middle" class="guide">E{{ i + 1 }}</text>
      </g>
      <rect x="325" y="203" width="190" height="46" rx="7" class="block" :class="{ current: active >= 7 }" />
      <text x="420" y="232" text-anchor="middle" class="node" :class="{ lit: active >= 7 }">Fusion → P4</text>
      <text v-if="active === 8" x="775" y="190" text-anchor="middle" class="guide">REPLACE [1, 2) WITH “ gain”</text>
      <rect x="594" y="203" width="362" height="46" rx="7" class="block" :class="{ current: active === 8 }" />
      <text x="775" y="232" text-anchor="middle" class="node" :class="{ lit: active === 8 }">
        {{ active === 8 ? 'We gain access to 7,000 records.' : 'Edit program → revised sentence' }}
      </text>
      <g :key="active" aria-hidden="true">
        <path v-for="path in moving" :key="path" :d="path" pathLength="100" class="packet" />
      </g>
    </svg>
    <div class="detail" aria-live="polite">
      <div class="progress"><span class="step">{{ String(active).padStart(2, '0') }} / 08</span>
        <div class="ticks" aria-hidden="true"><i v-for="n in 8" :key="n" :class="{ done: n <= active }" /></div>
      </div>
      <div><strong>{{ descriptions[active][0] }}</strong><p>{{ descriptions[active][1] }}</p></div>
    </div>
  </div>
</template>

<style scoped>
.trace { margin-top: 22px; }
svg { display: block; width: 100%; background-color: #302733; background-image: radial-gradient(#52434f .8px, transparent .8px); background-size: 14px 14px; border: 1px solid #77616d; border-radius: 8px; }
.family-0 { --family: #fbbe99; }
.family-1 { --family: #cbc0fa; }
.family-2 { --family: #9bd9c8; }
.family-line { stroke: var(--family); stroke-width: 3; }
.source .word { fill: #ffc7a2; font-weight: 750; }
.caption, .guide, .feature, .step { font: 650 13px Consolas, monospace; letter-spacing: .06em; }
.caption { fill: #d9cbd0; }
.source, .node { font-size: 17px; font-weight: 620; fill: #eaf5ef; }
.wire, .packet { fill: none; stroke-linecap: round; }
.wire { stroke: #806f80; stroke-width: 2; }
.wire.sent { stroke: #8ecda9; }
.wire.fused { stroke: #c1b4ee; }
.guide { fill: #a4e5bd; }
.feature { fill: #d8c8ff; }
.block { fill: #3d3542; stroke: #8f7c89; }
.block.visited { fill: #544652; }
.block.current { fill: var(--family, #f2c5ab); stroke: #fff1db; }
.current ~ .node.lit { fill: #2e2330; }
.packet { stroke: #fff1a8; stroke-width: 5; stroke-dasharray: 7 101; animation: transmit 1.3s ease-in-out both; }
@keyframes transmit { from { stroke-dashoffset: 7; } to { stroke-dashoffset: -99; } }
.detail { display: grid; grid-template-columns: 100px 1fr; gap: 16px; align-items: baseline; margin-top: 21px; }
.step { color: #f7c6a9; font-size: 16px; }
.ticks { display: flex; gap: 3px; margin-top: 9px; }
.ticks i { width: 8px; height: 4px; background: #725f6c; }
.ticks .done { background: #f7c6a9; }
.detail strong { font: 30px/1.1 Georgia, serif; color: #fff0db; }
.detail p { color: #dfcfce; font-size: 19px; }
@media (prefers-reduced-motion: reduce) { .packet { display: none; } }
</style>
