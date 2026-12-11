<script setup>
defineProps({step:Number})
const taps=['RNN 1','RNN 2','Transformer 2','Mamba 2']
const colors=['#8dbda9','#a9cebd','#edbc86','#c5afd6']
</script>
<template>
<svg class="stage" viewBox="0 0 980 250" role="img" aria-label="One Mamba state update and four feature strips moving into the P4 projection">
  <text x="26" y="26" class="micro">BLOCKS 5–6  /  ONE STATE COORDINATE</text>
  <text x="26" y="66" class="large">What carries forward?</text>
  <text x="26" y="105">Previous state</text><text x="396" y="105" text-anchor="end" class="num mint">0.80</text>
  <rect x="26" y="117" width="370" height="21" rx="5" fill="#34514f"/>
  <rect x="26" y="117" :width="step>=1?148:296" height="21" rx="5" fill="#93cbb3" class="build"/>
  <rect :x="step>=2?174:263" :y="step>=2?117:161" :width="step>=1?111:0" height="21" rx="4" fill="#f2b47a" class="build"/>
  <text x="26" y="180" class="micro">{{step<1?'Selective decay sets how much history survives.':step===1?'Retain 0.40. Write a new contribution of 0.30.':'Updated state = retained history + new input'}}</text>
  <text x="26" y="219" class="num" :class="{amber:step>=2}">{{step>=2?'0.40 + 0.30 = 0.70':step===1?'0.50 × 0.80 = 0.40':'sₜ = decay × sₜ₋₁ + writeₜ'}}</text>
  <path d="M435 19 V233" stroke="#58716d"/>
  <text x="465" y="26" class="micro">FOUR READOUTS  /  SAME TOKEN POSITION</text>
  <g v-for="(tap,i) in taps" :key="tap">
    <text x="465" :y="69+i*35" class="micro">{{tap}}</text>
    <path :d="'M580 '+(63+i*35)+' H620 Q640 '+(63+i*35)+' 658 118 L690 118'" class="line draw" pathLength="1" :class="{on:step>=3}"/>
    <g class="move" :style="{transform:'translate('+(step>=3?681+i*61:584)+'px,'+(step>=3?109:52+i*35)+'px)'}">
      <rect width="58" height="24" rx="4" :fill="colors[i]"/><text x="29" y="17" text-anchor="middle" style="fill:#263634;font:600 14px Consolas">F{{i+1}}</text>
    </g>
  </g>
  <g class="move" :style="{opacity:step>=3?1:.15}">
    <text x="802" y="90" text-anchor="middle">4 × 192 channels</text>
    <path d="M683 141 L769 179 H835 L924 141" fill="none" stroke="#bdabcb"/>
    <rect x="768" y="181" width="68" height="18" rx="4" fill="#d3bce2"/>
    <text x="802" y="224" text-anchor="middle" class="micro">Linear + LayerNorm → 192</text>
  </g>
</svg>
</template>
