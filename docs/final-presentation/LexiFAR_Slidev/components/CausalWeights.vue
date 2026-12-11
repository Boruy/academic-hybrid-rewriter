<script setup>
defineProps({ step:Number })
const names=['BOS','We','get','access']
const scores=[0,1,2]
const mass=scores.map(Math.exp)
const total=mass.reduce((a,b)=>a+b,0)
const weights=mass.map(x=>x/total)
const values=[1,2,4]
const mixed=weights.reduce((s,w,i)=>s+w*values[i],0)
</script>
<template>
<svg class="stage" viewBox="0 0 980 250" role="img" aria-label="Recurrent state and edit feedback followed by one masked attention query">
  <text x="26" y="25" class="micro">BLOCKS 1–2  /  TANH RNN</text>
  <text x="486" y="25" class="micro">BLOCKS 3–4  /  CAUSAL SELF-ATTENTION</text>
  <path d="M457 18 V230" stroke="#52716d"/>
  <g v-for="(name,i) in ['We','get']" :key="name" :transform="'translate('+(35+i*232)+' 47)'">
    <rect width="130" height="52" rx="8" :class="i?'focus':'tile'"/><text x="65" y="33" text-anchor="middle" class="large">{{name}}</text>
  </g>
  <path d="M168 73 H262" class="line"/><circle r="6" cy="73" fill="#ffc285" class="move" :style="{transform:'translateX('+(step?254:171)+'px)'}"/>
  <text x="27" y="137" class="num mint">tanh(0.60 + 0.20) ≈ 0.664</text>
  <text x="28" y="164" class="micro">Input contribution + previous-state contribution</text>
  <g class="move" :style="{opacity:step>=1?1:.18}">
    <text x="28" y="198">P1 / P2 edit feedback</text>
    <rect x="28" y="213" width="230" height="12" rx="3" fill="#45605b"/>
    <rect x="28" y="213" :width="step>=1?184:0" height="12" rx="3" fill="#f2b27a" class="build"/>
    <text x="273" y="225" class="micro">P(EDIT) = 0.80</text>
  </g>
  <g v-for="(name,i) in names" :key="name" :transform="'translate('+(490+i*116)+' 47)'">
    <rect width="105" height="49" rx="7" :class="i===2?'focus':'tile'"/>
    <text x="52" y="31" text-anchor="middle">{{name}}</text>
    <rect x="6" y="116" width="92" height="7" fill="#42615e"/>
    <rect x="6" y="116" :width="step>=3 && i<3?92*weights[i]:0" height="7" fill="#f4bd80" class="build"/>
    <text x="52" y="96" text-anchor="middle" class="num" :class="{amber:i===2}">{{step<2?'·':i===3?'−∞':step===2?scores[i]:weights[i].toFixed(2)}}</text>
    <path v-if="i===3" d="M8 6 L97 44 M97 6 L8 44" stroke="#e4aa7b" stroke-width="2" pathLength="1" class="draw" :class="{on:step>=2}"/>
  </g>
  <text x="490" y="197" class="micro">{{step>=3?'One value coordinate per visible key: 1, 2, 4':'The query at get can see BOS, We and itself.'}}</text>
  <text v-if="step>=3" x="490" y="227" class="num mint appear">Weighted value ≈ {{mixed.toFixed(2)}}</text>
</svg>
</template>
