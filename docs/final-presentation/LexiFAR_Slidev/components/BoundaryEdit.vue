<script setup>
import {computed} from 'vue'
const props=defineProps({step:Number})
const anchors=['We','get','.','EOS']
const base=[1.1,.6,.8,.4]
const support=[.1,1.2,.2,0]
const emitted=['BOS','start 1','stop 2','␠gain','EOS']
const count=computed(()=>[1,2,3,4,5][props.step]||1)
</script>
<template>
<svg class="stage" viewBox="0 0 980 250" role="img" aria-label="Boundary logits receive source evidence; an ordered program is emitted and applied to the original word range">
  <text x="25" y="26" class="micro">START BOUNDARY  /  SCORE + SOURCE SUPPORT</text>
  <text x="25" y="54" class="micro">Boundary</text><text x="121" y="54" class="micro">Anchor</text><text x="257" y="54" class="micro">Start-step logit</text>
  <g v-for="(name,i) in anchors" :key="name" :transform="'translate(0 '+(72+i*38)+')'">
    <text x="35" y="17" class="num" :class="{amber:i===1&&step>=1}">{{i}}</text>
    <text x="124" y="17" :class="{amber:i===1&&step>=1}">{{name}}</text>
    <rect x="221" y="5" :width="base[i]*77" height="13" rx="3" fill="#97c8b6"/>
    <rect :x="221+base[i]*77" y="5" :width="step>=1?support[i]*77:0" height="13" rx="2" fill="#f2b477" class="build"/>
    <text x="395" y="18" class="num">{{(base[i]+(step>=1?support[i]:0)).toFixed(1)}}</text>
  </g>
  <path d="M461 18 V230" stroke="#52716d"/>
  <path d="M439 118 Q478 118 480 111 H583 Q621 111 621 97" fill="none" stroke="#e5ae78" stroke-width="2" pathLength="1" class="draw" :class="{on:step>=1}"/>
  <text x="489" y="26" class="micro">P4  /  ONE SYMBOL PER DECODE STEP</text>
  <g v-for="(sym,i) in emitted" :key="i" class="move" :style="{transform:'translate('+(489+i*91)+'px,'+(i<count?56:72)+'px)',opacity:i<count?1:.14}">
    <rect width="84" height="40" rx="6" :class="[i===count-1?'focus':'tile']"/><text x="42" y="26" text-anchor="middle">{{i<count?sym:'·'}}</text>
  </g>
  <path d="M531 101 V116 H893 V101" class="line draw" pathLength="1" :class="{on:step>=2}"/>
  <text x="713" y="141" text-anchor="middle" class="micro">Feed each symbol back through the cached model</text>
  <text x="490" y="177" class="micro">{{step>=4?'RENDERED SENTENCE':'ORIGINAL WORD UNITS'}}</text>
  <text x="490" y="219" class="large">We</text>
  <g class="move" :style="{opacity:step>=4?0:1,transform:'translateY('+(step>=4?-22:0)+'px)'}">
    <rect x="548" y="186" width="84" height="43" rx="6" :class="step>=2?'focus':'tile'"/>
    <text x="590" y="216" text-anchor="middle" class="large">get</text>
  </g>
  <g class="move" :style="{opacity:step>=4?1:0,transform:'translateY('+(step>=4?0:23)+'px)'}">
    <text x="590" y="218" text-anchor="middle" class="large amber">gain</text>
  </g>
  <text x="647" y="219" class="large">access.</text>
</svg>
</template>
