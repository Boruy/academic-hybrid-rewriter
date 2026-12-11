<script setup>
defineProps({ step:Number })
const tokens=['BOS','We','␠get','␠access','.','EOS']
const ids=[1,448,1570,3065,17,2]
const sources=[[3,-2,1],[1,2,-1],[-1,0,1]]
const labels=['Token  [1570]','Position  [2]','Source  [0]']
const result=sources[0].map((_,j)=>sources.reduce((s,row)=>s+row[j],0))
</script>
<template>
<svg class="stage" viewBox="0 0 980 250" role="img" aria-label="Six input IDs, three aligned embedding rows and the destination tensor">
  <g v-for="(piece,i) in tokens" :key="piece" :transform="'translate('+(26+i*155)+' 8)'">
    <rect width="144" height="46" rx="7" :class="i===2?'focus':'tile'"/>
    <text x="10" y="29" :class="{amber:i===2}">{{ piece }}</text><text x="132" y="29" text-anchor="end" class="micro">{{ ids[i] }}</text>
  </g>
  <path class="line draw" :class="{on:step>=1}" pathLength="1" d="M402 55 V69 H178 Q161 69 161 85"/>
  <text x="28" y="86" class="micro">LOOKUP TABLES</text>
  <g v-for="(row,r) in sources" :key="r">
    <text x="28" :y="121+r*47">{{ labels[r] }}</text>
    <g v-for="(v,c) in row" :key="c" class="move" :style="{transform:'translate('+(210+c*62)+'px,'+(96+r*47)+'px)',opacity:step>=1?1:.12}">
      <rect width="54" height="34" rx="5" class="tile"/><text x="27" y="24" text-anchor="middle" class="num">{{ v }}</text>
    </g>
  </g>
  <g v-if="step===2" aria-hidden="true">
    <g v-for="(row,r) in sources" :key="r">
      <circle v-for="(_,c) in row" :key="c" r="4" fill="#ffc183" class="summand"
        :style="{'--from-x':(237+c*62)+'px','--from-y':(112+r*47)+'px','--to-x':(486+c*36)+'px','--delay':(c*170+r*80)+'ms'}"/>
    </g>
  </g>
  <g class="move" :style="{opacity:step>=2?1:.18}">
    <text x="424" y="160" class="large amber">Σ</text><text x="475" y="126" class="micro">SUM BY CHANNEL</text>
    <text x="475" y="161" class="num amber">[{{ result.join(', ') }}, …]</text>
    <text x="475" y="194" class="micro">Channel 1: 3 + 1 − 1</text>
  </g>
  <g v-for="(v,c) in result" :key="c" class="move" :style="{transform:'translate('+(step>=3?787+c*42:477+c*36)+'px,'+(step>=3?144:155)+'px)',opacity:step>=3?1:0}">
    <rect width="38" height="21" rx="3" fill="#f2b175"/><text x="19" y="16" text-anchor="middle" style="fill:#203435;font:bold 14px Consolas">{{v}}</text>
  </g>
  <text x="703" y="82" class="micro">H⁽⁰⁾ · [1, 6, 192]</text>
  <g v-for="(name,i) in tokens" :key="name" :transform="'translate(703 '+(94+i*25)+')'">
    <text x="0" y="15" class="micro">{{ name }}</text>
    <rect v-for="j in 4" :key="j" :x="84+(j-1)*42" width="38" height="21" rx="3" :fill="i===2?'none':'#375654'" :stroke="i===2?'#cb9d69':'none'"/>
    <text v-if="i===2" x="231" y="16" class="micro">…</text>
  </g>
</svg>
</template>
