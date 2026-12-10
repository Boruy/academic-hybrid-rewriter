<script setup>
const labels = ['BOS', 'We', 'get', 'access']
const scores = [[0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 2, 0], [0, 2, 1, 1]]
const weights = scores.map((row, t) => {
  const mass = row.map((score, j) => j <= t ? Math.exp(score) : 0)
  const total = mass.reduce((a, b) => a + b, 0)
  return mass.map(value => value / total)
})
defineProps({ query: { type: Number, default: 2 } })
</script>

<template>
  <div class="attention-grid" aria-label="Causal attention weights. Rows are queries, columns are keys.">
    <small>Q ↓ K →</small><small v-for="name in labels" :key="name">{{ name }}</small>
    <template v-for="(row, i) in weights" :key="i">
      <b>{{ labels[i] }}</b>
      <span v-for="(w,j) in row" :key="j" :class="{current:i===query,masked:j>i}"
        :style="j<=i ? { backgroundColor: 'rgba(46,135,110,' + (0.12 + 0.55*w) + ')' } : {}">
        {{ j > i ? '×' : w.toFixed(2) }}
      </span>
    </template>
  </div>
</template>

<style scoped>
.attention-grid{display:grid;grid-template-columns:62px repeat(4,1fr);align-items:center;gap:3px;margin:13px 0;font:15px/1.3 Consolas,monospace;text-align:center}
.attention-grid small{font-size:12px}.attention-grid b{text-align:left;font-size:13px}
.attention-grid span{padding:5px 0;border:1px solid transparent;color:#163f35}
.attention-grid .current{border-color:#31765e;font-weight:bold}
.attention-grid .masked{color:#888;background:repeating-linear-gradient(135deg,#f5f5ee 0 4px,#e8eae3 4px 5px)}
</style>
