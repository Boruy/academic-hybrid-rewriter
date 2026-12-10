<script setup>
import { computed } from 'vue'

const props = defineProps({ step: { type: Number, default: 0 } })
// IDs are v4 vocabulary entries. Coordinates are small, authored examples.
const tokens = [
  ['[BOS]', 1, [2, 0, -1]], ['We', 448, [1, 2, 0]],
  ['␠get', 1570, [3, -2, 1]], ['␠access', 3065, [0, 4, -2]],
  ['.', 17, [1, 0, 2]], ['[EOS]', 2, [-1, 1, 3]],
]
const positions = [[0,1,0], [1,0,1], [1,2,-1], [0,-1,1], [1,0,0], [0,0,1]]
const segment = [-1, 0, 1]
const row = computed(() => [1, 2, 3][Math.min(props.step, 2)])
function sumAt(index) {
  return tokens[index][2].map((v, j) => v + positions[index][j] + segment[j])
}
</script>

<template>
  <div class="lookup">
    <div class="input-tape">
      <div v-for="([piece, id], i) in tokens" :key="id" :class="{ selected: i === row }">
        <small>t = {{ i }}</small><b>{{ piece }}</b><span>{{ id }}</span>
      </div>
    </div>
    <div class="columns">
      <section>
        <h3>Three lookups at position {{ row }}</h3>
        <div v-for="([name, values]) in [
          ['token [' + tokens[row][1] + ']', tokens[row][2]],
          ['position [' + row + ']', positions[row]],
          ['source [0]', segment],
          ['sum', sumAt(row)]
        ]" :key="name" class="vector">
          <b>{{ name }}</b><span v-for="(v,j) in values" :key="j">{{ v }}</span><em>…</em>
        </div>
      </section>
      <section>
        <h3>Hidden tensor H⁽⁰⁾ <small>[1, 6, 192]</small></h3>
        <div v-for="([piece],i) in tokens" :key="piece" :class="['matrix-row',{selected:i===row}]">
          <b>{{ piece }}</b><span v-for="(v,j) in sumAt(i)" :key="j">{{ v }}</span><em>…</em>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.lookup{color:#203e38;margin:16px 0;font:16px/1.25 "Segoe UI",sans-serif}
.input-tape{display:grid;grid-template-columns:repeat(6,1fr);gap:5px}
.input-tape>div{display:grid;gap:3px;background:#e6eee8;padding:8px 12px;border-top:3px solid #a9beb2}
.input-tape small,.columns h3 small{font:12px/1.25 monospace}
.input-tape b,.input-tape span,.vector,.matrix-row{font-family:Consolas,monospace}
.input-tape .selected,.matrix-row.selected{background:#ffe2bc;color:#6d3912;border-color:#c47532}
.columns{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:16px}
.columns section{padding:12px 16px;border:1px solid #c5d5c9}
.columns h3{display:flex;justify-content:space-between;align-items:center;font:600 17px "Segoe UI",sans-serif;margin:0 0 10px}
.columns h3 small{color:#35665b}
.vector,.matrix-row{display:grid;grid-template-columns:1fr repeat(3,40px) 24px;align-items:center;text-align:center}
.vector{padding:7px 3px}.vector:last-child{border-top:1px solid #86a599;color:#1a6556;font-weight:bold}
.matrix-row{padding:2px 4px}.matrix-row:nth-child(even):not(.selected){background:#edf2eb}
.vector b,.matrix-row b{text-align:left;font-size:14px}.vector em,.matrix-row em{color:#778d81}
</style>
