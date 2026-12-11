<script setup>
import { computed, ref, watch } from 'vue'
import { useSlideContext } from '@slidev/client/context.ts'

const props = defineProps({ step: Number, cues: Array, section: String })
const { $nav, $page, $renderContext } = useSlideContext()
const last = computed(() => props.cues.length - 1)
const active = computed(() => Math.max(0, Math.min(props.step || 0, last.value)))
const visible = computed(() => $nav.value.currentSlideNo === $page.value && ['slide','presenter'].includes($renderContext.value) && !$nav.value.isPrintMode)
const playing = ref(false)
watch([playing, visible, active], ([run, shown, step], _, cleanup) => {
  if (!shown || step === last.value) { playing.value = false; return }
  if (!run) return
  const timer = setTimeout(() => $nav.value.go($page.value, step + 1), 8500)
  cleanup(() => clearTimeout(timer))
})
async function toggle(event) {
  event.currentTarget.blur()
  if (active.value === last.value) await $nav.value.go($page.value, 0)
  playing.value = !playing.value
}
</script>
<template>
  <div class="studio">
    <div class="studio-head"><b>{{ section }}</b><div class="beats" aria-hidden="true"><i v-for="(_,i) in cues" :key="i" :class="{lit:i<=active}"/></div>
      <button v-if="visible" type="button" @pointerdown.stop @click.stop="toggle" @keydown.enter.stop @keydown.space.stop>{{ playing ? 'Ⅱ  Pause' : active === last ? '↺  Replay' : '▶  Play' }}</button></div>
    <slot :step="active"/>
    <div class="explain" aria-live="polite"><b>{{ cues[active][0] }}</b><span>{{ cues[active][1] }}</span></div>
  </div>
</template>
