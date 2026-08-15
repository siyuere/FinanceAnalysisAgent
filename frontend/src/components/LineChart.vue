<script setup lang="ts">
import { computed, ref } from 'vue'

export interface Series {
  name: string
  color: string
  values: number[] // one per x tick, in [0, 1]
}

const props = defineProps<{
  series: Series[]
  labels: string[] // short x-axis tick labels, one per point
  fullLabels?: string[] // long labels for the tooltip header
}>()

// Fixed 0..100% band — every metric here is a rate, and a shared axis makes
// runs comparable across both charts.
const W = 560
const H = 220
const PAD = { top: 16, right: 74, bottom: 30, left: 40 }
const plotW = W - PAD.left - PAD.right
const plotH = H - PAD.top - PAD.bottom

const n = computed(() => props.labels.length)

function x(i: number): number {
  if (n.value <= 1) return PAD.left + plotW / 2
  return PAD.left + (i / (n.value - 1)) * plotW
}
function y(v: number): number {
  return PAD.top + (1 - v) * plotH
}

function path(values: number[]): string {
  return values
    .map((v, i) => `${i === 0 ? 'M' : 'L'} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`)
    .join(' ')
}

const gridLines = [0, 0.25, 0.5, 0.75, 1]

// Hover crosshair + tooltip.
const hoverIndex = ref<number | null>(null)
const svgEl = ref<SVGSVGElement | null>(null)

function onMove(e: MouseEvent) {
  const rect = svgEl.value?.getBoundingClientRect()
  if (!rect || n.value === 0) return
  const px = ((e.clientX - rect.left) / rect.width) * W
  // Nearest tick.
  let best = 0
  let bestD = Infinity
  for (let i = 0; i < n.value; i++) {
    const d = Math.abs(x(i) - px)
    if (d < bestD) {
      bestD = d
      best = i
    }
  }
  hoverIndex.value = best
}
function onLeave() {
  hoverIndex.value = null
}

const pct = (v: number) => `${Math.round(v * 100)}%`

// Tooltip box placement (flip side near the right edge).
const tipLeft = computed(() => {
  if (hoverIndex.value === null) return 0
  const xp = x(hoverIndex.value)
  return xp > PAD.left + plotW * 0.6 ? xp - 128 : xp + 10
})
</script>

<template>
  <div class="chart">
    <svg
      ref="svgEl"
      :viewBox="`0 0 ${W} ${H}`"
      class="svg"
      role="img"
      @mousemove="onMove"
      @mouseleave="onLeave"
    >
      <!-- gridlines + y labels -->
      <g class="grid">
        <template v-for="g in gridLines" :key="g">
          <line :x1="PAD.left" :x2="W - PAD.right" :y1="y(g)" :y2="y(g)" />
          <text :x="PAD.left - 8" :y="y(g) + 3" class="ytick">{{ pct(g) }}</text>
        </template>
      </g>

      <!-- x labels -->
      <g>
        <text
          v-for="(lab, i) in labels"
          :key="i"
          :x="x(i)"
          :y="H - 10"
          class="xtick"
        >
          {{ lab }}
        </text>
      </g>

      <!-- crosshair -->
      <line
        v-if="hoverIndex !== null"
        class="crosshair"
        :x1="x(hoverIndex)"
        :x2="x(hoverIndex)"
        :y1="PAD.top"
        :y2="PAD.top + plotH"
      />

      <!-- series -->
      <g v-for="s in series" :key="s.name">
        <path :d="path(s.values)" :stroke="s.color" class="line" />
        <circle
          v-for="(v, i) in s.values"
          :key="i"
          :cx="x(i)"
          :cy="y(v)"
          :r="hoverIndex === i ? 4.5 : 3"
          :fill="s.color"
          class="dot"
        />
        <!-- direct label at the last point (identity without relying on color alone) -->
        <text
          v-if="s.values.length"
          :x="x(s.values.length - 1) + 8"
          :y="y(s.values[s.values.length - 1]) + 3"
          :fill="s.color"
          class="direct-label"
        >
          {{ s.name }}
        </text>
      </g>
    </svg>

    <!-- tooltip -->
    <div
      v-if="hoverIndex !== null"
      class="tooltip"
      :style="{ left: `${(tipLeft / W) * 100}%`, top: '10px' }"
    >
      <div class="tt-head">{{ (fullLabels ?? labels)[hoverIndex] }}</div>
      <div v-for="s in series" :key="s.name" class="tt-row">
        <span class="tt-swatch" :style="{ background: s.color }" />
        <span class="tt-name">{{ s.name }}</span>
        <span class="tt-val">{{ pct(s.values[hoverIndex]) }}</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.chart {
  position: relative;
}

.svg {
  width: 100%;
  height: auto;
  display: block;
}

.grid line {
  stroke: #e1e0d9;
  stroke-width: 1;
}

.ytick {
  fill: #898781;
  font-size: 10px;
  text-anchor: end;
  font-variant-numeric: tabular-nums;
}

.xtick {
  fill: #898781;
  font-size: 10px;
  text-anchor: middle;
}

.line {
  fill: none;
  stroke-width: 2;
  stroke-linejoin: round;
  stroke-linecap: round;
}

.dot {
  stroke: #fff;
  stroke-width: 1.5;
}

.direct-label {
  font-size: 10.5px;
  font-weight: 600;
}

.crosshair {
  stroke: #c3c2b7;
  stroke-width: 1;
  stroke-dasharray: 3 3;
}

.tooltip {
  position: absolute;
  min-width: 120px;
  background: #fff;
  border: 1px solid #e3e5e8;
  border-radius: 8px;
  box-shadow: 0 4px 14px rgba(11, 11, 11, 0.1);
  padding: 8px 10px;
  font-size: 12px;
  pointer-events: none;
}

.tt-head {
  font-weight: 600;
  color: #1f2328;
  margin-bottom: 5px;
  white-space: nowrap;
}

.tt-row {
  display: flex;
  align-items: center;
  gap: 6px;
  line-height: 1.7;
}

.tt-swatch {
  width: 9px;
  height: 9px;
  border-radius: 2px;
  flex-shrink: 0;
}

.tt-name {
  color: #52514e;
}

.tt-val {
  margin-left: auto;
  font-weight: 600;
  color: #1f2328;
  font-variant-numeric: tabular-nums;
}
</style>
