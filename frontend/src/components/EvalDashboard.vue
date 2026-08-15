<script setup lang="ts">
import { computed, onMounted } from 'vue'
import { useEvalStore } from '@/stores/eval'
import LineChart, { type Series } from '@/components/LineChart.vue'

const store = useEvalStore()

onMounted(() => {
  if (!store.loaded) store.load()
})

// Validated categorical hues (dataviz palette): blue = strict metric, aqua = lenient.
const BLUE = '#2a78d6'
const AQUA = '#1baf7a'

const shortLabels = computed(() => store.runs.map((r) => r.version.split('-')[0]))
const fullLabels = computed(() =>
  store.runs.map((r) => `${r.version} · ${r.created_at.slice(0, 10)}`)
)

const extractionSeries = computed<Series[]>(() => [
  { name: 'Exact', color: BLUE, values: store.runs.map((r) => r.extraction.exact_rate) },
  { name: 'Within tol.', color: AQUA, values: store.runs.map((r) => r.extraction.tolerance_rate) },
])

const faithfulnessSeries = computed<Series[]>(() => [
  { name: 'Faithful', color: BLUE, values: store.runs.map((r) => r.qa_faithfulness.faithfulness) },
  { name: 'Relevant', color: AQUA, values: store.runs.map((r) => r.qa_faithfulness.relevance) },
])

interface Tile {
  label: string
  value: number
  delta: number | null
  spark: number[]
  hint: string
}

const tiles = computed<Tile[]>(() => {
  const latest = store.latest
  const prev = store.previous
  if (!latest) return []
  const d = (cur: number, p?: number) => (p === undefined ? null : cur - p)
  return [
    {
      label: 'Extraction · exact',
      value: latest.extraction.exact_rate,
      delta: d(latest.extraction.exact_rate, prev?.extraction.exact_rate),
      spark: store.runs.map((r) => r.extraction.exact_rate),
      hint: 'Extracted figure equals XBRL to the cent',
    },
    {
      label: 'Extraction · within tol.',
      value: latest.extraction.tolerance_rate,
      delta: d(latest.extraction.tolerance_rate, prev?.extraction.tolerance_rate),
      spark: store.runs.map((r) => r.extraction.tolerance_rate),
      hint: `Within ±${((latest.extraction.tolerance ?? 0.01) * 100).toFixed(0)}% of XBRL`,
    },
    {
      label: 'Q&A faithfulness',
      value: latest.qa_faithfulness.faithfulness,
      delta: d(latest.qa_faithfulness.faithfulness, prev?.qa_faithfulness.faithfulness),
      spark: store.runs.map((r) => r.qa_faithfulness.faithfulness),
      hint: 'Judge score: claims grounded in retrieved context',
    },
    {
      label: 'Answers fully supported',
      value: latest.qa_faithfulness.supported_rate,
      delta: d(latest.qa_faithfulness.supported_rate, prev?.qa_faithfulness.supported_rate),
      spark: store.runs.map((r) => r.qa_faithfulness.supported_rate),
      hint: 'Answers with zero unsupported claims',
    },
  ]
})

const pct = (v: number) => `${Math.round(v * 100)}%`
const signedPct = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(v * 100))} pt`

// Sparkline path for a tile (0..1 values).
function sparkPath(vals: number[]): string {
  if (vals.length < 2) return ''
  const w = 100
  const h = 26
  return vals
    .map((v, i) => {
      const px = (i / (vals.length - 1)) * w
      const py = h - v * (h - 4) - 2
      return `${i === 0 ? 'M' : 'L'} ${px.toFixed(1)} ${py.toFixed(1)}`
    })
    .join(' ')
}

// Per-run delta helper for the table (vs the previous run).
function rowDelta(i: number, get: (r: (typeof store.runs)[number]) => number): number | null {
  if (i === 0) return null
  return get(store.runs[i]) - get(store.runs[i - 1])
}

function configSummary(cfg: Record<string, string | number>): string {
  const parts: string[] = []
  if (cfg.retrieval) parts.push(String(cfg.retrieval))
  if (cfg.extraction_style) parts.push(`extract:${cfg.extraction_style}`)
  if (cfg.synthesis_guard) parts.push(String(cfg.synthesis_guard))
  return parts.join(' · ')
}
</script>

<template>
  <div class="dash">
    <div v-if="store.loading" class="notice">Loading eval runs…</div>
    <div v-else-if="store.error" class="notice err">Failed to load: {{ store.error }}</div>
    <div v-else-if="!store.runs.length" class="notice">
      No eval runs yet. Run <code>run_versioned_eval(...)</code> to record one.
    </div>

    <template v-else>
      <div class="intro">
        <div>
          <h2>Evaluation over versioned runs</h2>
          <p>
            Extraction accuracy vs XBRL ground truth and Q&amp;A faithfulness, tracked across
            {{ store.runs.length }} runs — so a prompt or retrieval change reads as a measured delta.
          </p>
        </div>
        <div v-if="store.latest" class="latest-chip">
          latest <strong>{{ store.latest.version }}</strong>
          <span class="dim">{{ store.latest.created_at.slice(0, 10) }}</span>
        </div>
      </div>

      <!-- KPI row -->
      <div class="tiles">
        <div v-for="t in tiles" :key="t.label" class="tile" :title="t.hint">
          <div class="tile-label">{{ t.label }}</div>
          <div class="tile-value-row">
            <span class="tile-value">{{ pct(t.value) }}</span>
            <span
              v-if="t.delta !== null && t.delta !== 0"
              class="delta"
              :class="t.delta > 0 ? 'up' : 'down'"
            >
              {{ t.delta > 0 ? '▲' : '▼' }} {{ signedPct(t.delta) }}
            </span>
            <span v-else-if="t.delta === 0" class="delta flat">— 0 pt</span>
          </div>
          <svg class="spark" viewBox="0 0 100 26" preserveAspectRatio="none">
            <path :d="sparkPath(t.spark)" />
          </svg>
        </div>
      </div>

      <!-- Charts -->
      <div class="charts">
        <section class="card">
          <div class="card-head">
            <h3>Extraction accuracy vs XBRL</h3>
            <span class="card-sub">share of gold facts matched</span>
          </div>
          <LineChart :series="extractionSeries" :labels="shortLabels" :full-labels="fullLabels" />
        </section>

        <section class="card">
          <div class="card-head">
            <h3>Q&amp;A faithfulness</h3>
            <span class="card-sub">LLM-judge score vs retrieved context</span>
          </div>
          <LineChart :series="faithfulnessSeries" :labels="shortLabels" :full-labels="fullLabels" />
        </section>
      </div>

      <!-- Runs table -->
      <section class="card">
        <div class="card-head">
          <h3>Run history</h3>
          <span class="card-sub">click a run for per-case detail · Δ vs previous run</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Date</th>
                <th class="l">Config</th>
                <th class="n">Exact</th>
                <th class="n">Tol.</th>
                <th class="n">Faithful</th>
                <th class="n">Supported</th>
              </tr>
            </thead>
            <tbody>
              <template v-for="(r, i) in store.runs" :key="r.run_id">
                <tr
                  class="run-row"
                  :class="{ active: store.selectedId === r.run_id }"
                  @click="store.select(r.run_id)"
                >
                  <td>
                    <span class="ver">{{ r.version }}</span>
                    <span v-if="r.seed" class="seed-tag" title="Seeded sample run">seed</span>
                  </td>
                  <td class="dim">{{ r.created_at.slice(0, 10) }}</td>
                  <td class="l cfg">{{ configSummary(r.config) || '—' }}</td>
                  <td class="n">
                    {{ pct(r.extraction.exact_rate) }}
                    <span
                      v-if="rowDelta(i, (x) => x.extraction.exact_rate) as number | null"
                      class="rd"
                      :class="(rowDelta(i, (x) => x.extraction.exact_rate) as number) > 0 ? 'up' : 'down'"
                    >{{ signedPct(rowDelta(i, (x) => x.extraction.exact_rate) as number) }}</span>
                  </td>
                  <td class="n">{{ pct(r.extraction.tolerance_rate) }}</td>
                  <td class="n">
                    {{ pct(r.qa_faithfulness.faithfulness) }}
                    <span
                      v-if="rowDelta(i, (x) => x.qa_faithfulness.faithfulness) as number | null"
                      class="rd"
                      :class="(rowDelta(i, (x) => x.qa_faithfulness.faithfulness) as number) > 0 ? 'up' : 'down'"
                    >{{ signedPct(rowDelta(i, (x) => x.qa_faithfulness.faithfulness) as number) }}</span>
                  </td>
                  <td class="n">
                    {{ pct(r.qa_faithfulness.supported_rate) }}
                    <span
                      v-if="rowDelta(i, (x) => x.qa_faithfulness.supported_rate) as number | null"
                      class="rd"
                      :class="(rowDelta(i, (x) => x.qa_faithfulness.supported_rate) as number) > 0 ? 'up' : 'down'"
                    >{{ signedPct(rowDelta(i, (x) => x.qa_faithfulness.supported_rate) as number) }}</span>
                  </td>
                </tr>

                <!-- Detail row -->
                <tr v-if="store.selectedId === r.run_id" class="detail-row">
                  <td colspan="7">
                    <div v-if="store.detailLoading" class="dim">Loading detail…</div>
                    <div v-else-if="store.detail" class="detail">
                      <div class="detail-col">
                        <h4>Extraction cases</h4>
                        <table class="mini">
                          <tr v-for="(c, ci) in store.detail.extraction.cases" :key="ci">
                            <td>{{ c.metric }}</td>
                            <td class="dim">{{ c.fiscal_period || '—' }}</td>
                            <td class="n">{{ c.expected }}</td>
                            <td class="n">{{ c.actual }}</td>
                            <td :class="c.match ? 'ok' : 'bad'">{{ c.match ? '✓' : '✗' }}</td>
                          </tr>
                        </table>
                        <p v-if="store.detail.label" class="label-note">{{ store.detail.label }}</p>
                      </div>
                      <div class="detail-col">
                        <h4>Q&amp;A faithfulness cases</h4>
                        <div v-for="(c, ci) in store.detail.qa_faithfulness.cases" :key="ci" class="qa-case">
                          <div class="qa-q">{{ c.question }}</div>
                          <div class="qa-meta">
                            <span>faithful {{ pct(c.faithfulness ?? 0) }}</span>
                            <span>relevant {{ pct(c.relevance ?? 0) }}</span>
                            <span :class="c.supported ? 'ok' : 'bad'">
                              {{ c.supported ? 'supported' : 'unsupported' }}
                            </span>
                          </div>
                          <div v-if="!c.supported && c.rationale" class="qa-why">⚠ {{ c.rationale }}</div>
                        </div>
                      </div>
                    </div>
                  </td>
                </tr>
              </template>
            </tbody>
          </table>
        </div>
      </section>
    </template>
  </div>
</template>

<style scoped>
.dash {
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.notice {
  color: #6b7280;
  font-size: 15px;
  padding: 40px 0;
  text-align: center;
}
.notice.err {
  color: #d03b3b;
}
.notice code {
  background: #f3f4f6;
  padding: 1px 5px;
  border-radius: 4px;
  font-size: 13px;
}

.intro {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
}
.intro h2 {
  font-size: 17px;
  color: #1f2328;
}
.intro p {
  font-size: 13px;
  color: #6b7280;
  margin-top: 4px;
  max-width: 640px;
  line-height: 1.5;
}
.latest-chip {
  font-size: 12px;
  color: #52514e;
  background: #fff;
  border: 1px solid #e3e5e8;
  border-radius: 999px;
  padding: 5px 12px;
  white-space: nowrap;
}
.latest-chip .dim {
  color: #9ca3af;
  margin-left: 6px;
}

/* KPI tiles */
.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 12px;
}
.tile {
  background: #fff;
  border: 1px solid #e3e5e8;
  border-radius: 12px;
  padding: 14px 16px;
}
.tile-label {
  font-size: 12px;
  color: #6b7280;
}
.tile-value-row {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin-top: 4px;
}
.tile-value {
  font-size: 26px;
  font-weight: 700;
  color: #1f2328;
  font-variant-numeric: tabular-nums;
}
.delta {
  font-size: 12px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.delta.up,
.rd.up,
.ok {
  color: #006300;
}
.delta.down,
.rd.down,
.bad {
  color: #d03b3b;
}
.delta.flat {
  color: #9ca3af;
}
.spark {
  width: 100%;
  height: 26px;
  margin-top: 8px;
}
.spark path {
  fill: none;
  stroke: #c3c2b7;
  stroke-width: 1.5;
  vector-effect: non-scaling-stroke;
}

/* Charts */
.charts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 12px;
}
.card {
  background: #fff;
  border: 1px solid #e3e5e8;
  border-radius: 12px;
  padding: 16px;
}
.card-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  margin-bottom: 8px;
  gap: 10px;
}
.card-head h3 {
  font-size: 14px;
  color: #1f2328;
}
.card-sub {
  font-size: 11.5px;
  color: #9ca3af;
}

/* Table */
.table-scroll {
  overflow-x: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
thead th {
  text-align: left;
  font-weight: 600;
  color: #6b7280;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  padding: 6px 10px;
  border-bottom: 1px solid #e3e5e8;
}
th.n,
td.n {
  text-align: right;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
th.l,
td.l {
  text-align: left;
}
tbody td {
  padding: 9px 10px;
  border-bottom: 1px solid #f0f1f2;
}
.run-row {
  cursor: pointer;
}
.run-row:hover {
  background: #f9fafb;
}
.run-row.active {
  background: #eef4fd;
}
.ver {
  font-weight: 600;
  color: #1f2328;
}
.seed-tag {
  font-size: 10px;
  color: #6b7280;
  background: #f3f4f6;
  border-radius: 4px;
  padding: 1px 5px;
  margin-left: 6px;
}
.dim {
  color: #9ca3af;
}
.cfg {
  color: #52514e;
  font-size: 12px;
}
.rd {
  font-size: 11px;
  font-weight: 600;
  margin-left: 6px;
}

/* Detail */
.detail-row td {
  background: #fbfcfd;
}
.detail {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 20px;
  padding: 6px 2px 10px;
}
.detail h4 {
  font-size: 12px;
  color: #6b7280;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin-bottom: 8px;
}
table.mini {
  width: 100%;
  font-size: 12px;
}
table.mini td {
  padding: 4px 8px 4px 0;
  border-bottom: 1px solid #f0f1f2;
}
.label-note {
  font-size: 12px;
  color: #6b7280;
  margin-top: 8px;
  font-style: italic;
}
.qa-case {
  margin-bottom: 10px;
}
.qa-q {
  font-size: 12.5px;
  color: #1f2328;
}
.qa-meta {
  display: flex;
  gap: 12px;
  font-size: 11.5px;
  color: #6b7280;
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}
.qa-why {
  font-size: 11.5px;
  color: #d03b3b;
  margin-top: 2px;
}
</style>
