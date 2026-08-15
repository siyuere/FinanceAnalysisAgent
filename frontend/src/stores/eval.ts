import { defineStore } from 'pinia'
import type { EvalRun } from '@/types/eval'

export const useEvalStore = defineStore('eval', {
  state: () => ({
    runs: [] as EvalRun[],
    loading: false,
    error: null as string | null,
    loaded: false,
    // Full per-case detail for a run, fetched lazily on selection.
    selectedId: null as string | null,
    detail: null as EvalRun | null,
    detailLoading: false,
  }),

  getters: {
    latest: (s): EvalRun | null => (s.runs.length ? s.runs[s.runs.length - 1] : null),
    previous: (s): EvalRun | null => (s.runs.length > 1 ? s.runs[s.runs.length - 2] : null),
  },

  actions: {
    async load() {
      this.loading = true
      this.error = null
      try {
        const res = await fetch('/eval/runs')
        if (!res.ok) throw new Error(`Request failed (${res.status})`)
        const data = await res.json()
        this.runs = data.runs ?? []
        this.loaded = true
      } catch (err: any) {
        this.error = err.message ?? String(err)
      } finally {
        this.loading = false
      }
    },

    async select(runId: string) {
      if (this.selectedId === runId) {
        // Toggle off.
        this.selectedId = null
        this.detail = null
        return
      }
      this.selectedId = runId
      this.detail = null
      this.detailLoading = true
      try {
        const res = await fetch(`/eval/runs/${encodeURIComponent(runId)}`)
        if (!res.ok) throw new Error(`Request failed (${res.status})`)
        this.detail = await res.json()
      } catch {
        this.detail = null
      } finally {
        this.detailLoading = false
      }
    },
  },
})
