export interface ExtractionMetrics {
  scored: number
  total: number
  exact_matches: number
  tolerance_matches: number
  exact_rate: number
  tolerance_rate: number
  tolerance: number
  cases?: ExtractionCase[]
}

export interface FaithfulnessMetrics {
  scored: number
  total: number
  faithfulness: number
  relevance: number
  supported_rate: number
  cases?: FaithfulnessCase[]
}

export interface ExtractionCase {
  metric: string
  cik: string
  fiscal_period: string | null
  expected: string | null
  actual: string | null
  confidence: number | null
  match: boolean
  rel_err: number | null
  status: string
}

export interface FaithfulnessCase {
  question: string
  faithfulness: number | null
  relevance: number | null
  supported: boolean
  unsupported_claims: string[]
  rationale: string
  status: string
}

export interface EvalRun {
  run_id: string
  version: string
  label: string
  created_at: string
  config: Record<string, string | number>
  extraction: ExtractionMetrics
  qa_faithfulness: FaithfulnessMetrics
  seed: boolean
}
