export interface Citation {
  company: string
  section: string
  filing_date: string
  accession_number: string
}

export interface Message {
  role: 'user' | 'assistant'
  text: string
  status?: string | null
  citations?: Citation[]
  isThinking?: boolean
}
