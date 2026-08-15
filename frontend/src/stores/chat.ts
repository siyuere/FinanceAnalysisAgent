import { defineStore } from 'pinia'
import type { Message } from '@/types/chat'

export const useChatStore = defineStore('chat', {
  state: () => ({
    messages: [] as Message[],
    userInput: '',
    isLoading: false,
    abortController: null as AbortController | null,
  }),

  actions: {
    async send() {
      const text = this.userInput.trim()
      if (!text || this.isLoading) return
      this.userInput = ''

      this.messages.push({ role: 'user', text })
      this.messages.push({
        role: 'assistant',
        text: '',
        status: null,
        citations: [],
        isThinking: true,
      })
      // Reference the reactive proxy Vue stores in the array — mutating the
      // raw object we pushed would not trigger re-renders.
      const botMsg = this.messages[this.messages.length - 1]

      // Server is stateless: send the whole visible transcript.
      const transcript = this.messages
        .filter((m) => m.text)
        .map((m) => ({ role: m.role, content: m.text }))

      this.isLoading = true
      this.abortController = new AbortController()

      try {
        const response = await fetch('/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ messages: transcript }),
          signal: this.abortController.signal,
        })
        if (!response.ok || !response.body) {
          throw new Error(`Request failed (${response.status})`)
        }

        const reader = response.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''

        while (true) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })

          let sep: number
          while ((sep = buffer.indexOf('\n\n')) !== -1) {
            const frame = buffer.slice(0, sep).trim()
            buffer = buffer.slice(sep + 2)
            if (!frame.startsWith('data: ')) continue
            const payload = frame.slice(6)
            if (payload === '[DONE]') continue

            const event = JSON.parse(payload)
            if (event.type === 'content') {
              botMsg.isThinking = false
              botMsg.status = null
              botMsg.text += event.content
            } else if (event.type === 'status') {
              botMsg.status = event.message
            } else if (event.type === 'citations') {
              botMsg.citations = event.citations
            } else if (event.type === 'error') {
              botMsg.isThinking = false
              botMsg.status = null
              botMsg.text += `\n[Error: ${event.content}]`
            }
          }
        }
      } catch (err: any) {
        botMsg.isThinking = false
        botMsg.status = null
        if (err.name === 'AbortError') {
          botMsg.text += botMsg.text ? ' *(stopped)*' : '*(stopped)*'
        } else {
          botMsg.text += `\n[Error: ${err.message ?? err}]`
        }
      } finally {
        botMsg.isThinking = false
        botMsg.status = null
        this.isLoading = false
        this.abortController = null
      }
    },

    stop() {
      this.abortController?.abort()
    },
  },
})
