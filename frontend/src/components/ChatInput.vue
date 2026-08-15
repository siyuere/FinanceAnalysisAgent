<script setup lang="ts">
import { useChatStore } from '@/stores/chat'

const store = useChatStore()

function onKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    store.send()
  }
}
</script>

<template>
  <footer class="inputbar">
    <textarea
      v-model="store.userInput"
      rows="1"
      placeholder="Ask about SEC filings… (Enter to send, Shift+Enter for newline)"
      @keydown="onKeydown"
    />
    <button v-if="store.isLoading" class="stop" @click="store.stop()">Stop</button>
    <button v-else :disabled="!store.userInput.trim()" @click="store.send()">Send</button>
  </footer>
</template>

<style scoped>
.inputbar {
  display: flex;
  gap: 10px;
  padding: 14px 20px 18px;
  border-top: 1px solid #e3e5e8;
  background: #fff;
}

textarea {
  flex: 1;
  resize: none;
  border: 1px solid #d1d5db;
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 15px;
  font-family: inherit;
  outline: none;
  min-height: 42px;
  max-height: 140px;
}

textarea:focus {
  border-color: #2563eb;
}

button {
  border: none;
  border-radius: 10px;
  padding: 0 20px;
  font-size: 15px;
  font-weight: 600;
  background: #2563eb;
  color: #fff;
  cursor: pointer;
}

button:disabled {
  background: #bfdbfe;
  cursor: default;
}

button.stop {
  background: #dc2626;
}
</style>
