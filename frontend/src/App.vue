<script setup lang="ts">
import { ref } from 'vue'
import ChatView from '@/components/ChatView.vue'
import EvalDashboard from '@/components/EvalDashboard.vue'

type Tab = 'chat' | 'evals'
const tab = ref<Tab>('chat')
</script>

<template>
  <div class="layout">
    <header class="header">
      <div class="brand">
        <h1>Filing Analysis Agent</h1>
        <p>Ask about SEC filings — risk factors, financials, MD&amp;A</p>
      </div>
      <nav class="tabs">
        <button :class="{ active: tab === 'chat' }" @click="tab = 'chat'">Chat</button>
        <button :class="{ active: tab === 'evals' }" @click="tab = 'evals'">Evals</button>
      </nav>
    </header>

    <div class="body">
      <ChatView v-show="tab === 'chat'" />
      <div v-if="tab === 'evals'" class="scroll">
        <EvalDashboard />
      </div>
    </div>
  </div>
</template>

<style scoped>
.layout {
  display: flex;
  flex-direction: column;
  height: 100vh;
}

.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 20px;
  border-bottom: 1px solid #e3e5e8;
  background: #fff;
}

.brand h1 {
  font-size: 18px;
}

.brand p {
  font-size: 13px;
  color: #6b7280;
  margin-top: 2px;
}

.tabs {
  display: flex;
  gap: 4px;
  background: #f0f1f3;
  border-radius: 10px;
  padding: 3px;
}

.tabs button {
  border: none;
  background: transparent;
  padding: 7px 16px;
  font-size: 14px;
  font-weight: 600;
  color: #6b7280;
  border-radius: 8px;
  cursor: pointer;
}

.tabs button.active {
  background: #fff;
  color: #2563eb;
  box-shadow: 0 1px 2px rgba(11, 11, 11, 0.08);
}

.body {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.scroll {
  flex: 1;
  overflow-y: auto;
  max-width: 1100px;
  width: 100%;
  margin: 0 auto;
}
</style>
