<script setup lang="ts">
import { computed } from 'vue'
import { marked } from 'marked'
import type { Message } from '@/types/chat'

const props = defineProps<{ message: Message }>()

const html = computed(() => marked.parse(props.message.text) as string)
</script>

<template>
  <div class="row" :class="message.role">
    <div class="bubble">
      <div v-if="message.isThinking && !message.text" class="thinking">
        <span class="dots"><i /><i /><i /></span>
        <span v-if="message.status" class="status">{{ message.status }}</span>
      </div>
      <template v-else>
        <div v-if="message.role === 'assistant'" class="markdown" v-html="html" />
        <div v-else>{{ message.text }}</div>
        <div v-if="message.status" class="status">{{ message.status }}</div>
        <div v-if="message.citations?.length" class="citations">
          <span
            v-for="(c, i) in message.citations"
            :key="i"
            class="chip"
            :title="`Accession ${c.accession_number}`"
          >
            [{{ c.company || '?' }}] {{ c.section }} ({{ c.filing_date }})
          </span>
        </div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.row {
  display: flex;
}

.row.user {
  justify-content: flex-end;
}

.bubble {
  max-width: 82%;
  padding: 10px 14px;
  border-radius: 12px;
  font-size: 15px;
  line-height: 1.55;
}

.user .bubble {
  background: #2563eb;
  color: #fff;
  border-bottom-right-radius: 4px;
  white-space: pre-wrap;
}

.assistant .bubble {
  background: #fff;
  border: 1px solid #e3e5e8;
  border-bottom-left-radius: 4px;
}

.markdown :deep(p) {
  margin: 0 0 8px;
}

.markdown :deep(p:last-child) {
  margin-bottom: 0;
}

.markdown :deep(ul),
.markdown :deep(ol) {
  margin: 0 0 8px;
  padding-left: 20px;
}

.markdown :deep(code) {
  background: #f3f4f6;
  padding: 1px 4px;
  border-radius: 4px;
  font-size: 13px;
}

.thinking {
  display: flex;
  align-items: center;
  gap: 10px;
  color: #6b7280;
}

.dots {
  display: inline-flex;
  gap: 4px;
}

.dots i {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #9ca3af;
  animation: pulse 1.2s infinite ease-in-out;
}

.dots i:nth-child(2) {
  animation-delay: 0.2s;
}

.dots i:nth-child(3) {
  animation-delay: 0.4s;
}

@keyframes pulse {
  0%,
  80%,
  100% {
    opacity: 0.3;
  }
  40% {
    opacity: 1;
  }
}

.status {
  margin-top: 6px;
  font-size: 13px;
  color: #6b7280;
  font-style: italic;
}

.citations {
  margin-top: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.chip {
  font-size: 12px;
  background: #eef2ff;
  color: #3730a3;
  border: 1px solid #c7d2fe;
  border-radius: 999px;
  padding: 2px 10px;
}
</style>
