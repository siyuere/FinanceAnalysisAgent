<script setup lang="ts">
import { nextTick, ref, watch } from 'vue'
import { useChatStore } from '@/stores/chat'
import ChatMessage from '@/components/ChatMessage.vue'
import ChatInput from '@/components/ChatInput.vue'

const store = useChatStore()
const listEl = ref<HTMLElement | null>(null)

watch(
  () => store.messages.map((m) => m.text + (m.status ?? '')).join(),
  async () => {
    await nextTick()
    listEl.value?.scrollTo({ top: listEl.value.scrollHeight })
  }
)
</script>

<template>
  <div class="chat">
    <main ref="listEl" class="messages">
      <div v-if="store.messages.length === 0" class="empty">
        <p>Try: <em>"What are Apple's main risk factors?"</em></p>
      </div>
      <ChatMessage v-for="(msg, i) in store.messages" :key="i" :message="msg" />
    </main>

    <ChatInput />
  </div>
</template>

<style scoped>
.chat {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-height: 0;
  max-width: 820px;
  width: 100%;
  margin: 0 auto;
}

.messages {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.empty {
  margin: auto;
  color: #9ca3af;
  font-size: 15px;
}
</style>
