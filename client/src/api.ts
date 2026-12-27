export interface Health {
  ok: boolean
  provider: 'anthropic' | 'agentrouter'
  model: string
  providerConfigured: boolean
  langsmithTracing: boolean
  langsmithProject: string
  langfuseTracing: boolean
  tools: { name: string; description: string }[]
}

export type AgentEvent =
  | { type: 'token'; text: string }
  | { type: 'tool_call'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; id: string; name: string; content: string }
  | { type: 'done' }
  | { type: 'error'; message: string }

export async function getHealth(): Promise<Health> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error(`Server returned ${res.status}`)
  return res.json()
}

/**
 * POSTs a message and yields Server-Sent Events as they arrive.
 * (EventSource only supports GET, so we parse the SSE stream from fetch by hand.)
 */
export async function* streamChat(message: string, threadId: string, signal: AbortSignal): AsyncGenerator<AgentEvent> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, threadId }),
    signal,
  })
  if (!res.ok || !res.body) throw new Error(`Server returned ${res.status}`)

  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    let sep: number
    while ((sep = buffer.indexOf('\n\n')) !== -1) {
      const raw = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      const event = raw.match(/^event: (.*)$/m)?.[1]
      const data = raw.match(/^data: (.*)$/m)?.[1]
      if (event && data) yield { type: event, ...JSON.parse(data) } as AgentEvent
    }
  }
}
