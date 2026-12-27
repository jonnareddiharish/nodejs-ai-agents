import { useEffect, useRef, useState } from 'react'
import { getHealth, streamChat, type Health } from './api'
import './App.css'

type Part =
  | { kind: 'text'; text: string }
  | { kind: 'tool'; id: string; name: string; args: Record<string, unknown>; result?: string }

interface Message {
  role: 'user' | 'assistant'
  parts: Part[]
  error?: string
}

const LESSONS = [
  ['01', 'Hello, model', 'invoke, stream, messages'],
  ['02', 'Prompts & chains', 'templates, LCEL pipe, batch'],
  ['03', 'Structured output', 'zod schemas, routing'],
  ['04', 'Tools by hand', 'bindTools + the agent loop'],
  ['05', 'createAgent', 'ReAct agent, memory, middleware'],
  ['06', 'LangGraph basics', 'state, nodes, conditional edges'],
  ['07', 'Agent from scratch', 'ToolNode, checkpointer, time travel'],
  ['08', 'Human-in-the-loop', 'interrupt + Command(resume)'],
  ['09', 'LangSmith', 'tracing, datasets, evals'],
  ['10', 'AgentRouter chat model', 'custom BaseChatModel, errors'],
]

const SUGGESTIONS = [
  'What is 18% tip on a $86.40 bill?',
  'Is it warmer in London or Tokyo right now?',
  'What time is it in Asia/Kolkata and in America/New_York?',
  'Search the notes: what does LangGraph add on top of LangChain?',
]

const newThreadId = () => crypto.randomUUID()

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [threadId, setThreadId] = useState(newThreadId)
  const abortRef = useRef<AbortController | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    getHealth().then(setHealth, (e: Error) => setHealthError(e.message))
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // Immutably update the last (assistant) message.
  const updateLast = (fn: (m: Message) => Message) =>
    setMessages((prev) => [...prev.slice(0, -1), fn(prev[prev.length - 1])])

  async function send(text: string) {
    if (!text.trim() || busy) return
    setInput('')
    setBusy(true)
    setMessages((prev) => [...prev, { role: 'user', parts: [{ kind: 'text', text }] }, { role: 'assistant', parts: [] }])

    const abort = new AbortController()
    abortRef.current = abort
    try {
      for await (const ev of streamChat(text, threadId, abort.signal)) {
        if (ev.type === 'token') {
          updateLast((m) => {
            const last = m.parts[m.parts.length - 1]
            return last?.kind === 'text'
              ? { ...m, parts: [...m.parts.slice(0, -1), { ...last, text: last.text + ev.text }] }
              : { ...m, parts: [...m.parts, { kind: 'text', text: ev.text }] }
          })
        } else if (ev.type === 'tool_call') {
          updateLast((m) => ({ ...m, parts: [...m.parts, { kind: 'tool', id: ev.id, name: ev.name, args: ev.args }] }))
        } else if (ev.type === 'tool_result') {
          updateLast((m) => ({
            ...m,
            parts: m.parts.map((p) => (p.kind === 'tool' && p.id === ev.id ? { ...p, result: ev.content } : p)),
          }))
        } else if (ev.type === 'error') {
          updateLast((m) => ({ ...m, error: ev.message }))
        }
      }
    } catch (e) {
      if (!abort.signal.aborted) updateLast((m) => ({ ...m, error: (e as Error).message }))
    } finally {
      setBusy(false)
      abortRef.current = null
    }
  }

  function resetThread() {
    abortRef.current?.abort()
    setMessages([])
    setThreadId(newThreadId())
  }

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>AI Agents Lab</h1>
        <p className="muted">LangChain · LangGraph · LangSmith</p>

        <section>
          <h2>Server</h2>
          {healthError && <p className="bad">Can't reach the API ({healthError}). Is <code>npm run dev</code> running?</p>}
          {health && (
            <ul className="status">
              <li>Provider: <code>{health.provider}</code></li>
              <li>Model: <code>{health.model}</code></li>
              <li className={health.providerConfigured ? 'good' : 'bad'}>
                {health.providerConfigured
                  ? '✓ API key configured'
                  : health.provider === 'agentrouter'
                    ? '✗ AGENTROUTER_API_KEY'
                    : '✗ ANTHROPIC_API_KEY'}
              </li>
              <li className={health.langsmithTracing ? 'good' : 'muted'}>
                {health.langsmithTracing ? `✓ LangSmith tracing → ${health.langsmithProject}` : '○ LangSmith tracing off'}
              </li>
              <li className={health.langfuseTracing ? 'good' : 'muted'}>
                {health.langfuseTracing ? '✓ Langfuse tracing on' : '○ Langfuse tracing off'}
              </li>
            </ul>
          )}
        </section>

        {health && (
          <section>
            <h2>Agent tools</h2>
            <ul className="tools">
              {health.tools.map((t) => (
                <li key={t.name} title={t.description}><code>{t.name}</code></li>
              ))}
            </ul>
          </section>
        )}

        <section>
          <h2>Lessons <span className="muted">(terminal)</span></h2>
          <ol className="lessons">
            {LESSONS.map(([n, title, sub]) => (
              <li key={n}>
                <strong>{n}</strong> {title}
                <div className="muted small">{sub}</div>
              </li>
            ))}
          </ol>
          <p className="muted small">Run with <code>npm run lesson:01</code></p>
        </section>
      </aside>

      <main className="chat">
        <header>
          <span className="muted small">thread <code>{threadId.slice(0, 8)}</code> — the agent remembers this conversation</span>
          <button className="ghost" onClick={resetThread}>New thread</button>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <p>Ask the agent something. It can use tools — watch them appear inline.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} className="ghost" onClick={() => send(s)}>{s}</button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, i) => (
            <div key={i} className={`msg ${m.role}`}>
              {m.parts.map((p, j) =>
                p.kind === 'text' ? (
                  <div key={j} className="text">{p.text}</div>
                ) : (
                  <details key={j} className="tool">
                    <summary>
                      🔧 <code>{p.name}</code>({JSON.stringify(p.args)}) {p.result === undefined ? '…' : '✓'}
                    </summary>
                    {p.result !== undefined && <pre>{p.result}</pre>}
                  </details>
                ),
              )}
              {m.role === 'assistant' && m.parts.length === 0 && !m.error && <div className="text muted">thinking…</div>}
              {m.error && <div className="bad">⚠ {m.error}</div>}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault()
            send(input)
          }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Message the agent…"
            disabled={busy}
            autoFocus
          />
          {busy ? (
            <button type="button" onClick={() => abortRef.current?.abort()}>Stop</button>
          ) : (
            <button type="submit" disabled={!input.trim()}>Send</button>
          )}
        </form>
      </main>
    </div>
  )
}
