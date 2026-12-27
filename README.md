# nodejs-ai-agents

A hands-on course for building AI agents in **Node.js + TypeScript** with
**LangChain**, **LangGraph** and **LangSmith**, using Claude as the model.

```
nodejs-ai-agents/
├── server/                     Node + Express + LangChain/LangGraph (npm workspace)
│   ├── src/lessons/            01–09: run each one from the terminal
│   ├── src/agents/tools.ts     tools shared by the lessons and the web agent
│   ├── src/agents/assistant.ts the agent behind the web UI (createAgent + memory)
│   ├── src/lib/model.ts        one place to pick the provider/model (PROVIDER=anthropic|agentrouter)
│   ├── src/lib/agentrouter/    hand-written LangChain chat model for AgentRouter (lesson 10)
│   └── src/index.ts            REST + Server-Sent Events API (/api/chat, /api/health)
└── client/                     Vite + React chat UI that streams tokens and tool calls
```

## Setup

Requires **Node 22+**.

```bash
npm install
cp server/.env.example server/.env    # then fill in the keys
```

| Variable | Where to get it | Needed for |
|---|---|---|
| `ANTHROPIC_API_KEY` | [platform.claude.com → API keys](https://platform.claude.com/settings/keys) | everything |
| `LANGSMITH_API_KEY` | [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys | tracing + lesson 09 |
| `LANGSMITH_TRACING=true` | – | turns on automatic tracing |
| `PROVIDER` | `anthropic` (default) or `agentrouter` | which model backend everything uses |
| `AGENTROUTER_API_KEY`, `AGENTROUTER_MODEL` | your AgentRouter account | `PROVIDER=agentrouter`, lesson 10 |
| `LANGSMITH_PROJECT` | any name | groups your traces |
| `LANGFUSE_TRACING=true` | – | turns on Langfuse tracing for the web app and all lessons |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | your Langfuse project → Settings → API Keys | Langfuse tracing |
| `LANGFUSE_BASE_URL` | e.g. `http://localhost:3000` for a local instance | Langfuse tracing |

LangSmith is optional for lessons 01–08, but turn it on early: every run is traced
automatically, and seeing a trace is the best way to understand what an agent did.

## Run the web app

```bash
npm run dev
```

Open http://localhost:5173. Vite serves the UI and forwards `/api/*` to the Node server
on port 3001, so API keys stay on the server. Tool calls show up inline as the agent
makes them. Click **New thread** to start a conversation with no memory.

## The lessons

Each lesson is a short script with comments at the top that explain the ideas. Read the
file, run it, then change it and run it again.

```bash
npm run lesson:01
```

| # | File | What you learn |
|---|---|---|
| 01 | `01-hello-model.ts` | Chat models, messages, `invoke` vs `stream`, token usage, why models are stateless |
| 02 | `02-prompts-and-chains.ts` | `ChatPromptTemplate`, LCEL `.pipe()`, `batch`, parallel branches, `MessagesPlaceholder` |
| 03 | `03-structured-output.ts` | `withStructuredOutput` + zod: extraction and classification |
| 04 | `04-tools.ts` | `tool()`, `bindTools`, and **the agent loop written by hand** |
| 05 | `05-create-agent.ts` | `createAgent`: a ReAct agent with streaming, middleware and memory |
| 06 | `06-langgraph-basics.ts` | LangGraph `StateSchema`, nodes, edges, conditional routing (a workflow) |
| 07 | `07-langgraph-agent-from-scratch.ts` | Rebuild the agent as a graph: `ToolNode`, `toolsCondition`, checkpointer, time travel |
| 08 | `08-human-in-the-loop.ts` | `interrupt()` + `Command({ resume })` for approve / edit / reject (interactive) |
| 09 | `09-langsmith.ts` | `traceable`, datasets, `evaluate()` with code-based and LLM-as-judge evaluators |
| 10 | `10-custom-chat-model.ts` | A hand-written `BaseChatModel` (`AgentRouterChatModel`), the OpenAI wire format, and how provider errors surface |

The big idea goes **04 → 05 → 07**: you write the agent loop by hand, then use the
one-line version, then build that version yourself as a graph. After that, nothing about
agents should feel like magic.

## AgentRouter (lesson 10)

[server/src/lib/agentrouter/](server/src/lib/agentrouter/) is a port of a custom LangChain chat
model for AgentRouter's OpenAI-compatible `/v1/chat/completions` endpoint. It shows what a
provider integration does: message conversion, `_generate`, SSE streaming, `bindTools` and
`withStructuredOutput`.

AgentRouter currently rejects generic HTTP clients, so with a real key every call fails with
an HTTP 401 `unauthorized_client_error`. The lesson and the UI use that to show how a provider
error moves through each layer:

```bash
npm run lesson:10                 # each step prints the error it hit
# or, in server/.env: PROVIDER=agentrouter, then
npm run dev                       # send a message: the error appears under the reply
```

## Claude-specific notes

The model is set in [server/src/lib/model.ts](server/src/lib/model.ts) (`claude-opus-5-5`
by default; override it with `MODEL=` in `.env`).

- **Thinking is always on.** Control how much the model thinks with `effort`
  (`low` / `medium` / `high` / `xhigh` / `max`). The lessons use `low` for simple calls
  and `medium` for agents.
- **No `temperature` / `topP` / `topK`.** This model rejects them.
- **No forced tool calls.** For structured output, use
  `withStructuredOutput(schema, { method: "jsonSchema" })`, which uses Claude's native
  JSON-schema output.
- **Refusal fallbacks are on.** If a safety classifier declines a request, the API
  retries it on a fallback model (`fallbacks: "default"`). To turn this off, remove
  `betas` and `invocationKwargs` in `model.ts`.

## Where to go next

- Swap `MemorySaver` for a persistent checkpointer (`@langchain/langgraph-checkpoint-postgres` or `-sqlite`).
- Add `humanInTheLoopMiddleware({ interruptOn: { your_tool: { allowedDecisions: ["approve", "reject"] } } })`
  to `createAgent` so risky tools need approval, and add approve/reject buttons to the UI.
- Add a real tool, such as web search or your own REST API, in `server/src/agents/tools.ts`.
- Build a multi-agent graph: a supervisor node that routes to specialist sub-agents.
- Grow the lesson 09 dataset and re-run `evaluate()` after every prompt change.
