import express from "express";
import cors from "cors";
import { AIMessageChunk, ToolMessage, type BaseMessage } from "@langchain/core/messages";
import { getAssistant } from "./agents/assistant.js";
import { allTools } from "./agents/tools.js";
import { checkLangfuse, langfuseBaseUrl, langfuseTracing } from "./lib/langfuse.js";
import { MODEL, PROVIDER, providerConfigured } from "./lib/model.js";

const app = express();
app.use(cors());
app.use(express.json());

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    provider: PROVIDER,
    model: MODEL,
    providerConfigured: providerConfigured(),
    langsmithTracing: process.env.LANGSMITH_TRACING === "true" && Boolean(process.env.LANGSMITH_API_KEY),
    langsmithProject: process.env.LANGSMITH_PROJECT ?? "default",
    langfuseTracing,
    tools: allTools.map((t) => ({ name: t.name, description: t.description })),
  });
});

/**
 * POST /api/chat  { message: string, threadId: string }
 * Streams Server-Sent Events:
 *   token        { text }                 - model text as it's generated
 *   tool_call    { id, name, args }       - the model decided to call a tool
 *   tool_result  { id, name, content }    - the tool's output
 *   done | error
 */
app.post("/api/chat", async (req, res) => {
  const { message, threadId } = req.body as { message?: string; threadId?: string };
  if (!message || !threadId) {
    res.status(400).json({ error: "message and threadId are required" });
    return;
  }

  res.writeHead(200, {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    Connection: "keep-alive",
  });
  const send = (event: string, data: unknown) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);

  const abort = new AbortController();
  res.on("close", () => abort.abort());

  try {
    // langfuseSessionId groups all turns of a conversation into one Langfuse session.
    const assistant = getAssistant().withConfig({
      runName: "web-chat",
      metadata: { langfuseSessionId: threadId },
    });
    const stream = await assistant.stream(
      { messages: [{ role: "user", content: message }] },
      {
        configurable: { thread_id: threadId },
        streamMode: ["messages", "updates"],
        signal: abort.signal,
        // thread_id is also recorded as trace metadata in LangSmith, so you can
        // filter traces by conversation.
      },
    );

    for await (const [mode, payload] of stream) {
      if (mode === "messages") {
        // Token-level streaming from the model node.
        const [chunk] = payload as [BaseMessage, Record<string, unknown>];
        if (AIMessageChunk.isInstance(chunk) && chunk.text) send("token", { text: chunk.text });
      } else if (mode === "updates") {
        // Completed steps: whole tool calls and tool results.
        for (const value of Object.values(payload as Record<string, { messages?: BaseMessage[] }>)) {
          for (const m of value?.messages ?? []) {
            if ("tool_calls" in m && Array.isArray(m.tool_calls)) {
              for (const tc of m.tool_calls) send("tool_call", { id: tc.id, name: tc.name, args: tc.args });
            }
            if (ToolMessage.isInstance(m)) {
              send("tool_result", { id: m.tool_call_id, name: m.name, content: m.text });
            }
          }
        }
      }
    }
    send("done", {});
  } catch (err) {
    if (!abort.signal.aborted) {
      console.error(err);
      send("error", { message: (err as Error).message });
    }
  } finally {
    res.end();
  }
});

const port = Number(process.env.PORT ?? 3001);
app.listen(port, () => {
  console.log(`Agent API listening on http://localhost:${port}  (provider: ${PROVIDER}, model: ${MODEL})`);
  if (process.env.LANGSMITH_TRACING === "true" && process.env.LANGSMITH_API_KEY) {
    console.log(`LangSmith tracing ON -> project "${process.env.LANGSMITH_PROJECT ?? "default"}"`);
  }
  if (langfuseTracing) {
    checkLangfuse().then((problem) =>
      problem
        ? console.warn(`Langfuse tracing will NOT work: ${problem} at ${langfuseBaseUrl}. Check LANGFUSE_* in server/.env`)
        : console.log(`Langfuse tracing ON -> ${langfuseBaseUrl}`),
    );
  }
});
