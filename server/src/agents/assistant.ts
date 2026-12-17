import { createAgent, toolCallLimitMiddleware } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { createModel } from "../lib/model.js";
import { allTools } from "./tools.js";

/**
 * The agent behind the web UI. MemorySaver keeps each conversation (thread_id)
 * in memory - swap for a persistent checkpointer (e.g. @langchain/langgraph-checkpoint-postgres)
 * in production.
 */
function buildAssistant() {
  return createAgent({
    model: createModel({ effort: "medium", streaming: true }),
    tools: allTools,
    systemPrompt: [
      "You are a friendly tutor helping a developer learn to build AI agents with LangChain, LangGraph and LangSmith.",
      "Use the tools when they make the answer more accurate (math, time, weather, course notes).",
      "Keep answers short and use Markdown for code.",
    ].join(" "),
    middleware: [toolCallLimitMiddleware({ runLimit: 15 })],
    checkpointer: new MemorySaver(),
  });
}

// Built on first use, so the server can start (and /api/health can report a
// missing API key) before .env is filled in.
let instance: ReturnType<typeof buildAssistant> | undefined;
export function getAssistant() {
  return (instance ??= buildAssistant());
}
