/**
 * LESSON 05 - createAgent(): a production-ready ReAct agent in a few lines
 *
 * Concepts:
 *  - createAgent (from `langchain`) builds the loop from lesson 04 for you,
 *    on top of a LangGraph graph: model node <-> tools node.
 *  - systemPrompt shapes behaviour; tools give it abilities.
 *  - stream() with streamMode "updates" shows each step as it happens.
 *  - Middleware hooks into the loop (here: cap tool calls to avoid runaway loops).
 *  - A checkpointer + thread_id gives the agent conversation memory.
 *
 * Run: npm run lesson:05 -w server
 */
import { createAgent, toolCallLimitMiddleware } from "langchain";
import { MemorySaver } from "@langchain/langgraph";
import { createModel, section } from "../lib/model.js";
import { allTools } from "../agents/tools.js";

const agent = createAgent({
  model: createModel({ effort: "medium" }),
  tools: allTools,
  systemPrompt: "You are a helpful assistant. Use tools whenever they give a more accurate answer. Be brief.",
  middleware: [toolCallLimitMiddleware({ runLimit: 10 })],
  checkpointer: new MemorySaver(),
});

section("1. invoke() - run to completion, read the final message");
const config = { configurable: { thread_id: "lesson-05" } };
const result = await agent.invoke(
  { messages: [{ role: "user", content: "Is it warmer in Sydney or Hyderabad right now, and by how many degrees?" }] },
  config,
);
console.log(result.messages.at(-1)?.text);

section("2. stream({ streamMode: 'updates' }) - watch each step");
const stream = await agent.stream(
  { messages: [{ role: "user", content: "Now convert that difference to Fahrenheit (difference, not absolute)." }] },
  { ...config, streamMode: "updates" },
);
for await (const update of stream) {
  for (const [node, value] of Object.entries(update)) {
    const msgs = (value as { messages?: { type: string; text: string; tool_calls?: unknown[] }[] })?.messages ?? [];
    for (const m of msgs) {
      const calls = m.tool_calls?.length ? ` tool_calls=${JSON.stringify(m.tool_calls)}` : "";
      console.log(`[${node}] ${m.type}: ${m.text.slice(0, 200)}${calls}`);
    }
  }
}

section("3. Memory - same thread_id remembers, new thread_id doesn't");
const again = await agent.invoke({ messages: [{ role: "user", content: "Which two cities were we comparing?" }] }, config);
console.log("same thread :", again.messages.at(-1)?.text);
const fresh = await agent.invoke(
  { messages: [{ role: "user", content: "Which two cities were we comparing?" }] },
  { configurable: { thread_id: "brand-new" } },
);
console.log("new thread  :", fresh.messages.at(-1)?.text);
