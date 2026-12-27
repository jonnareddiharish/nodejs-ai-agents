/**
 * LESSON 04 - Tools and the tool-calling loop (by hand)
 *
 * Concepts:
 *  - `model.bindTools(tools)` tells the model which tools exist.
 *  - The model doesn't RUN tools - it returns `tool_calls` (name + args).
 *  - YOUR code runs the tool and sends a ToolMessage back with the result.
 *  - Repeat until the model answers without tool calls. That loop IS an agent.
 *
 * Lesson 05 replaces this loop with createAgent(); lesson 07 rebuilds it in LangGraph.
 *
 * Run: npm run lesson:04 -w server
 */
import { HumanMessage, ToolMessage, type BaseMessage } from "@langchain/core/messages";
import type { StructuredToolInterface } from "@langchain/core/tools";
import { createModel, section } from "../lib/model.js";
import { allTools } from "../agents/tools.js";

const model = createModel({ effort: "low" }).bindTools(allTools);
const toolsByName: Record<string, StructuredToolInterface> = Object.fromEntries(allTools.map((t) => [t.name, t]));

section("1. One model call - inspect the tool calls it asks for");
const first = await model.invoke("What's the weather in Tokyo and London?");
console.log("text:", JSON.stringify(first.text));
console.log("tool_calls:", first.tool_calls);

section("2. The full loop: call model -> run tools -> feed results back");
const messages: BaseMessage[] = [
  new HumanMessage("What's 17.5% of 2,340, and what time is it in Asia/Kolkata right now?"),
];

for (let step = 1; step <= 8; step++) {
  const ai = await model.invoke(messages);
  messages.push(ai);

  if (!ai.tool_calls?.length) {
    console.log(`\n[step ${step}] final answer:\n${ai.text}`);
    break;
  }

  // Claude may request several tools at once (parallel tool calls) - run them all.
  for (const call of ai.tool_calls) {
    const t = toolsByName[call.name];
    // Passing the whole ToolCall (not just args) makes the tool return a ToolMessage
    // already linked to call.id - exactly what the model expects back.
    const toolMessage: ToolMessage = t
      ? await t.invoke(call)
      : new ToolMessage({ content: `Unknown tool ${call.name}`, tool_call_id: call.id!, status: "error" });
    console.log(`[step ${step}] ${call.name}(${JSON.stringify(call.args)}) -> ${toolMessage.text}`);
    messages.push(toolMessage);
  }
}
