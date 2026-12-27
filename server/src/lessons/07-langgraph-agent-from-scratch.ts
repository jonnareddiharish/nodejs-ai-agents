/**
 * LESSON 07 - Build a ReAct agent from scratch in LangGraph (+ memory)
 *
 * Concepts:
 *  - MessagesValue: a state field whose reducer APPENDS messages instead of replacing.
 *  - ToolNode: a prebuilt node that executes every tool call in the last AI message.
 *  - toolsCondition: routes to "tools" if the AI asked for tools, else to END.
 *  - The cycle agent -> tools -> agent is the ReAct loop from lesson 04, as a graph.
 *  - Checkpointer (MemorySaver): saves state after every step, keyed by thread_id.
 *    That gives you memory, resumability, time-travel and human-in-the-loop.
 *
 * This is (roughly) what createAgent() builds for you in lesson 05.
 *
 * Run: npm run lesson:07 -w server
 */
import { StateGraph, StateSchema, MessagesValue, MemorySaver, START } from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { SystemMessage } from "@langchain/core/messages";
import { createModel, section } from "../lib/model.js";
import { allTools } from "../agents/tools.js";

const AgentState = new StateSchema({ messages: MessagesValue });
type State = typeof AgentState.State;

const model = createModel({ effort: "medium" }).bindTools(allTools);
const SYSTEM = new SystemMessage("You are a helpful assistant. Prefer tools over guessing. Be brief.");

async function callModel(state: State) {
  const response = await model.invoke([SYSTEM, ...state.messages]);
  return { messages: [response] }; // appended by the MessagesValue reducer
}

const app = new StateGraph(AgentState)
  .addNode("agent", callModel)
  .addNode("tools", new ToolNode(allTools))
  .addEdge(START, "agent")
  .addConditionalEdges("agent", toolsCondition, ["tools", "__end__"])
  .addEdge("tools", "agent")
  .compile({ checkpointer: new MemorySaver() });

section("Graph");
console.log((await app.getGraphAsync()).drawMermaid());

const config = { configurable: { thread_id: "lesson-07" } };

section("Turn 1 - streamed step by step");
for await (const update of await app.stream(
  { messages: [{ role: "user", content: "What's the weather in Bengaluru? Then compute the temp in Fahrenheit." }] },
  { ...config, streamMode: "updates" },
)) {
  const [node, value] = Object.entries(update)[0] as [string, { messages: State["messages"] }];
  for (const m of value.messages) {
    const calls = "tool_calls" in m && (m as { tool_calls?: unknown[] }).tool_calls?.length
      ? ` -> tool_calls ${JSON.stringify((m as { tool_calls: unknown[] }).tool_calls)}` : "";
    console.log(`[${node}] ${m.type}: ${m.text.slice(0, 160)}${calls}`);
  }
}

section("Turn 2 - memory from the checkpointer");
const res = await app.invoke({ messages: [{ role: "user", content: "Which city did I ask about?" }] }, config);
console.log(res.messages.at(-1)?.text);

section("Inspect saved state (what the checkpointer stores)");
const snapshot = await app.getState(config);
console.log("messages in thread:", snapshot.values.messages.length);
console.log("next node to run  :", snapshot.next); // [] = finished

section("Time travel - list checkpoints for this thread");
let n = 0;
for await (const cp of app.getStateHistory(config)) {
  console.log(`#${n++} step=${cp.metadata?.step} next=${JSON.stringify(cp.next)} msgs=${cp.values.messages?.length ?? 0}`);
}
