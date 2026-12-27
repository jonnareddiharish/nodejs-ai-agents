/**
 * LESSON 06 - LangGraph basics: state, nodes, edges, conditional routing
 *
 * Concepts:
 *  - STATE: a typed object shared by every node (defined with StateSchema + zod).
 *  - NODES: functions (state) => partial state update.
 *  - EDGES: fixed transitions (a -> b) or conditional ones (a -> f(state)).
 *  - compile() turns the builder into a runnable app (invoke/stream like any runnable).
 *
 * The example: a support-ticket workflow. An LLM classifies the ticket, then the graph
 * routes to a specialist node. Notice: the LLM decides the label, but YOUR CODE decides
 * the control flow - this is a "workflow", the most reliable kind of agentic system.
 *
 * Run: npm run lesson:06 -w server
 */
import { z } from "zod";
import { StateGraph, StateSchema, START, END } from "@langchain/langgraph";
import { createModel, section } from "../lib/model.js";

const model = createModel({ effort: "low" });

// 1. State ---------------------------------------------------------------------
const TicketState = new StateSchema({
  ticket: z.string(),
  category: z.enum(["billing", "technical", "other"]).optional(),
  reply: z.string().optional(),
  steps: z.array(z.string()).default(() => []),
});
type Ticket = typeof TicketState.State;

// 2. Nodes ---------------------------------------------------------------------
const classifier = model.withStructuredOutput(
  z.object({ category: z.enum(["billing", "technical", "other"]) }),
  { name: "classify", method: "jsonSchema" },
);

async function classify(state: Ticket) {
  const { category } = await classifier.invoke(`Classify this support ticket:\n\n${state.ticket}`);
  return { category, steps: [...state.steps, `classify -> ${category}`] };
}

function specialist(name: string, instructions: string) {
  return async (state: Ticket) => {
    const res = await model.invoke([
      ["system", `${instructions} Reply to the customer in 2-3 sentences.`],
      ["human", state.ticket],
    ]);
    return { reply: res.text, steps: [...state.steps, name] };
  };
}

// 3. Graph ---------------------------------------------------------------------
const app = new StateGraph(TicketState)
  .addNode("classify", classify)
  .addNode("billing", specialist("billing", "You are a billing specialist. Offer to open a refund request if relevant."))
  .addNode("technical", specialist("technical", "You are a support engineer. Ask for one specific diagnostic detail."))
  .addNode("other", specialist("other", "You are a friendly generalist support agent."))
  .addEdge(START, "classify")
  .addConditionalEdges("classify", (s: Ticket) => s.category ?? "other", ["billing", "technical", "other"])
  .addEdge("billing", END)
  .addEdge("technical", END)
  .addEdge("other", END)
  .compile();

section("Graph (paste into https://mermaid.live to visualise)");
console.log((await app.getGraphAsync()).drawMermaid());

for (const ticket of [
  "I was charged for the Pro plan after I cancelled last week.",
  "Webhooks stopped arriving since yesterday's deploy, status page says all green.",
]) {
  section(`Ticket: ${ticket}`);
  const out = await app.invoke({ ticket });
  console.log("path :", out.steps.join("  ->  "));
  console.log("reply:", out.reply);
}
