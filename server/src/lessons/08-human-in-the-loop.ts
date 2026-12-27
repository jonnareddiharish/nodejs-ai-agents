/**
 * LESSON 08 - Human-in-the-loop with interrupt() and Command({ resume })
 *
 * Concepts:
 *  - interrupt(payload) PAUSES the graph mid-node and surfaces `payload` to the caller.
 *  - The paused state is saved by the checkpointer (required for interrupts).
 *  - Resume later - even from another process/request - with
 *    app.invoke(new Command({ resume: value }), sameThreadConfig).
 *    The value becomes the return value of interrupt() inside the node.
 *
 * The example: an agent drafts an email; a human must approve, edit or reject it
 * before the (fake) "send" step runs. Same pattern guards payments, deletes, deploys...
 *
 * Tip: createAgent() has humanInTheLoopMiddleware({ interruptOn: { tool_name: ... } })
 * that applies this pattern to any tool call - see the README.
 *
 * Run: npm run lesson:08 -w server   (interactive - answer in the terminal)
 */
import { createInterface } from "node:readline/promises";
import { z } from "zod";
import { Command, MemorySaver, StateGraph, StateSchema, START, END, interrupt } from "@langchain/langgraph";
import { createModel, section } from "../lib/model.js";

const model = createModel({ effort: "low" });

const EmailState = new StateSchema({
  request: z.string(),
  draft: z.string().optional(),
  status: z.enum(["drafted", "approved", "rejected", "sent"]).optional(),
});
type State = typeof EmailState.State;

type Review = { action: "approve" } | { action: "edit"; text: string } | { action: "reject" };

const app = new StateGraph(EmailState)
  .addNode("draft", async (s: State) => {
    const res = await model.invoke(`Write a short, friendly email (max 80 words, no subject line) for: ${s.request}`);
    return { draft: res.text, status: "drafted" as const };
  })
  .addNode("human_review", (s: State) => {
    // Execution stops here until someone resumes with a Review.
    const review = interrupt<{ draft: string; question: string }, Review>({
      draft: s.draft!,
      question: "Approve, edit or reject this email?",
    });
    if (review.action === "reject") return { status: "rejected" as const };
    if (review.action === "edit") return { draft: review.text, status: "approved" as const };
    return { status: "approved" as const };
  })
  .addNode("send", (s: State) => {
    console.log(`\n📧 (pretend) SENDING:\n${s.draft}\n`);
    return { status: "sent" as const };
  })
  .addEdge(START, "draft")
  .addEdge("draft", "human_review")
  .addConditionalEdges("human_review", (s: State) => (s.status === "approved" ? "send" : END), ["send", END])
  .addEdge("send", END)
  .compile({ checkpointer: new MemorySaver() }); // interrupts REQUIRE a checkpointer

const config = { configurable: { thread_id: `email-${Date.now()}` } };

section("1. Run until the interrupt");
await app.invoke({ request: "Tell the team the demo moved to Friday 3pm" }, config);
// The checkpointer saved the paused state; the interrupt payload lives on the pending task.
const snapshot = await app.getState(config);
const pending = snapshot.tasks[0]?.interrupts[0]?.value as { draft: string; question: string } | undefined;
console.log("Graph paused. Next node:", snapshot.next);
console.log(`\n--- DRAFT ---\n${pending?.draft}\n-------------`);

section("2. A human decides");
let review: Review = { action: "approve" };
if (process.stdin.isTTY) {
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  const answer = (await rl.question("[a]pprove / [e]dit / [r]eject? ")).trim().toLowerCase();
  if (answer.startsWith("r")) review = { action: "reject" };
  else if (answer.startsWith("e")) review = { action: "edit", text: await rl.question("New email text: ") };
  rl.close();
} else {
  console.log("(no interactive terminal - auto-approving)");
}

section("3. Resume with Command({ resume })");
const final = await app.invoke(new Command({ resume: review }), config);
console.log("Final status:", final.status);
