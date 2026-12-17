/**
 * LESSON 10 - A hand-written chat model: AgentRouterChatModel
 *
 * Concepts:
 *  - What a provider integration really does: messages -> JSON -> HTTP -> AIMessage.
 *  - The OpenAI Chat Completions wire format that AgentRouter (and most gateways) speak.
 *  - Extending BaseChatModel: implement _generate + _streamResponseChunks + bindTools,
 *    and you get invoke/stream/batch/pipe/tracing/createAgent for free.
 *  - How a provider error surfaces: HTTP failure -> thrown Error -> your app / agent / UI.
 *
 * Read server/src/lib/agentrouter/agentrouter-chat-model.ts alongside this file.
 *
 * Setup (server/.env):  AGENTROUTER_API_KEY=...   AGENTROUTER_MODEL=claude-opus-5-5
 *
 * Expected today: AgentRouter rejects this generic client (HTTP 401), so every step below
 * prints the error it produced. That's the point of the demo - see how each layer reports it.
 *
 * Run: npm run lesson:10
 */
import { z } from "zod";
import { createAgent } from "langchain";
import { createAgentRouterModel, section } from "../lib/model.js";
import { allTools } from "../agents/tools.js";

const model = createAgentRouterModel({ maxTokens: 2000 });
const baseUrl = (process.env.AGENTROUTER_BASE_URL || "https://agentrouter.org/v1").replace(/\/+$/, "");
console.log(`AgentRouter: ${baseUrl}   model: ${model.model}`);

/** Run one step; print the result, or the error exactly as LangChain surfaced it. */
async function step(title: string, fn: () => Promise<void>) {
  section(title);
  try {
    await fn();
  } catch (err) {
    console.log(`✗ ${(err as Error).name}: ${(err as Error).message}`);
  }
}

await step("1. The raw HTTP call - this is all a chat model integration wraps", async () => {
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${process.env.AGENTROUTER_API_KEY}` },
    body: JSON.stringify({
      model: model.model,
      max_tokens: 200,
      messages: [{ role: "user", content: "What is an OpenAI-compatible API? One sentence." }],
    }),
  });
  console.log(`HTTP ${res.status} ${res.statusText}`);
  console.log((await res.text()).slice(0, 500));
});

await step("2. invoke() through AgentRouterChatModel (_generate)", async () => {
  const reply = await model.invoke([
    ["system", "Answer in one sentence."],
    ["human", "What is an OpenAI-compatible API?"],
  ]);
  console.log(reply.text, "\nusage:", reply.usage_metadata);
});

await step("3. stream() (_streamResponseChunks parsing Server-Sent Events)", async () => {
  for await (const chunk of await model.stream("Count from 1 to 10, comma separated.")) {
    process.stdout.write(chunk.text);
  }
  console.log();
});

await step("4. bindTools() - tool calls in LangChain's standard shape", async () => {
  const reply = await model.bindTools(allTools).invoke("What's the weather in Hyderabad?");
  console.log("tool_calls:", reply.tool_calls);
});

await step("5. withStructuredOutput() - one forced 'extract' tool", async () => {
  const Movie = z.object({ title: z.string(), year: z.number(), genres: z.array(z.string()) });
  console.log(await model.withStructuredOutput(Movie, { name: "movie" }).invoke("Inception, the 2010 sci-fi heist film."));
});

await step("6. Inside createAgent() - any error is raised from the agent's model node", async () => {
  const agent = createAgent({ model, tools: allTools, systemPrompt: "Use tools when useful. Be brief." });
  const result = await agent.invoke({ messages: [{ role: "user", content: "How much warmer is Sydney than Tokyo?" }] });
  console.log(result.messages.at(-1)?.text);
});

console.log("\nIn the web UI: set PROVIDER=agentrouter in server/.env, run `npm run dev`, and send a message -");
console.log("the same error arrives as an SSE `error` event and is shown under the reply.");
