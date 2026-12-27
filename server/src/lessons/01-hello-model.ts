/**
 * LESSON 01 - Talking to a chat model
 *
 * Concepts:
 *  - A ChatModel takes a list of messages and returns an AIMessage.
 *  - Messages have roles: system (instructions), human (user), ai (model).
 *  - `.invoke()` waits for the whole answer, `.stream()` yields chunks as they arrive.
 *  - Every response carries usage metadata (token counts) - useful for cost tracking.
 *
 * Run: npm run lesson:01 -w server
 */
import { HumanMessage, SystemMessage } from "@langchain/core/messages";
import { createModel, section } from "../lib/model.js";

const model = createModel({ effort: "low" });

section("1. invoke() - single request/response");
const reply = await model.invoke([
  new SystemMessage("You are a concise tutor. Answer in at most 2 sentences."),
  new HumanMessage("What is an AI agent?"),
]);
console.log(reply.text);
console.log("\nToken usage:", reply.usage_metadata);

section("2. Shorthand - plain tuples instead of message classes");
const reply2 = await model.invoke([
  ["system", "You are a concise tutor."],
  ["human", "Name one difference between a chain and an agent."],
]);
console.log(reply2.text);

section("3. stream() - tokens as they are generated");
const stream = await model.stream("Write a haiku about graphs of nodes and edges.");
for await (const chunk of stream) {
  process.stdout.write(chunk.text);
}
console.log();

section("4. Multi-turn - the model is stateless, YOU send the history");
const history = [
  new HumanMessage("My name is Asha. Remember it."),
  await model.invoke("My name is Asha. Remember it."),
  new HumanMessage("What is my name?"),
];
console.log((await model.invoke(history)).text);
