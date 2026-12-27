/**
 * LESSON 03 - Structured output
 *
 * Concepts:
 *  - Agents need machine-readable output, not just prose.
 *  - `withStructuredOutput(zodSchema)` returns a typed object instead of an AIMessage.
 *  - method "jsonSchema" uses Claude's native structured outputs: the response is
 *    constrained to your schema. (Claude Opus 5.5 doesn't support forced tool calls,
 *    so prefer "jsonSchema" over the default "functionCalling" method.)
 *
 * Run: npm run lesson:03 -w server
 */
import { z } from "zod";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { createModel, section } from "../lib/model.js";

const model = createModel({ effort: "low" });

section("1. Extract a typed object from free text");
const Contact = z.object({
  name: z.string().describe("Full name"),
  email: z.string().nullable().describe("Email address if present, else null"),
  company: z.string().nullable(),
  topics: z.array(z.string()).describe("What they want to talk about"),
});

const extractor = model.withStructuredOutput(Contact, { name: "contact", method: "jsonSchema" });
const contact = await extractor.invoke(
  "Hi, I'm Priya Raman from Acme Robotics (priya@acme.io). Keen to chat about LangGraph checkpointers and evals.",
);
console.log(contact); // <- typed: { name: string; email: string | null; ... }
console.log("Topics count:", contact.topics.length);

section("2. Classification as a routing primitive (used again in lesson 06)");
const Route = z.object({
  category: z.enum(["billing", "technical", "sales", "other"]),
  urgency: z.enum(["low", "medium", "high"]),
  reasoning: z.string().describe("One sentence explaining the choice"),
});

const classify = ChatPromptTemplate.fromMessages([
  ["system", "Classify customer support messages."],
  ["human", "{message}"],
]).pipe(model.withStructuredOutput(Route, { name: "route", method: "jsonSchema" }));

for (const message of [
  "My card was charged twice this month!!",
  "The API returns 502 every time I upload a file larger than 10MB.",
  "Do you offer discounts for a 200-seat team?",
]) {
  console.log(message, "\n  ->", await classify.invoke({ message }));
}
