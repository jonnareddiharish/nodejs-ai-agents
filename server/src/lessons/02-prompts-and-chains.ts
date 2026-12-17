/**
 * LESSON 02 - Prompt templates and chains (LCEL)
 *
 * Concepts:
 *  - ChatPromptTemplate: reusable prompts with {placeholders}.
 *  - Runnables: prompts, models and parsers all share invoke/stream/batch.
 *  - `.pipe()` composes runnables into a chain: prompt -> model -> parser.
 *  - RunnableSequence / RunnableParallel / RunnableLambda for richer pipelines.
 *
 * Run: npm run lesson:02 -w server
 */
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";
import { RunnableLambda, RunnableParallel } from "@langchain/core/runnables";
import { HumanMessage, AIMessage } from "@langchain/core/messages";
import { createModel, section } from "../lib/model.js";

const model = createModel({ effort: "low" });

section("1. A prompt template on its own");
const explainPrompt = ChatPromptTemplate.fromMessages([
  ["system", "You explain technical topics to a {audience}. Keep it under 60 words."],
  ["human", "Explain: {topic}"],
]);
const formatted = await explainPrompt.invoke({ audience: "10 year old", topic: "APIs" });
console.log(formatted.toChatMessages());

section("2. prompt -> model -> parser chain");
const explainChain = explainPrompt.pipe(model).pipe(new StringOutputParser());
console.log(await explainChain.invoke({ audience: "senior engineer", topic: "vector embeddings" }));

section("3. batch() - run the same chain on many inputs concurrently");
const results = await explainChain.batch(
  [
    { audience: "chef", topic: "recursion" },
    { audience: "musician", topic: "event loops" },
  ],
  { maxConcurrency: 2 },
);
results.forEach((r, i) => console.log(`[${i}] ${r}\n`));

section("4. Composing chains - parallel branches + a custom function step");
const toneChain = ChatPromptTemplate.fromTemplate("In one word, what is the tone of: {text}")
  .pipe(model)
  .pipe(new StringOutputParser());
const summaryChain = ChatPromptTemplate.fromTemplate("Summarize in 8 words or fewer: {text}")
  .pipe(model)
  .pipe(new StringOutputParser());

const analyze = RunnableParallel.from({ tone: toneChain, summary: summaryChain }).pipe(
  RunnableLambda.from((r: { tone: string; summary: string }) => `TONE=${r.tone.trim()} | SUMMARY=${r.summary.trim()}`),
);
console.log(
  await analyze.invoke({
    text: "We finally shipped the release after three weeks of late nights. The team is exhausted but proud.",
  }),
);

section("5. MessagesPlaceholder - inject chat history into a template");
const chatPrompt = ChatPromptTemplate.fromMessages([
  ["system", "You are a helpful assistant."],
  new MessagesPlaceholder("history"),
  ["human", "{question}"],
]);
const chatChain = chatPrompt.pipe(model).pipe(new StringOutputParser());
console.log(
  await chatChain.invoke({
    history: [new HumanMessage("I'm learning LangGraph."), new AIMessage("Great choice! What would you like to know?")],
    question: "What did I say I'm learning?",
  }),
);
