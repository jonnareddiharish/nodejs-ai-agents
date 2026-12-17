/**
 * LESSON 09 - LangSmith: tracing and evaluation
 *
 * Concepts:
 *  - TRACING: with LANGSMITH_TRACING=true + LANGSMITH_API_KEY, every LangChain /
 *    LangGraph run is recorded automatically - you already traced lessons 01-08!
 *  - traceable(): trace YOUR OWN functions too, so they appear as parent runs.
 *  - runName / tags / metadata: make traces easy to filter in the UI.
 *  - EVALUATION: a dataset of inputs + reference outputs, a target function,
 *    and evaluators that score each run. Re-run after every prompt/model change
 *    and compare experiments side by side in LangSmith.
 *
 * Run: npm run lesson:09 -w server   (needs LANGSMITH_API_KEY)
 */
import { z } from "zod";
import { Client } from "langsmith";
import { traceable } from "langsmith/traceable";
import { evaluate } from "langsmith/evaluation";
import { createAgent } from "langchain";
import { createModel, section } from "../lib/model.js";
import { allTools } from "../agents/tools.js";

if (!process.env.LANGSMITH_API_KEY) {
  console.error("Set LANGSMITH_API_KEY (and LANGSMITH_TRACING=true) in server/.env to run this lesson.");
  process.exit(1);
}

const agent = createAgent({
  model: createModel({ effort: "low" }),
  tools: allTools,
  systemPrompt: "Answer using tools when useful. Reply with just the answer, no extra prose.",
});

// ---------------------------------------------------------------------------
section("1. traceable() - wrap your own code so it shows up as a parent run");
const answerQuestion = traceable(
  async (question: string) => {
    const result = await agent.invoke({ messages: [{ role: "user", content: question }] });
    return result.messages.at(-1)?.text ?? "";
  },
  { name: "answer_question", run_type: "chain", tags: ["lesson-09"], metadata: { course: "nodejs-ai-agents" } },
);
console.log(await answerQuestion("What is 2^16?"));
console.log(`\nOpen https://smith.langchain.com -> project "${process.env.LANGSMITH_PROJECT ?? "default"}" to see the trace.`);

// ---------------------------------------------------------------------------
section("2. Create (or reuse) a dataset");
const client = new Client();
const DATASET = "nodejs-ai-agents-quiz";
const examples = [
  { inputs: { question: "What is 15% of 240?" }, outputs: { answer: "36" } },
  { inputs: { question: "What is the temperature in Tokyo in Celsius?" }, outputs: { answer: "11" } },
  { inputs: { question: "What is (7 + 3) * 12?" }, outputs: { answer: "120" } },
  { inputs: { question: "Which library adds checkpointers and interrupts for agents?" }, outputs: { answer: "LangGraph" } },
];
if (!(await client.hasDataset({ datasetName: DATASET }))) {
  const ds = await client.createDataset(DATASET, { description: "Tiny quiz for lesson 09" });
  await client.createExamples(examples.map((e) => ({ ...e, dataset_id: ds.id })));
  console.log(`Created dataset "${DATASET}" with ${examples.length} examples.`);
} else {
  console.log(`Dataset "${DATASET}" already exists - reusing it.`);
}

// ---------------------------------------------------------------------------
section("3. Evaluate the agent against the dataset");

// Code evaluator: cheap, deterministic.
const containsAnswer = ({ outputs, referenceOutputs }: { outputs: Record<string, any>; referenceOutputs?: Record<string, any> }) => ({
  key: "contains_answer",
  score: String(outputs.answer).toLowerCase().includes(String(referenceOutputs?.answer).toLowerCase()) ? 1 : 0,
});

// LLM-as-judge evaluator: flexible, for fuzzy criteria.
const judge = createModel({ effort: "low" }).withStructuredOutput(
  z.object({ correct: z.boolean(), reason: z.string() }),
  { name: "grade", method: "jsonSchema" },
);
const llmJudge = async ({ inputs, outputs, referenceOutputs }: {
  inputs: Record<string, any>; outputs: Record<string, any>; referenceOutputs?: Record<string, any>;
}) => {
  const grade = await judge.invoke(
    `Question: ${inputs.question}\nReference answer: ${referenceOutputs?.answer}\nStudent answer: ${outputs.answer}\n\n` +
      "Is the student answer factually consistent with the reference? Ignore formatting.",
  );
  return { key: "llm_judge_correct", score: grade.correct ? 1 : 0, comment: grade.reason };
};

const results = await evaluate(
  async (inputs: Record<string, any>) => ({ answer: await answerQuestion(inputs.question) }),
  {
    data: DATASET,
    evaluators: [containsAnswer, llmJudge],
    experimentPrefix: "lesson-09",
    maxConcurrency: 2,
  },
);

for (const row of results.results) {
  const scores = row.evaluationResults.results.map((r) => `${r.key}=${r.score}`).join(" ");
  console.log(`${row.example.inputs.question}\n   -> ${row.run.outputs?.answer}   [${scores}]`);
}
console.log("\nCompare experiments in LangSmith -> Datasets & Experiments ->", DATASET);
