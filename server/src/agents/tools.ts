import { tool } from "langchain";
import { z } from "zod";

/**
 * Tools are just functions + a name, description and input schema.
 * The model reads the description to decide WHEN to call a tool, and the
 * schema to decide WHAT arguments to pass. Write them like docs for a colleague.
 */

export const calculator = tool(
  async ({ expression }) => {
    // Only allow digits, whitespace, operators and parentheses - never eval arbitrary input.
    if (!/^[\d\s+\-*/().%^]+$/.test(expression)) {
      return `Error: unsupported characters in "${expression}". Use numbers and + - * / % ^ ( ) only.`;
    }
    try {
      const result = Function(`"use strict"; return (${expression.replace(/\^/g, "**")});`)();
      return String(result);
    } catch (err) {
      return `Error evaluating "${expression}": ${(err as Error).message}`;
    }
  },
  {
    name: "calculator",
    description: "Evaluate an arithmetic expression exactly. Use this for any math instead of computing in your head.",
    schema: z.object({
      expression: z.string().describe("Arithmetic expression, e.g. '(12.5 * 4) / 3' or '2^10'"),
    }),
  },
);

export const getCurrentTime = tool(
  async ({ timeZone }) => {
    try {
      return new Date().toLocaleString("en-US", { timeZone, dateStyle: "full", timeStyle: "long" });
    } catch {
      return `Error: unknown time zone "${timeZone}". Use an IANA name like "Asia/Kolkata".`;
    }
  },
  {
    name: "get_current_time",
    description: "Get the current date and time in a given IANA time zone.",
    schema: z.object({
      timeZone: z.string().describe("IANA time zone, e.g. 'America/New_York', 'Asia/Kolkata', 'UTC'"),
    }),
  },
);

// A fake weather API so the lessons work without extra API keys.
const FAKE_WEATHER: Record<string, { tempC: number; condition: string }> = {
  london: { tempC: 9, condition: "light rain" },
  "new york": { tempC: 4, condition: "clear" },
  bengaluru: { tempC: 24, condition: "partly cloudy" },
  hyderabad: { tempC: 27, condition: "sunny" },
  tokyo: { tempC: 11, condition: "windy" },
  sydney: { tempC: 26, condition: "sunny" },
};

export const getWeather = tool(
  async ({ city }) => {
    const w = FAKE_WEATHER[city.toLowerCase().trim()];
    if (!w) return `No weather data for "${city}". Known cities: ${Object.keys(FAKE_WEATHER).join(", ")}.`;
    return JSON.stringify({ city, ...w });
  },
  {
    name: "get_weather",
    description: "Get the current weather for a city (demo data). Returns temperature in Celsius and conditions.",
    schema: z.object({ city: z.string().describe("City name, e.g. 'London'") }),
  },
);

// A tiny "knowledge base" to show retrieval as a tool.
const NOTES = [
  { title: "LangChain", body: "LangChain provides model wrappers, prompts, tools, output parsers and the createAgent() helper." },
  { title: "LangGraph", body: "LangGraph models an agent as a graph of nodes sharing state, with checkpointers for memory and interrupts for human-in-the-loop." },
  { title: "LangSmith", body: "LangSmith records traces of every run and lets you build datasets and run evaluations against them." },
  { title: "ReAct", body: "ReAct = Reason + Act: the model alternates between thinking, calling a tool, and observing the result until it can answer." },
];

export const searchNotes = tool(
  async ({ query }) => {
    const terms = query.toLowerCase().split(/\W+/).filter(Boolean);
    const hits = NOTES.filter((n) => terms.some((t) => `${n.title} ${n.body}`.toLowerCase().includes(t)));
    return hits.length ? hits.map((n) => `## ${n.title}\n${n.body}`).join("\n\n") : "No matching notes.";
  },
  {
    name: "search_notes",
    description: "Search the course notes about LangChain, LangGraph, LangSmith and agent concepts.",
    schema: z.object({ query: z.string().describe("Keywords to search for") }),
  },
);

export const allTools = [calculator, getCurrentTime, getWeather, searchNotes];
