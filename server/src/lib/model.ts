import { ChatAnthropic } from "@langchain/anthropic";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AgentRouterChatModel } from "./agentrouter/index.js";
import "./langfuse.js"; // turns on Langfuse tracing when configured

/**
 * One place to create the chat model used by every lesson and agent.
 *
 * PROVIDER=anthropic (default) - Claude via the official @langchain/anthropic integration.
 * PROVIDER=agentrouter         - AgentRouter's OpenAI-compatible endpoint via the
 *                                hand-written AgentRouterChatModel (see lesson 10).
 *
 * Notes on Claude Opus 5.5 (the default Anthropic model):
 * - Thinking is always on (adaptive). You control depth with `effort`
 *   (low | medium | high | xhigh | max). The API default is "medium".
 * - Sampling params (temperature / topP / topK) are not accepted - don't set them.
 * - Forced tool calling (tool_choice "any"/"tool") is not accepted, so structured
 *   output uses the native JSON-schema mode instead (see lesson 03).
 * - Server-side refusal fallbacks are enabled: if a safety classifier declines a
 *   request, the API retries on a suitable fallback model for you.
 */
export const PROVIDER = (process.env.PROVIDER ?? "anthropic") as "anthropic" | "agentrouter";
export const MODEL =
  PROVIDER === "agentrouter"
    ? (process.env.AGENTROUTER_MODEL ?? "deepseek-v4.1-flash")
    : (process.env.MODEL ?? "claude-opus-5-5");

/** Any provider's chat model, as the lessons use it (always supports tools). */
export type ChatModel = BaseChatModel & { bindTools: NonNullable<BaseChatModel["bindTools"]> };

export type Effort = "low" | "medium" | "high" | "xhigh" | "max";

export interface ModelOptions {
  /** Anthropic only - gateways generally don't pass this through. */
  effort?: Effort;
  maxTokens?: number;
  /** Stream tokens as they are generated (used by `.stream()` and agents). */
  streaming?: boolean;
}

export function createModel(opts: ModelOptions = {}): ChatModel {
  return PROVIDER === "agentrouter" ? createAgentRouterModel(opts) : createAnthropicModel(opts);
}

export function createAnthropicModel({ effort = "medium", maxTokens = 16000, streaming = false }: ModelOptions = {}) {
  if (!process.env.ANTHROPIC_API_KEY) {
    throw new Error("ANTHROPIC_API_KEY is not set. Copy server/.env.example to server/.env and fill it in.");
  }
  return new ChatAnthropic({
    model: process.env.MODEL ?? "claude-opus-5-5",
    maxTokens,
    streaming,
    outputConfig: { effort },
    betas: ["server-side-fallback-2026-07-01"],
    invocationKwargs: { fallbacks: "default" },
  });
}

export function createAgentRouterModel({ maxTokens = 16000 }: ModelOptions = {}) {
  const apiKey = process.env.AGENTROUTER_API_KEY;
  if (!apiKey) throw new Error("PROVIDER=agentrouter needs AGENTROUTER_API_KEY in server/.env.");
  return new AgentRouterChatModel({
    model: process.env.AGENTROUTER_MODEL ?? "claude-opus-5-5",
    apiKey,
    baseUrl: process.env.AGENTROUTER_BASE_URL || undefined, // default https://agentrouter.org/v1
    maxTokens,
  });
}

/** Whether the selected provider has the keys it needs. */
export function providerConfigured(): boolean {
  return PROVIDER === "agentrouter" ? Boolean(process.env.AGENTROUTER_API_KEY) : Boolean(process.env.ANTHROPIC_API_KEY);
}

/** Small helper for lesson output. */
export function section(title: string) {
  console.log(`\n${"=".repeat(70)}\n${title}\n${"=".repeat(70)}`);
}
