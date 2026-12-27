import { registerConfigureHook } from "@langchain/core/context";
import { CallbackHandler } from "@langfuse/langchain";
import { LangfuseSpanProcessor } from "@langfuse/otel";
import { NodeTracerProvider } from "@opentelemetry/sdk-trace-node";

/**
 * Langfuse tracing (self-hosted or cloud), switched on from server/.env.
 *
 * lib/model.ts imports this file, so the web agent and every lesson are traced
 * without passing `callbacks` to each call:
 *  - the hook makes LangChain attach a Langfuse CallbackHandler to every top-level run
 *    whenever LANGFUSE_TRACING=true (nested runs inherit it);
 *  - the handler emits OpenTelemetry spans, which the span processor sends to Langfuse.
 */
export const langfuseTracing =
  process.env.LANGFUSE_TRACING === "true" &&
  Boolean(process.env.LANGFUSE_PUBLIC_KEY && process.env.LANGFUSE_SECRET_KEY);

export const langfuseBaseUrl = process.env.LANGFUSE_BASE_URL || "https://cloud.langfuse.com";

if (langfuseTracing) {
  const provider = new NodeTracerProvider({
    // "immediate" sends each span as it ends, so Ctrl+C or a tsx restart loses very little.
    spanProcessors: [new LangfuseSpanProcessor({ baseUrl: langfuseBaseUrl, exportMode: "immediate" })],
  });
  provider.register();
  registerConfigureHook({ handlerClass: CallbackHandler, envVar: "LANGFUSE_TRACING" });
}

/** Ask Langfuse whether the keys work. Returns a problem description, or undefined if all is well. */
export async function checkLangfuse(): Promise<string | undefined> {
  const auth = Buffer.from(`${process.env.LANGFUSE_PUBLIC_KEY}:${process.env.LANGFUSE_SECRET_KEY}`).toString("base64");
  try {
    const res = await fetch(new URL("/api/public/projects", langfuseBaseUrl), {
      headers: { Authorization: `Basic ${auth}` },
      signal: AbortSignal.timeout(5000),
    });
    if (res.status === 401) return "the API keys were rejected (401)";
    return res.ok ? undefined : `HTTP ${res.status}`;
  } catch (err) {
    return `not reachable (${(err as Error).message})`;
  }
}
