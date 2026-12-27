import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type {
  BaseLanguageModelInput,
  StructuredOutputMethodOptions,
  ToolDefinition,
} from '@langchain/core/language_models/base';
import {
  BaseChatModel,
  type BaseChatModelCallOptions,
  type BaseChatModelParams,
  type BindToolsInput,
  type LangSmithParams,
} from '@langchain/core/language_models/chat_models';
import { assembleStructuredOutputPipeline } from '@langchain/core/language_models/structured_output';
import { AIMessage, AIMessageChunk, type BaseMessage, ToolMessage } from '@langchain/core/messages';
import { defaultToolCallParser } from '@langchain/core/messages/tool';
import { ChatGenerationChunk, type ChatResult } from '@langchain/core/outputs';
import { Runnable, RunnableLambda } from '@langchain/core/runnables';
import { convertEventStreamToIterableReadableDataStream } from '@langchain/core/utils/event_source_parse';
import { convertToOpenAITool } from '@langchain/core/utils/function_calling';
import { toJsonSchema } from '@langchain/core/utils/json_schema';
import {
  type SerializableSchema,
  isSerializableSchema,
} from '@langchain/core/utils/standard_schema';
import {
  type InteropZodType,
  getSchemaDescription,
  interopSafeParseAsync,
  isInteropZodSchema,
} from '@langchain/core/utils/types';
import type {
  AgentRouterChatRequestBody,
  AgentRouterChatResponse,
  AgentRouterMessage,
  AgentRouterRole,
  AgentRouterStreamChunk,
  AgentRouterToolChoice,
  AgentRouterToolDefinition,
} from './types.js';

const DEFAULT_BASE_URL = 'https://agentrouter.org/v1';


const IDENTITY_HEADERS: Readonly<Record<string, string>> = {
  Originator: 'codex_cli_rs',
  'User-Agent': 'codex_cli_rs/0.101.0 (Mac OS 26.0.1; arm64) Apple_Terminal/464',
  Version: '0.101.0',
};

export interface AgentRouterChatModelCallOptions extends BaseChatModelCallOptions {
  tools?: AgentRouterToolDefinition[];
  tool_choice?: AgentRouterToolChoice;
}

export interface AgentRouterChatModelParams extends BaseChatModelParams {
  model: string;
  apiKey: string;
  baseUrl?: string;
  maxTokens?: number;
}

function messageContentToString(content: BaseMessage['content']): string {
  if (typeof content === 'string') return content;
  return content
    .map((part) =>
      typeof part === 'string'
        ? part
        : 'text' in part && typeof part.text === 'string'
          ? part.text
          : '',
    )
    .join('');
}

function convertMessage(message: BaseMessage): AgentRouterMessage {
  const type = message.getType();
  const content = messageContentToString(message.content);

  if (type === 'system') return { role: 'system', content };
  if (type === 'human') return { role: 'user', content };
  if (type === 'tool') {
    const toolMessage = message as ToolMessage;
    return { role: 'tool', content, tool_call_id: toolMessage.tool_call_id };
  }
  if (type === 'ai') {
    const aiMessage = message as AIMessage;
    const toolCalls = aiMessage.tool_calls?.length
      ? aiMessage.tool_calls.map((toolCall) => ({
          id: toolCall.id ?? '',
          type: 'function' as const,
          function: { name: toolCall.name, arguments: JSON.stringify(toolCall.args ?? {}) },
        }))
      : undefined;
    return {
      role: 'assistant' as AgentRouterRole,
      content: content || null,
      tool_calls: toolCalls,
    };
  }
  throw new Error(
    `AgentRouterChatModel: unsupported message type "${type}" — expected system/human/ai/tool.`,
  );
}

/**
 * `BaseChatModel` for Claude (and other) models served through AgentRouter's
 * `/v1/chat/completions` endpoint. Does its own `fetch()` rather than using `@langchain/openai`,
 * which makes it a compact example of a hand-written LangChain provider: message conversion,
 * `_generate`, SSE streaming, `bindTools` and `withStructuredOutput`.
 */
export class AgentRouterChatModel extends BaseChatModel<AgentRouterChatModelCallOptions> {
  static lc_name(): string {
    return 'AgentRouterChatModel';
  }

  readonly model: string;
  readonly maxTokens?: number;
  private readonly apiKey: string;
  private readonly baseUrl: string;

  constructor(fields: AgentRouterChatModelParams) {
    super(fields);
    if (!fields.apiKey) {
      throw new Error('AgentRouterChatModel: apiKey is required (set AGENTROUTER_API_KEY).');
    }
    this.model = fields.model;
    this.apiKey = fields.apiKey;
    this.baseUrl = fields.baseUrl ?? DEFAULT_BASE_URL;
    this.maxTokens = fields.maxTokens;
  }

  _llmType(): string {
    return 'agentrouter';
  }

  get lc_secrets(): Record<string, string> {
    return { apiKey: 'AGENTROUTER_API_KEY' };
  }

  invocationParams(): Record<string, unknown> {
    return { model: this.model, max_tokens: this.maxTokens };
  }

  getLsParams(options: this['ParsedCallOptions']): LangSmithParams {
    return {
      ls_provider: 'agentrouter',
      ls_model_name: this.model,
      ls_model_type: 'chat',
      ls_max_tokens: this.maxTokens,
      ls_stop: options.stop,
    };
  }

  bindTools(
    tools: BindToolsInput[],
    kwargs?: Partial<AgentRouterChatModelCallOptions>,
  ): Runnable<BaseLanguageModelInput, AIMessageChunk, AgentRouterChatModelCallOptions> {
    const formattedTools = tools.map(
      (tool) => convertToOpenAITool(tool) as AgentRouterToolDefinition,
    );
    return this.withConfig({ tools: formattedTools, ...kwargs });
  }

  private buildRequestBody(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    stream: boolean,
  ): AgentRouterChatRequestBody {
    return {
      model: this.model,
      messages: messages.map(convertMessage),
      stream,
      max_tokens: this.maxTokens,
      tools: options.tools,
      tool_choice: options.tool_choice,
    };
  }

  private async postChatCompletion(
    body: AgentRouterChatRequestBody,
    signal?: AbortSignal,
  ): Promise<Response> {
    const response = await fetch(`${this.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.apiKey}`,
        ...IDENTITY_HEADERS,
      },
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok) {
      const errorText = await response.text().catch(() => '<unreadable body>');
      throw new Error(
        `AgentRouterChatModel: request failed with HTTP ${response.status}: ${errorText}`,
      );
    }

    return response;
  }

  async _generate(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    const body = this.buildRequestBody(messages, options, false);
    const response = await this.postChatCompletion(body, options.signal);

    let payload: AgentRouterChatResponse;
    try {
      payload = (await response.json()) as AgentRouterChatResponse;
    } catch (error) {
      throw new Error(
        `AgentRouterChatModel: response body was not valid JSON: ${(error as Error).message}`,
      );
    }

    const choice = payload.choices?.[0];
    if (!choice) {
      throw new Error('AgentRouterChatModel: response had no choices.');
    }

    const [toolCalls, invalidToolCalls] = defaultToolCallParser(choice.message.tool_calls ?? []);
    const aiMessage = new AIMessage({
      content: choice.message.content ?? '',
      tool_calls: toolCalls.length ? toolCalls : undefined,
      invalid_tool_calls: invalidToolCalls.length ? invalidToolCalls : undefined,
      usage_metadata: payload.usage
        ? {
            input_tokens: payload.usage.prompt_tokens ?? 0,
            output_tokens: payload.usage.completion_tokens ?? 0,
            total_tokens:
              payload.usage.total_tokens ??
              (payload.usage.prompt_tokens ?? 0) + (payload.usage.completion_tokens ?? 0),
          }
        : undefined,
    });

    // No token-by-token callback here — this is the non-streaming path, invoked once per call.
    void runManager;

    return {
      generations: [
        {
          text: typeof aiMessage.content === 'string' ? aiMessage.content : '',
          message: aiMessage,
          generationInfo: { finishReason: choice.finish_reason },
        },
      ],
      llmOutput: { tokenUsage: payload.usage },
    };
  }

  async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    const body = this.buildRequestBody(messages, options, true);
    const response = await this.postChatCompletion(body, options.signal);

    if (!response.body) {
      throw new Error('AgentRouterChatModel: streaming response had no body.');
    }

    // A gateway can answer HTTP 200 with a plain JSON/HTML error instead of an event stream.
    const contentType = response.headers.get('content-type') ?? '';
    if (/application\/json|text\/html/i.test(contentType)) {
      const text = await response.text();
      throw new Error(
        `AgentRouterChatModel: expected an event stream but got ${contentType}: ${text.slice(0, 500)}`,
      );
    }

    let receivedChunk = false;
    let lastSkipped = '';
    const dataStream = convertEventStreamToIterableReadableDataStream(response.body);

    for await (const line of dataStream) {
      if (line === '[DONE]') break;

      // AgentRouter interleaves stray `data: null` keepalive lines between real chunks — skip
      // anything that doesn't parse to a usable chunk object rather than treating it as an error.
      let chunk: AgentRouterStreamChunk | null;
      try {
        chunk = JSON.parse(line) as AgentRouterStreamChunk | null;
      } catch {
        lastSkipped = line;
        continue;
      }
      if (!chunk) continue;
      if ('error' in chunk && chunk.error) {
        throw new Error(
          `AgentRouterChatModel: error in stream: ${JSON.stringify(chunk.error).slice(0, 500)}`,
        );
      }

      const delta = chunk.choices?.[0]?.delta;
      if (!delta) {
        lastSkipped = line;
        continue;
      }

      const toolCallChunks = delta.tool_calls?.map((toolCall) => ({
        name: toolCall.function?.name,
        args: toolCall.function?.arguments,
        id: toolCall.id,
        index: toolCall.index,
      }));

      const text = delta.content ?? '';
      const messageChunk = new AIMessageChunk({ content: text, tool_call_chunks: toolCallChunks });

      if (text) await runManager?.handleLLMNewToken(text);

      receivedChunk = true;
      yield new ChatGenerationChunk({ text, message: messageChunk });
    }

    if (!receivedChunk) {
      throw new Error(
        `AgentRouterChatModel: "${this.model}" returned an empty stream (HTTP ${response.status}, ${contentType || 'no content-type'}). ` +
          `Last unrecognised data: ${lastSkipped.slice(0, 500) || 'none'}`,
      );
    }
  }

  /**
   * Tool-forced structured output (design doc §6) — the OpenAI-compatible analogue of Anthropic's
   * "one tool, `tool_choice` forced to it" pattern: builds a single function tool from `outputSchema`,
   * forces the model to call it, and returns the parsed arguments directly (never wrapped in an
   * AIMessage) so call sites can destructure the result exactly like every other provider's
   * `.withStructuredOutput()` already does. Throws — rather than returning a sentinel — on a missing
   * or schema-mismatched tool call, matching every other failure mode this class throws on; the
   * extraction nodes' own retry loops are what catch it.
   */
  override withStructuredOutput<
    RunOutput extends Record<string, unknown> = Record<string, unknown>,
  >(
    outputSchema:
      | InteropZodType<RunOutput>
      | SerializableSchema<RunOutput>
      | Record<string, unknown>,
    config?: StructuredOutputMethodOptions<boolean>,
  ):
    | Runnable<BaseLanguageModelInput, RunOutput>
    | Runnable<BaseLanguageModelInput, { raw: BaseMessage; parsed: RunOutput }> {
    const functionName = config?.name ?? 'extract';
    const description =
      getSchemaDescription(outputSchema as Parameters<typeof getSchemaDescription>[0]) ??
      'Structured output matching the required schema.';
    const parameters = toJsonSchema(outputSchema as Parameters<typeof toJsonSchema>[0]) as Record<
      string,
      unknown
    >;

    const tool: ToolDefinition = {
      type: 'function',
      function: { name: functionName, description, parameters },
    };

    const boundLlm = this.bindTools([tool], {
      tool_choice: { type: 'function', function: { name: functionName } },
    });

    const parseOutput = RunnableLambda.from(async (message: AIMessageChunk): Promise<RunOutput> => {
      const toolCall = message.tool_calls?.find((tc) => tc.name === functionName);
      if (!toolCall) {
        throw new Error(
          `AgentRouterChatModel: expected a "${functionName}" tool call in the response but got none — the endpoint may have declined to call the forced tool, or returned a malformed tool_calls block.`,
        );
      }
      if (isInteropZodSchema(outputSchema)) {
        const parsed = await interopSafeParseAsync(outputSchema, toolCall.args);
        if (!parsed.success) {
          throw new Error(
            `AgentRouterChatModel: "${functionName}" tool call arguments did not match the schema: ${JSON.stringify(parsed.error?.issues)}`,
          );
        }
        return parsed.data as RunOutput;
      }
      if (isSerializableSchema(outputSchema)) {
        const validated = await outputSchema['~standard'].validate(toolCall.args);
        if (validated.issues) {
          throw new Error(
            `AgentRouterChatModel: "${functionName}" tool call arguments did not match the schema: ${JSON.stringify(validated.issues)}`,
          );
        }
        return validated.value as RunOutput;
      }
      return toolCall.args as RunOutput;
    });

    const includeRaw = config?.includeRaw ?? false;
    return assembleStructuredOutputPipeline(
      boundLlm,
      parseOutput,
      includeRaw,
      includeRaw ? 'AgentRouterStructuredOutputRunnable' : 'AgentRouterStructuredOutput',
    );
  }
}
