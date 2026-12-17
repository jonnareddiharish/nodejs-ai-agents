// Wire format for AgentRouter's `/v1/chat/completions` endpoint — an OpenAI Chat Completions
// shape (not Anthropic's Messages API), confirmed empirically against the real endpoint. See
// agentrouter-chat-model.ts's header comment for how the endpoint treats this client.

export type AgentRouterRole = 'system' | 'user' | 'assistant' | 'tool';

export interface AgentRouterToolCall {
  id: string;
  type: 'function';
  function: { name: string; arguments: string };
}

export interface AgentRouterMessage {
  role: AgentRouterRole;
  content: string | null;
  tool_calls?: AgentRouterToolCall[];
  tool_call_id?: string;
}

export interface AgentRouterToolDefinition {
  type: 'function';
  function: {
    name: string;
    description?: string;
    parameters: Record<string, unknown>;
  };
}

export type AgentRouterToolChoice =
  | 'auto'
  | 'none'
  | { type: 'function'; function: { name: string } };

export interface AgentRouterChatRequestBody {
  model: string;
  messages: AgentRouterMessage[];
  stream?: boolean;
  max_tokens?: number;
  tools?: AgentRouterToolDefinition[];
  tool_choice?: AgentRouterToolChoice;
}

export interface AgentRouterUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
}

export interface AgentRouterChatResponse {
  id: string;
  model: string;
  choices: Array<{
    index: number;
    message: AgentRouterMessage;
    finish_reason: string | null;
  }>;
  usage?: AgentRouterUsage;
}

export interface AgentRouterStreamToolCallDelta {
  index: number;
  id?: string;
  type?: 'function';
  function?: { name?: string; arguments?: string };
}

export interface AgentRouterStreamDelta {
  role?: AgentRouterRole;
  content?: string;
  tool_calls?: AgentRouterStreamToolCallDelta[];
}

export interface AgentRouterStreamChunk {
  id: string;
  model: string;
  choices: Array<{
    index: number;
    delta: AgentRouterStreamDelta;
    finish_reason: string | null;
  }>;
  usage?: AgentRouterUsage | null;
}
