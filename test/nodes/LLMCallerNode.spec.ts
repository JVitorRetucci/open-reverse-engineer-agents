import { describe, it, expect, vi } from 'vitest';

// Mock base Node class to allow importing LLMCallerNode without full project wiring
vi.mock('@agents/common/nodes/Node.js', () => ({ Node: class {} }));

import { LLMCallerNode } from '../../src/agents/main/nodes/LLMCallerNode';
import { AgentState } from '../../src/agents/common/states/AgentState';
import { BaseMessage, HumanMessage, SystemMessage, AIMessage } from '@langchain/core/messages';
import { LLMCreditLimitError } from '../../src/domain/agents/common/LLMCreditLimitError';
import { LLMRecoveryRequiredError } from '../../src/agents/common/errors/LLMRecoveryRequiredError';

describe('LLMCallerNode', () => {
  it('uses systemPromptVersion when present and windows history', async () => {
    const invokedWith: any[] = [];
    const mockLLM = {
      invoke: async (params: BaseMessage[]) => {
        invokedWith.push(params);
        return new AIMessage('ok');
      },
    } as any;

    const node = new LLMCallerNode(mockLLM, 2);

    const state: AgentState = {
      messages: [new HumanMessage('m1'), new HumanMessage('m2'), new HumanMessage('m3')],
      systemPromptVersion: 'v1',
    } as any;

    const newState = await node.execute(state);
    expect(invokedWith.length).toBe(1);
    const params = invokedWith[0];
    // first param should be SystemMessage with version marker
    expect((params[0] as SystemMessage).content).toContain('SystemPromptVersion:v1');
    // history window size is 2, so only last 2 messages passed
    expect(params.length).toBe(1 + 2); // system + 2 history
    expect(newState.messages[newState.messages.length - 1]).toBeInstanceOf(AIMessage);
  });

  it('falls back to full PROMPT_TEMPLATE when no version', async () => {
    const invokedWith: any[] = [];
    const mockLLM = {
      invoke: async (params: BaseMessage[]) => {
        invokedWith.push(params);
        return new AIMessage('ok');
      },
    } as any;

    const node = new LLMCallerNode(mockLLM, 5);

    const state: AgentState = {
      messages: [new HumanMessage('only')],
    } as any;

    await node.execute(state);
    const params = invokedWith[0];
    expect((params[0] as SystemMessage).content.length).toBeGreaterThan(10);
    expect(params.length).toBe(2); // system + 1 message
  });

  it('marks an initial chat turn as FIRST_RESPONSE', async () => {
    const invokedWith: BaseMessage[][] = [];
    const mockLLM = {
      invoke: async (params: BaseMessage[]) => {
        invokedWith.push(params);
        return new AIMessage('ok');
      },
    } as any;

    const node = new LLMCallerNode(mockLLM, 5);
    await node.execute({
      messages: [new HumanMessage('new chat')],
      isFirstResponse: true,
    } as AgentState);

    expect((invokedWith[0][0] as SystemMessage).content)
      .toContain('CONVERSATION_PHASE:FIRST_RESPONSE');
  });

  it('marks a chat with history as CONTINUATION', async () => {
    const invokedWith: BaseMessage[][] = [];
    const mockLLM = {
      invoke: async (params: BaseMessage[]) => {
        invokedWith.push(params);
        return new AIMessage('ok');
      },
    } as any;

    const node = new LLMCallerNode(mockLLM, 5);
    await node.execute({
      messages: [
        new HumanMessage('first question'),
        new AIMessage('first answer'),
        new HumanMessage('follow-up'),
      ],
      isFirstResponse: false,
    } as AgentState);

    expect((invokedWith[0][0] as SystemMessage).content)
      .toContain('CONVERSATION_PHASE:CONTINUATION');
  });

  it('does not call the LLM while a child recovery is pending', async () => {
    const invoke = vi.fn();
    const node = new LLMCallerNode({ invoke } as any, 5);
    const state = {
      messages: [new HumanMessage('pending recovery')],
      pendingRecovery: {
        retryToken: 'retry-token',
        agentName: 'usecase-specialist-agent',
        toolCallId: 'tool-call-1',
        errorMessage: 'Credits exhausted.',
        completedToolResults: [],
      },
    } as AgentState;

    await expect(node.execute(state)).resolves.toBe(state);
    expect(invoke).not.toHaveBeenCalled();
  });

  it('preserves the Main-agent state when the LLM credit limit is reached', async () => {
    const state: AgentState = {
      messages: [new HumanMessage('continue the request')],
      iterationLevel: 1,
    };
    const invoke = vi.fn().mockRejectedValue(
      new LLMCreditLimitError(new Error('Insufficient credits')),
    );
    const node = new LLMCallerNode({ invoke } as any, 5);

    await expect(node.execute(state)).rejects.toMatchObject({
      name: 'LLMRecoveryRequiredError',
      state,
      retryToken: expect.any(String),
    } satisfies Partial<LLMRecoveryRequiredError>);
  });
});
