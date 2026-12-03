import { describe, it, expect, beforeEach, vi } from 'vitest';

// Mocks to avoid heavy imports when loading the executor module
vi.mock('@agents/common/llmServices/factories/DefaultLLMServiceFactory.js', () => ({
  DefaultLLMServiceFactory: class { create() { return { invoke: async () => ({}) }; } },
}));
vi.mock('@agents/common/mcpClients/mcpAdapter.js', () => ({
  MCPClientsAdapter: { getMultipleClientsConnection: () => ({ getTools: async () => [] }) },
}));
vi.mock('@agents/main/agent.js', () => ({ MainAgent: class { constructor(){} async getNewAgentInstance(){ return null } } }));
vi.mock('@agents/main/nodes/AgentsCallerNode.js', () => ({ AgentsCallerNode: class {} }));
vi.mock('@agents/main/nodes/LLMCallerNode.js', () => ({ LLMCallerNode: class {} }));
vi.mock('@agents/main/nodes/ToolsNode.js', () => ({ ToolsNode: class {} }));
// Use the real ConversationStore implementation for tests
vi.mock('@agents/common/store/ConversationStore.js', async () => {
  return await import('../../src/agents/common/store/ConversationStore');
});

import { MainAgentExecutor } from '../../src/agents/main/executor';
import ConversationStore from '../../src/agents/common/store/ConversationStore';
import { AIMessage, ToolMessage } from '@langchain/core/messages';
import { LLMCreditLimitError } from '../../src/domain/agents/common/LLMCreditLimitError';
import { LLMRecoveryRequiredError } from '../../src/agents/common/errors/LLMRecoveryRequiredError';

describe('MainAgentExecutor integration (light)', () => {
  it('loads history and appends new messages', async () => {
    const exec = new MainAgentExecutor();
    // override store with in-memory
    // @ts-ignore
    exec.conversationStore = ConversationStore.init(':memory:');

    // stub agent to avoid full graph init
    // @ts-ignore
    exec.agent = {
      invoke: async (state: any) => {
        return { messages: [new AIMessage('automated-reply')] } as any;
      },
    };

    const published: any[] = [];
    const eventBus = {
      publish: (m: any) => published.push(m),
      finished: () => {},
    } as any;

    const requestContext: any = {
      contextId: 'test-convo-1',
      userMessage: {
        parts: [{ kind: 'text', text: 'hello' }],
        role: 'user',
      },
    };

    await exec.execute(requestContext, eventBus);

    const history = exec.conversationStore.loadHistory('test-convo-1', { window: 10 });
    expect(history.length).toBeGreaterThanOrEqual(1);
    expect(history[history.length - 1].content).toContain('automated-reply');
  });

  it('pauses on a child credit limit and resumes that child on retry', async () => {
    const exec = new MainAgentExecutor();
    await new Promise((resolve) => setTimeout(resolve, 0));

    const recoveryState = {
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              name: 'usecase-specialist-agent',
              args: { message: 'Analyze this use case' },
              id: 'tool-call-1',
            },
          ],
        }),
      ],
      pendingRecovery: {
        retryToken: 'retry-token',
        agentName: 'usecase-specialist-agent',
        toolCallId: 'tool-call-1',
        errorMessage: 'The credit limit was reached.',
        completedToolResults: [],
      },
    };
    const invoke = vi
      .fn()
      .mockResolvedValueOnce(recoveryState)
      .mockResolvedValueOnce({ messages: [new AIMessage('final answer')] });
    const sendRecoveryAction = vi.fn().mockResolvedValue(
      new ToolMessage({
        tool_call_id: 'recovery',
        content: JSON.stringify({ content: 'specialist result', type: 'ai' }),
      }),
    );
    const executeAgentCalls = vi.fn(
      async (state: any, results: Map<string, ToolMessage>) => ({
        ...state,
        messages: [...state.messages, ...results.values()],
        pendingRecovery: undefined,
      }),
    );

    // @ts-ignore
    exec.agent = { invoke };
    // @ts-ignore
    exec.agentsCallerNode = {
      sendRecoveryAction,
      execute: executeAgentCalls,
    };
    // @ts-ignore
    exec.conversationStore = ConversationStore.init(':memory:');

    const published: any[] = [];
    const eventBus = {
      publish: (message: any) => published.push(message),
      finished: () => {},
    } as any;

    await exec.execute(
      {
        contextId: 'recovery-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Start request' }],
        },
      } as any,
      eventBus,
    );

    expect(published[0].parts[0].data.type).toBe('llm_credit_limit');
    expect(published[0].parts[0].data.recoveryToken).toBe('retry-token');
    expect(invoke).toHaveBeenCalledTimes(1);

    await exec.execute(
      {
        contextId: 'recovery-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Retry' }],
          metadata: {
            creditRecoveryAction: 'retry',
            recoveryToken: 'retry-token',
          },
        },
      } as any,
      eventBus,
    );

    expect(sendRecoveryAction).toHaveBeenCalledWith(
      'usecase-specialist-agent',
      'retry',
      'retry-token',
    );
    expect(executeAgentCalls).toHaveBeenCalledTimes(1);
    expect(invoke).toHaveBeenCalledTimes(2);
    expect(published[1].parts[0].data.content).toBe('final answer');
  });

  it('cancels the pending child recovery without invoking the Main agent again', async () => {
    const exec = new MainAgentExecutor();
    await new Promise((resolve) => setTimeout(resolve, 0));

    const recoveryState = {
      messages: [new AIMessage('pending child call')],
      pendingRecovery: {
        retryToken: 'cancel-token',
        agentName: 'usecase-specialist-agent',
        toolCallId: 'tool-call-2',
        errorMessage: 'The credit limit was reached.',
        completedToolResults: [],
      },
    };
    const invoke = vi.fn().mockResolvedValue(recoveryState);
    const sendRecoveryAction = vi.fn().mockResolvedValue(
      new ToolMessage({
        tool_call_id: 'recovery',
        content: JSON.stringify({
          content: 'Cancelled',
          type: 'llm_credit_limit_cancelled',
        }),
      }),
    );

    // @ts-ignore
    exec.agent = { invoke };
    // @ts-ignore
    exec.agentsCallerNode = { sendRecoveryAction };

    const published: any[] = [];
    const eventBus = {
      publish: (message: any) => published.push(message),
      finished: () => {},
    } as any;

    await exec.execute(
      {
        contextId: 'cancel-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Start request' }],
        },
      } as any,
      eventBus,
    );
    await exec.execute(
      {
        contextId: 'cancel-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Cancel' }],
          metadata: {
            creditRecoveryAction: 'cancel',
            recoveryToken: 'cancel-token',
          },
        },
      } as any,
      eventBus,
    );

    expect(sendRecoveryAction).toHaveBeenCalledWith(
      'usecase-specialist-agent',
      'cancel',
      'cancel-token',
    );
    expect(invoke).toHaveBeenCalledTimes(1);
    expect(published[1].parts[0].data.type).toBe(
      'llm_credit_limit_cancelled',
    );
  });

  it('publishes a Main-agent credit limit and resumes the saved state on retry', async () => {
    const exec = new MainAgentExecutor();
    await new Promise((resolve) => setTimeout(resolve, 0));

    const recoveryState = {
      messages: [new AIMessage('state before failed Main-agent invocation')],
      iterationLevel: 1,
    };
    const recoveryError = new LLMRecoveryRequiredError(
      recoveryState as any,
      new LLMCreditLimitError(new Error('Insufficient credits')),
      'main-retry-token',
    );
    const invoke = vi
      .fn()
      .mockRejectedValueOnce(recoveryError)
      .mockResolvedValueOnce({
        messages: [new AIMessage('Main-agent resumed successfully')],
      });

    // @ts-ignore
    exec.agent = { invoke };
    // @ts-ignore
    exec.conversationStore = ConversationStore.init(':memory:');

    const published: any[] = [];
    const eventBus = {
      publish: (message: any) => published.push(message),
      finished: () => {},
    } as any;

    await exec.execute(
      {
        contextId: 'main-recovery-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Start request' }],
        },
      } as any,
      eventBus,
    );

    expect(published[0].parts[0].data).toMatchObject({
      type: 'llm_credit_limit',
      recoveryToken: 'main-retry-token',
      agentName: 'main-agent',
    });

    await exec.execute(
      {
        contextId: 'main-recovery-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Retry' }],
          metadata: {
            creditRecoveryAction: 'retry',
            recoveryToken: 'main-retry-token',
          },
        },
      } as any,
      eventBus,
    );

    expect(invoke).toHaveBeenNthCalledWith(
      2,
      recoveryState,
      expect.objectContaining({ runName: 'Main Agent Retry' }),
    );
    expect(published[1].parts[0].data.content).toBe(
      'Main-agent resumed successfully',
    );
  });

  it('cancels a pending Main-agent credit recovery without retrying', async () => {
    const exec = new MainAgentExecutor();
    await new Promise((resolve) => setTimeout(resolve, 0));

    const recoveryError = new LLMRecoveryRequiredError(
      { messages: [new AIMessage('saved Main-agent state')] } as any,
      new LLMCreditLimitError(new Error('Insufficient credits')),
      'main-cancel-token',
    );
    const invoke = vi.fn().mockRejectedValueOnce(recoveryError);

    // @ts-ignore
    exec.agent = { invoke };

    const published: any[] = [];
    const eventBus = {
      publish: (message: any) => published.push(message),
      finished: () => {},
    } as any;

    await exec.execute(
      {
        contextId: 'main-cancel-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Start request' }],
        },
      } as any,
      eventBus,
    );

    await exec.execute(
      {
        contextId: 'main-cancel-test',
        userMessage: {
          role: 'user',
          parts: [{ kind: 'text', text: 'Cancel' }],
          metadata: {
            creditRecoveryAction: 'cancel',
            recoveryToken: 'main-cancel-token',
          },
        },
      } as any,
      eventBus,
    );

    expect(invoke).toHaveBeenCalledTimes(1);
    expect(published[1].parts[0].data.type).toBe(
      'llm_credit_limit_cancelled',
    );
  });
});
