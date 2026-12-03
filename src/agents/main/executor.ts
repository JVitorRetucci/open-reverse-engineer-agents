import { Message } from "@a2a-js/sdk";
import {
  AgentExecutor,
  ExecutionEventBus,
  RequestContext,
} from "@a2a-js/sdk/server";
import { DefaultLLMServiceFactory } from "@agents/common/llmServices/factories/DefaultLLMServiceFactory.js";
import { MCPClientsAdapter } from "@agents/common/mcpClients/mcpAdapter.js";
import { AgentState } from "@agents/common/states/AgentState.js";
import { MainAgent } from "@agents/main/agent.js";
import { AgentsCallerNode } from "@agents/main/nodes/AgentsCallerNode.js";
import { LLMCallerNode } from "@agents/main/nodes/LLMCallerNode.js";
import { ToolsNode } from "@agents/main/nodes/ToolsNode.js";
import ConversationStore from "@agents/common/store/ConversationStore.js";
import { AIMessage, ToolMessage } from "@langchain/core/messages";
import { BaseMessage, HumanMessage } from "@langchain/core/messages";
import { DynamicStructuredTool } from "@langchain/core/tools";
import { CompiledStateGraph } from "@langchain/langgraph";
import { MultiServerMCPClient } from "@langchain/mcp-adapters";
import { v4 as uuidv4 } from "uuid";
import { z } from "zod";
import { getRuntimeConfig } from "@core/RuntimeConfig.js";
import { LLMRecoveryRequiredError } from "@agents/common/errors/LLMRecoveryRequiredError.js";

type PendingCreditRecovery = {
  state: AgentState;
  pendingRecovery: NonNullable<AgentState["pendingRecovery"]>;
  contextId?: string;
};

type PendingMainCreditRecovery = {
  state: AgentState;
  contextId?: string;
};

export class MainAgentExecutor implements AgentExecutor {
  private agent?: CompiledStateGraph<
    AgentState,
    AgentState,
    string | "__start__"
  > = undefined;
  private mcpClientAdapter: MultiServerMCPClient;
  private conversationStore: ConversationStore;
  private agentsCallerNode?: AgentsCallerNode;
  private pendingCreditRecoveries = new Map<string, PendingCreditRecovery>();
  private pendingMainCreditRecoveries = new Map<
    string,
    PendingMainCreditRecovery
  >();

  private serializeMessageContent(message: BaseMessage): string {
    const content = message.content;
    if (typeof content === "string") {
      return content;
    }

    if (Array.isArray(content)) {
      return content
        .map((block: unknown) => {
          if (typeof block === "string") return block;
          if (block && typeof (block as any).text === "string") return (block as any).text;
          return JSON.stringify(block);
        })
        .join("");
    }

    return JSON.stringify(content ?? "");
  }

  constructor() {
    const runtime = getRuntimeConfig();
    this.mcpClientAdapter = MCPClientsAdapter.getMultipleClientsConnection({
      mcpServers: {
        "metrics-extractor": {
          command: "npm",
          args: [
            "run",
            "--prefix",
            runtime.mcp_servers.metrics_extractor_path,
            "mcp-server/metrics-extractor",
          ],
        },
      },
    });

    this.initializeAgent();
    // inicializa store de conversas (file-backed por padrão)
    try {
      this.conversationStore = ConversationStore.init(runtime.conversation_store_path);
    } catch (e) {
      // fallback para store em memória
      // @ts-ignore
      this.conversationStore = ConversationStore.init(":memory:");
    }
  }

  private mapUserMessageToAgentMessages(
    requestContext: RequestContext,
  ): BaseMessage[] {
    const parts = requestContext.userMessage.parts ?? [];

    const textParts = parts
      .filter((part) => part.kind === "text" && "text" in part)
      .map((part: any) => part.text as string);

    const content =
      textParts.length > 0 ? textParts.join("\n\n") : JSON.stringify(parts);

    // Para este projeto, qualquer mensagem que chega ao agente principal
    // deve ser tratada como entrada do "usuário" do ponto de vista do LLM,
    // mesmo quando vem de outro agente via A2A.
    return [new HumanMessage(content)];
  }
  private createAgentTools(
    agents: Record<string, string>,
  ): DynamicStructuredTool<z.ZodObject<any, any, any, any>>[] {
    return Object.entries(agents).map(([agentName, agentUrl]) => {
      const AgentToolSchema = z.object({
        message: z
          .string()
          .describe(`Message to be sent to agent '${agentName}'.`),
      });

      return new DynamicStructuredTool({
        name: agentName,
        description: `Call agent '${agentName}' via A2A. Use this tool to delegate some task or ask some specific question to the '${agentName}' agent.`,
        schema: AgentToolSchema,
        func: async ({ message }) => {
          return JSON.stringify({
            message: "This tool is processed by AgentsCallerNode",
            agent: agentName,
            originalMessage: message,
          });
        },
      });
    });
  }

  private async initializeAgent(): Promise<void> {
    const allMcpTools = await this.mcpClientAdapter.getTools();

    const agentsConfig: Record<string, string> = {
      // "metrics-agent": "http://localhost:4201/.well-known/agent-card.json",
      // "artifact-extractor-agent":
        // "http://localhost:4202/.well-known/agent-card.json",
      "architecture-contract-validator-agent":
        "http://localhost:4101/.well-known/agent-card.json",
      "architecture-contract-extractor-agent":
        "http://localhost:4102/.well-known/agent-card.json",
      "usecase-specialist-agent":
        "http://localhost:4103/.well-known/agent-card.json",
      // "diagram-specialist-agent":
        // "http://localhost:4203/.well-known/agent-card.json",
    };

    const agentTools = this.createAgentTools(agentsConfig);

    // const allTools = [...allMcpTools, ...agentTools];
    const allTools = [...agentTools];

    const llmService = new DefaultLLMServiceFactory().create({
      tools: allTools,
    });

    const llmNode = new LLMCallerNode(llmService);
    const toolsNode = new ToolsNode({
      tools: allMcpTools,
      agentName: "main-agent",
    });

    const agentsCallerNode = new AgentsCallerNode({
      agents: agentsConfig,
    });
    this.agentsCallerNode = agentsCallerNode;

    const agentCompiler = new MainAgent({
      llmCallerNode: llmNode,
      toolsNode: toolsNode,
      agentsCallerNode: agentsCallerNode,
    });

    this.agent =
      (await agentCompiler.getNewAgentInstance()) as CompiledStateGraph<
        AgentState,
        AgentState,
        string | "__start__"
      >;
  }

  async execute(
    requestContext: RequestContext,
    eventBus: ExecutionEventBus,
  ): Promise<void> {
    if (!this.agent) await this.initializeAgent();
    if (!this.agent) return;

    const metadata = requestContext.userMessage.metadata;
    const recoveryAction = metadata?.creditRecoveryAction;
    const recoveryToken = metadata?.recoveryToken;
    if (
      (recoveryAction === "retry" || recoveryAction === "cancel") &&
      typeof recoveryToken === "string"
    ) {
      await this.handleCreditRecoveryAction(
        requestContext,
        eventBus,
        recoveryAction,
        recoveryToken,
      );
      return;
    }

    const mappedMessages = this.mapUserMessageToAgentMessages(requestContext);
    const contextId = requestContext.contextId;

    // Carrega histórico do store (se existir) e converte para BaseMessage[]
    let stateMessages = mappedMessages;
    let storedHistoryLength = 0;
    if (contextId) {
      try {
        const stored = this.conversationStore.loadHistory(contextId, { window: 20 });
        storedHistoryLength = stored.length;
        const converted = stored.map((s) => {
          const content = s.content;
          const role = (s.role || "user").toString();
          if (role === "user" || role === "human") return new HumanMessage(content);
          if (role === "assistant" || role === "ai" || role === "agent") return new AIMessage(content);
          return new ToolMessage({ tool_call_id: `${contextId}_${requestContext.taskId}`, content: content });
        });
        stateMessages = [...converted, ...mappedMessages];
      } catch (e) {
        console.warn("ConversationStore load failed, continuing without history", e);
      }
    }

    let result: AgentState;
    try {
      const initialIteration =
        requestContext.userMessage.role === "user"
          ? 0
          : (Number(requestContext.userMessage.metadata?.iterationLevel ?? 0) + 1);
      const isFirstResponse = storedHistoryLength === 0;

      result = (await this.agent.invoke(
        {
          iterationLevel:
          requestContext.userMessage.role === "user"
          ? 0
          : (requestContext.userMessage.metadata?.iterationLevel ?? 0 + 1),
          isFirstResponse,
          messages: stateMessages,
        },
        { recursionLimit: 100, runName: "Main Agent" },
      )) as AgentState;
    } catch (error) {
      if (error instanceof LLMRecoveryRequiredError) {
        this.pendingMainCreditRecoveries.set(error.retryToken, {
          state: error.state,
          contextId: requestContext.contextId,
        });
        this.publishMainCreditLimitResponse(
          eventBus,
          requestContext.contextId,
          error.retryToken,
        );
        return;
      }

      console.error("Unhandled error while executing MainAgent graph:", error);

      const responseMessage: Message = {
        kind: "message",
        messageId: uuidv4(),
        role: "agent",
        parts: [
          {
            kind: "data",
            data: {
              content:
                "The MainAgent encountered an internal error while orchestrating the task. Check server logs for more details.",
              type: "error",
            },
          },
        ],
        contextId: requestContext.contextId,
      };

      eventBus.publish(responseMessage);
      eventBus.finished();
      return;
    }

    this.publishExecutionResult(eventBus, requestContext.contextId, result);
  }

  private async handleCreditRecoveryAction(
    requestContext: RequestContext,
    eventBus: ExecutionEventBus,
    action: "retry" | "cancel",
    recoveryToken: string,
  ): Promise<void> {
    const mainPending = this.pendingMainCreditRecoveries.get(recoveryToken);
    if (mainPending) {
      await this.handleMainCreditRecoveryAction(
        requestContext,
        eventBus,
        action,
        recoveryToken,
        mainPending,
      );
      return;
    }

    const pending = this.pendingCreditRecoveries.get(recoveryToken);
    if (!pending) {
      this.publishResponse(
        eventBus,
        requestContext.contextId,
        "This recovery request has expired. Please submit the original request again.",
        "llm_recovery_expired",
      );
      return;
    }

    if (action === "cancel") {
      try {
        await this.agentsCallerNode?.sendRecoveryAction(
          pending.pendingRecovery.agentName,
          "cancel",
          pending.pendingRecovery.retryToken,
        );
      } catch (error) {
        console.warn("Could not clear the pending sub-agent recovery:", error);
      }

      this.pendingCreditRecoveries.delete(recoveryToken);
      this.publishResponse(
        eventBus,
        pending.contextId ?? requestContext.contextId,
        "The Use-Case Specialist request was cancelled. The Main-agent execution has stopped.",
        "llm_credit_limit_cancelled",
      );
      return;
    }

    if (!this.agent || !this.agentsCallerNode) {
      throw new Error("Main-agent recovery dependencies are not initialized.");
    }

    const responseContextId = pending.contextId ?? requestContext.contextId;

    try {
      const recoveredToolMessage =
        await this.agentsCallerNode.sendRecoveryAction(
          pending.pendingRecovery.agentName,
          "retry",
          pending.pendingRecovery.retryToken,
        );
      const childResponse = this.parseToolMessageData(recoveredToolMessage);

      if (childResponse?.type === "llm_credit_limit") {
        const nextToken =
          typeof childResponse.recoveryToken === "string"
            ? childResponse.recoveryToken
            : pending.pendingRecovery.retryToken;
        const nextPendingRecovery = {
          ...pending.pendingRecovery,
          retryToken: nextToken,
          errorMessage:
            typeof childResponse.content === "string"
              ? childResponse.content
              : pending.pendingRecovery.errorMessage,
        };
        this.pendingCreditRecoveries.delete(recoveryToken);
        this.pendingCreditRecoveries.set(nextToken, {
          state: pending.state,
          pendingRecovery: nextPendingRecovery,
          contextId: pending.contextId,
        });
        this.publishCreditLimitResponse(
          eventBus,
          responseContextId,
          nextPendingRecovery,
        );
        return;
      }

      if (
        childResponse?.type === "llm_recovery_expired" ||
        childResponse?.type === "llm_recovery_failed" ||
        childResponse?.type === "error"
      ) {
        this.pendingCreditRecoveries.delete(recoveryToken);
        this.publishResponse(
          eventBus,
          requestContext.contextId,
          typeof childResponse.content === "string"
            ? childResponse.content
            : "The Use-Case Specialist could not resume the pending request.",
          "llm_recovery_failed",
        );
        return;
      }

      const completedResults = new Map<string, ToolMessage>(
        pending.pendingRecovery.completedToolResults.map((item) => [
          item.toolCallId,
          new ToolMessage({
            tool_call_id: item.toolCallId,
            content: item.content,
          }),
        ]),
      );
      completedResults.set(
        pending.pendingRecovery.toolCallId,
        recoveredToolMessage,
      );

      const stateForResume = {
        ...pending.state,
        pendingRecovery: undefined,
      };
      const stateAfterAgentCalls = await this.agentsCallerNode.execute(
        stateForResume,
        completedResults,
      );
      const result = (await this.agent.invoke(stateAfterAgentCalls, {
        recursionLimit: 100,
        runName: "Main Agent Recovery",
      })) as AgentState;

      this.pendingCreditRecoveries.delete(recoveryToken);
      this.publishExecutionResult(eventBus, responseContextId, result);
    } catch (error) {
      console.error("Failed to resume the Main-agent execution:", error);
      this.publishCreditLimitResponse(
        eventBus,
        responseContextId,
        {
          ...pending.pendingRecovery,
          errorMessage:
            "Retry failed before the agent could continue. You can try again.",
        },
      );
    }
  }

  private async handleMainCreditRecoveryAction(
    requestContext: RequestContext,
    eventBus: ExecutionEventBus,
    action: "retry" | "cancel",
    recoveryToken: string,
    pending: PendingMainCreditRecovery,
  ): Promise<void> {
    const responseContextId = pending.contextId ?? requestContext.contextId;
    if (action === "cancel") {
      this.pendingMainCreditRecoveries.delete(recoveryToken);
      this.publishResponse(
        eventBus,
        responseContextId,
        "The Main-agent request was cancelled.",
        "llm_credit_limit_cancelled",
      );
      return;
    }

    if (!this.agent) {
      throw new Error("Main-agent recovery dependencies are not initialized.");
    }

    try {
      const result = (await this.agent.invoke(pending.state, {
        recursionLimit: 100,
        runName: "Main Agent Retry",
      })) as AgentState;

      this.pendingMainCreditRecoveries.delete(recoveryToken);
      this.publishExecutionResult(eventBus, responseContextId, result);
    } catch (error) {
      if (error instanceof LLMRecoveryRequiredError) {
        this.pendingMainCreditRecoveries.set(recoveryToken, {
          state: error.state,
          contextId: pending.contextId,
        });
        this.publishMainCreditLimitResponse(
          eventBus,
          responseContextId,
          recoveryToken,
        );
        return;
      }

      this.pendingMainCreditRecoveries.delete(recoveryToken);
      console.error("Failed to retry the Main-agent request:", error);
      this.publishResponse(
        eventBus,
        responseContextId,
        error instanceof Error
          ? `Retrying the Main-agent request failed: ${error.message}`
          : `Retrying the Main-agent request failed: ${String(error)}`,
        "llm_recovery_failed",
      );
    }
  }

  private publishMainCreditLimitResponse(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    recoveryToken: string,
  ): void {
    this.publishResponse(
      eventBus,
      contextId,
      "The LLM API credit limit was reached in the Main-agent. Increase the limit, then choose Retry to continue.",
      "llm_credit_limit",
      { recoveryToken, agentName: "main-agent" },
    );
  }

  private publishExecutionResult(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    result: AgentState,
  ): void {
    if (result.pendingRecovery) {
      const pendingRecovery = result.pendingRecovery;
      this.pendingCreditRecoveries.set(pendingRecovery.retryToken, {
        state: result,
        pendingRecovery,
        contextId,
      });
      this.publishCreditLimitResponse(eventBus, contextId, pendingRecovery);
      return;
    }

    this.publishFinalResult(eventBus, contextId, result);
  }

  private publishCreditLimitResponse(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    pendingRecovery: NonNullable<AgentState["pendingRecovery"]>,
  ): void {
    this.publishResponse(
      eventBus,
      contextId,
      pendingRecovery.errorMessage,
      "llm_credit_limit",
      {
        recoveryToken: pendingRecovery.retryToken,
        agentName: pendingRecovery.agentName,
      },
    );
  }

  private publishResponse(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    content: unknown,
    type: string,
    extraData: Record<string, unknown> = {},
  ): void {
    const responseMessage: Message = {
      kind: "message",
      messageId: uuidv4(),
      role: "agent",
      parts: [
        {
          kind: "data",
          data: {
            content,
            type,
            ...extraData,
          },
        },
      ],
      contextId,
    };

    eventBus.publish(responseMessage);
    eventBus.finished();
  }

  private parseToolMessageData(
    message: ToolMessage,
  ): Record<string, unknown> | null {
    if (typeof message.content !== "string") {
      return null;
    }

    try {
      const parsed: unknown = JSON.parse(message.content);
      return typeof parsed === "object" && parsed !== null
        ? (parsed as Record<string, unknown>)
        : null;
    } catch {
      return null;
    }
  }

  private publishFinalResult(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    result: AgentState,
  ): void {
    console.log("Publishing final Main-agent result.");
    console.log(`Messages:\n`);

    result.messages.forEach((msg) =>
      console.log(`\n======= [${msg.type}] =======
      \n${msg.content}`),
    );

    const lastMessage =
      result.messages[
        result.messages.length > 0 ? result.messages.length - 1 : 0
      ];

    this.publishResponse(
      eventBus,
      contextId,
      this.serializeMessageContent(lastMessage),
      lastMessage.type,
    );

    console.log(`Responded:\n`);
    console.log({ contextId, type: lastMessage.type });

    // Persiste mensagens geradas no store (se houver contextId)
    if (contextId) {
      try {
        const toAppend = (result.messages ?? []).map((m: any) => {
          const rawType = typeof m?._getType === 'function' ? m._getType() : m.type;
          let role = rawType;
          if (rawType === 'human') role = 'user';
          if (rawType === 'ai') role = 'assistant';
          const content = typeof m.content === 'string' ? m.content : JSON.stringify(m.content ?? '');
          return { role, content, timestamp: Date.now() };
        });
        this.conversationStore.appendMessages(contextId, toAppend);
      } catch (e) {
        console.warn('Failed to append messages to ConversationStore', e);
      }
    }
  }

  async cancelTask(
    taskId: string,
    eventBus: ExecutionEventBus,
  ): Promise<void> {}
}
