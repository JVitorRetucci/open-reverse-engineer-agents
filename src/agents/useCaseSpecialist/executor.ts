import { Message } from "@a2a-js/sdk";
import {
  AgentExecutor,
  ExecutionEventBus,
  RequestContext,
} from "@a2a-js/sdk/server";
import { DefaultLLMServiceFactory } from "@agents/common/llmServices/factories/DefaultLLMServiceFactory.js";
import { AgentState } from "@agents/common/states/AgentState.js";
import { BaseMessage, HumanMessage } from "@langchain/core/messages";
import { DynamicStructuredTool } from "@langchain/core/tools";
import { CompiledStateGraph } from "@langchain/langgraph";
import { v4 as uuidv4 } from "uuid";
import { z } from "zod";
import { UseCaseSpecialistAgent } from "./agent.js";
import { AgentsCallerNode } from "@agents/useCaseSpecialist/nodes/AgentsCallerNode.js";
import { LLMCallerNode } from "@agents/useCaseSpecialist/nodes/LLMCallerNode.js";
import { ToolsNode } from "@agents/useCaseSpecialist/nodes/ToolsNode.js";
import { LLMRecoveryRequiredError } from "@agents/common/errors/LLMRecoveryRequiredError.js";

export class UseCaseSpecialistAgentExecutor implements AgentExecutor {
  private agent?: CompiledStateGraph<
    AgentState,
    AgentState,
    string | "__start__"
  > = undefined;
  private pendingCreditRecoveries = new Map<string, AgentState>();

  constructor() {
    this.initializeAgent();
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
        description: `Call agent '${agentName}' via A2A. Use this tool to collect specific evidence required to discover and validate use case inferences.`,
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
    const agentsConfig: Record<string, string> = {
      "metrics-agent": "http://localhost:4201/.well-known/agent-card.json",
      "artifact-extractor-agent":
        "http://localhost:4202/.well-known/agent-card.json",
      "diagram-specialist-agent":
        "http://localhost:4203/.well-known/agent-card.json",
    };

    const agentTools = this.createAgentTools(agentsConfig);

    const llmService = new DefaultLLMServiceFactory().create({
      tools: agentTools,
    });

    const llmNode = new LLMCallerNode(llmService);
    const toolsNode = new ToolsNode({
      tools: [],
      agentName: "usecase-specialist-agent",
    });
    const agentsCallerNode = new AgentsCallerNode({
      agents: agentsConfig,
    });

    const agentCompiler = new UseCaseSpecialistAgent({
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
      if (recoveryAction === "cancel") {
        this.pendingCreditRecoveries.delete(recoveryToken);
        this.publishStatus(
          eventBus,
          requestContext.contextId,
          "The pending Use-Case Specialist request was cancelled.",
          "llm_credit_limit_cancelled",
        );
        return;
      }

      const pendingState = this.pendingCreditRecoveries.get(recoveryToken);
      if (!pendingState) {
        this.publishStatus(
          eventBus,
          requestContext.contextId,
          "This recovery request has expired. Please submit the original request again.",
          "llm_recovery_expired",
        );
        return;
      }

      try {
        const result = (await this.agent.invoke(pendingState, {
          recursionLimit: 100,
          runName: "Use Case Specialist Agent Retry",
        })) as AgentState;
        this.pendingCreditRecoveries.delete(recoveryToken);
        this.publishResult(eventBus, requestContext.contextId, result);
      } catch (error) {
        if (error instanceof LLMRecoveryRequiredError) {
          this.pendingCreditRecoveries.set(recoveryToken, error.state);
          this.publishCreditLimitError(
            eventBus,
            requestContext.contextId,
            recoveryToken,
          );
          return;
        }

        this.pendingCreditRecoveries.delete(recoveryToken);
        console.error("Failed to retry the Use-Case Specialist request:", error);
        this.publishStatus(
          eventBus,
          requestContext.contextId,
          "Retrying the Use-Case Specialist request failed. Please submit the original request again.",
          "llm_recovery_failed",
        );
      }
      return;
    }

    const mappedMessages = this.mapUserMessageToAgentMessages(requestContext);

    let result: AgentState;
    try {
      const initialIteration =
        requestContext.userMessage.role === "user"
          ? 0
          : Number(requestContext.userMessage.metadata?.iterationLevel ?? 0) + 1;

      result = (await this.agent.invoke(
        {
          iterationLevel: initialIteration,
          messages: mappedMessages,
        },
        { recursionLimit: 100, runName: "Use Case Specialist Agent" },
      )) as AgentState;
    } catch (error) {
      if (error instanceof LLMRecoveryRequiredError) {
        this.pendingCreditRecoveries.set(error.retryToken, error.state);
        this.publishCreditLimitError(
          eventBus,
          requestContext.contextId,
          error.retryToken,
        );
        return;
      }

      console.error(
        "Unhandled error while executing UseCaseSpecialistAgent graph:",
        error,
      );

      this.publishStatus(
        eventBus,
        requestContext.contextId,
        "The UseCase Specialist encountered an internal error while processing the task. Check server logs for more details.",
        "error",
      );
      return;
    }

    this.publishResult(eventBus, requestContext.contextId, result);
  }

  private publishResult(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    result: AgentState,
  ): void {
    const lastMessage =
      result.messages[
        result.messages.length > 0 ? result.messages.length - 1 : 0
      ];

    this.publishStatus(eventBus, contextId, lastMessage.content, lastMessage.type);
  }

  private publishCreditLimitError(
    eventBus: ExecutionEventBus,
    contextId: string | undefined,
    recoveryToken: string,
  ): void {
    this.publishStatus(
      eventBus,
      contextId,
      "The LLM API credit limit was reached in the Use-Case Specialist. Increase the limit, then choose Retry to continue.",
      "llm_credit_limit",
      { recoveryToken, agentName: "usecase-specialist-agent" },
    );
  }

  private publishStatus(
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

  async cancelTask(
    taskId: string,
    eventBus: ExecutionEventBus,
  ): Promise<void> {}
}
