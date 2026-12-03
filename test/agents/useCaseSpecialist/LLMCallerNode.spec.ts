import { LLMRecoveryRequiredError } from "@agents/common/errors/LLMRecoveryRequiredError.js";
import { LLMCallerNode } from "@agents/useCaseSpecialist/nodes/LLMCallerNode.js";
import { LLMCreditLimitError } from "@domain/agents/common/LLMCreditLimitError.js";
import { BaseMessage, HumanMessage } from "@langchain/core/messages";
import { LLMService } from "@domain/agents/common/LLMService.js";
import { describe, expect, it, vi } from "vitest";

class CreditLimitedLLMService extends LLMService<BaseMessage[], BaseMessage> {
  constructor(private readonly error: LLMCreditLimitError) {
    super();
  }

  async invoke(): Promise<BaseMessage> {
    throw this.error;
  }
}

describe("UseCaseSpecialist LLMCallerNode", () => {
  it("preserves the exact state that can be invoked again after credits are increased", async () => {
    const state = {
      iterationLevel: 2,
      messages: [new HumanMessage("Continue the investigation")],
    };
    const creditLimitError = new LLMCreditLimitError(
      new Error("Insufficient credits"),
    );
    const node = new LLMCallerNode(
      new CreditLimitedLLMService(creditLimitError),
    );

    await expect(node.execute(state)).rejects.toMatchObject({
      state,
      creditLimitError,
      retryToken: expect.any(String),
    } satisfies Partial<LLMRecoveryRequiredError>);
  });
});
