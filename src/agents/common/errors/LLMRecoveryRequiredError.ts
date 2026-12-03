import { AgentState } from "@agents/common/states/AgentState.js";
import { LLMCreditLimitError } from "@domain/agents/common/LLMCreditLimitError.js";
import { v4 as uuidv4 } from "uuid";

export class LLMRecoveryRequiredError extends Error {
  readonly retryToken: string;

  constructor(
    readonly state: AgentState,
    readonly creditLimitError: LLMCreditLimitError,
    retryToken = uuidv4(),
  ) {
    super(creditLimitError.message);
    this.name = "LLMRecoveryRequiredError";
    this.retryToken = retryToken;
  }
}
