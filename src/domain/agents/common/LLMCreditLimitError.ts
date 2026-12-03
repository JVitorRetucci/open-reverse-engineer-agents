export class LLMCreditLimitError extends Error {
  readonly code = "LLM_CREDIT_LIMIT";

  constructor(readonly originalError: unknown) {
    super("The LLM API credit limit has been reached.");
    this.name = "LLMCreditLimitError";
  }
}
