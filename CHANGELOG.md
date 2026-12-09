# ai-sdk-acs

## 0.2.0

### Minor Changes

- 5aef3c0: Add `acsSession`, which connects an AI SDK agent to an Agent Control Standard Guardian. Wrap your model and tools to review messages, tool calls and responses, with an OpenTelemetry span for each step.

### Patch Changes

- f753b29: Send model reasoning to the Guardian with each response, and apply its rewrites across the whole result.
- b06ed5f: Show `ToolLoopAgent` as the main way to use `acsSession`.
