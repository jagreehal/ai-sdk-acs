# AI SDK - Agent Control Standard

The **Agent Control Standard integration** for the [AI SDK](https://ai-sdk.dev/docs) puts an [OWASP Agent Control Standard (ACS)](https://owasp-genai-acs.org/) Guardian in front of your agent. The Guardian reviews user messages, tool calls, tool results and model responses, and the package applies each decision before your agent takes the step.

> Experimental community package, built for ACS specification v0.1.0.

## Why

With ACS, your security team runs one policy service, the Guardian, and your agents ask it before they act. It answers `allow`, `deny`, `modify`, `ask` or `defer` over a signed channel.

- **One policy across agents.** Point your AI SDK agents and any other ACS client at the same Guardian.
- **Review before action.** The Guardian can stop a tool call before it runs, redact a message before the model reads it, and hold back a response before your caller sees it.
- **Secure by default.** A step proceeds on a signed answer from your Guardian. You can opt in to proceeding when the Guardian is offline.
- **Traceable.** You get an OpenTelemetry span per step, with the Guardian's verdict on it.
- **Two wrappers to add.** Wrap your model and your tools, and keep the rest of your agent code.

## Setup

```bash
npm i ai ai-sdk-acs zod
```

Needs Node.js 22 or later, `ai` 7 and `zod` 4.

## Skill for Coding Agents

If you use coding agents such as Claude Code or Cursor, add this package's skill to your repository:

```shell
npx skills add jagreehal/ai-sdk-acs
```

## Usage

```ts
import { ToolLoopAgent } from 'ai';
import { openai } from '@ai-sdk/openai';
import { acsSession } from 'ai-sdk-acs';

// 1. Open a session with the Guardian.
const acs = acsSession({ agentId: 'billing-agent' });

// 2. Wrap the model and the tools.
const agent = new ToolLoopAgent({
  model: acs.model(openai('gpt-4o')),
  tools: acs.tools({ bash, readFile }),
});

try {
  const { text } = await agent.generate({ prompt: 'Clean up the temp directory' });
} finally {
  // 3. Close the session.
  await acs.end();
}
```

An ACS session covers one conversation. Create the session and its agent together for each conversation, and reuse both for every turn in it.

The same wrappers work with `generateText` and `streamText`:

```ts
import { generateText, isStepCount } from 'ai';

const { text } = await generateText({
  model: acs.model(openai('gpt-4o')),
  tools: acs.tools({ bash, readFile }),
  stopWhen: isStepCount(5),
  prompt: 'Clean up the temp directory',
});
```

### Streaming

`agent.stream()` and `streamText` deliver each step after the Guardian approves it. Your app gets a step's text in one piece, and an agent with several steps shows progress between them. To replay approved text word by word, add `smoothStream`:

```ts
import { smoothStream, streamText } from 'ai';

const result = streamText({
  model: acs.model(openai('gpt-4o')),
  tools: acs.tools({ bash, readFile }),
  prompt: 'Clean up the temp directory',
  experimental_transform: smoothStream(),
  onError: ({ error }) => console.error(error),
});
```

Use `onError` to handle a denied message or response in a stream. It receives the `AcsDeniedError`.

### Denied steps

When the Guardian denies a tool call, the tool doesn't run and the model is told why, so it can take another path. When it denies a user message or a response, `agent.generate()` and `generateText` throw `AcsDeniedError`.

Set `ACS_GUARDIAN_URL`, `ACS_HMAC_SECRET` and `ACS_HMAC_KEY_ID` to match your Guardian.

## Configuration

| Option | Environment default | Meaning |
|---|---|---|
| `guardianUrl` | `ACS_GUARDIAN_URL`, then `http://127.0.0.1:8787/acs` | Guardian endpoint. |
| `secret` | `ACS_HMAC_SECRET` | Shared secret, at least 32 bytes. |
| `keyId` | `ACS_HMAC_KEY_ID` | The label that names that secret. |
| `agentId` | `'ai-sdk'` | This agent's identity on the wire. |
| `defaultDeny` | `true`, unless `ACS_DEFAULT_DENY=0` | Deny a step when no usable decision arrives. |
| `sessionId` | A new UUID | ACS session id. |

`acs.ping()` reports whether the Guardian answers `system/ping`.

## What the Guardian sees

| Hook | Sent when | Sent by |
|---|---|---|
| `steps/sessionStart` | Right after the handshake, before the first step. | Either wrapper |
| `steps/turnStart` | A model call whose prompt ends with a user message. | `acs.model` |
| `steps/userMessage` | The same call, before the model sees the message. | `acs.model` |
| `steps/toolCallRequest` | Before a tool's `execute` runs. | `acs.tools` |
| `steps/toolCallResult` | After it runs, before the model sees the output. | `acs.tools` |
| `steps/agentResponse` | The model produced text, files or reasoning, before the caller sees it. | `acs.model` |
| `steps/turnEnd` | The model answered without calling a tool, or the turn failed. | `acs.model` |
| `steps/sessionEnd` | `acs.end()`, with the session's decision failures by class. | `acs.end` |

Only the hooks the Guardian lists in `methods_evaluated` are sent. Every step inside a turn carries the turn's `turn_id`.

The package handles the wire protocol: the handshake, HMAC-SHA256 signing over RFC 8785 canonical JSON, and verification of every answer.

## What happens on each decision

| Guardian says | Turn, user message, response | Tool call | Tool result |
|---|---|---|---|
| `allow` | Proceeds. | The tool runs. | The output is returned. |
| `deny`, `ask`, `defer` | `AcsDeniedError` from the agent or `generateText` call, or in `onError` when streaming. | `AcsDeniedError` in the tool. It doesn't run. | `AcsDeniedError` in the tool. The output is withheld. |
| `modify` | `modified_content` replaces the user message or the response text. Any other shape is a deny. | `parameter_overrides` replace those inputs. Any other shape is a deny. | `modified_content` replaces the output. Any other shape withholds it. |
| No answer | `AcsDeniedError`, unless `defaultDeny` is `false` and the Guardian didn't negotiate `deny`. | Same. | Same. |
| Unsigned, altered or mismatched answer | `AcsDeniedError`, always. | Same. | Same. |

The AI SDK reports an `AcsDeniedError` thrown in a tool to the model as a tool error, so the model sees the Guardian's reasoning. `turnEnd` and `sessionEnd` are audit only: nothing they answer blocks.

Every decision failure, every step denied because the session didn't start, and every `modify` that couldn't be applied writes one `ACS_AUDIT {...}` JSON line to stderr.

## OpenTelemetry

Every step sent to the Guardian is an OpenTelemetry span, named and attributed as the ACS specification's [OpenTelemetry mapping](https://owasp-genai-acs.org/docs/spec/trace/extend_opentelemetry/) requires. The spans go to whatever OpenTelemetry SDK your application has configured, nest under the active span, and cost nothing when there is no SDK.

The spans sit beside the AI SDK's own telemetry, so one trace shows the model call, the tool call and the Guardian's decision on it.

| Step | Span | Attributes besides `acs.session.id`, `acs.agent.id` and `acs.request_id` |
|---|---|---|
| Handshake and `sessionStart` | `acs.session` | |
| `turnStart` | `acs.turn` | `acs.turn.id`, `acs.turn.triggered_by` |
| `userMessage` | `acs.message.user` | `acs.content.types` |
| `toolCallRequest` | `gen_ai.tool.call` | `gen_ai.tool.name` |
| `toolCallResult` | `gen_ai.tool.result` | `gen_ai.tool.name`, `acs.exit_status`, `acs.request_id_ref` |
| `agentResponse` | `acs.message.agent` | `acs.content.types` |
| `turnEnd` | `acs.turn.end` | `acs.turn.id`, `acs.turn.outcome` |
| `sessionEnd` | `acs.session.end` | `acs.session.reason` |

The Guardian's verdict is an `acs.decision` event on the step's span. A step that got no usable decision has an `acs.decision.failure` event instead, and the span's status is an error. Prompts, tool arguments and tool outputs are never put on a span. The tracer is named `ai-sdk-acs`.

## Limitations

- A span covers one round trip to the Guardian. The `acs.session` and `acs.turn` spans don't last for the session or the turn.
- Trace context isn't sent to the Guardian, so its own spans aren't joined to the agent's trace. Join them on `acs.session.id` and `acs.request_id`.
- It declares the `acs-core` profile in the handshake because it sends every hook that profile requires. The emitted messages are checked against the ACS schemas, signatures and request id rules. Full ACS-Core conformance hasn't been assessed.
- Streaming waits for each step's full response, so the first text takes as long as that step plus the Guardian's review.
- When the Guardian rewrites a response, the package drops its reasoning and raw provider data. A provider that needs the reasoning back with a tool call can reject the next step.
- Sources and provider-specific content in a response aren't sent to the Guardian.
- A turn starts at a prompt that ends with a user message. A call that passes a finished conversation without a new user message continues the open turn.
- A user message the Guardian rewrote stays rewritten on every later request in the session. The model call carries no message ids, so a message is recognised by the conversation leading up to it. Where that can't tell two user messages with the same content apart, the rewrite wins, so a message the Guardian allowed can be shown to the model rewritten.
- Rewrites live in the session object. A new `acsSession` over an old conversation doesn't have them.
- A user message or a response that isn't text is sent as it is, and `modified_content` replaces it with text.
- MCP tools are guarded as ordinary tools. MCP isn't declared as a wrapped protocol.
- No `steps/subagentStart`, `steps/agentTrigger` or the other optional hooks.
- Tools without `execute` (provider-executed or client-side tools) pass through unguarded.
- A tool that throws sends no `toolCallResult`.
- A streaming tool is drained, and only its final value is returned.
- A session whose handshake or `sessionStart` fails denies every step. There is no fail-open startup posture.
- `ask` and `defer` block. They don't pause for a person.
- Signing is HMAC-SHA256 only.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md).

## License

MIT
