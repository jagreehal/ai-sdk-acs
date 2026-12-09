---
name: ai-sdk-acs
description: 'Put an OWASP Agent Control Standard (ACS) Guardian in front of a Vercel AI SDK agent with the ai-sdk-acs package. Use when developers: (1) want an external policy service to allow, deny or rewrite tool calls, user messages or model responses, (2) ask about ACS, a Guardian, acsSession, AcsDeniedError or ACS_GUARDIAN_URL, (3) need to debug why a step was denied or why a Guardian is not reached. Triggers on: "ai-sdk-acs", "ACS", "Agent Control Standard", "Guardian", "acsSession", "AcsDeniedError", "guard tool calls", "policy for my agent".'
---

## What ai-sdk-acs Is

`ai-sdk-acs` connects a Vercel AI SDK agent to an ACS Guardian: a separate service that decides `allow`, `deny`, `modify`, `ask` or `defer` for each step, over an HMAC-signed channel. The package sends each step, verifies the answer and applies it before the step happens.

It is a community package for ACS specification v0.1.0.

- Standard: https://owasp-genai-acs.org/

## Read the Installed Docs First

Read `node_modules/ai-sdk-acs/README.md` and `node_modules/ai-sdk-acs/dist/index.d.ts` for the installed version before writing code. If something isn't there, tell the developer.

## The Whole API

```ts
import { ToolLoopAgent } from 'ai';
import { acsSession, AcsDeniedError } from 'ai-sdk-acs';

const acs = acsSession({ agentId: 'billing-agent' });

const agent = new ToolLoopAgent({
  model: acs.model(model),
  tools: acs.tools({ bash, readFile }),
});

try {
  const { text } = await agent.generate({ prompt });
} catch (error) {
  if (error instanceof AcsDeniedError) {
    // The Guardian blocked the turn, the user message or the response.
  } else {
    throw error;
  }
} finally {
  await acs.end();
}
```

The wrappers also work with `generateText` and `streamText`. Prefer `ToolLoopAgent`, which the AI SDK docs recommend for most agents.

- `acsSession(options)` opens one ACS session.
- `acs.model(model)` sends `turnStart`, `userMessage`, `agentResponse` and `turnEnd`.
- `acs.tools(tools)` sends `toolCallRequest` before a tool runs and `toolCallResult` before the model sees its output.
- `acs.end(reason?)` sends `sessionEnd`.
- `acs.ping()` reports whether the Guardian answers.

## Rules That Matter

1. **Wrap both.** Use `acs.model` and `acs.tools` from the same session. Wrapping only one leaves the other half of the agent unguarded.
2. **One session per conversation.** Create the session and its `ToolLoopAgent` together, for example in a `createAgent()` function, and reuse both for every turn in that conversation. An agent defined once at module level would put every user's conversation in the same ACS session. The session also holds the Guardian's rewrites of earlier user messages.
3. **Always call `acs.end()`**, in a `finally` block.
4. **Keep the default deny.** `defaultDeny` is `true`. Do not set it to `false`, or `ACS_DEFAULT_DENY=0`, to make an error go away. That lets steps run when the Guardian can't be reached. Change it only when the developer asks for fail-open behaviour.
5. **A denied tool does not throw to the caller.** The tool gets an `AcsDeniedError`, which the AI SDK reports to the model as a tool error, so the model can take another path. Only a blocked turn, user message or response throws from `agent.generate()` or `generateText`. When streaming, read the `AcsDeniedError` in `onError`; awaiting `result.text` rejects with a generic AI SDK error.
6. **Tools without `execute`** (provider-executed and client-side tools) pass through unguarded. Tell the developer when their agent has any.
7. **Never put the secret in source.** It comes from `ACS_HMAC_SECRET`.

## Configuration

| Option | Environment default |
|---|---|
| `guardianUrl` | `ACS_GUARDIAN_URL`, then `http://127.0.0.1:8787/acs` |
| `secret` | `ACS_HMAC_SECRET`, at least 32 bytes |
| `keyId` | `ACS_HMAC_KEY_ID` |
| `agentId` | `'ai-sdk'` |
| `defaultDeny` | `true`, unless `ACS_DEFAULT_DENY=0` |
| `sessionId` | a new UUID |

Needs Node.js 22 or later, `ai` 7 and `zod` 4.

## When Something Is Denied

Every decision failure writes one `ACS_AUDIT {...}` JSON line to stderr. Read it first: it names the method and the cause.

- **Every step is denied.** The handshake or `sessionStart` failed, so the session denies everything. Check that the Guardian is running at `guardianUrl` (`await acs.ping()`), and that the secret and key id match the Guardian's.
- **"at least 32 bytes".** The secret is too short.
- **A step is denied with a reason.** That is the Guardian's policy working. Report the reasoning to the developer. Do not work around it.
- **`ask` and `defer` block.** This package has no way to pause for a person, so both are treated as a deny.

Each step is also an OpenTelemetry span (tracer `ai-sdk-acs`) with an `acs.decision` or `acs.decision.failure` event, when the application has an OpenTelemetry SDK configured.

## Limits to Tell the Developer About

- Streaming delivers each step's text in one piece, after the Guardian approves it. Add `smoothStream()` to replay it word by word.
- A tool that throws sends no `toolCallResult`.
- MCP tools are guarded as ordinary tools.

The README's Limitations section has the full list.

## After Making Changes

Run the project's type checker and tests. Call `await acs.ping()` to check that the app reaches its Guardian.
