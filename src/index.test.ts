import { createServer } from 'node:http';
import type { Server } from 'node:http';
import { context, trace } from '@opentelemetry/api';
import { AsyncLocalStorageContextManager } from '@opentelemetry/context-async-hooks';
import { InMemorySpanExporter, SimpleSpanProcessor, TracerProvider } from '@opentelemetry/sdk-trace';
import { ToolLoopAgent, generateText, isStepCount, streamText, tool } from 'ai';
import { MockLanguageModelV4 } from 'ai/test';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { AcsDeniedError, acsSession, jcs, sessionKey, signatureOf } from './index';
import { jsonObjectSchema, signed } from './wire';
import type { JsonObject } from './wire';

const secret = 'k'.repeat(32);
const keyId = 'kid';

const HOOKS = [
  'steps/sessionStart',
  'steps/turnStart',
  'steps/userMessage',
  'steps/toolCallRequest',
  'steps/toolCallResult',
  'steps/agentResponse',
  'steps/turnEnd',
  'steps/sessionEnd',
];

const requestSchema = z.object({
  id: z.string(),
  method: z.string(),
  params: z.object({
    request_id: z.string(),
    metadata: z.object({ session_id: z.string(), turn_id: z.string().optional() }),
    payload: jsonObjectSchema,
  }),
});

type Request = z.infer<typeof requestSchema>;

interface Reply {
  result?: JsonObject;
  error?: JsonObject;
  unsigned?: boolean;
  tamper?: boolean;
}

let server: Server | undefined;

const exporter = new InMemorySpanExporter();

context.setGlobalContextManager(new AsyncLocalStorageContextManager().enable());

trace.setGlobalTracerProvider(new TracerProvider({ spanProcessors: [new SimpleSpanProcessor({ exporter })] }));

function answer(request: Request, reply: Reply): JsonObject {
  const container = reply.error === undefined ? 'result' : 'error';
  const result = { type: 'final', acs_version: '0.1.0', request_id: request.params.request_id, decision: 'allow', ...reply.result };
  const envelope: JsonObject = { jsonrpc: '2.0', id: request.id, [container]: reply.error ?? result };

  if (reply.unsigned === true) {
    return envelope;
  }

  const credentials = { key: sessionKey(secret, request.params.metadata.session_id), keyId };
  const sealed = signed(envelope, container, credentials);

  // Tampering after signing: the signature no longer covers the decision.
  return reply.tamper === true ? { ...sealed, result: { ...jsonObjectSchema.parse(sealed.result), decision: 'allow' } } : sealed;
}

/** A minimal Guardian: answers the handshake, then whatever `step` returns, signed with the session key. */
async function fakeGuardian(step: (request: Request) => Reply = () => ({}), hello: JsonObject = {}) {
  const seen: Array<Request> = [];

  const negotiated = {
    negotiated_version: '0.1.0',
    methods_evaluated: HOOKS,
    selected_transport: 'http',
    timeout_config: { default_ms: 2000 },
    on_decision_failure: 'proceed',
    ...hello,
  };

  const listening = createServer((incoming, outgoing) => {
    let body = '';

    incoming.on('data', (chunk) => {
      body += String(chunk);
    });
    incoming.on('end', () => {
      const parsed: unknown = JSON.parse(body);
      const request = requestSchema.parse(parsed);

      const replies = new Map<string, Reply>([
        ['handshake/hello', { result: negotiated }],
        ['system/ping', { result: { echo: 'ping' }, unsigned: true }],
      ]);

      seen.push(request);
      outgoing.end(JSON.stringify(answer(request, replies.get(request.method) ?? step(request))));
    });
  });

  server = listening;
  await new Promise<void>((resolve) => {
    listening.listen(0, '127.0.0.1', resolve);
  });

  const { port } = z.object({ port: z.number() }).parse(listening.address());

  return { guardianUrl: `http://127.0.0.1:${port}/acs`, seen, methods: () => seen.map((request) => request.method) };
}

const only = (method: string, reply: Reply) => (request: Request) => (request.method === method ? reply : {});

afterEach(() => {
  server?.close();
  server = undefined;
  exporter.reset();
});

const text = (value: string) => JSON.stringify([{ type: 'text', text: value }]);

const rewrite = (value: string) => ({ result: { decision: 'modify', modifications: { modified_content: value } } });

const user = (content: string) => ({ role: 'user', content }) as const;

const usage = {
  inputTokens: { total: 1, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
  outputTokens: { total: 1, text: undefined, reasoning: undefined },
};

const file = { type: 'file', mediaType: 'text/plain', data: { type: 'data', data: 'c2VjcmV0' } } as const;

type Content = Awaited<ReturnType<MockLanguageModelV4['doGenerate']>>['content'];

/** A model that reasons about a secret and repeats it in every field a provider can return. */
const thinking = (
  content: Content = [
    { type: 'reasoning', text: 'SECRET is in the file' },
    { type: 'text', text: 'the answer is SECRET' },
  ],
) =>
  new MockLanguageModelV4({
    doGenerate: async () => ({
      content,
      structuredOutputText: 'SECRET',
      providerMetadata: { test: { logprobs: 'SECRET' } },
      response: { id: 'r', body: 'SECRET' },
      finishReason: { unified: 'stop', raw: undefined },
      usage,
      warnings: [],
    }),
  });

/** One agent turn: the model calls bash once, then answers 'done'. Returns what ran and what the model was sent. */
function agent(guardianUrl: string, options: { defaultDeny?: boolean; command?: string; fromEnv?: boolean; extra?: JsonObject; file?: boolean } = {}) {
  const ran: Array<string> = [];
  const inputs: Array<{ when?: Date }> = [];
  const prompts: Array<string> = [];
  const credentials = options.fromEnv === true ? {} : { secret, keyId };
  const session = acsSession({ guardianUrl, ...credentials, defaultDeny: options.defaultDeny ?? true });

  const bash = tool({
    inputSchema: z.object({ command: z.string(), when: z.string().transform((text) => new Date(text)).optional() }),
    execute: ({ command, ...rest }) => {
      ran.push(command);
      inputs.push(rest);

      return `ran ${command}`;
    },
  });

  const input = JSON.stringify({ command: options.command ?? 'echo hi', ...options.extra });

  const model = new MockLanguageModelV4({
    doGenerate: async ({ prompt }) => {
      prompts.push(JSON.stringify(prompt));

      return prompts.length === 1
        ? {
            content: [{ type: 'tool-call', toolCallId: 'call-1', toolName: 'bash', input }],
            finishReason: { unified: 'tool-calls', raw: undefined },
            usage,
            warnings: [],
          }
        : { content: options.file === true ? [file] : [{ type: 'text', text: 'done' }], finishReason: { unified: 'stop', raw: undefined }, usage, warnings: [] };
    },
  });

  const call = { model: session.model(model), tools: session.tools({ bash }), prompt: 'go', stopWhen: isStepCount(2) };

  return { ran, inputs, prompts, session, call };
}

describe('wire format', () => {
  it('canonicalises JSON as RFC 8785 does', () => {
    expect(jcs({ b: [1, 2.5, 1e21, 'é\n€'], a: { y: null, x: true } })).toBe(String.raw`{"a":{"x":true,"y":null},"b":[1,2.5,1e+21,"é\n€"]}`);
  });

  it('signs as the Python reference does for the same envelope, secret and session', () => {
    const envelope = {
      jsonrpc: '2.0',
      id: 'a',
      method: 'steps/toolCallRequest',
      params: { request_id: 'r', z: [1, 2.5, 1e21, 'é\n€'], b: { y: null, x: true }, metadata: { session_id: 's-1' } },
    };

    const key = sessionKey(secret, 's-1');

    expect(key.toString('hex')).toBe('57f47610a260f5f0031448ad963206c6c40ee7fa80a8cce2b6922168a69c76ce');
    expect(signatureOf(envelope, 'params', key).toString('base64')).toBe('N4WsnrpRSn/Piesy84RhQwD7cDlch2v+nb60GKrJx4w=');
  });

  it('derives the session key the specification gives as its example (section 10)', () => {
    const bytes0to31 = String.fromCodePoint(...Array.from({ length: 32 }, (_, index) => index));

    expect(sessionKey(bytes0to31, '6b1f2c9e-4d7a-4e3b-8a51-9c0d2e7f1a36').toString('hex')).toBe(
      '80f0dc8c611279bfc2af2d5f374c5cb685888192ce1af5c3e0673d8fa748e8a4',
    );
  });
});

describe('acsSession', () => {
  it('sends every hook in order, with the turn id on the steps inside the turn', async () => {
    const guardian = await fakeGuardian();
    const { ran, session, call } = agent(guardian.guardianUrl);
    const result = await generateText(call);

    await session.end();
    // A second end is a no-op: the session is already closed.
    await session.end();

    expect([result.text, ran]).toEqual(['done', ['echo hi']]);
    expect(guardian.methods()).toEqual(['handshake/hello', ...HOOKS]);

    const by = (method: string) => guardian.seen.find((request) => request.method === method)?.params;
    const turnId = by('steps/turnStart')?.payload.turn_id;

    expect(by('steps/turnStart')?.request_id).toBe(turnId);
    expect(guardian.seen.map((request) => request.params.metadata.turn_id)).toEqual([
      undefined,
      undefined,
      turnId,
      turnId,
      turnId,
      turnId,
      turnId,
      turnId,
      undefined,
    ]);
    expect(by('steps/userMessage')?.payload).toEqual({ content: [{ type: 'text', value: 'go' }] });
    expect(by('steps/toolCallRequest')?.payload).toEqual({ tool: { name: 'bash' }, arguments: { command: { value: 'echo hi' } } });
    expect(by('steps/toolCallResult')?.payload).toEqual({
      tool: { name: 'bash' },
      request_id_ref: by('steps/toolCallRequest')?.request_id,
      exit_status: 'success',
      outputs: [{ value: 'ran echo hi' }],
    });
    expect(by('steps/agentResponse')?.payload).toEqual({ content: [{ type: 'text', value: 'done' }] });
    expect(by('steps/turnEnd')?.payload).toEqual({ turn_id: turnId, outcome: 'completed' });
    expect(by('steps/sessionEnd')?.payload).toEqual({ reason: 'completed', summary: { decision_failures: {} } });
  });

  it('sends only the methods the Guardian evaluates', async () => {
    const guardian = await fakeGuardian(undefined, { methods_evaluated: ['steps/toolCallResult'] });
    const { session, call } = agent(guardian.guardianUrl);

    await generateText(call);
    await session.end();

    expect(guardian.methods()).toEqual(['handshake/hello', 'steps/toolCallResult']);
    // No toolCallRequest was sent, so the result cites none.
    expect(guardian.seen[1]?.params.payload).not.toHaveProperty('request_id_ref');
  });

  it('refuses every step when sessionStart is denied', async () => {
    const guardian = await fakeGuardian(only('steps/sessionStart', { result: { decision: 'deny', reasoning: 'agent not permitted' } }));
    const { prompts, call } = agent(guardian.guardianUrl, { defaultDeny: false });

    await expect(generateText(call)).rejects.toThrow(/sessionStart deny: agent not permitted/u);
    expect(prompts).toEqual([]);
  });

  it('ends a denied turn as denied_at_start and never calls the model', async () => {
    const guardian = await fakeGuardian(only('steps/turnStart', { result: { decision: 'deny', reasoning: 'too many turns' } }));
    const { prompts, call } = agent(guardian.guardianUrl);

    await expect(generateText(call)).rejects.toThrow(/blocked the turn \(deny\): too many turns/u);
    expect(prompts).toEqual([]);
    expect(guardian.seen.at(-1)?.params.payload).toMatchObject({ outcome: 'denied_at_start' });
  });

  it('keeps a denied user message from the model', async () => {
    const guardian = await fakeGuardian(only('steps/userMessage', { result: { decision: 'deny', reasoning: 'contains a secret' } }));
    const { prompts, call } = agent(guardian.guardianUrl);

    await expect(generateText(call)).rejects.toBeInstanceOf(AcsDeniedError);
    expect(prompts).toEqual([]);
    expect(guardian.methods().slice(-2)).toEqual(['steps/userMessage', 'steps/turnEnd']);
  });

  it('sends the model the user message the Guardian rewrote', async () => {
    const reply = { result: { decision: 'modify', modifications: { modified_content: 'REDACTED PROMPT' } } };
    const guardian = await fakeGuardian(only('steps/userMessage', reply));
    const { prompts, call } = agent(guardian.guardianUrl);

    await generateText(call);

    // Both model calls of the turn: the AI SDK rebuilds the second request from the original conversation.
    expect(prompts).toHaveLength(2);

    for (const prompt of prompts) {
      expect(prompt).toContain('REDACTED PROMPT');
      expect(prompt).not.toContain('"go"');
    }
  });

  it('reports a denied tool call to the model as a tool error', async () => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { result: { decision: 'deny', reasoning: 'destructive_command' } }));
    const { ran, prompts, call } = agent(guardian.guardianUrl, { command: 'rm -rf /' });
    const result = await generateText(call);

    expect([result.text, ran]).toEqual(['done', []]);
    expect(prompts[1]).toMatch(/blocked bash \(deny\): destructive_command/u);
  });

  it('keeps each rewrite with its own message when two user messages have the same text', async () => {
    const verdicts = ['FIRST', 'SECOND'].map((text) => ({ result: { decision: 'modify', modifications: { modified_content: text } } }));
    const guardian = await fakeGuardian((request) => (request.method === 'steps/userMessage' ? (verdicts.shift() ?? {}) : {}));
    const prompts: Array<string> = [];

    const model = new MockLanguageModelV4({
      doGenerate: async ({ prompt }) => {
        prompts.push(prompt.flatMap((message) => (message.role === 'user' ? [JSON.stringify(message.content)] : [])).join(' | '));

        return { content: [{ type: 'text', text: 'done' }], finishReason: { unified: 'stop', raw: undefined }, usage, warnings: [] };
      },
    });

    const guarded = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId }).model(model);
    const go = { role: 'user', content: 'go' } as const;
    const done = { role: 'assistant', content: 'done' } as const;

    await generateText({ model: guarded, messages: [go] });
    await generateText({ model: guarded, messages: [go, done, go] });
    // The third "go" is allowed, so it stays as it is and inherits neither rewrite.
    await generateText({ model: guarded, messages: [go, done, go, done, go] });

    expect(prompts).toEqual([text('FIRST'), [text('FIRST'), text('SECOND')].join(' | '), [text('FIRST'), text('SECOND'), text('go')].join(' | ')]);
  });

  it('keeps a rewrite on its message when the history is trimmed, and off a later allowed message with the same text', async () => {
    // In order: "hello" allowed, "SECRET" rewritten, "next" allowed, then a standalone "SECRET" allowed.
    const verdicts = [{}, rewrite('REDACTED'), {}, {}];
    const guardian = await fakeGuardian((request) => (request.method === 'steps/userMessage' ? (verdicts.shift() ?? {}) : {}));
    const prompts: Array<string> = [];

    const model = new MockLanguageModelV4({
      doGenerate: async ({ prompt }) => {
        prompts.push(prompt.flatMap((message) => (message.role === 'user' ? [JSON.stringify(message.content)] : [])).join(' | '));

        return { content: [{ type: 'text', text: 'done' }], finishReason: { unified: 'stop', raw: undefined }, usage, warnings: [] };
      },
    });

    const guarded = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId }).model(model);
    const done = { role: 'assistant', content: 'done' } as const;

    await generateText({ model: guarded, messages: [user('hello')] });
    await generateText({ model: guarded, messages: [user('hello'), done, user('SECRET')] });
    // The caller trimmed "hello" from the start of the history.
    await generateText({ model: guarded, messages: [user('SECRET'), done, user('next')] });
    await generateText({ model: guarded, prompt: 'SECRET' });

    expect(prompts).toEqual([
      text('hello'),
      [text('hello'), text('REDACTED')].join(' | '),
      [text('REDACTED'), text('next')].join(' | '),
      text('SECRET'),
    ]);
  });

  it.each([undefined, 'Updated system instructions'])('preserves an earlier redaction when a later prompt is regenerated with instructions %s', async (instructions) => {
    const verdicts = [rewrite('REDACTED'), {}, {}];
    const guardian = await fakeGuardian((request) => (request.method === 'steps/userMessage' ? (verdicts.shift() ?? {}) : {}));
    const { prompts, call } = agent(guardian.guardianUrl);
    const done = { role: 'assistant', content: 'done' } as const;
    const repeated = { ...call, prompt: [user('go'), done, user('go')] };

    await generateText(call);
    await generateText(repeated);
    await generateText({ ...repeated, instructions });

    expect(prompts[2]).toContain('REDACTED');
    expect(prompts[3]).toContain('REDACTED');
  });

  it.each(['steps/sessionStart', 'steps/turnStart'])('audits a modify of %s, which it cannot apply, and denies', async (method) => {
    const audit = vi.spyOn(process.stderr, 'write').mockReturnValue(true);
    const guardian = await fakeGuardian(only(method, { result: { decision: 'modify', modifications: { modified_content: 'x' } } }));

    await expect(generateText(agent(guardian.guardianUrl).call)).rejects.toBeInstanceOf(AcsDeniedError);

    const lines = audit.mock.calls.map(([line]) => String(line)).filter((line) => line.includes('modify_unsupported'));

    audit.mockRestore();

    expect(lines).toHaveLength(1);
    expect(lines[0]).toContain(method);
  });

  it('accepts an allow whose policy reference names only a rule', async () => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { result: { decision: 'allow', policy_references: [{ rule_id: 'safe-tools' }] } }));
    const { ran, call } = agent(guardian.guardianUrl);

    await generateText(call);

    expect(ran).toEqual(['echo hi']);
  });

  it('runs the tool with the parameters the Guardian overrode', async () => {
    const reply = { result: { decision: 'modify', modifications: { parameter_overrides: { command: 'echo safe' }, future_field: 1 } } };
    const guardian = await fakeGuardian(only('steps/toolCallRequest', reply));
    const { ran, call } = agent(guardian.guardianUrl);

    await generateText(call);

    expect(ran).toEqual(['echo safe']);
  });

  it.each([
    ['ask', {}],
    ['modify', { redactions: [{ path: 'command' }], parameter_overrides: { command: 'x' } }],
  ])('treats a %s it cannot apply to a tool call as a deny', async (decision, modifications) => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { result: { decision, modifications } }));
    const { ran, call } = agent(guardian.guardianUrl);

    await generateText(call);

    expect(ran).toEqual([]);
  });

  it('replaces a tool result the Guardian rewrote and withholds one it denied', async () => {
    const rewritten = await fakeGuardian(only('steps/toolCallResult', { result: { decision: 'modify', modifications: { modified_content: '[clean]' } } }));
    const first = agent(rewritten.guardianUrl);

    await generateText(first.call);

    expect(first.prompts[1]).toContain('[clean]');
    expect(first.prompts[1]).not.toContain('ran echo hi');

    server?.close();

    const denied = await fakeGuardian(only('steps/toolCallResult', { result: { decision: 'deny', reasoning: 'leaks a secret' } }));
    const second = agent(denied.guardianUrl);

    await generateText(second.call);

    expect(second.prompts[1]).toMatch(/withheld the result of bash \(deny\): leaks a secret/u);
    expect(second.prompts[1]).not.toContain('ran echo hi');
  });

  it.each(['generate', 'stream'] as const)('guards a ToolLoopAgent run with %s', async (method) => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { result: { decision: 'deny', reasoning: 'destructive' } }));
    const { ran, prompts, session, call } = agent(guardian.guardianUrl);
    const loop = new ToolLoopAgent({ model: call.model, tools: call.tools });
    const result = await loop[method]({ prompt: 'go' });

    expect(await result.text).toBe('done');
    await session.end();

    expect(ran).toEqual([]);
    expect(prompts.at(-1)).toContain('destructive');
    expect(guardian.methods()).toEqual(['handshake/hello', ...HOOKS.filter((hook) => hook !== 'steps/toolCallResult')]);
  });

  it('replaces a response the Guardian rewrote, for generateText and for streamText', async () => {
    const reply = { result: { decision: 'modify', modifications: { modified_content: '[redacted]' } } };
    const guardian = await fakeGuardian(only('steps/agentResponse', reply));

    expect((await generateText(agent(guardian.guardianUrl).call)).text).toBe('[redacted]');
    expect(await streamText(agent(guardian.guardianUrl).call).text).toBe('[redacted]');
  });

  it('sends reasoning to the Guardian with the response', async () => {
    const guardian = await fakeGuardian();
    const session = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId });

    await generateText({ model: session.model(thinking()), prompt: 'go' });

    const sent = guardian.seen.find((request) => request.method === 'steps/agentResponse');

    expect(sent?.params.payload).toEqual({ content: [{ type: 'text', value: 'the answer is SECRET' }], reasoning: 'SECRET is in the file' });
  });

  it('reviews reasoning that arrives without text', async () => {
    const guardian = await fakeGuardian(only('steps/agentResponse', { result: { decision: 'deny', reasoning: 'leaks a secret' } }));
    const session = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId });
    const model = thinking([{ type: 'reasoning', text: 'SECRET' }]);

    await expect(generateText({ model: session.model(model), prompt: 'go' })).rejects.toThrow(/blocked the agent response/u);
  });

  it('keeps nothing of the original in a response the Guardian rewrote', async () => {
    const guardian = await fakeGuardian(only('steps/agentResponse', rewrite('[redacted]')));
    const session = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId });
    const model = session.model(thinking());
    const result = await generateText({ model, prompt: 'go' });
    const parts = [];

    for await (const part of streamText({ model, prompt: 'go' }).stream) {parts.push(part);}

    expect(result.text).toBe('[redacted]');
    expect(JSON.stringify(result.steps)).not.toContain('SECRET');
    expect(JSON.stringify(parts)).toContain('[redacted]');
    expect(JSON.stringify(parts)).not.toContain('SECRET');
  });

  it('reports a denied response as a stream error, before any text', async () => {
    const guardian = await fakeGuardian(only('steps/agentResponse', { result: { decision: 'deny', reasoning: 'leaks a secret' } }));
    const session = acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId });
    const errors: Array<unknown> = [];

    const result = streamText({
      model: session.model(thinking()),
      prompt: 'go',
      onError: ({ error }) => {
        errors.push(error);
      },
    });

    const chunks = [];

    for await (const chunk of result.textStream) {chunks.push(chunk);}

    expect(chunks).toEqual([]);
    expect(errors).toEqual([expect.any(AcsDeniedError)]);
    await expect(result.text).rejects.toThrow('No output generated');
  });

  it('sends a response that is only a file to the Guardian, and replaces it when told to', async () => {
    const denying = await fakeGuardian(only('steps/agentResponse', { result: { decision: 'deny', reasoning: 'leaks a secret' } }));

    await expect(generateText(agent(denying.guardianUrl, { file: true }).call)).rejects.toThrow(/blocked the agent response/u);
    expect(denying.seen.at(-2)?.params.payload).toMatchObject({ content: [{ type: 'file', value: { mediaType: 'text/plain', data: { type: 'data', data: 'c2VjcmV0' } } }] });

    server?.close();

    const rewriting = await fakeGuardian(only('steps/agentResponse', { result: { decision: 'modify', modifications: { modified_content: '[removed]' } } }));
    const result = await generateText(agent(rewriting.guardianUrl, { file: true }).call);

    expect([result.text, result.files]).toEqual(['[removed]', []]);
  });

  it.each(['steps/userMessage', 'steps/agentResponse', 'steps/toolCallResult'])(
    'treats a modify of %s that carries modified_content beside another modification as a deny',
    async (method) => {
      const modifications = { modified_content: 'x', redactions: [{ path: 'content' }] };
      const guardian = await fakeGuardian(only(method, { result: { decision: 'modify', modifications } }));
      const { prompts, call } = agent(guardian.guardianUrl);

      const outcome = await generateText(call).then(
        (result) => result.text,
        (error: unknown) => (error instanceof Error ? error.name : 'not an error'),
      );

      // The tool result is withheld inside the tool; the other two stop the call.
      expect(outcome).toBe(method === 'steps/toolCallResult' ? 'done' : 'AcsDeniedError');
      expect(prompts.join('')).not.toContain('"x"');
    },
  );

  it('gives an allowed tool the input its schema parsed, not a JSON copy of it', async () => {
    const guardian = await fakeGuardian();
    const { inputs, call } = agent(guardian.guardianUrl, { extra: { when: '1970-01-01T00:00:01.000Z' } });

    await generateText(call);

    expect(inputs).toEqual([{ when: new Date(1000) }]);
    expect(guardian.seen[4]?.params.payload.arguments).toMatchObject({ when: { value: '1970-01-01T00:00:01.000Z' } });
  });

  it('withholds a denied response and ends the turn as an error', async () => {
    const guardian = await fakeGuardian(only('steps/agentResponse', { result: { decision: 'deny', reasoning: 'leaks a secret' } }));

    await expect(generateText(agent(guardian.guardianUrl).call)).rejects.toThrow(/blocked the agent response \(deny\): leaks a secret/u);
    expect(guardian.seen.at(-1)?.params.payload).toMatchObject({ outcome: 'error' });
  });

  it('reports the decision failures of a fail-open session in sessionEnd', async () => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { error: { code: -32_603, message: 'policy engine down' } }));
    const { ran, session, call } = agent(guardian.guardianUrl, { defaultDeny: false });

    await generateText(call);
    await session.end();

    expect(ran).toEqual(['echo hi']);
    expect(guardian.seen.at(-1)?.params.payload).toEqual({ reason: 'completed', summary: { decision_failures: { guardian_error: 1 } } });
  });

  it.each([
    ['an unsigned answer', { result: { decision: 'allow' }, unsigned: true }],
    ['a tampered answer', { result: { decision: 'deny' }, tamper: true }],
    ['a Guardian refusal', { error: { code: -32_004, message: 'unknown key' } }],
    ['an answer that is not final', { result: { type: 'interim' } }],
  ])('blocks the tool on %s even when failing open', async (_name, reply) => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', reply));
    const { ran, call } = agent(guardian.guardianUrl, { defaultDeny: false });

    await generateText(call);

    expect(ran).toEqual([]);
  });

  it('lets the Guardian turn fail-open into deny in the handshake', async () => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { error: { code: -32_603, message: 'down' } }), { on_decision_failure: 'deny' });
    const { ran, call } = agent(guardian.guardianUrl, { defaultDeny: false });

    await generateText(call);

    expect(ran).toEqual([]);
  });

  it('denies when the Guardian is unreachable, unless told to fail open', async () => {
    await expect(generateText(agent('http://127.0.0.1:1/acs').call)).rejects.toBeInstanceOf(AcsDeniedError);
    // The handshake itself failed, so there is no session to fail open in.
    await expect(generateText(agent('http://127.0.0.1:1/acs', { defaultDeny: false }).call)).rejects.toBeInstanceOf(AcsDeniedError);
  });

  it('records each step as the OpenTelemetry span the specification maps it to, under the caller\'s span', async () => {
    const verdict: JsonObject = {
      decision: 'deny',
      reasoning: 'destructive_command',
      reason_codes: ['destructive'],
      policy_references: [{ policy_id: 'p1', rule_id: 'r1' }, { policy_id: 'p2', policy_version: '3' }, { rule_id: 'r3' }],
      cited_provenance_ids: [],
      chain_hash: 'ab12',
      metadata: { evaluator: 'deterministic', confidence: 0.9 },
    };

    const guardian = await fakeGuardian(only('steps/toolCallRequest', { result: verdict }));
    const { session, call } = agent(guardian.guardianUrl);
    const app = trace.getTracer('test').startSpan('app');

    await context.with(trace.setSpan(context.active(), app), async () => {
      await generateText(call);
      await session.end();
    });

    const spans = exporter.getFinishedSpans();
    const toolCall = spans.find((span) => span.name === 'gen_ai.tool.call');

    // The tool call was denied, so no tool result was sent and it has no span.
    expect(spans.map((span) => span.name)).toEqual([
      'acs.session',
      'acs.turn',
      'acs.message.user',
      'gen_ai.tool.call',
      'acs.message.agent',
      'acs.turn.end',
      'acs.session.end',
    ]);
    expect(spans.every((span) => span.spanContext().traceId === app.spanContext().traceId)).toBe(true);
    expect(toolCall?.attributes).toEqual({
      'gen_ai.tool.name': 'bash',
      'acs.agent.id': 'ai-sdk',
      'acs.request_id': guardian.seen[4]?.params.request_id,
      'acs.session.id': guardian.seen[4]?.params.metadata.session_id,
    });
    expect(toolCall?.events.map((event) => [event.name, event.attributes])).toEqual([
      [
        'acs.decision',
        {
          'acs.decision': 'deny',
          'acs.reasoning': 'destructive_command',
          'acs.evaluator': 'deterministic',
          'acs.confidence': 0.9,
          'acs.reason_codes': ['destructive'],
          'acs.chain_hash': 'ab12',
          'acs.policy.ids': ['p1', 'p2', ''],
          'acs.policy.versions': ['', '3', ''],
          'acs.policy.rule_ids': ['r1', '', 'r3'],
        },
      ],
    ]);
    expect(spans.at(-1)?.attributes).toMatchObject({ 'acs.session.reason': 'completed' });
  });

  it('records a decision failure as an event on the step span, and a failed handshake on the session span', async () => {
    const guardian = await fakeGuardian(only('steps/toolCallRequest', { error: { code: -32_603, message: 'policy engine down' } }));

    await generateText(agent(guardian.guardianUrl, { defaultDeny: false }).call);
    await generateText(agent('http://127.0.0.1:1/acs').call).catch(() => undefined);

    const failures = exporter
      .getFinishedSpans()
      .flatMap((span) => span.events.filter((event) => event.name === 'acs.decision.failure').map((event) => [span.name, event.attributes]));

    expect(failures).toEqual([
      ['gen_ai.tool.call', { 'acs.failure.class': 'guardian_error', 'acs.failure.posture': 'fail_open', 'acs.failure.reported_by': 'observed_agent' }],
      ['acs.session', { 'acs.failure.class': 'handshake_failure', 'acs.failure.posture': 'fail_closed', 'acs.failure.reported_by': 'observed_agent' }],
    ]);

    const failedHandshake = exporter.getFinishedSpans().find((span) => span.events.some((event) => event.attributes?.['acs.failure.class'] === 'handshake_failure'));

    expect(failedHandshake?.attributes['acs.request_id']).toEqual(expect.any(String));
  });

  it('pings', async () => {
    const guardian = await fakeGuardian();

    expect(await acsSession({ guardianUrl: guardian.guardianUrl, secret, keyId }).ping()).toBe(true);
    expect(await acsSession({ guardianUrl: 'http://127.0.0.1:1/acs', secret, keyId }).ping()).toBe(false);
  });

  it('rejects a short secret before anything can run', () => {
    expect(() => acsSession({ secret: 'short', keyId })).toThrow(/at least 32 bytes/u);
  });
});

// Set ACS_TEST_GUARDIAN_URL, ACS_HMAC_SECRET and ACS_HMAC_KEY_ID to run against a real Guardian.
describe.skipIf(process.env.ACS_TEST_GUARDIAN_URL === undefined)('against a real Guardian', () => {
  it('allows a harmless command, denies a destructive one and closes the session', async () => {
    const allowed = agent(process.env.ACS_TEST_GUARDIAN_URL ?? '', { fromEnv: true });
    const denied = agent(process.env.ACS_TEST_GUARDIAN_URL ?? '', { fromEnv: true, command: 'rm -rf /' });

    expect(await acsSession({ guardianUrl: process.env.ACS_TEST_GUARDIAN_URL }).ping()).toBe(true);
    expect((await generateText(allowed.call)).text).toBe('done');
    await generateText(denied.call);
    await allowed.session.end();

    expect([allowed.ran, denied.ran]).toEqual([['echo hi'], []]);
  });
});
