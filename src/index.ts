/**
 * Send each step of a Vercel AI SDK agent to an ACS Guardian and apply its decision.
 * Speaks ACS specification v0.1.0: HMAC-SHA256 over RFC 8785 canonical JSON, one handshake per session.
 */
import { createHash, randomUUID } from 'node:crypto';
import { simulateStreamingMiddleware, wrapLanguageModel } from 'ai';
import type { LanguageModelMiddleware, ToolSet } from 'ai';
import { z } from 'zod';
import { AcsDeniedError, Guardian, METHODS, requireAllow } from './guardian';
import type { AcsOptions, SessionEndReason } from './guardian';
import { jsonObjectSchema, jsonSchema } from './wire';
import type { Decision, Json, JsonObject } from './wire';

export { AcsDeniedError, type AcsOptions, type SessionEndReason } from './guardian';
export { jcs, sessionKey, signatureOf } from './wire';

type Model = Parameters<typeof wrapLanguageModel>[0]['model'];

type CallOptions = Parameters<NonNullable<LanguageModelMiddleware['transformParams']>>[0]['params'];

type Generated = Awaited<ReturnType<NonNullable<LanguageModelMiddleware['wrapGenerate']>>>;

type PromptMessage = CallOptions['prompt'][number];

type UserMessage = Extract<PromptMessage, { role: 'user' }>;

export interface AcsSession {
  /** Wrap tools so each call sends toolCallRequest before it runs and toolCallResult before its output is returned. */
  tools: <TOOLS extends ToolSet>(tools: TOOLS) => TOOLS;
  /** Wrap a model so each turn sends turnStart, userMessage, agentResponse and turnEnd. */
  model: (model: Model) => Model;
  /** Send sessionEnd. Call it when the conversation is over. */
  end: (reason?: SessionEndReason) => Promise<void>;
  /** Whether the Guardian answers system/ping. */
  ping: () => Promise<boolean>;
}

/** What JSON can carry of a value, so what is signed is exactly what is sent. */
const bigintSchema = z.bigint();

/** A JSON.stringify replacer: a bigint has no JSON form, so it is sent as its digits. */
const bigintAsDigits = (_key: string, item: Json | bigint) => {
  const big = bigintSchema.safeParse(item);

  return big.success ? big.data.toString() : item;
};

/** The text a MODIFY replaces content with. Section 6.3: modified_content is exclusive of the other modifications. */
function replacementOf(decision: Decision | undefined): string | undefined {
  const changes = decision?.modifications;
  const exclusive = changes?.redactions === undefined && changes?.parameter_overrides === undefined;

  return decision?.decision === 'modify' && exclusive ? changes?.modified_content : undefined;
}

function fromText(text: string): Json {
  const parsed: unknown = JSON.parse(text);

  return jsonSchema.parse(parsed);
}

/** A user message as userMessage content parts: text stays text, and anything else is sent as a file part. */
function userContent(message: UserMessage): Array<Json> {
  return message.content.map((part) => (part.type === 'text' ? { type: 'text', value: part.text } : { type: 'file', value: fromText(JSON.stringify(part, bigintAsDigits)) }));
}

/** One review of a user message in this session. */
interface Review {
  /** The JSON of the message's content. */
  key: string;
  /** The replacement content, or undefined when the message stays as it is. */
  outcome: UserMessage['content'] | undefined;
  /**
   * A digest of each message of the conversation up to and including the reviewed one. System messages are left
   * out, so changing the instructions doesn't make a message look new.
   */
  conversation: Array<string>;
}

const reviewKey = (message: UserMessage) => JSON.stringify(message.content);

const digest = (message: PromptMessage) => createHash('sha256').update(JSON.stringify(message)).digest('base64');

const endsWith = (whole: Array<string>, tail: Array<string>) =>
  tail.length <= whole.length && tail.every((item, index) => item === whole[whole.length - tail.length + index]);

const same = (left: Array<string>, right: Array<string>) => left.length === right.length && endsWith(left, right);

/** Record a review, newest last. Reviewing the same message of the same conversation again replaces its review. */
function record(reviews: Array<Review>, review: Review): void {
  const earlier = reviews.findIndex((other) => other.key === review.key && same(other.conversation, review.conversation));

  if (earlier !== -1) {reviews.splice(earlier, 1);}

  reviews.push(review);
}

/**
 * The content a user message in a prompt is replaced with, or undefined when it stays as it is.
 *
 * The model call carries no message ids, so a message is recognised by the conversation that leads up to it. When
 * that is not enough to tell two messages with the same content apart, the rewrite wins: a message the Guardian
 * allowed may be shown rewritten, but one it rewrote is never shown in the original.
 */
function outcomeFor(reviews: Array<Review>, key: string, conversation: Array<string>): UserMessage['content'] | undefined {
  const mine = reviews.filter((review) => review.key === key);
  const rewrites = mine.filter((review) => review.outcome !== undefined);
  const exact = mine.findLast((review) => same(review.conversation, conversation));

  // Not a conversation this session reviewed: the history was trimmed or edited, so any rewrite of this content applies.
  if (exact === undefined) {return rewrites.at(-1)?.outcome;}

  // The message just reviewed, or one the Guardian rewrote in exactly this conversation.
  if (exact === reviews.at(-1) || exact.outcome !== undefined) {return exact.outcome;}

  // Allowed in this conversation, unless this could also be the end of a longer conversation where it was rewritten.
  return rewrites.findLast((review) => endsWith(review.conversation, conversation))?.outcome;
}

/**
 * The prompt with every rewritten user message replaced. The AI SDK rebuilds each request from the caller's original
 * conversation, so each later step and turn applies the rewrites again.
 */
function withRewrites(params: CallOptions, reviews: Array<Review>): CallOptions {
  const conversation: Array<string> = [];

  const prompt = params.prompt.map((message) => {
    if (message.role === 'system') {return message;}

    conversation.push(digest(message));

    const content = message.role === 'user' ? outcomeFor(reviews, reviewKey(message), [...conversation]) : undefined;

    return content === undefined ? message : { ...message, role: 'user' as const, content };
  });

  return { ...params, prompt };
}

/** turnStart and userMessage for a prompt that ends with a user message; any other prompt continues the open turn. */
async function userTurn(guardian: Guardian, params: CallOptions, reviews: Array<Review>): Promise<CallOptions> {
  const last = params.prompt.at(-1);

  if (last?.role !== 'user') {return withRewrites(params, reviews);}

  await guardian.beginTurn();

  try {
    const decision = await guardian.decide(METHODS.userMessage, { content: userContent(last) });
    const replacement = replacementOf(decision);

    if (replacement === undefined) {
      if (decision?.decision === 'modify') {guardian.modifyUnsupported(METHODS.userMessage, 'only modified_content alone can replace a user message');}

      requireAllow(decision, 'the user message');
    }

    // Every review that lets the message through is recorded, an allow included, so a later allow of the same
    // content isn't given an earlier rewrite.
    const outcome: UserMessage['content'] | undefined = replacement === undefined ? undefined : [{ type: 'text', text: replacement }];

    const conversation = params.prompt.flatMap((message) => (message.role === 'system' ? [] : [digest(message)]));

    record(reviews, { key: reviewKey(last), outcome, conversation });

    return withRewrites(params, reviews);
  } catch (error) {
    await guardian.endTurn('error');

    throw error;
  }
}

/** What the caller will see of a response, as an agentResponse payload: its text, files and reasoning. */
function responsePayload(generated: Generated): JsonObject | undefined {
  const text = generated.content.flatMap((part) => (part.type === 'text' ? [part.text] : [])).join('');
  const reasoning = generated.content.flatMap((part) => (part.type === 'reasoning' ? [part.text] : [])).join('');

  const files = generated.content.flatMap((part) =>
    part.type === 'file' || part.type === 'reasoning-file' ? [{ type: 'file', value: fromText(JSON.stringify(part, bigintAsDigits)) }] : [],
  );

  if (text === '' && reasoning === '' && files.length === 0) {return undefined;}

  // The schema requires a content part, so reasoning on its own goes with empty text.
  const content = text === '' && files.length > 0 ? files : [{ type: 'text', value: text }, ...files];

  return reasoning === '' ? { content } : { content, reasoning };
}

/**
 * A response whose content the Guardian replaced. Only fields that can't repeat the original are carried over, which
 * leaves out the reasoning, the structured output text, the provider metadata and the raw response body.
 */
function rewritten(generated: Generated, replacement: string): Generated {
  const { finishReason, usage, warnings, request, response } = generated;
  const replaced = new Set(['text', 'reasoning', 'file', 'reasoning-file']);
  const kept = generated.content.filter((part) => !replaced.has(part.type));

  return {
    content: [{ type: 'text', text: replacement }, ...kept],
    finishReason,
    usage,
    warnings,
    request,
    response: { id: response?.id, timestamp: response?.timestamp, modelId: response?.modelId, headers: response?.headers },
  };
}

/** agentResponse for what the model produced; the turn ends once the model stops calling tools. */
async function agentResponse(guardian: Guardian, generated: Generated): Promise<Generated> {
  const payload = responsePayload(generated);
  const callsTools = generated.content.some((part) => part.type === 'tool-call');
  const decision = payload === undefined ? undefined : await guardian.decide(METHODS.agentResponse, payload);
  const replacement = replacementOf(decision);

  if (replacement === undefined) {
    if (decision?.decision === 'modify') {guardian.modifyUnsupported(METHODS.agentResponse, 'only modified_content alone can replace a response');}

    requireAllow(decision, 'the agent response');
  }

  if (!callsTools) {await guardian.endTurn('completed');}

  return replacement === undefined ? generated : rewritten(generated, replacement);
}

function middleware(guardian: Guardian, reviews: Array<Review>): LanguageModelMiddleware {
  return {
    specificationVersion: 'v4',
    transformParams: async ({ params }) => userTurn(guardian, params, reviews),
    wrapGenerate: async ({ doGenerate }) => {
      try {
        return await agentResponse(guardian, await doGenerate());
      } catch (error) {
        await guardian.endTurn('error');

        throw error;
      }
    },
  };
}

/**
 * The Guardian's overrides for a tool input, or undefined when the tool runs with its own parsed input untouched.
 * Only a copy is serialised for the wire, so a Date or a bigint the schema produced reaches the tool as it is.
 */
async function allowedOverrides(guardian: Guardian, call: { name: string; requestId: string; wire: Json }): Promise<JsonObject | undefined> {
  const fields = jsonObjectSchema.safeParse(call.wire);
  // An input that isn't an object is sent as one argument named input.
  const named = fields.success ? fields.data : { input: call.wire };
  const wrapped = Object.fromEntries(Object.entries(named).map(([key, value]) => [key, { value }]));
  const decision = await guardian.decide(METHODS.toolCallRequest, { tool: { name: call.name }, arguments: wrapped }, call.requestId);

  if (decision === undefined || decision.decision === 'allow') {return undefined;}

  const changes = decision.modifications;
  const overridesOnly = changes.redactions === undefined && changes.modified_content === undefined && fields.success;

  if (decision.decision === 'modify' && changes.parameter_overrides !== undefined && overridesOnly) {return changes.parameter_overrides;}

  if (decision.decision === 'modify') {guardian.modifyUnsupported(METHODS.toolCallRequest, `tool ${call.name}`);}

  // ask and defer have no pause here, and a modify this wrapper can't apply in full is never applied in part.
  throw new AcsDeniedError(`ACS Guardian blocked ${call.name} (${decision.decision}): ${decision.reasoning}`);
}

/** The tool output the Guardian allowed: the original, or the Guardian's replacement. */
async function allowedOutput<OUTPUT>(guardian: Guardian, call: { name: string; requestId: string; output: OUTPUT }): Promise<OUTPUT | string> {
  // request_id_ref cites the toolCallRequest only when that request was really sent.
  const reference: JsonObject = (await guardian.evaluates(METHODS.toolCallRequest)) ? { request_id_ref: call.requestId } : {};
  const outputs = [{ value: fromText(JSON.stringify(call.output ?? null, bigintAsDigits)) }];
  const decision = await guardian.decide(METHODS.toolCallResult, { tool: { name: call.name }, ...reference, exit_status: 'success', outputs });

  if (decision === undefined || decision.decision === 'allow') {return call.output;}

  const replacement = replacementOf(decision);

  if (replacement !== undefined) {return replacement;}

  if (decision.decision === 'modify') {guardian.modifyUnsupported(METHODS.toolCallResult, `tool ${call.name}`);}

  // The tool already ran, so the only thing left to refuse is the output.
  throw new AcsDeniedError(`ACS Guardian withheld the result of ${call.name} (${decision.decision}): ${decision.reasoning}`);
}

/** The final value of a tool's output. A streaming tool is drained, so the Guardian sees the output before the model does. */
async function finalOutput<OUTPUT>(output: AsyncIterable<OUTPUT> | PromiseLike<OUTPUT> | OUTPUT): Promise<OUTPUT | undefined> {
  if (!(output instanceof Object) || !(Symbol.asyncIterator in output)) {return output;}

  let last: OUTPUT | undefined;

  for await (const chunk of output) {last = chunk;}

  return last;
}

function guardTool<TOOL extends ToolSet[string]>(guardian: Guardian, name: string, tool: TOOL): TOOL {
  const execute = tool.execute;

  // Provider-executed and client-side tools have no execute to guard.
  if (execute === undefined) {return tool;}

  const guarded: typeof execute = async (input, options) => {
    const requestId = randomUUID();
    const wire = fromText(JSON.stringify(input ?? {}, bigintAsDigits));
    const overrides = await allowedOverrides(guardian, { name, requestId, wire });
    const output: unknown = await finalOutput(execute(overrides === undefined ? input : { ...input, ...overrides }, options));

    return allowedOutput(guardian, { name, requestId, output });
  };

  return { ...tool, execute: guarded };
}

/**
 * Open an ACS session. Pass its `model` and `tools` wrappers to generateText, streamText or an agent, and call
 * `end` when the conversation is over. A blocked tool call throws AcsDeniedError inside the tool, which the AI SDK
 * reports to the model as a tool error; a blocked turn, user message or response throws it from the call itself.
 */
export function acsSession(options: AcsOptions = {}): AcsSession {
  const guardian = new Guardian(options);
  const reviews: Array<Review> = [];

  return {
    tools: (tools) => {
      const guarded = Object.entries(tools).map(([name, tool]): [string, ToolSet[string]] => [name, guardTool(guardian, name, tool)]);

      return Object.assign({ ...tools }, Object.fromEntries(guarded));
    },
    // Streaming is simulated from a complete response, so the Guardian sees a response before any of it is shown.
    model: (model) =>
      wrapLanguageModel({ model: wrapLanguageModel({ model, middleware: middleware(guardian, reviews) }), middleware: simulateStreamingMiddleware() }),
    end: async (reason) => guardian.end(reason),
    ping: async () => guardian.ping(),
  };
}
