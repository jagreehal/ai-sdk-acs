/** One ACS session with a Guardian: the handshake, signed steps, the failure posture and the audit lines. */
import { randomUUID } from 'node:crypto';
import { decisionSchema, guardianErrorSchema, isSigned, jsonObjectSchema, serverHelloSchema, sessionKey, signed } from './wire';
import type { Span } from '@opentelemetry/api';
import { inStepSpan, recordDecision, recordFailure } from './trace';
import type { Decision, JsonObject, ServerHello } from './wire';

const ACS_VERSION = '0.1.0';
const HELLO = 'handshake/hello';

export const METHODS = {
  sessionStart: 'steps/sessionStart',
  turnStart: 'steps/turnStart',
  userMessage: 'steps/userMessage',
  toolCallRequest: 'steps/toolCallRequest',
  toolCallResult: 'steps/toolCallResult',
  agentResponse: 'steps/agentResponse',
  turnEnd: 'steps/turnEnd',
  sessionEnd: 'steps/sessionEnd',
  ping: 'system/ping',
} as const;

// Not decision-eligible: they are sent for the audit chain, and nothing they answer blocks.
const AUDIT_ONLY = new Set<string>([METHODS.turnEnd, METHODS.sessionEnd]);

// Session-level steps carry no turn_id.
const OUTSIDE_TURN = new Set<string>([HELLO, METHODS.sessionStart, METHODS.sessionEnd]);

// A Guardian error with one of these codes refuses the step whatever the failure posture.
const REFUSAL_CODES = new Set([-32_000, -32_004, -32_005, -32_006, -32_600, -32_700]);

/** The failure classes sessionEnd reports (specification section 6.4). */
type FailureClass = 'timeout' | 'unreachable' | 'malformed_response' | 'guardian_error' | 'signature_invalid' | 'handshake_failure';

interface Failure {
  ok: false;
  detail: string;
  failureClass: FailureClass;
  /** A refusal blocks the step whatever the posture; anything else follows the posture. */
  refused: boolean;
}

type Answer = { ok: true; result: JsonObject } | Failure;

type Session = { started: true; evaluated: ReadonlySet<string> } | { started: false; reason: string };

export type TurnOutcome = 'completed' | 'error' | 'interrupted' | 'denied_at_start';

export type SessionEndReason = 'completed' | 'cancelled' | 'error' | 'timeout' | 'abandoned';

export interface AcsOptions {
  /** Guardian endpoint. Default: ACS_GUARDIAN_URL, then http://127.0.0.1:8787/acs. */
  guardianUrl?: string;
  /** Shared secret, at least 32 bytes. Default: ACS_HMAC_SECRET. */
  secret?: string;
  /** The label that names the secret. Default: ACS_HMAC_KEY_ID. */
  keyId?: string;
  /** This agent's identity on the wire. Default: 'ai-sdk'. */
  agentId?: string;
  /** Deny a step when no usable decision arrives. Default: true, unless ACS_DEFAULT_DENY=0. */
  defaultDeny?: boolean;
  /** ACS session id, a UUID. Default: a new one per session. */
  sessionId?: string;
}

/** The Guardian blocked a step, or no usable decision arrived and the failure posture is deny. */
export class AcsDeniedError extends Error {
  override name = 'AcsDeniedError';
}

const NO_ANSWER_CLASSES = new Map<string, FailureClass>([
  ['TimeoutError', 'timeout'],
  ['SyntaxError', 'malformed_response'],
]);

const major = (version: string): string => version.split('.')[0] ?? '';

/** The endpoint and its scheme, which is also the transport the handshake offers. */
function endpointOf(options: AcsOptions) {
  const url = options.guardianUrl ?? process.env.ACS_GUARDIAN_URL ?? 'http://127.0.0.1:8787/acs';
  const scheme = new URL(url).protocol.slice(0, -1);

  if (scheme !== 'http' && scheme !== 'https') {
    throw new Error(`ACS Guardian URL must be http(s), got ${scheme}`);
  }

  return { url, scheme };
}

function credentialsOf(options: AcsOptions, sessionId: string) {
  const secret = options.secret ?? process.env.ACS_HMAC_SECRET ?? '';
  const keyId = options.keyId ?? process.env.ACS_HMAC_KEY_ID ?? '';

  if (Buffer.byteLength(secret) < 32) {
    throw new Error('ACS secret must be at least 32 bytes (ACS_HMAC_SECRET)');
  }

  if (keyId === '') {
    throw new Error('ACS key id is not set (ACS_HMAC_KEY_ID)');
  }

  return { key: sessionKey(secret, sessionId), keyId };
}

const refusal = (failureClass: FailureClass, detail: string): Failure => ({ ok: false, detail, failureClass, refused: true });

/** Write one JSON audit line to stderr. */
function audit(event: string, fields: JsonObject): void {
  process.stderr.write(`ACS_AUDIT ${JSON.stringify({ acs_audit_event: event, timestamp: new Date().toISOString(), ...fields })}\n`);
}

/** Stop unless the step proceeds: used where there is no way to pause for a person. */
export function requireAllow(decision: Decision | undefined, what: string): void {
  if (decision === undefined || decision.decision === 'allow') {return;}

  throw new AcsDeniedError(`ACS Guardian blocked ${what} (${decision.decision}): ${decision.reasoning}`);
}

/** Why a request got no answer, as a failure the posture settles. */
function noAnswer(error: Error): Failure {
  return {
    ok: false,
    detail: `no answer from the Guardian: ${error.message}`,
    failureClass: NO_ANSWER_CLASSES.get(error.name) ?? 'unreachable',
    refused: false,
  };
}

/** The result or error object of a JSON-RPC answer, when it carries exactly one. */
function answerOf(body: JsonObject): { container: 'result' | 'error'; answer: JsonObject } | undefined {
  const hasResult = Object.hasOwn(body, 'result');

  if (body.jsonrpc !== '2.0' || hasResult === Object.hasOwn(body, 'error')) {return undefined;}

  const container = hasResult ? 'result' : 'error';
  const answer = jsonObjectSchema.safeParse(body[container]);

  return answer.success ? { container, answer: answer.data } : undefined;
}

export class Guardian {
  readonly #url: string;
  readonly #scheme: string;
  readonly #credentials: { key: Buffer; keyId: string };
  readonly #metadata: { agent_id: string; session_id: string; platform: string };
  readonly #failures = new Map<FailureClass, number>();
  #denyOnFailure: boolean;
  #timeouts: ServerHello['timeout_config'] = { default_ms: 5000, per_method_ms: {} };
  #session: Promise<Session> | undefined;
  #turnId: string | undefined;
  #ended = false;

  constructor(options: AcsOptions) {
    const sessionId = options.sessionId ?? randomUUID();
    const endpoint = endpointOf(options);

    this.#url = endpoint.url;
    this.#scheme = endpoint.scheme;
    this.#credentials = credentialsOf(options, sessionId);
    this.#metadata = { agent_id: options.agentId ?? 'ai-sdk', session_id: sessionId, platform: 'ai-sdk' };
    this.#denyOnFailure = options.defaultDeny ?? process.env.ACS_DEFAULT_DENY !== '0';
  }

  /** The Guardian's decision for a step, or undefined when the step proceeds without one. Throws when it must not. */
  async decide(method: string, payload: JsonObject, requestId: string = randomUUID()): Promise<Decision | undefined> {
    this.#session ??= this.#open();
    const session = await this.#session;

    if (!session.started) {return this.#settle(method, refusal('handshake_failure', `ACS session not started: ${session.reason}`));}

    // A method the Guardian doesn't evaluate is allowed by default and isn't sent.
    if (!session.evaluated.has(method)) {return undefined;}

    return inStepSpan({ ...this.#ids, method, requestId, payload }, async (span) => {
      const answer = await this.#exchange(method, requestId, payload);

      if (!answer.ok) {return this.#settle(method, answer, span);}

      const decision = decisionSchema.safeParse(answer.result);

      if (!decision.success || decision.data.request_id !== requestId) {
        return this.#settle(method, refusal('malformed_response', 'Guardian answer is not a final decision for this request'), span);
      }

      recordDecision(span, decision.data);

      return decision.data;
    });
  }

  /** Whether toolCallResult may cite a toolCallRequest: only when the Guardian was really sent one. */
  async evaluates(method: string): Promise<boolean> {
    const session = await this.#session;

    return session?.started === true && session.evaluated.has(method);
  }

  /** Open a turn. A Guardian may refuse it, which ends the turn as denied_at_start. */
  async beginTurn(): Promise<void> {
    if (this.#turnId !== undefined) {await this.endTurn('interrupted');}

    const turnId = randomUUID();

    this.#turnId = turnId;

    try {
      // turn-start.json: the turnStart's request_id should be the turn_id.
      const decision = await this.decide(METHODS.turnStart, { turn_id: turnId, triggered_by: 'user_message' }, turnId);

      if (decision?.decision === 'modify') {this.modifyUnsupported(METHODS.turnStart, 'a turn has nothing to modify');}

      requireAllow(decision, 'the turn');
    } catch (error) {
      await this.endTurn('denied_at_start');

      throw error;
    }
  }

  async endTurn(outcome: TurnOutcome): Promise<void> {
    const turnId = this.#turnId;

    if (turnId === undefined) {return;}

    await this.decide(METHODS.turnEnd, { turn_id: turnId, outcome });
    this.#turnId = undefined;
  }

  /** Close the session. Audit-only: it reports the decision failures this session recorded and never throws. */
  async end(reason: SessionEndReason = 'completed'): Promise<void> {
    if (this.#ended || this.#session === undefined) {return;}

    this.#ended = true;
    await this.endTurn(reason === 'completed' ? 'completed' : 'interrupted');
    await this.decide(METHODS.sessionEnd, { reason, summary: { decision_failures: Object.fromEntries(this.#failures) } });
  }

  /** Whether the Guardian answers system/ping. A liveness probe: it is unsigned and says nothing about enforcement. */
  async ping(): Promise<boolean> {
    const answer = await this.#post(METHODS.ping, this.#request(METHODS.ping, randomUUID(), { echo: 'ping' }));

    return answer.ok && answerOf(answer.result)?.container === 'result';
  }

  /** Record a modify this client can't apply, which it then treats as a deny (specification section 6.5). */
  modifyUnsupported(method: string, detail: string): void {
    audit('modify_unsupported', { session_id: this.#metadata.session_id, method, detail, reason_codes: ['modify_unsupported'] });
  }

  /** Record a step that got no usable decision, and stop it unless the posture lets it proceed. */
  #settle(method: string, failure: Failure, span?: Span): undefined {
    const proceed = !failure.refused && !this.#denyOnFailure;
    const closed = failure.refused ? 'guardian_refusal_fail_closed' : 'decision_failure_fail_closed';
    const fields = { session_id: this.#metadata.session_id, method, failure_class: failure.failureClass, detail: failure.detail };

    audit(proceed ? 'fail_open_bypass' : closed, fields);

    // A step refused because the session never started has no span: the handshake's span already holds that failure.
    if (span !== undefined) {recordFailure(span, failure.failureClass, proceed);}

    this.#failures.set(failure.failureClass, (this.#failures.get(failure.failureClass) ?? 0) + 1);

    if (proceed || AUDIT_ONLY.has(method)) {return undefined;}

    throw new AcsDeniedError(`ACS decision failure (${method}): ${failure.detail}`);
  }

  #request(method: string, requestId: string, payload: JsonObject): JsonObject {
    const inTurn = this.#turnId !== undefined && !OUTSIDE_TURN.has(method);
    const metadata = inTurn ? { ...this.#metadata, turn_id: this.#turnId } : this.#metadata;
    const params = { acs_version: ACS_VERSION, request_id: requestId, timestamp: new Date().toISOString(), metadata, payload };

    return jsonObjectSchema.parse({ jsonrpc: '2.0', id: randomUUID(), method, params });
  }

  async #post(method: string, request: JsonObject): Promise<Answer> {
    const timeout = this.#timeouts.per_method_ms[method] ?? this.#timeouts.default_ms;

    try {
      const http = await fetch(this.#url, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(request),
        signal: AbortSignal.timeout(timeout),
      });

      // A Guardian that sheds load has refused the step; it hasn't failed to decide.
      if (http.status === 429) {return refusal('guardian_error', 'the Guardian answered HTTP 429');}

      const parsed: unknown = JSON.parse(await http.text());
      const body = jsonObjectSchema.safeParse(parsed);

      return body.success ? { ok: true, result: body.data } : refusal('malformed_response', 'Guardian answer is not a JSON object');
    } catch (error) {
      return noAnswer(error instanceof Error ? error : new Error(String(error)));
    }
  }

  /**
   * Sign and send one request, and return its result only when the answer is bound to the request and signed with
   * this session's key. Any other answer that arrived is refused whatever the posture, so tampering with an answer
   * can never turn a deny into a fail-open allow.
   */
  async #exchange(method: string, requestId: string, payload: JsonObject): Promise<Answer> {
    const request = signed(this.#request(method, requestId, payload), 'params', this.#credentials);
    const posted = await this.#post(method, request);

    if (!posted.ok) {return posted;}

    const body = posted.result;
    const found = answerOf(body);

    if (found === undefined) {return refusal('malformed_response', 'Guardian answer is not a JSON-RPC result or error');}

    if (body.id !== request.id) {return refusal('malformed_response', 'Guardian answer is for another request');}

    if (!isSigned(body, found.container, this.#credentials)) {return refusal('signature_invalid', 'Guardian answer signature is invalid');}

    if (found.container === 'result') {return { ok: true, result: found.answer };}

    const error = guardianErrorSchema.safeParse(found.answer);
    const code = error.success ? error.data.code : 0;
    const detail = `Guardian error ${code}: ${error.success ? error.data.message : 'unreadable'}`;

    return { ok: false, detail, failureClass: 'guardian_error', refused: REFUSAL_CODES.has(code) };
  }

  /** The handshake, then sessionStart. A session that doesn't start denies every step. */
  async #open(): Promise<Session> {
    return inStepSpan({ ...this.#ids, method: METHODS.sessionStart, payload: {} }, async (span) => this.#handshake(span));
  }

  get #ids() {
    return { sessionId: this.#metadata.session_id, agentId: this.#metadata.agent_id };
  }

  async #handshake(span: Span): Promise<Session> {
    const helloId = randomUUID();

    // A handshake that fails is found in the Guardian's own records by this id.
    span.setAttribute('acs.request_id', helloId);

    const hello = await this.#exchange(HELLO, helloId, {
      acs_versions_supported: [ACS_VERSION],
      methods_implemented: Object.values(METHODS),
      transports_supported: [this.#scheme],
      max_payload_size_bytes: 1_048_576,
      provenance_producer: 'none',
      wrapped_protocols: [],
      profiles_supported: ['acs-core'],
      signature_algorithms_supported: ['HMAC-SHA256'],
    });

    if (!hello.ok) {
      recordFailure(span, 'handshake_failure', false);

      return { started: false, reason: hello.detail };
    }

    const negotiated = serverHelloSchema.safeParse(hello.result);

    if (!negotiated.success || major(negotiated.data.negotiated_version) !== major(ACS_VERSION) || negotiated.data.selected_transport !== this.#scheme) {
      recordFailure(span, 'handshake_failure', false);

      return { started: false, reason: 'the Guardian sent an invalid ServerHello' };
    }

    // Deny wins over proceed, and the negotiated timeouts replace the local one.
    this.#denyOnFailure ||= negotiated.data.on_decision_failure === 'deny';
    this.#timeouts = negotiated.data.timeout_config;

    return this.#start(new Set(negotiated.data.methods_evaluated), span);
  }

  /** A sessionStart with no usable decision follows the posture like any other step. */
  #startFailed(failure: Failure, evaluated: ReadonlySet<string>, span: Span): Session {
    const proceed = !failure.refused && !this.#denyOnFailure;

    recordFailure(span, failure.failureClass, proceed);
    audit(proceed ? 'fail_open_bypass' : 'decision_failure_fail_closed', { ...this.#metadata, method: METHODS.sessionStart, detail: failure.detail });
    this.#failures.set(failure.failureClass, (this.#failures.get(failure.failureClass) ?? 0) + 1);

    return proceed ? { started: true, evaluated } : { started: false, reason: failure.detail };
  }

  async #start(evaluated: ReadonlySet<string>, span: Span): Promise<Session> {
    if (!evaluated.has(METHODS.sessionStart)) {return { started: true, evaluated };}

    const requestId = randomUUID();

    span.setAttribute('acs.request_id', requestId);

    const answer = await this.#exchange(METHODS.sessionStart, requestId, { platform_context: { framework: 'ai-sdk' } });

    if (!answer.ok) {
      return this.#startFailed(answer, evaluated, span);
    }

    const decision = decisionSchema.safeParse(answer.result);

    if (!decision.success || decision.data.request_id !== requestId) {
      recordFailure(span, 'malformed_response', false);

      return { started: false, reason: 'sessionStart got no final decision' };
    }

    recordDecision(span, decision.data);

    if (decision.data.decision === 'allow') {return { started: true, evaluated };}

    if (decision.data.decision === 'modify') {this.modifyUnsupported(METHODS.sessionStart, 'a session start has nothing to modify');}

    return { started: false, reason: `sessionStart ${decision.data.decision}: ${decision.data.reasoning}` };
  }
}
