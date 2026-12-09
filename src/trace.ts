/** OpenTelemetry spans for ACS steps, named and attributed as the specification's trace/otel-mapping.json requires. */
import { SpanStatusCode, trace } from '@opentelemetry/api';
import type { Attributes, Span } from '@opentelemetry/api';
import { z } from 'zod';
import type { Decision, JsonObject } from './wire';

// A no-op until the application registers an OpenTelemetry SDK.
const tracer = trace.getTracer('ai-sdk-acs');

const SPAN_NAMES = new Map([
  ['steps/sessionStart', 'acs.session'],
  ['steps/turnStart', 'acs.turn'],
  ['steps/userMessage', 'acs.message.user'],
  ['steps/toolCallRequest', 'gen_ai.tool.call'],
  ['steps/toolCallResult', 'gen_ai.tool.result'],
  ['steps/agentResponse', 'acs.message.agent'],
  ['steps/turnEnd', 'acs.turn.end'],
  ['steps/sessionEnd', 'acs.session.end'],
]);

const text = z.string().optional();

// The payload fields the mapping turns into span attributes. Content itself is never put on a span.
const attributedSchema = z.object({
  tool: z.object({ name: z.string() }).optional(),
  exit_status: text,
  request_id_ref: text,
  turn_id: text,
  triggered_by: text,
  outcome: text,
  reason: text,
  content: z.array(z.object({ type: z.string() })).optional(),
});

/** Only the attributes that have a value: the mapping says to omit one whose source field is absent. */
function present(attributes: Attributes): Attributes {
  return Object.fromEntries(Object.entries(attributes).filter(([, value]) => value !== undefined));
}

export interface Step {
  method: string;
  sessionId: string;
  agentId: string;
  requestId?: string;
  payload: JsonObject;
}

/** Run one ACS step inside its span, so the Guardian round trip is timed and nests under the caller's active span. */
export async function inStepSpan<RESULT>(step: Step, run: (span: Span) => Promise<RESULT>): Promise<RESULT> {
  const fields = attributedSchema.parse(step.payload);

  const attributes = present({
    'acs.session.id': step.sessionId,
    'acs.agent.id': step.agentId,
    'acs.request_id': step.requestId,
    'gen_ai.tool.name': fields.tool?.name,
    'acs.exit_status': fields.exit_status,
    'acs.request_id_ref': fields.request_id_ref,
    'acs.turn.id': fields.turn_id,
    'acs.turn.triggered_by': fields.triggered_by,
    'acs.turn.outcome': fields.outcome,
    'acs.session.reason': fields.reason,
    'acs.content.types': fields.content?.map((part) => part.type),
  });

  return tracer.startActiveSpan(SPAN_NAMES.get(step.method) ?? step.method, { attributes }, async (span) => {
    try {
      return await run(span);
    } finally {
      span.end();
    }
  });
}

/** An empty source array counts as absent, as the mapping says. */
const nonEmpty = (values: Array<string> = []) => (values.length === 0 ? undefined : values);

/** Three parallel arrays, one entry per policy reference, with an empty string where a reference lacks the field. */
function policyAttributes(decision: Decision): Attributes {
  const policies = decision.policy_references ?? [];

  if (policies.length === 0) {
    return {};
  }

  return {
    'acs.policy.ids': policies.map((policy) => policy.policy_id ?? ''),
    'acs.policy.versions': policies.map((policy) => policy.policy_version ?? ''),
    'acs.policy.rule_ids': policies.map((policy) => policy.rule_id ?? ''),
  };
}

/** The Guardian's verdict, as the acs.decision event on the step's span, with every mapped field the answer carried. */
export function recordDecision(span: Span, decision: Decision): void {
  const evaluation = decision.metadata ?? {};

  span.addEvent(
    'acs.decision',
    present({
      'acs.decision': decision.decision,
      'acs.reasoning': decision.reasoning === '' ? undefined : decision.reasoning,
      'acs.evaluator': evaluation.evaluator,
      'acs.evaluator_version': evaluation.evaluator_version,
      'acs.model_id': evaluation.model_id,
      'acs.confidence': evaluation.confidence,
      'acs.reason_codes': nonEmpty(decision.reason_codes),
      'acs.cited_provenance_ids': nonEmpty(decision.cited_provenance_ids),
      'acs.chain_hash': decision.chain_hash,
      ...policyAttributes(decision),
    }),
  );
}

/** A step that got no usable decision, as the acs.decision.failure event on its span. */
export function recordFailure(span: Span, failureClass: string, proceeded: boolean): void {
  // No acs.failure.detail: the mapping forbids copying text that came from the Guardian.
  span.addEvent('acs.decision.failure', {
    'acs.failure.class': failureClass,
    'acs.failure.posture': proceeded ? 'fail_open' : 'fail_closed',
    'acs.failure.reported_by': 'observed_agent',
  });
  span.setStatus({ code: SpanStatusCode.ERROR, message: failureClass });
}
