/** The ACS v0.1.0 wire format: canonical JSON, the per-session key, signatures and the answers a Guardian sends. */
import { createHmac, hkdfSync, timingSafeEqual } from 'node:crypto';
import { z } from 'zod';

export const jsonSchema = z.json();

export type Json = z.infer<typeof jsonSchema>;

export const jsonObjectSchema = z.record(z.string(), jsonSchema);

export type JsonObject = z.infer<typeof jsonObjectSchema>;

export type Container = 'params' | 'result' | 'error';

const signatureSchema = z.object({ algorithm: z.literal('HMAC-SHA256'), value: z.string(), key_id: z.string() });

/** A step's final decision. Unknown fields are dropped, as the specification requires. */
export const decisionSchema = z.object({
  type: z.literal('final'),
  request_id: z.string(),
  decision: z.enum(['allow', 'deny', 'modify', 'ask', 'defer']),
  reasoning: z.string().default(''),
  modifications: z
    .object({
      modified_content: z.string().optional(),
      redactions: jsonSchema.optional(),
      parameter_overrides: jsonObjectSchema.optional(),
    })
    .default({}),
  // Carried onto the acs.decision trace event when the Guardian sends them.
  reason_codes: z.array(z.string()).optional(),
  policy_references: z.array(z.object({ policy_id: z.string().optional(), policy_version: z.string().optional(), rule_id: z.string().optional() })).optional(),
  cited_provenance_ids: z.array(z.string()).optional(),
  chain_hash: z.string().optional(),
  metadata: z
    .object({ evaluator: z.string().optional(), evaluator_version: z.string().optional(), model_id: z.string().optional(), confidence: z.number().optional() })
    .optional(),
});

export type Decision = z.infer<typeof decisionSchema>;

const milliseconds = z.number().int().min(1);

export const serverHelloSchema = z.object({
  negotiated_version: z.string().regex(/^\d+\.\d+\.\d+$/u),
  methods_evaluated: z.array(z.string()),
  selected_transport: z.string(),
  timeout_config: z.object({ default_ms: milliseconds, per_method_ms: z.record(z.string(), milliseconds).default({}) }),
  on_decision_failure: z.enum(['proceed', 'deny']).default('proceed'),
});

export type ServerHello = z.infer<typeof serverHelloSchema>;

export const guardianErrorSchema = z.object({ code: z.number(), message: z.string().default('') });

const byCodeUnit = (left: string, right: string): number => {
  if (left === right) {return 0;}

  return left < right ? -1 : 1;
};

/** RFC 8785 canonical JSON. Members sort by UTF-16 code unit, which is how JavaScript compares strings. */
export function jcs(value: Json): string {
  if (Array.isArray(value)) {return `[${value.map((item) => jcs(item)).join(',')}]`;}

  if (!(value instanceof Object)) {return JSON.stringify(value);}

  const members = Object.keys(value)
    .toSorted(byCodeUnit)
    .map((key) => `${JSON.stringify(key)}:${jcs(value[key] ?? null)}`);

  return `{${members.join(',')}}`;
}

/** The per-session key: HKDF-SHA256 of the secret, no salt, the session id as info (specification section 10). */
export function sessionKey(secret: string, sessionId: string): Buffer {
  return Buffer.from(hkdfSync('sha256', secret, new Uint8Array(0), sessionId, 32));
}

/** HMAC-SHA256 over the canonical envelope without its signature. */
export function signatureOf(envelope: JsonObject, container: Container, key: Buffer): Buffer {
  const { signature: _signature, ...unsigned } = jsonObjectSchema.parse(envelope[container]);

  return createHmac('sha256', key)
    .update(jcs({ ...envelope, [container]: unsigned }))
    .digest();
}

export function signed(envelope: JsonObject, container: Container, credentials: { key: Buffer; keyId: string }): JsonObject {
  const value = signatureOf(envelope, container, credentials.key).toString('base64');
  const signature = { algorithm: 'HMAC-SHA256', value, key_id: credentials.keyId };

  return { ...envelope, [container]: { ...jsonObjectSchema.parse(envelope[container]), signature } };
}

/** Whether the answer carries this session's signature under the key id this client signs with. */
export function isSigned(envelope: JsonObject, container: Container, credentials: { key: Buffer; keyId: string }): boolean {
  const signature = signatureSchema.safeParse(jsonObjectSchema.parse(envelope[container]).signature);

  if (!signature.success || signature.data.key_id !== credentials.keyId) {return false;}

  const supplied = Buffer.from(signature.data.value, 'base64');
  const expected = signatureOf(envelope, container, credentials.key);
  // Only the canonical base64 spelling is accepted, so one signature has one form.
  const canonical = supplied.toString('base64') === signature.data.value;

  return canonical && supplied.length === expected.length && timingSafeEqual(supplied, expected);
}
