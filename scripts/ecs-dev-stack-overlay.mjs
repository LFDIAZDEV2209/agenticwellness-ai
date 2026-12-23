#!/usr/bin/env node
// Re-points an ECS task definition at the DEV stack and fails closed if anything of the review (live) stack survives.
//
//   node ecs-dev-stack-overlay.mjs --service api < task-definition.json > dev-task-definition.json
//
// Runs as the last step before `aws ecs register-task-definition`, after every step that injects values copied from the live
// environment (CORS lists, secret ARNs, task roles, voice flags...). Exits 3 and prints WHAT survived (never values of secrets).
//
// Input : task definition JSON on stdin (fields describe-task-definition returns are fine, they are dropped).
// Env   : DEV_SECRET_MAP = JSON [[name, arn], ...] of the agenticwellness-dev/* secrets, from
//         `aws secretsmanager list-secrets --filters Key=name,Values=agenticwellness-dev/ --query 'SecretList[].[Name,ARN]'`.
// Synced copies: agenticwellness-back, agenticwellness-ai, food-ai-service (keep them identical).

import fs from 'node:fs';

export const DEV = {
  prefix: 'agenticwellness-dev',
  account: '933629770820',
  albDns: 'internal-agenticwellness-dev-alb-internal-1726276654.us-east-2.elb.amazonaws.com',
  domain: 'erp-dev.agenticwellness.ai',
  bucket: 'agenticwellness-dev-storage',
  // Duplicate of the Vita voice agent whose custom LLM points at erp-dev (ElevenLabs workspace agent "Vita - Runtime integral (dev stack)").
  // The version id is pinned like in the live stack: bump it here when the dev agent is republished.
  voiceAgentId: 'agent_9301macqxexyfktaeax6t03sanjx',
  voiceVersionId: 'agtvrsn_0501macqy5w8et88jajhx4jt6t6y',
};
const LIVE_INTERNAL_ALB = 'internal-cooppadresd-alb-internal-1395345436.us-east-2.elb.amazonaws.com';
const LIVE_PUBLIC_ALB = 'cooppadresd-alb-269201785.us-east-2.elb.amazonaws.com';
const LIVE_DOMAIN = 'erp.agenticwellness.ai';
const LIVE_BUCKET = 'cooppadresd-storage-prod';

// Outbound effects stay OFF in dev: the cloned database holds real contacts and device tokens.
const FORCE_ENV = {
  Fcm__Enabled: 'false', Sms__IsEnabled: 'false', Voice__IsEnabled: 'false', Twilio__IsEnabled: 'false',
  WhatsApp__Reminders__Enabled: 'false', WHATSAPP_ENABLED: '0', Medications__RemindersEnabled: 'false', Medications__DemoRemindersOnly: 'false',
  Email__Provider: 'Log', VITA_TRANSCRIPT_SYNC_ENABLED: 'false',
};
// In-app Vita voice (ElevenLabs -> erp-dev API proxy -> dev ai) is allowed in dev, but only against the DEV agent: the live agent id/version
// are replaced here and guard() rejects them. Twilio voice calls (Voice__IsEnabled) stay forced off above.
// Dev-only tuning of the ai service. Monthly voice-minutes limit (seconds) and the cheaper text-chat model + style addendum are tried here first; live leaves them unset (= off).
const AI_DEV_ENV = { VITA_VOICE_MONTHLY_LIMIT_SECONDS: '300', VITA_TEXT_MODEL: 'claude-haiku-5-5', VITA_TEXT_STYLE_ADDENDUM: 'true' };
const VOICE_ENV = { VITA_ELEVENLABS_AGENT_ID: DEV.voiceAgentId, VITA_ELEVENLABS_VERSION_ID: DEV.voiceVersionId };
// Auth refuses to boot (Auth:LegacyPatientIdentityEnabled=false) unless recovery by link is configured: Smtp + a non-empty host.
// A localhost host is a sink: the service boots, no mail can leave.
const AUTH_FORCE_ENV = { Email__Provider: 'Smtp', Email__SmtpHost: 'localhost' };
const DROP_ENV = /^(PaidActivationDemo__|Email__(Transport|ActivationTransport|PasswordResetTransport|PasswordResetSesRegion)$|Medications__DemoReminderUserIds$)/;
const DROP_SECRET_FAMILY = /^auth-paid-welcome/;
const DEV_CORS = [`https://${DEV.domain}`, 'capacitor://localhost', 'ionic://localhost', 'http://localhost', 'https://localhost'].join(',');

const swap = (v) => String(v).split(LIVE_INTERNAL_ALB).join(DEV.albDns).split(LIVE_PUBLIC_ALB).join(DEV.albDns)
  .split(`https://${LIVE_DOMAIN}`).join(`https://${DEV.domain}`).split(LIVE_BUCKET).join(DEV.bucket);

export function secretFamily(valueFrom) {
  const name = valueFrom.split(':secret:')[1]?.split(':')[0] ?? valueFrom.split(':')[0];
  return name.replace(/^(cooppadresd|agenticwellness-dev)\//, '').replace(/-[A-Za-z0-9]{6}$/, '');
}

export function overlay(td, service, secretMap) {
  const out = structuredClone(td);
  for (const k of ['status', 'compatibilities', 'taskDefinitionArn', 'revision', 'registeredAt', 'registeredBy', 'requiresAttributes']) delete out[k];
  out.family = `${DEV.prefix}-${service}`;
  out.executionRoleArn = `arn:aws:iam::${DEV.account}:role/${DEV.prefix}-ecsTaskExecutionRole`;
  if (out.taskRoleArn) out.taskRoleArn = `arn:aws:iam::${DEV.account}:role/${DEV.prefix}-ecsTaskRole`;
  const c = out.containerDefinitions[0];
  const force = service === 'auth' ? { ...FORCE_ENV, ...AUTH_FORCE_ENV, ...VOICE_ENV } : { ...FORCE_ENV, ...VOICE_ENV };
  let env = (c.environment ?? []).filter((e) => !DROP_ENV.test(e.name)).map((e) => ({ name: e.name, value: swap(e.value) }));
  env = env.map((e) => (e.name === 'Cors__Origins' ? { name: e.name, value: DEV_CORS } : e))
    .map((e) => (e.name in force ? { name: e.name, value: force[e.name] } : e));
  // Settings the service must have even if the cloned definition lacks them (auth cannot boot without recovery delivery).
  if (service === 'auth') for (const [k, v] of Object.entries(AUTH_FORCE_ENV)) if (!env.some((e) => e.name === k)) env.push({ name: k, value: v });
  if (service === 'ai') for (const [k, v] of Object.entries(AI_DEV_ENV)) env = env.some((e) => e.name === k) ? env.map((e) => (e.name === k ? { name: k, value: v } : e)) : [...env, { name: k, value: v }];
  c.environment = env;
  const map = new Map(secretMap);
  c.secrets = (c.secrets ?? []).filter((s) => !DROP_SECRET_FAMILY.test(secretFamily(s.valueFrom))).map((s) => {
    const family = secretFamily(s.valueFrom);
    const arn = map.get(`${DEV.prefix}/${family}`);
    if (!arn) throw new Error(`no dev secret agenticwellness-dev/${family} (needed by ${s.name})`);
    const key = s.valueFrom.split(':secret:')[1]?.split(':').slice(1).join(':');
    return { name: s.name, valueFrom: key ? `${arn}:${key}` : arn };
  });
  c.logConfiguration.options['awslogs-group'] = `/ecs/${DEV.prefix}-${service}`;
  return out;
}

export function guard(td) {
  const text = JSON.stringify(td);
  const markers = [LIVE_INTERNAL_ALB, LIVE_PUBLIC_ALB, `https://${LIVE_DOMAIN}`, LIVE_BUCKET, 'secret:cooppadresd/', 'role/cooppadresd-', '/ecs/cooppadresd',
    'cooppadresd-postgres', 'agent_5501m7dgvbpff26b1nk5s73qx4kf', 'agtvrsn_8101m9vey64tfsvt0f33smynnbsq'];
  const problems = markers.filter((m) => text.includes(m)).map((m) => `still references ${m}`);
  const env = Object.fromEntries((td.containerDefinitions[0].environment ?? []).map((e) => [e.name, e.value]));
  for (const [k, v] of Object.entries(FORCE_ENV)) {
    const want = td.family === `${DEV.prefix}-auth` && k in AUTH_FORCE_ENV ? AUTH_FORCE_ENV[k] : v;
    if (k in env && env[k] !== want) problems.push(`${k} must be ${want}`);
  }
  for (const [k, v] of Object.entries(VOICE_ENV)) if (k in env && env[k] !== v) problems.push(`${k} must be the dev voice agent`);
  // The live Twilio token must never travel as a plain env literal into dev (it is a secret reference there, with a placeholder value).
  if ('Voice__AuthToken' in env) problems.push('Voice__AuthToken must be a secret reference, not an env literal');
  if (!td.family.startsWith(`${DEV.prefix}-`)) problems.push(`family ${td.family} is not a dev family`);
  return problems;
}

if (import.meta.url === `file:///${process.argv[1]?.replace(/\\/g, '/')}` || process.argv[1]?.endsWith('ecs-dev-stack-overlay.mjs')) {
  const svc = process.argv[process.argv.indexOf('--service') + 1];
  if (!svc || svc.startsWith('--')) { console.error('usage: --service <api|auth|community|ai|foodai|frontend>'); process.exit(2); }
  const td = JSON.parse(fs.readFileSync(0, 'utf8'));
  const result = overlay(td, svc, JSON.parse(process.env.DEV_SECRET_MAP ?? '[]'));
  const problems = guard(result);
  if (problems.length) { console.error(`DEV OVERLAY GUARD FAILED (${svc}): ${problems.join('; ')}`); process.exit(3); }
  process.stdout.write(JSON.stringify(result));
}
