import test from 'node:test';
import assert from 'node:assert/strict';
import { overlay, guard, secretFamily, DEV } from './ecs-dev-stack-overlay.mjs';

const SECRETS = [
  ['agenticwellness-dev/postgres-connection', 'arn:aws:secretsmanager:us-east-2:1:secret:agenticwellness-dev/postgres-connection-AAAAAA'],
  ['agenticwellness-dev/ai-vita-runtime', 'arn:aws:secretsmanager:us-east-2:1:secret:agenticwellness-dev/ai-vita-runtime-BBBBBB'],
  ['agenticwellness-dev/whatsapp', 'arn:aws:secretsmanager:us-east-2:1:secret:agenticwellness-dev/whatsapp-CCCCCC'],
  ['agenticwellness-dev/smtp-password', 'arn:aws:secretsmanager:us-east-2:1:secret:agenticwellness-dev/smtp-password-DDDDDD'],
];
const live = (svc) => ({
  family: `agenticwellness-${svc}`, taskDefinitionArn: 'x', revision: 3, status: 'ACTIVE',
  executionRoleArn: 'arn:aws:iam::933629770820:role/cooppadresd-ecsTaskExecutionRole',
  taskRoleArn: 'arn:aws:iam::933629770820:role/cooppadresd-auth-password-reset-ses',
  containerDefinitions: [{
    name: svc, image: 'x/cooppadresd-api:abc',
    environment: [
      { name: 'Cors__Origins', value: 'http://cooppadresd-alb-269201785.us-east-2.elb.amazonaws.com,https://erp.agenticwellness.ai' },
      { name: 'AuthService__BaseUrl', value: 'http://internal-cooppadresd-alb-internal-1395345436.us-east-2.elb.amazonaws.com' },
      { name: 'Storage__S3__Bucket', value: 'cooppadresd-storage-prod' },
      { name: 'Vita__VoiceProxyEnabled', value: 'true' }, { name: 'Fcm__Enabled', value: 'true' }, { name: 'WHATSAPP_ENABLED', value: '1' },
      { name: 'Medications__DemoRemindersOnly', value: 'true' }, { name: 'Email__Provider', value: 'Smtp' },
      { name: 'Email__PasswordResetTransport', value: 'Ses' }, { name: 'PaidActivationDemo__Enabled', value: 'true' },
      { name: 'VITA_ELEVENLABS_AGENT_ID', value: 'agent_5501m7dgvbpff26b1nk5s73qx4kf' }, { name: 'VITA_ELEVENLABS_VERSION_ID', value: 'agtvrsn_8101m9vey64tfsvt0f33smynnbsq' }, { name: 'VITA_VOICE_ENABLED', value: 'true' },
    ],
    secrets: [
      { name: 'ConnectionStrings__DefaultConnection', valueFrom: 'arn:aws:secretsmanager:us-east-2:933629770820:secret:cooppadresd/postgres-connection-CbXGY6' },
      { name: 'Vita__VoiceServiceKey', valueFrom: 'arn:aws:secretsmanager:us-east-2:933629770820:secret:cooppadresd/ai-vita-runtime-wO0tKF:voice_service_key::' },
      { name: 'WHATSAPP_ACCESS_TOKEN', valueFrom: 'arn:aws:secretsmanager:us-east-2:933629770820:secret:cooppadresd/whatsapp-1Y5Tbc:WHATSAPP_ACCESS_TOKEN::' },
      { name: 'PaidActivationDemo__ProductionKeyXml', valueFrom: 'arn:aws:secretsmanager:us-east-2:933629770820:secret:cooppadresd/auth-paid-welcome-live-test-20261201-crsckX:keyXml::' },
    ],
    logConfiguration: { logDriver: 'awslogs', options: { 'awslogs-group': '/ecs/cooppadresd-auth-ordinary' } },
  }],
});
const envOf = (td) => Object.fromEntries(td.containerDefinitions[0].environment.map((e) => [e.name, e.value]));

test('secretFamily strips prefix and the 6-char suffix, including hyphenated names', () => {
  assert.equal(secretFamily('arn:aws:secretsmanager:r:1:secret:cooppadresd/ai-vita-runtime-wO0tKF:voice_service_key::'), 'ai-vita-runtime');
  assert.equal(secretFamily('arn:aws:secretsmanager:r:1:secret:cooppadresd/postgres-connection-CbXGY6'), 'postgres-connection');
  assert.equal(secretFamily('arn:aws:secretsmanager:r:1:secret:cooppadresd/smtp-password-XjggyI'), 'smtp-password');
});

test('overlay re-points everything and the guard passes', () => {
  const out = overlay(live('api'), 'api', SECRETS);
  assert.deepEqual(guard(out), []);
  const env = envOf(out);
  assert.equal(out.family, 'agenticwellness-dev-api');
  assert.equal(env.AuthService__BaseUrl, `http://${DEV.albDns}`);
  assert.equal(env.Storage__S3__Bucket, DEV.bucket);
  assert.equal(env.Cors__Origins.includes('cooppadresd'), false);
  assert.match(out.taskRoleArn, /agenticwellness-dev-ecsTaskRole$/);
  assert.match(out.executionRoleArn, /agenticwellness-dev-ecsTaskExecutionRole$/);
  assert.equal(out.containerDefinitions[0].logConfiguration.options['awslogs-group'], '/ecs/agenticwellness-dev-api');
});

test('side effects are forced off; in-app voice stays on but only against the dev agent', () => {
  const env = envOf(overlay(live('api'), 'api', SECRETS));
  for (const [k, v] of Object.entries({ Fcm__Enabled: 'false', WHATSAPP_ENABLED: '0', Medications__DemoRemindersOnly: 'false', Email__Provider: 'Log', Vita__VoiceProxyEnabled: 'true', VITA_VOICE_ENABLED: 'true', VITA_ELEVENLABS_AGENT_ID: DEV.voiceAgentId, VITA_ELEVENLABS_VERSION_ID: DEV.voiceVersionId })) assert.equal(env[k], v, k);
  assert.deepEqual(guard(overlay(live('api'), 'api', SECRETS)), []);
  assert.equal('Email__PasswordResetTransport' in env, false);
  assert.equal('PaidActivationDemo__Enabled' in env, false);
});

test('auth boots with a sink SMTP host instead of SES', () => {
  const env = envOf(overlay(live('auth'), 'auth', SECRETS));
  assert.equal(env.Email__Provider, 'Smtp');
  assert.equal(env.Email__SmtpHost, 'localhost');
});

test('secrets map to dev ARNs, keep their json key, and prod-only secrets are dropped', () => {
  const s = overlay(live('api'), 'api', SECRETS).containerDefinitions[0].secrets;
  assert.deepEqual(s.map((x) => x.name), ['ConnectionStrings__DefaultConnection', 'Vita__VoiceServiceKey', 'WHATSAPP_ACCESS_TOKEN']);
  assert.equal(s[1].valueFrom, 'arn:aws:secretsmanager:us-east-2:1:secret:agenticwellness-dev/ai-vita-runtime-BBBBBB:voice_service_key::');
});

test('a secret with no dev counterpart fails closed', () => {
  assert.throws(() => overlay(live('api'), 'api', SECRETS.slice(1)), /no dev secret agenticwellness-dev\/postgres-connection/);
});

test('the guard rejects a definition that still touches the live stack', () => {
  const out = overlay(live('api'), 'api', SECRETS);
  out.containerDefinitions[0].environment.push({ name: 'X', value: 'http://internal-cooppadresd-alb-internal-1395345436.us-east-2.elb.amazonaws.com' });
  assert.match(guard(out).join(), /internal-cooppadresd-alb-internal/);
  const out2 = overlay(live('api'), 'api', SECRETS);
  out2.containerDefinitions[0].environment.find((e) => e.name === 'Fcm__Enabled').value = 'true';
  assert.match(guard(out2).join(), /Fcm__Enabled must be false/);
});

test('the guard rejects a Twilio token left as a plain env literal', () => {
  const td = overlay(live('api'), 'api', SECRETS);
  td.containerDefinitions[0].environment.push({ name: 'Voice__AuthToken', value: 'x' });
  assert.ok(guard(td).some((p) => p.includes('Voice__AuthToken')));
});

test('only the ai service gets the dev voice-minutes limit', () => {
  const ai = envOf(overlay(live('ai'), 'ai', SECRETS));
  assert.equal(ai.VITA_VOICE_MONTHLY_LIMIT_SECONDS, '300');
  assert.equal(envOf(overlay(live('ai'), 'ai', SECRETS)).VITA_VOICE_MONTHLY_LIMIT_SECONDS, '300');
  assert.equal(envOf(overlay(live('api'), 'api', SECRETS)).VITA_VOICE_MONTHLY_LIMIT_SECONDS, undefined);
  assert.equal(ai.VITA_TEXT_MODEL, 'claude-haiku-5-5');
  assert.equal(ai.VITA_TEXT_STYLE_ADDENDUM, 'true');
  assert.equal(envOf(overlay(live('api'), 'api', SECRETS)).VITA_TEXT_MODEL, undefined);
  const preset = live('ai'); preset.containerDefinitions[0].environment.push({ name: 'VITA_VOICE_MONTHLY_LIMIT_SECONDS', value: '9999' });
  assert.equal(envOf(overlay(preset, 'ai', SECRETS)).VITA_VOICE_MONTHLY_LIMIT_SECONDS, '300');
});
