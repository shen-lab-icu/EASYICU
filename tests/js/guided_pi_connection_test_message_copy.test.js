/* A failed test message before saving names its cause in the interface language. */
'use strict';
const assert = require('node:assert/strict');
const { test } = require('node:test');
const path = require('node:path');
const root = process.argv[2] || path.resolve(__dirname, '../..');
global.window = global;
global.EU_HTML = { esc: value => String(value ?? '') };
for (const file of ['screens-guided-pi-modules.js', 'screens-guided-pi-error-text.js']) {
  require(path.join(root, 'src/easyicu/webserver/static/js', file));
}
const modules = global.EasyICU.guidedPi;
const backendMessage = 'The selected model did not accept a bounded verification request.';
const failed = status => ({
  code: 'pi_provider_inference_verification_failed',
  message: backendMessage,
  details: status === undefined ? {} : { status_code: status },
});

for (const language of ['zh', 'en']) {
  const tr = (en, zh) => language === 'zh' ? zh : en;
  const { errorText } = modules.require('errorText').create({ tr });

  for (const status of [500, 502, 503, 429]) {
    test(`${language}: status ${status} reads as a temporary outage`, () => {
      assert.equal(errorText(failed(status)), tr(
        `The model service is temporarily unavailable (status ${status}). Try again in a moment.`,
        `模型服务暂时不可用（状态码 ${status}），请稍后重试。`));
    });
  }

  test(`${language}: a rejected test message points at the model`, () => {
    assert.equal(errorText(failed(400)), tr(
      'The selected model did not answer a test message (status 400). Check the model name or choose another model.',
      '所选模型没有回应测试消息（状态码 400），请检查模型名或换一个模型。'));
  });

  test(`${language}: an unknown status keeps the sentence whole`, () => {
    assert.equal(errorText(failed(undefined)), tr(
      'The selected model did not answer a test message. Check the model name or choose another model.',
      '所选模型没有回应测试消息，请检查模型名或换一个模型。'));
  });

  test(`${language}: no verification code falls back to the backend sentence`, () => {
    for (const code of ['pi_provider_inference_verification_failed', 'pi_provider_inference_response_invalid',
      'pi_provider_response_too_large']) {
      const text = errorText({ code, message: backendMessage, details: { status_code: 503 } });
      assert.notEqual(text, backendMessage, code);
      if (language === 'zh') assert.match(text, /[一-鿿]/, code);
    }
  });

  // UX M5 (2026-11-19): the same code is an expired sign-in mid-study.
  test(`${language}: a missing or expired ChatGPT sign-in says to sign in again`, () => {
    assert.equal(errorText({ code: 'codex_auth_login_required' }), tr(
      'Your ChatGPT sign-in is missing or has expired. Sign in again to continue; completed records are kept.',
      'ChatGPT 账户未登录或登录已过期。请重新登录后继续；已完成的记录会保留。'));
  });

  // X07 (2026-11-30): web-mode missing/broken Codex shows actionable copy, never raw code.
  test(`${language}: missing or broken Codex maps to actionable copy in UI language`, () => {
    const { jobErrorText } = modules.require('errorText').create({ tr });
    for (const [code, pattern] of [
      ['codex_auth_executable_missing', tr(/npm i -g @openai\/codex.*path in Settings if available.*API key.*DeepSeek preselected/, /npm i -g @openai\/codex.*设置.*Codex 路径.*若有此选项.*API key.*默认选择 DeepSeek/)],
      ['codex_auth_executable_override_invalid', tr(/EASYICU_CODEX_EXECUTABLE.*restart EasyICU/, /EASYICU_CODEX_EXECUTABLE.*重启 EasyICU/)],
      ['codex_auth_app_server_start_failed', tr(/Reinstall.*API key/, /重新安装.*API key/)],
    ]) {
      for (const text of [errorText({ code }), jobErrorText(code)]) {
        assert.match(text, pattern, code);
        assert.doesNotMatch(text, new RegExp(code), code);
        if (code === 'codex_auth_executable_missing') assert.doesNotMatch(text, /reinstall|gitHub|重新安装|自带/i);
        if (language === 'en') assert.doesNotMatch(text, /[\u3400-\u9fff]/, code);
      }
    }
    assert.equal(errorText(null), '');
  });
}
