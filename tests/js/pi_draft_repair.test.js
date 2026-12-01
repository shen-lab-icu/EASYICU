'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const test = require('node:test');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const readline = require('node:readline');
const { spawn } = require('node:child_process');
const root = path.resolve(__dirname, '../..');
const source = path.join(root, 'src/easyicu/webserver/pi_copilot/node_app/src');
const imports = Promise.all(['draft-repair.mjs', 'shell-budget.mjs'].map(file => import(pathToFileURL(path.join(source, file)).href)));
const request = '只更新讨论草案，不读取患者数据，不批准研究或运行分析';
const body = (overrides = {}) => ({ schema: 'easyicu.research-draft/1', title: '草案', question: '问题',
  population: '', exposure: '目录声明，待核验', outcome: '', candidate_data: '', approach: '',
  data_requirements: [], open_questions: [], changes: [], ...overrides });
const block = data => '```easyicu-research-draft\n' + JSON.stringify(data) + '\n```';
const answer = text => ({ role: 'assistant', stopReason: 'stop', content: [{ type: 'text', text }] });

async function fixture({ piEngine = null, maxCalls = 4, response = answer(block(body())), onSend } = {}) {
  const [{ repairDraftOnce }, { ShellBudgetGuard }] = await imports;
  const guard = new ShellBudgetGuard({ tokenBudget: 100000, maxOutputTokens: 256,
    maxProviderCallsPerMessage: maxCalls, maxProviderCallsPerSession: 100, consumedTokens: () => 0 });
  guard.beginMessage(); guard.authorize({ systemPrompt: '', messages: [] });
  let tools = ['easyicu_list_source_concepts'];
  const calls = [];
  const record = { agentMode: 'research', piEngine, abortRevision: 0, budgetGuard: guard,
    session: { messages: [answer(block(body({ exposure: '旧的未核验声明' }))),
      { role: 'user', content: [{ type: 'text', text: request }] }, answer('已查到字典信息。')],
      agent: { state: { systemPrompt: '' } },
      getActiveToolNames: () => [...tools],
      setActiveToolsByName: value => { tools = [...value]; },
      sendCustomMessage: async (message, options) => {
        calls.push({ message, options, tools: [...tools] });
        guard.authorize({ systemPrompt: '', messages: record.session.messages });
        if (onSend) await onSend(record);
        if (response instanceof Error) throw response;
        record.session.messages.push(response);
      } } };
  return { repairDraftOnce, record, guard, calls, activeTools: () => tools };
}

test('missing draft retries once with no tools and cumulative budget; shared parser accepts reply', async () => {
  const f = await fixture();
  assert.equal(await f.repairDraftOnce(f.record, request, 0), 'completed');
  assert.equal(f.calls.length, 1);
  assert.deepEqual(f.calls[0].tools, []);
  assert.equal(f.calls[0].message.display, false);
  assert.equal(f.calls[0].options.triggerTurn, true);
  assert.deepEqual(f.activeTools(), ['easyicu_list_source_concepts']);
  assert.equal(f.guard.messageProviderCalls, 2);
  assert.equal(f.guard.sessionProviderCalls, 2);
  assert.equal(f.guard.messageActive, true);
});

test('valid schema, non-revision, cancelled turn, errors and exhausted budget never trigger retry', async () => {
  for (const variant of ['valid', 'other', 'blank', 'missing', 'cancelled', 'error',
    'exhausted', 'inactive', 'no_prior', 'partial_prior', 'no_user', 'negated_en', 'negated_zh']) {
    const f = await fixture({ piEngine: {}, maxCalls: variant === 'exhausted' ? 1 : 4 });
    if (variant === 'valid') f.record.session.messages.push(answer(block(body())));
    if (variant === 'cancelled') f.record.abortRevision = 1;
    if (variant === 'error') f.record.session.messages.push({ ...answer('x'), stopReason: 'aborted' });
    if (variant === 'inactive') f.guard.endMessage();
    if (variant === 'no_prior') f.record.session.messages.shift();
    if (variant === 'partial_prior') f.record.session.messages[0] = answer(block({ schema: 'easyicu.research-draft/1' }));
    if (variant === 'no_user') f.record.session.messages.splice(1, 1);
    const messages = { blank: '  ', missing: null, other: '解释字典',
      negated_en: 'Don’t update the discussion draft.', negated_zh: '不要更新讨论稿。' };
    const message = Object.hasOwn(messages, variant) ? messages[variant] : request;
    const result = await f.repairDraftOnce(f.record, message, 0);
    assert.equal(result, variant === 'exhausted' ? 'budget_unavailable' : 'not_applicable', variant);
    assert.equal(f.calls.length, 0, variant);
    assert.equal(f.guard.messageProviderCalls, 1, variant);
  }
});

test('malformed output receives only one attempt and cancellation or failure never replays tools', async () => {
  for (const variant of ['invalid', 'truncated', 'cancel', 'exception']) {
    const malformed = variant === 'truncated' ? '```easyicu-research-draft\n{"schema":\n```' : block(body({ schema: 'bad' }));
    const f = await fixture({ piEngine: {}, response: variant === 'exception' ? new Error('provider error') : answer(malformed),
      onSend: variant === 'cancel' ? record => { record.abortRevision += 1; } : null });
    const result = await f.repairDraftOnce(f.record, request, 0);
    assert.equal(result, variant === 'cancel' ? 'cancelled' : 'failed');
    assert.equal(f.calls.length, 1);
    assert.equal(await f.repairDraftOnce(f.record, request, 0), 'not_applicable');
    assert.equal(f.calls.length, 1);
    assert.deepEqual(f.activeTools(), ['easyicu_list_source_concepts']);
    assert.equal(f.guard.messageProviderCalls, 2);
  }
});

for (const engine of ['legacy', 'pi']) test(`real ${engine} sidecar repairs an omitted draft once with no active tools`, { timeout: 60000 }, async t => {
  const app = path.join(root, 'src/easyicu/webserver/pi_copilot/node_app');
  if (!fs.existsSync(path.join(app, 'node_modules/@earendil-works/pi-ai/package.json'))) return t.skip('requires the pinned Pi runtime');
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'easyicu-draft-repair-'));
  const toolName = engine === 'pi' ? 'pe_list_concepts' : 'easyicu_list_source_concepts';
  const guard = path.join(root, 'src/easyicu/pi_engine/extensions/guard_hook.ts');
  const piEngine = engine === 'pi' ? { pi_engine: { skills: [], extensions: [guard], tools: [
    { name: toolName, description: 'Read synthetic catalog metadata', parameters: { type: 'object' } },
  ] } } : {};
  const requests = [];
  let rejectedRepairAt = Infinity;
  const server = http.createServer(async (req, res) => {
    let data = ''; for await (const part of req) data += part;
    const payload = JSON.parse(data); requests.push(payload);
    const text = requests.length === 1 ? block(body({ exposure: '旧的未核验声明' }))
      : requests.length === 3 || requests.length === 6 || requests.length >= 8 || requests.length === rejectedRepairAt - 1
        ? '字典元数据已核对，但未生成草案。' : block(body({ exposure: '目录声明，待核验' }));
    const toolCall = requests.length === 2 || requests.length === rejectedRepairAt;
    const chunk = (delta, finish_reason) => JSON.stringify({ id: 'synthetic', object: 'chat.completion.chunk', created: 1,
      model: 'draft-test', choices: [{ index: 0, delta, finish_reason }] });
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const delta = toolCall ? { role: 'assistant', tool_calls: [{ index: 0, id: 'catalog-1', type: 'function',
      function: { name: toolName, arguments: JSON.stringify({ source_id: 'synthetic-source', query: 'lactate', limit: 20 }) } }] }
      : { role: 'assistant', content: text };
    res.write('data: ' + chunk(delta, null) + '\n\n');
    res.write('data: ' + chunk({}, toolCall ? 'tool_calls' : 'stop') + '\n\n');
    res.end('data: [DONE]\n\n');
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const env = { PATH: process.env.PATH, TMPDIR: temp, EASYICU_PI_API_KEY: 'synthetic',
    EASYICU_PI_BASE_URL: `http://127.0.0.1:${server.address().port}/v1`, EASYICU_PI_MODEL: 'draft-test',
    EASYICU_PI_PROVIDER: 'local', EASYICU_PI_API: 'openai-completions', EASYICU_PI_SESSION_DIR: path.join(temp, 'sessions'),
    EASYICU_PI_CWD: temp, EASYICU_PI_MAX_TOKENS: '1024', EASYICU_PI_MAX_PROVIDER_CALLS_PER_MESSAGE: '4' };
  const child = spawn(process.execPath, [path.join(app, 'src/main.mjs')], { cwd: app, env, stdio: ['pipe', 'pipe', 'pipe'] });
  const pending = new Map(); let sequence = 0; let stderr = ''; const toolCalls = [];
  child.stderr.on('data', part => { stderr += part; });
  child.once('exit', code => { for (const item of pending.values()) item.reject(new Error(`sidecar exited ${code}: ${stderr}`)); });
  readline.createInterface({ input: child.stdout }).on('line', line => {
    const row = JSON.parse(line);
    if (row.kind === 'event') return;
    if (row.kind === 'tool_request') {
      toolCalls.push(row.params.name);
      child.stdin.write(JSON.stringify({ protocol_version: 'easyicu.pi-copilot/1', kind: 'tool_response', request_id: row.request_id,
        ok: true, result: { status: 'ok', code: 'workflow_inspected', summary: 'synthetic', details: { workflow: { missing_setup_fields: [] } } } }) + '\n');
    } else if (pending.has(row.request_id)) {
      const item = pending.get(row.request_id); pending.delete(row.request_id);
      row.ok ? item.resolve(row.result) : item.reject(new Error(row.error.message));
    }
  });
  function rpc(method, params) {
    if (engine === 'pi' && (method === 'session.prompt' || method === 'session.regenerate')) {
      params = { ...params, run_id: 'synthetic-draft', run_workspace: temp,
        guard_log_path: path.join(temp, 'guard.jsonl'), guard_data_root: '' };
    }
    const request_id = `request-${++sequence}`;
    return new Promise((resolve, reject) => { pending.set(request_id, { resolve, reject });
      child.stdin.write(JSON.stringify({ protocol_version: 'easyicu.pi-copilot/1', kind: 'request', request_id, method, params }) + '\n'); });
  }
  try {
    await rpc('session.create', { session_id: 'draft-test', agent_mode: 'research', language: 'zh', ...piEngine });
    await rpc('session.prompt', { session_id: 'draft-test', message: '请形成一份研究讨论稿。' });
    const result = await rpc('session.prompt', { session_id: 'draft-test', message: request });
    assert.equal(requests.length, 4);
    assert.equal((requests[3].tools || []).length, 0);
    assert.equal(result.shell_usage.message_provider_calls, 3);
    assert.equal(result.shell_usage.provider_calls, 4);
    assert.equal(result.transcript.filter(item => item.role === 'user').length, 2);
    assert.ok(result.transcript.some(item => JSON.stringify(item.content).includes('目录声明，待核验')));
    assert.equal(toolCalls.filter(name => name === toolName).length, 1);
    assert.ok(toolCalls.every(name => ['easyicu_inspect_workflow', toolName].includes(name)));

    if (engine === 'pi') {
      const complete = await rpc('session.prompt', { session_id: 'draft-test', message: request });
      assert.equal(requests.length, 5);
      assert.equal(complete.shell_usage.message_provider_calls, 1);
      assert.ok(requests[4].tools.some(tool => tool.function.name === toolName));
      assert.ok(complete.transcript.at(-1).content[0].text.includes('目录声明，待核验'));

      const target = result.transcript.filter(item => item.role === 'user').at(-1);
      const regenerated = await rpc('session.regenerate', {
        session_id: 'draft-test', user_entry_id: target.entry_id, message: request,
      });
      assert.equal(requests.length, 7);
      assert.equal((requests[6].tools || []).length, 0);
      assert.equal(regenerated.shell_usage.message_provider_calls, 2);
      assert.equal(regenerated.replaced_turn_index, 1);
      assert.equal(regenerated.transcript.filter(item => item.role === 'user').length, 2);
      assert.ok(regenerated.transcript.at(-1).content[0].text.includes('目录声明，待核验'));

      const typed = await rpc('session.prompt', {
        session_id: 'draft-test', message: request, intent: 'confirm_formal_plan_generation',
      });
      assert.equal(requests.length, 8);
      assert.equal(typed.shell_usage.message_provider_calls, 1);

      const stillMissing = await rpc('session.prompt', { session_id: 'draft-test', message: request });
      assert.equal(requests.length, 10);
      assert.equal(stillMissing.shell_usage.message_provider_calls, 2);
      assert.equal((requests[9].tools || []).length, 0);
      assert.equal(stillMissing.transcript.at(-1).content[0].text, '字典元数据已核对，但未生成草案。');
    }

    const callsBefore = requests.length;
    const catalogCallsBefore = toolCalls.filter(name => name === toolName).length;
    rejectedRepairAt = callsBefore + 2;
    const rejected = await rpc('session.prompt', { session_id: 'draft-test', message: request });
    assert.equal(requests.length - callsBefore - 1, 1, 'tool use must not trigger a second repair request');
    assert.deepEqual(requests.at(-1).tools || [], []);
    assert.equal(rejected.shell_usage.message_provider_calls, 2);
    assert.equal(toolCalls.filter(name => name === toolName).length, catalogCallsBefore);
    assert.equal(rejected.transcript.at(-1).stop_reason, 'error');
    assert.deepEqual(rejected.transcript.at(-1).content, []);

    const next = await rpc('session.prompt', { session_id: 'draft-test', message: '请解释字典。' });
    assert.equal(next.shell_usage.message_provider_calls, 1);
    assert.ok(requests.at(-1).tools.some(tool => tool.function.name === toolName));
  } finally {
    if (child.exitCode === null) { const exited = new Promise(resolve => child.once('exit', resolve)); child.stdin.end(); await exited; }
    await new Promise(resolve => server.close(resolve));
    fs.rmSync(temp, { recursive: true, force: true });
  }
});
