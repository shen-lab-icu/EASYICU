/* Owner: Guided Copilot view of engine=pi research runs.
   When a project's engine is `pi`, the conversation's run area shows the
   latest engine run (status, elapsed time, the tools it called with their
   guard status, Cancel through the existing jobs API) and its deliverables
   (manuscript, results document, figures, advisory validator findings).
   With engine `legacy` it renders nothing, so the legacy view is unchanged.
   It reads only the engine-run endpoints (aggregates); files under tables/
   and code/ are never listed, linked or fetched. */
(function () {
  'use strict';
  const modules = window.EasyICU.guidedPi;
  const tr = (en, zh) => window.EU_LANG === 'zh' ? zh : en;
  const esc = value => window.EU_HTML.esc(value == null ? '' : value);
  const rows = value => Array.isArray(value) ? value : [];
  const BASE = '/api/copilot/pi';
  const PROJECT_KEY = 'easyicu.piEngine.project';
  const TOOL_GROUPS = ['data', 'concepts', 'methods', 'results', 'validators', 'numeric_audit', 'literature', 'export', 'sandbox'];
  const CONFIG_KEYS = ['engine', 'disabled_tool_groups', 'disabled_tools', 'disabled_skills', 'raw_tables_mode', 'min_cell', 'round_to'];
  const READABLE_ROOTS = new Set(['results', 'figures', 'manuscript', 'receipts']);
  const STATUS = {
    running: ['Running', '运行中'], paused: ['Review required', '需要审阅'], done: ['Complete', '已完成'],
    failed: ['Did not complete', '未完成'], cancelled: ['Cancelled', '已取消'],
    refused: ['Refused', '已拒绝'],
  };
  const DATABASE_STATUS = {
    queued: ['Queued', '排队中'], running: STATUS.running, done: STATUS.done, failed: STATUS.failed,
  };
  const GUARD = { passed: ['passed', '通过'], redacted: ['redacted', '已脱敏'], blocked: ['blocked', '已拦截'] };
  const POLL_MS = 3000;
  const REFRESH_MS = 5000;

  // Only the four deliverable roots, never tables/ or code/, and no dot segments.
  function readable(relpath) {
    const parts = String(relpath || '').split('/');
    return parts.length > 1 && READABLE_ROOTS.has(parts[0]) && !String(relpath).includes('\\')
      && parts.every(part => part && part !== '.' && part !== '..');
  }
  const fileUrl = (runId, relpath) => `${BASE}/engine-runs/${encodeURIComponent(runId)}/files/`
    + String(relpath).split('/').map(encodeURIComponent).join('/');
  const query = projectId => projectId ? `?project_id=${encodeURIComponent(projectId)}` : '';

  async function request(path, options) {
    const response = await window.fetch(path, { credentials: 'same-origin', cache: 'no-store',
      headers: { Accept: 'application/json', ...(options && options.body ? { 'Content-Type': 'application/json' } : {}) }, ...options });
    if (!response.ok) throw new Error(`${path} -> HTTP ${response.status}`);
    return response;
  }
  const getJSON = path => request(path).then(response => response.json());
  function onlyConfig(value) {
    const source = value && typeof value === 'object' ? value : {};
    return Object.fromEntries(CONFIG_KEYS.filter(key => key in source).map(key => [key, source[key]]));
  }
  const transport = {
    loadConfig: projectId => getJSON(`${BASE}/engine-config${query(projectId)}`),
    saveConfig: (projectId, config) => request(`${BASE}/engine-config${query(projectId)}`,
      { method: 'PUT', body: JSON.stringify(onlyConfig(config)) }).then(response => response.json()),
    loadRuns: projectId => getJSON(`${BASE}/engine-runs${query(projectId)}`),
    loadReceipt: (runId, projectId) => getJSON(`${BASE}/engine-runs/${encodeURIComponent(runId)}/receipt${query(projectId)}`),
    loadFile(runId, relpath, asText) {
      if (!readable(relpath)) return Promise.reject(new Error('file_not_readable'));
      return request(fileUrl(runId, relpath)).then(response => asText ? response.text() : response.json());
    },
  };

  const state = { project: '', jobId: '', configs: new Map(), runs: [], checkedAt: 0, receipts: new Map(), files: new Map(),
    open: new Set(), cancelling: new Set(), error: '', loading: null, timer: 0 };
  try { state.project = window.sessionStorage.getItem(PROJECT_KEY) || ''; } catch (_) { /* storage unavailable */ }

  function currentProject() { return state.project; }
  function configFor(projectId) { return state.configs.get(projectId || '') || null; }
  function setConfig(projectId, config) { state.configs.set(projectId || '', onlyConfig(config)); paint(); }
  const timeString = value => typeof value === 'string' ? value : '';
  function currentRun() {
    if (state.jobId) return state.runs.find(run => run.run_id === state.jobId) || null;
    return rows(state.runs).slice().sort((a, b) => timeString(b.started).localeCompare(timeString(a.started)))[0] || null;
  }
  function running(run) { return Boolean(run) && run.status === 'running'; }

  async function refresh(projectId) {
    const ticket = projectId;
    state.checkedAt = Date.now();
    try {
      if (!state.configs.has(projectId)) {
        const config = onlyConfig(await transport.loadConfig(projectId));
        if (ticket !== state.project) return;
        state.configs.set(projectId, config);
      }
      if (configFor(projectId).engine !== 'pi') return;
      const runs = await transport.loadRuns(projectId);
      if (ticket !== state.project) return;
      state.runs = rows(runs).filter(run => run && run.run_id && run.engine !== 'legacy');
      const run = currentRun();
      if (run) {
        // A replacement can have the same name and size.
        state.receipts.delete(run.run_id);
        state.files.delete(run.run_id);
        const receipt = await transport.loadReceipt(run.run_id, projectId);
        if (ticket !== state.project) return;
        state.receipts.set(run.run_id, receipt);
        if (state.open.has('deliverables:' + run.run_id) && !running(run)) await loadDeliverables(run.run_id);
      }
      state.error = '';
    } catch (error) {
      if (ticket === state.project) state.error = String((error && error.message) || error);
    }
  }
  function schedule() {
    if (state.timer) clearTimeout(state.timer);
    state.timer = 0;
    const run = currentRun();
    // The current turn can pause before it ever appears in the run list.
    if (!(running(run) || (state.jobId && !run)) || !mounted()) return;
    state.timer = setTimeout(() => { state.timer = 0; load(state.project).then(schedule); }, POLL_MS);
  }
  function load(projectId) {
    if (!state.loading) {
      state.loading = refresh(projectId).finally(() => {
        state.loading = null;
        if (projectId !== state.project) load(state.project); else paint();
      });
    }
    return state.loading;
  }

  async function loadDeliverables(runId) {
    const receipt = state.receipts.get(runId);
    if (!receipt || state.files.has(runId)) return;
    const paths = new Set(rows(receipt.deliverables).filter(item => item?.available === true && readable(item.path)).map(item => item.path));
    const entry = { results: null, manuscript: '', error: '' };
    state.files.set(runId, entry);
    const reads = [];
    if (paths.has('results/result_tables.json')) {
      reads.push(transport.loadFile(runId, 'results/result_tables.json').then(value => { entry.results = value; }));
    }
    if (paths.has('manuscript/manuscript.md')) {
      reads.push(transport.loadFile(runId, 'manuscript/manuscript.md', true).then(value => { entry.manuscript = String(value || ''); }));
    }
    const settled = await Promise.allSettled(reads);
    if (settled.some(result => result.status === 'rejected')) {
      entry.error = tr('Some deliverables could not be read.', '部分交付文件未能读取。');
    }
  }

  function durationText(started, ended) {
    const start = Date.parse(timeString(started));
    if (!Number.isFinite(start)) return '';
    const end = Date.parse(timeString(ended));
    const seconds = Math.max(0, Math.round(((Number.isFinite(end) ? end : Date.now()) - start) / 1000));
    const minutes = Math.floor(seconds / 60);
    return minutes ? tr(`${minutes} min ${seconds % 60} s`, `${minutes} 分 ${seconds % 60} 秒`) : tr(`${seconds} s`, `${seconds} 秒`);
  }
  const numeric = value => value != null && value !== '' && Number.isFinite(Number(value));
  // The receipt route uses the same inclusive Number.MAX_SAFE_INTEGER limit.
  const minimum = value => Number.isSafeInteger(value) && value >= 10 ? value : 10;
  const number = (value, digits) => numeric(value) ? Number(value).toFixed(digits) : '';
  const pValue = value => !numeric(value) ? '' : Number(value) < 0.001 ? '<0.001' : Number(value).toFixed(3);
  const tableText = value => esc(value && typeof value === 'object' ? JSON.stringify(value) : value);
  const table = (headers, body, caption) => body.length ? `<table class="gpi-engine-table">${caption ? `<caption>${esc(caption)}</caption>` : ''}<thead><tr>${headers.map(head => `<th scope="col">${esc(head)}</th>`).join('')}</tr></thead><tbody>${body.map(cells => `<tr>${cells.map(cell => `<td>${tableText(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>` : '';
  const chip = status => typeof status === 'string' && Object.hasOwn(GUARD, status)
    ? `<span class="gpi-engine-chip is-${status}">${esc(tr(...GUARD[status]))}</span>`
    : `<span class="gpi-engine-chip">${tr('unknown', '未知')}</span>`;

  function modelUsageHtml(usage) {
    if (usage?.schema_version !== 'easyicu.pi-run-usage/1' || (usage.cost_reason_code === 'usage_unavailable' && usage.input_tokens === 0 && usage.output_tokens === 0)) return `<p class="gpi-trust-usage">${esc(tr('Model usage unreported', '模型用量未报告'))}</p>`;
    const {input_tokens: input, output_tokens: output, cached_input_tokens: cached, estimated_cost_usd: usd} = usage;
    if (![input, output, cached].every(n => Number.isSafeInteger(n) && n >= 0) || cached > input) return '';
    const tokens = tr(`${input} input · ${output} output · ${cached} cached tokens`, `输入 ${input} · 输出 ${output} · 缓存 ${cached} 令牌`);
    const cost = usage.cost_reason_code == null && Number.isFinite(usd) && usd >= 0 ? tr(`Est. $${usd}`, `预估 $${usd}`) : tr('Cost unavailable', '费用未知');
    return `<p class="gpi-trust-usage">${esc(usage.cost_reason_code === 'usage_unavailable' ? tr('Partial model usage', '部分模型用量') : tr('Reported model usage', '已报告的模型用量'))} · ${esc(tokens)} · ${esc(cost)}</p>`;
  }

  function progressHtml(run, receipt) {
    const status = (receipt && receipt.status) || run.status;
    const label = typeof status === 'string' && Object.hasOwn(STATUS, status) ? tr(...STATUS[status]) : tr('Status unknown', '状态未知');
    const tools = rows(receipt && receipt.tools_called);
    const counts = Object.keys(GUARD).map(key => [key, tools.filter(row => row.guard_status === key).length]);
    const jobId = receipt && receipt.job_id;
    const cancelling = state.cancelling.has(run.run_id);
    const cancel = status === 'running' && jobId
      ? `<button class="btn danger sm" type="button" data-gpi-engine-cancel="${esc(jobId)}" data-gpi-engine-run="${esc(run.run_id)}" ${cancelling ? 'disabled' : ''}>${cancelling ? tr('Stopping…', '正在停止…') : tr('Cancel', '取消')}</button>` : '';
    const list = tools.map(row => `<li><code>${esc(row.tool)}</code>${chip(row.guard_status)}<time>${esc(String(row.ts || '').replace('T', ' ').slice(0, 19))}</time></li>`).join('');
    const key = 'tools:' + run.run_id;
    const model = receipt?.model;
    const modelLabel = [model?.provider, model?.id]
      .filter(part => typeof part === 'string' && part.trim()).join(' · ');
    const databases = Object.entries(receipt?.database_progress || {})
      .filter(([, status]) => typeof status === 'string' && Object.hasOwn(DATABASE_STATUS, status))
      .map(([database, status]) => [database, tr(...DATABASE_STATUS[status])]);
    return `<div class="gpi-engine-progress" role="status" aria-live="polite">
      <div class="gpi-engine-head"><strong>${tr('Research run', '研究运行')} · ${esc(label)}</strong>
        <time>${esc(durationText((receipt && receipt.started) || run.started, (receipt && receipt.ended) || run.ended))}</time>
        ${modelLabel ? `<small>${esc(modelLabel)}</small>` : ''}${cancel}</div>${modules.optional('runTrust')?.piChipsHtml?.(receipt?.trust) || ''}${modelUsageHtml(receipt?.model_usage)}
      ${table([tr('Database', '数据库'), tr('Status', '状态')], databases, tr('Database progress', '各数据库进度'))}
      <details class="gpi-engine-tools" data-gpi-engine-open="${esc(key)}" ${state.open.has(key) ? 'open' : ''}>
        <summary>${tr(`${tools.length} tool calls`, `${tools.length} 次工具调用`)} · ${counts.map(([name, count]) => `${count} ${esc(tr(...GUARD[name]))}`).join(' · ')}</summary>
        ${list ? `<ol>${list}</ol>` : `<p>${tr('No tool calls yet.', '尚无工具调用。')}</p>`}
      </details></div>`;
  }

  function flowHtml(flow, caption, minCell) {
    const count = value => Number.isSafeInteger(value) && value >= minCell
      ? value : value == null ? '' : tr('Suppressed', '已隐藏');
    return table([tr('Step', '步骤'), 'n', tr('Excluded', '排除'), tr('Reason', '原因')],
      rows(flow).filter(step => typeof step?.step === 'string')
        .map(step => [step.step, count(step.n), count(step.excluded), step.reason || '']), caption);
  }

  function replicationHtml(reports, minCell) {
    return rows(reports).filter(report => report && typeof report === 'object'
      && !Array.isArray(report) && Object.values(report).every(Array.isArray))
      .map(report => {
        const panels = Object.entries(report).filter(([database]) => database)
          .map(([database, flow]) => `<li>${flowHtml(flow, database, minCell)
            || `<p>${esc(database)} · ${tr('Cohort flow unavailable', '队列流程不可用')}</p>`}</li>`).join('');
        return `<section class="gpi-engine-results"><h4>${tr('Cohort flow per database', '各数据库队列流程')}</h4><ol type="A">${panels}</ol></section>`;
      }).join('');
  }

  function resultsHtml(doc, minCell) {
    if (!doc || typeof doc !== 'object') return '';
    const flow = flowHtml(doc.cohort_flow, tr('Cohort flow', '队列流程'), Math.max(minCell, minimum(doc.min_cell)));
    const definitions = table([tr('Role', '角色'), tr('Definition', '定义'), tr('Variant', '变体'), tr('Note', '说明')],
      rows(doc.definitions).map(row => [row.role, row.key, row.variant || '', row.note || '']), tr('Definitions', '定义'));
    const estimates = table([tr('Estimate', '估计'), tr('Measure', '指标'), tr('Value (95% CI)', '值（95% CI）'), 'p', 'n', tr('Events', '事件'), tr('Method', '方法')],
      rows(doc.estimates).map(row => [row.label || row.id, row.measure,
        row.supported === false ? tr('Not supported', '不支持') + (row.unsupported_reason ? `: ${row.unsupported_reason}` : '')
          : `${number(row.estimate, 2)}${row.ci_low != null && row.ci_high != null ? ` (${number(row.ci_low, 2)}–${number(row.ci_high, 2)})` : ''}`,
        pValue(row.p_value), row.n ?? '', row.events ?? '', row.method || '']), tr('Estimates', '效应估计'));
    const extra = rows(doc.tables).map(item => table(rows(item.columns).map(String), rows(item.rows).map(cells => rows(cells).map(cell => cell ?? '')), item.title || item.id)).join('');
    const limits = rows(doc.limitations).length ? `<h5>${tr('Limitations', '局限')}</h5><ul>${rows(doc.limitations).map(text => `<li>${esc(text)}</li>`).join('')}</ul>` : '';
    return `<section class="gpi-engine-results"><h4>${tr('Results', '结果')}</h4>${doc.question ? `<p>${esc(doc.question)}${doc.database ? ` · ${esc(doc.database)}` : ''}</p>` : ''}${flow}${definitions}${estimates}${extra}${limits}</section>`;
  }

  function findingsHtml(findings) {
    if (!findings.length) return '';
    return `<section class="gpi-engine-findings"><h4>${tr('Validator findings (advisory)', '校验发现（仅供参考）')}</h4><ul>${findings.map(row => `<li class="is-${esc(String(row.severity || 'info').toLowerCase())}">
      <strong>${esc(row.severity || 'info')}</strong> <code>${esc(row.code || '')}</code>${row.location ? ` <small>${esc(row.location)}</small>` : ''}
      ${row.fix_hint ? `<p>${tr('Fix', '修正')}: ${esc(row.fix_hint)}</p>` : ''}</li>`).join('')}</ul></section>`;
  }

  function deliverablesHtml(run, receipt) {
    const key = 'deliverables:' + run.run_id;
    const items = rows(receipt && receipt.deliverables).filter(item => item && readable(item.path));
    const findings = rows(receipt && receipt.validator_findings);
    const unavailable = Number.isSafeInteger(receipt?.unavailable_deliverables) ? receipt.unavailable_deliverables : 0;
    if (!items.length && !findings.length && !unavailable) return '';
    const isOpen = state.open.has(key);
    const files = state.files.get(run.run_id);
    const minCell = minimum(receipt?.min_cell);
    const available = items.filter(item => item.available === true);
    const paths = new Set(available.map(item => item.path));
    const pdf = paths.has('manuscript/manuscript.pdf')
      ? `<a class="btn sm" href="${esc(fileUrl(run.run_id, 'manuscript/manuscript.pdf'))}" target="_blank" rel="noopener">${tr('Open manuscript PDF', '打开稿件 PDF')}</a>` : '';
    const markdown = modules.optional('markdown');
    const manuscript = files && files.manuscript
      ? `<details class="gpi-engine-manuscript"><summary>${tr('Manuscript preview', '稿件预览')}</summary><div class="gpi-engine-md">${markdown ? markdown.render(files.manuscript) : `<pre>${esc(files.manuscript)}</pre>`}</div></details>` : '';
    const figures = available.filter(item => /^figures\/.+\.(png|svg|jpe?g)$/i.test(item.path)).map(item => `<figure><img src="${esc(fileUrl(run.run_id, item.path))}" alt="${esc(item.path.split('/').pop())}" loading="lazy"><figcaption>${esc(item.path.split('/').pop())}</figcaption></figure>`).join('');
    const size = bytes => Number.isInteger(bytes) && bytes >= 0 ? (bytes < 1024 ? `${bytes} B` : `${Math.round(bytes / 102.4) / 10} KB`) : '';
    const list = items.map(item => {
      const name = esc(item.path);
      const link = item.available === true ? `<a href="${esc(fileUrl(run.run_id, item.path))}" target="_blank" rel="noopener">${name}</a>` : name;
      const review = item.review_state === 'approved' ? tr('Approved', '已批准') : tr('Unreviewed', '未审核');
      return `<tr class="gpi-run-file"><td>${link}</td><td>${review}</td><td class="gpi-run-file-size">${esc(size(item.bytes))}</td></tr>`;
    }).join('');
    const error = files?.error || (receipt?.replication?.incomplete && tr('Some deliverables could not be read.', '部分交付文件未能读取。'));
    const body = isOpen ? `${error ? `<p class="gpi-run-files-error" role="alert">${esc(error)}</p>` : ''}
      ${pdf ? `<div class="gpi-run-files-actions">${pdf}</div>` : ''}${manuscript}
      ${files ? resultsHtml(files.results, minCell)
        : `<p role="status">${tr('Reading deliverables…', '正在读取交付文件…')}</p>`}
      ${replicationHtml(receipt?.replication?.reports, minCell)}
      ${figures ? `<section class="gpi-engine-figures"><h4>${tr('Figures', '图')}</h4>${figures}</section>` : ''}
      ${findingsHtml(findings)}
      ${list ? `<details class="gpi-run-extra"><summary>${tr('All files', '全部文件')}</summary><table class="gpi-run-file-list"><tbody>${list}</tbody></table></details>` : ''}` : '';
    const missing = unavailable > 0 ? tr(` · ${unavailable} unavailable`, ` · ${unavailable} 个不可用`) : '';
    return `<details class="gpi-run-files gpi-engine-files" data-gpi-engine-open="${esc(key)}" ${isOpen ? 'open' : ''}><summary><span>${tr('Run deliverables', '本次运行交付')}</span><small>${esc(tr(`${items.length} files · ${findings.length} validator findings`, `${items.length} 个文件 · ${findings.length} 条校验发现`) + missing)}</small></summary>${body}</details>`;
  }

  function innerHtml() {
    const config = configFor(state.project);
    if (!config || config.engine !== 'pi') return '';
    const run = currentRun();
    const error = state.error ? `<p class="gpi-run-files-error" role="alert">${esc(tr('Engine run status could not be read: ', '运行状态未能读取：') + state.error)}</p>` : '';
    if (!run) return error;
    const receipt = state.receipts.get(run.run_id) || null;
    if (run.upgrade_state === 'pi_state_upgrade_review_required') return error + progressHtml(run, receipt) + `<button type="button" class="btn sm" data-gpi-upgrade-review="${esc(run.run_id)}">${tr('Review archived run', '审阅归档运行')}</button>` + deliverablesHtml(run, receipt);
    const review = run.status === 'paused' && run.run_id === state.jobId
      ? `<pi-engine-checkpoint data-run="${esc(run.run_id)}" data-project="${esc(state.project)}"></pi-engine-checkpoint>` : '';
    return error + progressHtml(run, receipt) + (review || (running(run) || run.status === 'paused' ? '' : deliverablesHtml(run, receipt)));
  }
  function mounted() {
    return typeof document !== 'undefined' && document.querySelector && Boolean(document.querySelector('[data-gpi-engine]'));
  }
  function archivedReviewsHtml() {
    const selected = currentRun();
    return state.runs.filter(run => run !== selected && run.upgrade_state === 'pi_state_upgrade_review_required')
      .map(run => `<button type="button" class="btn sm" data-gpi-upgrade-review="${esc(run.run_id)}">${tr('Review archived run from', '审阅归档运行时间')} ${esc(timeString(run.started) || run.run_id)}</button>`).join('');
  }
  // Repaint in place; with engine legacy the placeholder is removed, so the
  // conversation holds no engine markup at all.
  function paint() {
    if (typeof document === 'undefined' || !document.querySelectorAll) return;
    const config = configFor(state.project);
    document.querySelectorAll('[data-gpi-engine]').forEach(node => {
      if (config && config.engine !== 'pi') { node.remove(); return; }
      node.hidden = !config;
      node.innerHTML = innerHtml() + archivedReviewsHtml();
    });
    schedule();
  }

  function render(ctx) {
    const projectId = String((ctx && ctx.projectId) || '').trim();
    const jobId = typeof ctx?.jobId === 'string' ? ctx.jobId.trim() : '';
    if (!projectId) return '';
    if (projectId !== state.project) {
      state.project = projectId; state.runs = []; state.checkedAt = 0; state.error = '';
      state.receipts.clear(); state.files.clear();
      try { window.sessionStorage.setItem(PROJECT_KEY, projectId); } catch (_) { /* storage unavailable */ }
    }
    const jobChanged = jobId !== state.jobId;
    state.jobId = jobId;
    const config = configFor(projectId);
    // Throttled, so a missing endpoint is not re-read on every conversation repaint.
    if ((!config || config.engine === 'pi') && (jobChanged || Date.now() - state.checkedAt > REFRESH_MS)) load(projectId);
    if (config && config.engine !== 'pi') return '';
    return `<section class="gpi-engine" data-gpi-engine ${config ? '' : 'hidden'}>${innerHtml()}${archivedReviewsHtml()}</section>`;
  }

  async function cancel(jobId, runId) {
    if (!jobId || state.cancelling.has(runId) || !window.EU_API || typeof window.EU_API.cancelJob !== 'function') return;
    state.cancelling.add(runId); state.error = ''; paint();
    try { await window.EU_API.cancelJob(jobId, 'user_requested'); } catch (error) {
      state.cancelling.delete(runId); state.error = String((error && error.message) || error);
    }
    await load(state.project);
  }
  function handleClick(event) {
    const target = event && event.target;
    if (!target || typeof target.closest !== 'function') return false;
    const archived = target.closest('[data-gpi-upgrade-review]');
    if (archived) {
      const project = state.project, url = `${BASE}/engine-runs/${encodeURIComponent(archived.dataset.gpiUpgradeReview)}/review${query(project)}`;
      getJSON(url).then(async card => {
        if (project !== state.project || card.error_code !== 'pi_state_upgrade_review_required' || !/^[a-f0-9]{64}$/.test(card.digest)) return;
        if (!window.confirm(tr('Confirm reuse of this archived run after reviewing its recorded state?', '审阅归档记录后，确认允许重新使用本次运行？'))) return;
        const response = await request(url, { method: 'POST', body: JSON.stringify({ action: 'confirm', digest: card.digest }) });
        if ((await response.json()).error_code !== null) throw new Error();
        if (project === state.project) await load(project);
      }).catch(() => { if (project === state.project) { state.error = tr('Archived run review could not be recorded.', '未能记录归档运行审阅。'); paint(); } });
      return true;
    }
    const button = target.closest('[data-gpi-engine-cancel]');
    if (button) { if (!button.disabled) cancel(button.dataset.gpiEngineCancel, button.dataset.gpiEngineRun); return true; }
    return false;
  }
  function handleToggle(event) {
    const node = event && event.target;
    const key = node && node.dataset && node.dataset.gpiEngineOpen;
    if (!key) return;
    const reopening = node.open && !state.open.has(key);
    if (node.open) state.open.add(key); else state.open.delete(key);
    if (reopening && key.startsWith('deliverables:')) load(state.project);
  }

  if (typeof customElements !== 'undefined') {
    const cohortReviews = new Map();
    function retainReview(key, current, project) {
      cohortReviews.delete(key);
      if (current) cohortReviews.set(key, current);
      let inactive = 0;
      for (const [id, review] of [...cohortReviews].reverse()) {
        if (review.project === project) review.superseded = id !== key;
        if (review.locked) continue;
        if (review.superseded || (!review.sync && ++inactive > 20)) cohortReviews.delete(id);
      }
    }
    customElements.define('pi-engine-checkpoint', class extends HTMLElement {
      #detach;

      disconnectedCallback() {
        this.#detach?.();
      }

      async connectedCallback() {
        const { run, project } = this.dataset;
        if (!run || !project) return;
        const url = `${BASE}/engine-runs/${encodeURIComponent(run)}/review${query(project)}`;
        const problem = tr('The review could not be loaded. Refresh to try again.', '未能读取审阅，请刷新后重试。');
        this.innerHTML = '<p role="status"></p>';
        const status = this.querySelector('p');
        const card = await getJSON(url).catch(() => null);
        if (!this.isConnected) return;
        if (!card || typeof card.digest !== 'string' || !/^[a-f0-9]{64}$/.test(card.digest)) {
          status.textContent = problem;
          return;
        }
        if (card.kind === 'export' || card.kind === 'finding') {
          retainReview(null, null, project);
          this.innerHTML = `<pi-engine-review data-run="${esc(run)}" data-project="${esc(project)}"></pi-engine-review>`;
          return;
        }
        const { definition, eligibility, flow } = card;
        if (card.kind !== 'cohort' || !Array.isArray(definition) || !eligibility
          || !Array.isArray(flow?.columns) || !Array.isArray(flow?.rows)) {
          status.textContent = problem;
          return;
        }
        this.dataset.kind = card.kind;
        this.innerHTML = `<section class="gpi-engine-progress" aria-label="${tr('Cohort review', '队列审阅')}">
          <h4>${tr('Review the cohort', '审阅队列')}</h4>
          <pre class="gpi-engine-md">${esc(JSON.stringify({ definition, eligibility }, null, 2))}</pre>
          ${table(flow.columns, flow.rows.filter(Array.isArray), tr('Cohort flow', '队列流程'))}
          <button type="button" class="btn primary sm" data-confirm>${tr('Confirm', '确认')}</button>
          <button type="button" class="btn sm" data-change>${tr('Change', '更改')}</button>
          <form hidden><label>${tr('Population changes (JSON)', '人群更改（JSON）')}<textarea required></textarea></label>
            <button class="btn sm" type="submit">${tr('Review changes', '审阅更改')}</button></form>
          <p role="status"></p></section>`;
        const form = this.querySelector('form'), input = form.querySelector('textarea');
        const confirm = this.querySelector('[data-confirm]'), change = this.querySelector('[data-change]');
        const feedback = this.querySelector('p');
        const key = JSON.stringify([project, run, card.digest]);
        const review = cohortReviews.get(key) || { project, draft: '', editing: false, locked: false };
        input.oninput = () => { review.draft = input.value; };
        const sync = review.sync = message => {
          form.hidden = !review.editing;
          input.value = review.draft;
          confirm.disabled = review.locked || review.editing;
          change.disabled = input.disabled = review.locked;
          if (message) feedback.textContent = message;
        };
        retainReview(key, review, project);
        this.#detach = () => {
          if (review.sync !== sync) return;
          review.sync = null;
          // Keep the newly detached review recent if it still belongs to the store.
          if (cohortReviews.get(key) === review) retainReview(key, review);
        };
        sync();
        const decide = async (action, changes) => {
          if (review.locked || review.superseded || !this.isConnected) return;
          review.locked = true;
          retainReview(key, review);
          review.sync?.();
          let message;
          try {
            const body = JSON.stringify({ action, digest: card.digest, ...(changes ? { changes } : {}) });
            const response = await request(url, { method: 'POST', body }).then(res => res.json());
            if (response?.error_code !== null && response?.error_code !== 'pi_review_required') throw new Error();
          } catch (_) {
            message = tr('The decision could not be recorded. Check the current review and try again.', '未能记录决定，请核对当前审阅后重试。');
            return;
          } finally {
            review.locked = false;
            if (!message) Object.assign(review, { draft: '', editing: false });
            retainReview(key, message && (review.editing || review.draft) ? review : null);
            review.sync?.(message);
          }
          if (state.loading) await state.loading;
          if (state.project === project && state.jobId === run) await load(project);
        };
        confirm.onclick = () => { if (form.hidden) void decide('confirm'); };
        change.onclick = () => {
          if (review.locked || review.superseded) return;
          review.editing = !review.editing;
          retainReview(key, review);
          sync();
          if (!form.hidden) input.focus();
        };
        form.onsubmit = event => {
          event.preventDefault();
          if (form.hidden || review.locked) return;
          try {
            const population = JSON.parse(input.value);
            if (!population || typeof population !== 'object' || Array.isArray(population)) throw new Error();
            void decide('edit', { population });
          } catch (_) {
            feedback.textContent = tr('Enter a population object in JSON.', '请输入 JSON 格式的人群对象。');
          }
        };
      }
    });
  }
  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
    document.addEventListener('click', handleClick);
    document.addEventListener('toggle', handleToggle, true);
  }

  modules.declare('piEngine', {
    TOOL_GROUPS, transport, readable, fileUrl, render, refresh, load, loadDeliverables, handleClick, handleToggle,
    currentProject, configFor, setConfig, onlyConfig, state,
  });
})();
