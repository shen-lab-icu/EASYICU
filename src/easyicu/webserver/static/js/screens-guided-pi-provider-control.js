/* Owner: Guided Pi provider/account control widget. */
/* Copilot-owned provider/account event controller.
   The parent screen passes its mutable session state and narrow callbacks;
   this owner handles only account login, model discovery, and API verification.
   An API connection is made in two steps: connect (the service lists its
   models), then choose a model and verify-and-save. */
(function () {
  'use strict';

  function connectionTarget(state) {
    const { session, researchProvider, researchModel, runtime } = state;
    if (session?.model_connection != null) return session.model_connection;
    if (session?.model_connection === null || session?.model?.id) return { provider: 'openai', model: session.model?.id };
    return researchProvider === 'codex' ? { provider: 'codex', model: researchModel }
      : { provider: 'openai', model: runtime?.configuration?.model };
  }

  function create(options) {
    const {
      state, api, tr, render, runtimeReady, shellReady,
      connectionConfigured, connectionReady, errorText, loadWorkflow,
    } = options;

    const OPENROUTER = Object.freeze({ provider: 'openrouter', base_url: 'https://openrouter.ai/api/v1' });
    let openrouterReturn = null, codexStatusRevision = 0;
    (function landFromOpenRouter() {
      let params;
      try { params = new URLSearchParams(window.location.search || ''); } catch (_) { return; }
      const outcome = params.get('openrouter_login');
      if (outcome !== 'signed_in' && outcome !== 'failed') return;
      const reason = String(params.get('reason') || '');
      params.delete('openrouter_login'); params.delete('reason');
      try {
        const query = params.toString();
        window.history.replaceState(null, '', window.location.pathname + (query ? '?' + query : '') + window.location.hash);
      } catch (_) { /* the outcome still applies to this page */ }
      state.researchProvider = 'api'; state.showSetup = true;
      state.apiDraft = { preset: 'openrouter', provider: OPENROUTER.provider, base_url: OPENROUTER.base_url, api_transport: 'openai-completions' };
      state.openrouterLogin = outcome === 'signed_in' ? 'signed_in' : null;
      openrouterReturn = outcome === 'signed_in' ? { error: '' } : { error: /^[a-z_]{1,64}$/.test(reason) ? reason : 'openrouter_login_denied' };
    })();

    function stopCodexPoll() {
      if (state.codexPoll) window.clearTimeout(state.codexPoll);
      state.codexPoll = null;
    }

    window.addEventListener?.('easyicu:codex-signout', event => {
      codexStatusRevision++;
      state.codexSigningOut = event.detail === true;
      state.codexAuth = state.codexVerification = null;
      stopCodexPoll();
      render();
    });

    async function refreshStatus({ staticPreview, selectProvider, prepareProject, onSettled }) {
      const request = state.providerStatusRequest = { pending: true };
      const current = () => state.providerStatusRequest === request;
      state.loading = true; state.error = ''; render();
      try {
        if (staticPreview) {
          state.runtime = { status: 'unavailable', blockers: ['static_preview_no_backend'] };
          state.showSetup = true;
          return;
        }
        const payload = await api().loadPiCopilotStatus();
        if (!current()) return;
        state.runtime = payload?.runtime;
        selectProvider();
        await loadCodexResearchStatus(false);
        if (!current()) return;
        request.pending = false;
        await prepareProject();
      } catch (error) {
        if (!current()) return;
        if (request.pending) state.runtime = { status: 'unavailable', blockers: ['status_request_failed'] };
        state.error = errorText(error);
      } finally {
        if (current()) {
          request.pending = false;
          if (!staticPreview) onSettled();
          state.loading = false;
          state.projectLoading = false;
          render();
        }
      }
    }

    async function loadCodexModels(renderAfter) {
      if (!api().loadPiCopilotCodexModels) return;
      const auth = state.codexAuth;
      try {
        const payload = await api().loadPiCopilotCodexModels();
        if (state.codexAuth !== auth) return;
        state.codexModels = Array.isArray(payload && payload.models) ? payload.models : [];
        // The conversation runtime can load only some account models; default to one it can start.
        const usable = state.codexModels.filter(row => row.conversation_supported !== false);
        // The server owns the selection: a deliberate choice is kept, and the
        // recommended default tracks the newest callable model of its tier.
        const selection = payload && payload.model_selection;
        state.codexRecommended = String((payload && payload.recommended) || '');
        state.codexRecommendationReason = String((payload && payload.recommendation_reason_code) || '');
        const chosen = selection && selection.model && usable.some(row => row.id === selection.model) ? String(selection.model) : '';
        if (chosen) {
          state.researchModel = chosen;
        } else if (!state.researchModel || !usable.some(row => row.id === state.researchModel)) {
          const preferred = usable.find(row => row.is_default) || usable[0] || state.codexModels[0];
          state.researchModel = preferred ? String(preferred.id || '') : '';
        }
      } catch (error) {
        // Preserve the last verified catalog through a transient account probe.
        if (renderAfter) state.error = errorText(error);
      }
      if (renderAfter) render();
    }

    async function loadCodexResearchStatus(renderAfter) {
      state.codexVerification = null;
      if (!api().loadPiCopilotCodexStatus) return;
      const revision = ++codexStatusRevision;
      try {
        const payload = await api().loadPiCopilotCodexStatus();
        if (revision !== codexStatusRevision || state.codexSigningOut) return;
        const auth = payload?.auth;
        const previousAuth = state.codexAuth;
        const verified = auth?.authentication_verified === true;
        const loginInThisTab = Boolean(state.codexLogin);
        if (auth) {
          const verifiedAt = auth.verified_at ?? (verified && loginInThisTab
            ? new Date().toISOString() : previousAuth?.verified_at);
          state.codexAuth = { ...auth, verified_at: verifiedAt };
        }
        if (verified) {
          const wasPending = loginInThisTab || previousAuth?.account_session_status === 'codex_auth_login_pending';
          stopCodexPoll();
          state.codexLogin = null;
          if (wasPending) await loadWorkflow();
          if (revision === codexStatusRevision) await loadCodexModels(false);
        }
      } catch (error) {
        if (renderAfter) state.error = errorText(error);
      }
      if (state.codexAuth?.account_session_status === 'codex_auth_login_pending') {
        stopCodexPoll();
        state.codexPoll = window.setTimeout(() => loadCodexResearchStatus(true), 1500);
      }
      if (renderAfter) render();
    }

    function safeAuthUrl(value) {
      // D-P1-3: same semantics as literature.safeUrl (https + hostname +
      // no userinfo) plus the Codex allowlist. Never navigate a backend URL
      // that fails this gate; report via errorText and close the popup.
      const registry = window.EasyICU && window.EasyICU.guidedPi
        && typeof window.EasyICU.guidedPi.optional === 'function'
        ? window.EasyICU.guidedPi.optional('literature') : null;
      if (registry && typeof registry.safeUrl === 'function') {
        const cleaned = registry.safeUrl(value);
        try {
          const parsed = new URL(cleaned);
          if (parsed.hostname.toLowerCase() !== 'auth.openai.com') return '';
          if (parsed.port) return '';
          return cleaned;
        } catch (_) { return ''; }
      }
      try {
        const parsed = new URL(String(value || ''));
        if (parsed.protocol !== 'https:' || !parsed.hostname || parsed.username || parsed.password) return '';
        if (parsed.port) return '';
        if (parsed.hostname.toLowerCase() !== 'auth.openai.com') return '';
        return parsed.href;
      } catch (_) { return ''; }
    }

    async function startCodexLogin(flow, popup) {
      if (state.codexBusy || state.codexSigningOut || !api().startPiCopilotCodexLogin) return;
      codexStatusRevision++;
      state.codexVerification = null;
      state.codexBusy = true; state.error = ''; render();
      try {
        if (api().saveSetting) await api().saveSetting('ai_enabled', true);
        const runtimePayload = await api().loadPiCopilotStatus();
        state.runtime = runtimePayload && runtimePayload.runtime;
        const payload = await api().startPiCopilotCodexLogin(flow || 'browser');
        state.codexAuth = payload && payload.auth ? payload.auth : state.codexAuth;
        state.codexLogin = payload && payload.login_started ? {
          auth_url: payload.auth_url || payload.verification_url || '',
          user_code: payload.user_code || '',
          browser_opened: payload.browser_opened === true,
        } : null;
        const authUrl = String((payload && (payload.auth_url || payload.verification_url)) || '');
        if (authUrl) {
          const safeUrl = safeAuthUrl(authUrl);
          if (!safeUrl) {
            if (popup && !popup.closed) popup.close();
            state.error = errorText({ code: 'codex_auth_url_invalid' });
          } else if (payload.browser_opened) {
            // The desktop backend opened the system browser (codex_account_sessions).
            if (popup && !popup.closed) popup.close();
          } else if (popup && !popup.closed) popup.location.href = safeUrl;
          else window.open(safeUrl, '_blank', 'noopener,noreferrer');
        } else if (popup && !popup.closed) {
          popup.close();
        }
        await loadCodexResearchStatus(false);
      } catch (error) {
        if (popup && !popup.closed) popup.close();
        state.error = errorText(error);
      } finally {
        state.codexBusy = false; render();
      }
    }

    function openAuthorizationPopup() {
      const popup = window.open('about:blank', '_blank');
      if (popup) {
        try { popup.opener = null; } catch (error) {}
      }
      return popup;
    }

    async function cancelCodexLogin() {
      if (state.codexBusy || !api().cancelPiCopilotCodexLogin) return;
      state.codexBusy = true; state.error = ''; render();
      try {
        const payload = await api().cancelPiCopilotCodexLogin();
        stopCodexPoll();
        state.codexAuth = payload && payload.auth ? payload.auth : null;
        state.codexLogin = null;
      } catch (error) { state.error = errorText(error); }
      finally { state.codexBusy = false; render(); }
    }

    async function logoutCodex() {
      if (state.codexBusy || !api().logoutPiCopilotCodex) return;
      codexStatusRevision++;
      state.codexVerification = null;
      state.codexBusy = true; state.error = ''; render();
      try {
        const payload = await api().logoutPiCopilotCodex();
        stopCodexPoll();
        state.codexAuth = payload && payload.auth ? payload.auth : null;
        state.codexLogin = null; state.codexModels = []; state.researchModel = '';
      } catch (error) { state.error = errorText(error); }
      finally { state.codexBusy = false; render(); }
    }

    // D-P2-4: documentation-reserved example hosts (RFC 2606) are placeholder
    // text only and must never receive a verification probe with the key.
    function presetHostname(value) {
      try {
        return new URL(String(value || '')).hostname.toLowerCase().replace(/\.+$/, '') || '';
      } catch (_) {
        return '';
      }
    }

    function isExampleHostname(host) {
      // Includes the reserved .example top-level name the placeholder uses.
      return !!host && ['example', 'example.com', 'example.org', 'example.net', 'example.edu']
        .some(root => host === root || host.endsWith('.' + root));
    }

    // The credential typed into the open form lives here, in page memory,
    // only while that form is open: never in state, storage or markup. The
    // screen re-renders the whole form, so it is captured before and put
    // back after each render.
    let heldKey = '';

    function presets() {
      const owner = window.EasyICU.guidedPi.optional('provider');
      return (owner && owner.PRESETS) || {};
    }

    function signature(values) {
      const owner = window.EasyICU.guidedPi.optional('provider');
      return owner && owner.connectionSignature ? owner.connectionSignature(values) : '';
    }

    function providerForm(host) {
      return host && host.querySelector ? host.querySelector('[data-gpi-provider-form]') : null;
    }

    function connectionValues(form) {
      const data = new FormData(form);
      return {
        provider: String(data.get('provider') || '').trim(),
        base_url: String(data.get('base_url') || '').trim(),
        api_transport: String(data.get('api_transport') || 'openai-completions'),
      };
    }

    function captureForm(host) {
      const form = providerForm(host);
      // A closed form discards what it held; reopening shows the saved connection.
      // A return from OpenRouter keeps its draft until the form shows it.
      if (!form) { if (openrouterReturn) return; heldKey = ''; state.apiDraft = null; state.modelCatalog = null; return; }
      const data = new FormData(form);
      const preset = form.querySelector('[data-gpi-provider-preset]');
      const previous = state.apiDraft || {};
      state.apiDraft = {
        ...connectionValues(form),
        preset: preset ? preset.value : previous.preset,
        model: data.has('model') ? String(data.get('model') || '') : previous.model ?? presets()[preset?.value]?.model ?? '',
        remember_key: form.querySelector('[name="remember_key"]') ? data.has('remember_key') : previous.remember_key,
      };
      heldKey = String(data.get('api_key') || '');
    }

    function restoreForm(host) {
      const form = providerForm(host);
      const input = form && form.querySelector('[name="api_key"]');
      if (input && heldKey) input.value = heldKey;
      // Back from OpenRouter: report a failed sign-in, or list the models
      // with the key the host now holds, once the form is on screen.
      if (form && !state.loading && openrouterReturn) {
        const landed = openrouterReturn; openrouterReturn = null;
        if (landed.error) { state.error = errorText({ code: landed.error }); render(); }
        else discoverModels(form);
      }
    }

    function catalogMatches(values) {
      return !!(state.modelCatalog && (state.modelCatalog.models.length || state.modelCatalog.manual)
        && state.modelCatalog.signature === signature(values));
    }

    // The key from an OpenRouter sign-in is used for OpenRouter only; the
    // host enforces the same rule (openrouter_login.resolve_api_key).
    function credentialFields(values, apiKey) {
      const viaLogin = state.openrouterLogin === 'signed_in' && values.provider === OPENROUTER.provider
        && values.base_url.replace(/\/+$/, '') === OPENROUTER.base_url;
      return viaLogin ? { api_key: '', credential_source: 'openrouter_login' } : { api_key: apiKey };
    }

    function forgetFailedLogin(error) {
      if (error && (error.code === 'openrouter_login_not_signed_in' || error.code === 'openrouter_login_not_started')) state.openrouterLogin = null;
    }

    function safeOpenRouterUrl(value) {
      try {
        const parsed = new URL(String(value || ''));
        if (parsed.protocol !== 'https:' || parsed.username || parsed.password || parsed.port) return '';
        if (parsed.hostname.toLowerCase() !== 'openrouter.ai' || parsed.pathname !== '/auth') return '';
        return parsed.href;
      } catch (_) { return ''; }
    }

    // OpenRouter's sign-in page returns this window to the host callback,
    // which comes back here with ?openrouter_login=signed_in|failed.
    async function startOpenRouterLogin() {
      if (state.openrouterStarting || !api().startPiCopilotOpenRouterLogin) return;
      state.openrouterStarting = true; state.error = ''; render();
      try {
        const payload = await api().startPiCopilotOpenRouterLogin({ enable_ai: true });
        const url = safeOpenRouterUrl(payload && payload.auth_url);
        if (!url) throw { code: 'openrouter_auth_url_invalid' };
        window.location.assign(url);
      } catch (error) {
        state.error = errorText(error);
      } finally {
        // The page normally leaves; one restored from history can retry.
        state.openrouterStarting = false; render();
      }
    }

    function forgetCredential(form) {
      heldKey = '';
      const keyInput = form && form.querySelector('[name="api_key"]');
      if (keyInput) keyInput.value = '';
    }

    function forgetRefusedCredential(form) {
      forgetCredential(form);
      forgetCredential(providerForm(state.host));
    }

    // A changed service clears the credential (it was typed for the other
    // service) and the model list; a changed address or protocol clears
    // only the list, which then belongs to another endpoint.
    function handleChange(event) {
      const form = event.target.closest && event.target.closest('[data-gpi-provider-form]');
      if (!form) return false;
      if (event.target.matches('[data-gpi-provider-preset]')) {
        const selected = presets()[event.target.value];
        if (!selected) return true;
        ['provider', 'base_url', 'api_transport'].forEach(name => {
          const field = form.elements.namedItem(name);
          if (field) field.value = selected[name];
        });
        forgetCredential(form);
        state.modelCatalog = null; state.error = '';
        const model = form.querySelector('[name="model"]');
        if (model) model.value = selected.model || '';
        if (state.apiDraft) state.apiDraft.model = selected.model;
        render(); return true;
      }
      if (event.target.matches('[name="base_url"], [name="api_transport"], [name="provider"]')) {
        if (state.modelCatalog && !catalogMatches(connectionValues(form))) {
          state.modelCatalog = null; render();
        }
        return true;
      }
      return false;
    }

    function handleClick(event) {
      if (event.target.closest && event.target.closest('[data-gpi-openrouter-login]')) { startOpenRouterLogin(); return true; }
      const button = event.target.closest && event.target.closest('[data-gpi-provider-rediscover]');
      if (!button) return false;
      const form = button.closest('[data-gpi-provider-form]');
      if (form) discoverModels(form);
      return true;
    }

    function addressRefused(form, baseUrl) {
      // D-P2-4: the custom-openai preset leaves the address empty and the
      // example domain is placeholder text only. Refuse both here — before
      // any request could carry the API key to a stand-in host — and
      // require the user to type a real gateway address. The backend
      // (validate_credential_endpoint) rejects example.* a second time.
      if (baseUrl && !isExampleHostname(presetHostname(baseUrl))) return false;
      forgetCredential(form);
      state.error = tr(
        'Enter the service address before connecting. The example address is only a placeholder and is never submitted.',
        '请先填写服务地址再连接。示例地址只是占位文本，不会提交。',
      );
      render();
      return true;
    }

    async function discoverModels(form) {
      if (state.modelDiscovering || state.setupSaving || !form || !api().discoverPiCopilotProviderModels) return;
      const values = connectionValues(form);
      if (addressRefused(form, values.base_url)) return;
      const apiKey = String(new FormData(form).get('api_key') || '').trim();
      state.modelDiscovering = true; state.error = ''; state.modelCatalog = null; render();
      try {
        const payload = await api().discoverPiCopilotProviderModels({ ...values, ...credentialFields(values, apiKey), enable_ai: true });
        const models = Array.isArray(payload && payload.models) ? payload.models.map(String) : [];
        const recommended = String((payload && payload.recommended) || '');
        state.modelCatalog = { signature: signature(values), models, recommended: models.includes(recommended) ? recommended : '' };
      } catch (error) {
        // No catalog on this service: the researcher names the model, and
        // saving proves it answers (provider_config.verify_provider_connection).
        if (error && error.code === 'pi_provider_model_list_unavailable' && values.api_transport === 'openai-completions') {
          state.modelCatalog = { signature: signature(values), models: [], recommended: '', manual: true };
        } else {
          forgetRefusedCredential(form);
          forgetFailedLogin(error);
          state.error = errorText(error);
        }
      } finally {
        state.modelDiscovering = false; render();
      }
    }

    // Submitting the form connects first; once the service has listed its
    // models for exactly this address, it verifies and saves the choice.
    async function configureProvider(form) {
      if (state.setupSaving || state.modelDiscovering || !form) return;
      const values = connectionValues(form);
      if (!catalogMatches(values) && !form.querySelector('[name="model"]')) { discoverModels(form); return; }
      if (addressRefused(form, values.base_url)) return;
      const data = new FormData(form);
      const apiKey = String(data.get('api_key') || '').trim();
      state.setupSaving = true; state.error = '';
      const submit = form.querySelector('[type="submit"]');
      if (submit) { submit.disabled = true; submit.textContent = tr('Verifying…', '正在验证…'); }
      try {
        const payload = await api().savePiCopilotProviderConfig({
          ...values,
          ...credentialFields(values, apiKey),
          model: String(data.get('model') || '').trim(),
          remember_key: data.has('remember_key'),
          enable_ai: true,
        });
        state.runtime = payload && payload.runtime;
        state.openrouterLogin = null;
        forgetCredential(providerForm(state.host));
        state.apiDraft = null; state.modelCatalog = null;
        if (!runtimeReady()) {
          state.error = tr('The model connection was saved, but the Copilot runtime is not ready yet.', '模型连接已保存，但研究助手运行环境尚未就绪。');
          return;
        }
        state.error = '';
      } catch (error) {
        forgetRefusedCredential(form);
        const reported = error && error.details && error.details.available_models;
        if (Array.isArray(reported) && state.modelCatalog) state.modelCatalog = { ...state.modelCatalog, models: reported.map(String) };
        forgetFailedLogin(error);
        state.error = errorText(error);
      } finally {
        state.setupSaving = false; render();
      }
    }

    async function finishProviderSetup(verify = false) {
      if (!connectionConfigured() || state.setupSaving) return false;
      const { provider, model } = connectionTarget(state);
      const selectionRevision = state.sessionSelectionRevision;
      if (provider === 'codex') state.codexVerification = null;
      state.setupSaving = true; state.error = ''; render();
      try {
        if (provider === 'codex') {
          const auth = state.codexAuth;
          const result = await api().verifyPiCopilotCodexModel(model);
          const current = connectionTarget(state);
          if (result?.ok !== true || auth !== state.codexAuth || model !== current.model
            || provider !== current.provider || selectionRevision !== state.sessionSelectionRevision || !connectionConfigured()) {
            throw new Error('codex_model_probe_failed');
          }
          // The status API exposes a masked account label. Bind this proof to
          // the current auth snapshot and require a new probe after a refresh.
          state.codexVerification = { auth, model };
        }
        if (!shellReady() && api().saveSetting) {
          await api().saveSetting('ai_enabled', true);
          const payload = await api().loadPiCopilotStatus();
          state.runtime = payload && payload.runtime;
        }
        if (!connectionReady()) {
          throw new Error(tr('The selected model connection is not ready yet.', '所选模型连接尚未就绪。'));
        }
        state.showSetup = false;
        return true;
      } catch (error) {
        state.error = verify ? window.EU_FIRST_RUN_TEXT('modelError') : errorText(error);
        return false;
      } finally {
        state.setupSaving = false; render();
      }
    }

    // A deliberate account-model choice is stored as the researcher's own, so a
    // later catalog refresh never replaces it with the recommendation.
    async function saveCodexModel(model) {
      if (!api().setPiCopilotCodexModel || !model) return;
      try {
        const payload = await api().setPiCopilotCodexModel(String(model));
        const chosen = payload && payload.model_selection && payload.model_selection.model;
        if (chosen) state.researchModel = String(chosen);
      } catch (error) {
        state.error = errorText(error);
      }
      render();
    }

    return Object.freeze({
      refreshStatus,
      stopCodexPoll,
      saveCodexModel,
      loadCodexModels,
      loadCodexResearchStatus,
      startCodexLogin,
      openAuthorizationPopup,
      cancelCodexLogin,
      logoutCodex,
      configureProvider,
      finishProviderSetup,
      captureForm,
      restoreForm,
      handleChange,
      handleClick,
    });
  }

  window.EasyICU.guidedPi.declare('providerControl', { create, connectionTarget });
})();
