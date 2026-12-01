const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { cp, mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } = require("node:fs/promises");
const { tmpdir } = require("node:os");
const { dirname, join, resolve } = require("node:path");
const { createInterface } = require("node:readline");
const { test } = require("node:test");

const copilot = resolve(__dirname, "../../src/easyicu/webserver/pi_copilot");
const older = "gpt-5.6-luna";
const current = "gpt-6.2-luna";
const later = "gpt-6.2-sol";
const unavailable = "gpt-6.3-unloadable";
const refused = "gpt-6.3-refused";
const sdkError = "gpt-6.3-sdk-error";
const marker = "synthetic-account-value";
const api = "openai-codex-responses";
const provider = "openai-codex";
const metadata = {
  reasoning: true, input: ["text", "image"], contextWindow: 120000, maxTokens: 9000,
  cost: { input: 1, output: 2, cacheRead: 3, cacheWrite: 4 },
};
const registryPath = "node_modules/@earendil-works/pi-ai/dist/providers/data/openai-codex.json";

async function fakeRuntime(root) {
  const put = async (path, content) => {
    const target = join(root, path);
    await mkdir(dirname(target), { recursive: true });
    await writeFile(target, content);
  };
  await cp(join(copilot, "node_app/src"), join(root, "src"), { recursive: true });
  await cp(join(copilot, "tool_catalog.json"), join(root, "tool_catalog.json"));
  await mkdir(join(root, "shared"));
  await cp(join(copilot, "../static/js/screens-guided-pi-research-draft.js"),
    join(root, "shared/screens-guided-pi-research-draft.cjs"));
  const ai = "node_modules/@earendil-works/pi-ai";
  await put(ai + "/package.json", '{"type":"module","exports":"./dist/index.js"}');
  await put(ai + "/dist/index.js", `
    export class InMemoryCredentialStore {}
    export function lazyStream() { throw new Error("No provider calls in this fixture"); }
    export const createAssistantMessageEventStream = lazyStream;
  `);
  await put(registryPath, JSON.stringify({
    [api]: {
      ["chat:" + older]: { id: older, type: "chat", ...metadata },
      "chat:gpt-5.6-sol": { id: "gpt-5.6-sol", type: "chat", ...metadata, maxTokens: 7000 },
    },
  }));
  const sdk = "node_modules/@earendil-works/pi-coding-agent";
  await put(sdk + "/package.json", '{"type":"module","exports":"./index.js"}');
  await put(sdk + "/core/extensions/loader.js",
    "export const loadExtensions = async () => ({ extensions: [] });");
  await put(sdk + "/index.js", `
    import { readFileSync } from "node:fs";
    const api = ${JSON.stringify(api)};
    const provider = ${JSON.stringify(provider)};
    const bundled = JSON.parse(readFileSync(new URL(
      "../pi-ai/dist/providers/data/openai-codex.json", import.meta.url
    )))[api];
    export const ModelRuntime = {
      async create({ modelsPath, refreshOnCreate }) {
        if (refreshOnCreate !== false) throw new Error("Credential refresh was enabled");
        const custom = modelsPath
          ? JSON.parse(readFileSync(modelsPath)).providers[provider].models : [];
        const models = new Map([...Object.values(bundled), ...custom].map(row => [
          row.id, { provider, api, ...row },
        ]));
        models.delete(${JSON.stringify(unavailable)});
        return { getModel: (owner, id) => owner === provider ? models.get(id) : undefined };
      },
    };
    export const SettingsManager = { inMemory: value => value };
    export const SessionManager = {
      open(file) {
        const entries = [];
        return {
          file, getBranch: () => entries, getEntries: () => entries,
          buildContextEntries: () => entries,
          appendCustomEntry: (customType, data) => entries.push({ type: "custom", customType, data }),
        };
      },
    };
    export const defineTool = tool => tool;
    export const sessionEntryToContextMessages = entry => entry.type === "message" ? [entry.message] : [];
    export const createExtensionRuntime = () => ({});
    export const discoverAndLoadExtensions = () => ({ extensions: [] });
    export async function createAgentSession({ model, sessionManager }) {
      if (model.id === ${JSON.stringify(sdkError)}) throw new Error(${JSON.stringify(marker)});
      const entries = sessionManager.getEntries();
      let count = 0;
      return { session: {
        model: model.id === ${JSON.stringify(refused)} ? undefined : model,
        sessionFile: sessionManager.file, agent: {},
        get messages() { return entries.filter(entry => entry.type === "message").map(entry => entry.message); },
        thinkingLevel: "medium", isStreaming: false,
        getActiveToolNames: () => [],
        setActiveToolsByName() {},
        async prompt(text) {
          const expectsContext = text.startsWith("Review the project note.");
          for (const [section, expected] of [
            ["EASYICU_ATTACHED_SKILLS_V1", "Summarize the fixture note."],
            ["EASYICU_MENTIONED_OBJECTS_V1", "Synthetic note excerpt."],
          ]) {
            if (text.includes(section) !== expectsContext || text.includes(expected) !== expectsContext) {
              throw new Error("Provider prompt attachment context did not match the fixture.");
            }
          }
          const message = { role: "user", content: text, timestamp: Date.now() };
          entries.push({ type: "message", id: "turn-" + ++count, message });
        },
        async navigateTree(id) {
          entries.splice(entries.findIndex(entry => entry.id === id));
          return { cancelled: false };
        },
        getSessionStats: () => ({ tokens: { total: 0 }, assistantMessages: 0 }),
        subscribe: () => () => {},
        async setModel(next) {
          if (next.id === ${JSON.stringify(sdkError)}) throw new Error(${JSON.stringify(marker)});
          if (next.id !== ${JSON.stringify(refused)}) this.model = next;
        },
        dispose() {},
      } };
    }
  `);
  await put("node_modules/typebox/package.json",
    '{"type":"module","exports":{".":"./index.js","./value":"./value.js"}}');
  await put("node_modules/typebox/index.js", "export const Type = new Proxy({}, {get: () => () => ({})});");
  await put("node_modules/typebox/value.js", "export const Check = () => true;");
}

test("account sidecar registers the live catalog and rejects unavailable models", { timeout: 10000 }, async () => {
  const root = await mkdtemp(join(tmpdir(), "pi-account-fixture-"));
  try {
    await fakeRuntime(root);
    const stateDir = join(root, "state");
    const child = spawn(process.execPath, [join(root, "src/main.mjs")], {
      cwd: root,
      env: {
        TMPDIR: root, EASYICU_PI_SESSION_DIR: stateDir, EASYICU_PI_MODEL: current,
        EASYICU_PI_CODEX_AUTH_FILE: join(root, marker),
        EASYICU_PI_CODEX_SESSION_SHA256: marker,
        EASYICU_PI_BASE_URL: `https://example.invalid/${marker}`,
      },
      stdio: ["pipe", "pipe", "pipe"],
    });
    const exited = once(child, "exit");
    const output = createInterface({ input: child.stdout })[Symbol.asyncIterator]();
    let requestId = 0;
    const request = async (method, params) => {
      const id = String(++requestId);
      child.stdin.write(JSON.stringify({
        protocol_version: "easyicu.pi-copilot/1", kind: "request", request_id: id, method, params,
      }) + "\n");
      for (;;) {
        const { value } = await output.next();
        assert.ok(value, "Sidecar returned no response");
        const reply = JSON.parse(value);
        if (reply.kind === "event") continue;
        if (reply.kind === "tool_request") {
          assert.equal(reply.params.name, "easyicu_inspect_workflow");
          child.stdin.write(JSON.stringify({
            protocol_version: "easyicu.pi-copilot/1", kind: "tool_response",
            request_id: reply.request_id, ok: true, result: { status: "ok" },
          }) + "\n");
          continue;
        }
        assert.equal(reply.kind, "response");
        assert.equal(reply.request_id, id);
        return reply;
      }
    };
    const create = (session_id, account_models, model) =>
      request("session.create", { session_id, account_models, model });
    const reject = (reply, reason) => {
      assert.equal(reply.ok, false);
      assert.equal(reply.error.code, "pi_session_model_unavailable");
      assert.equal(reply.error.details.reason_code, reason);
      assert.equal(JSON.stringify(reply).includes(marker), false);
    };
    try {
      for (const bad of [undefined, null, [], [""], [7], [current, current], [current, "bad model"]]) {
        reject(await create("invalid", bad), "account_catalog_invalid");
      }
      reject(await create("invalid", [older], current), "model_not_in_account_catalog");
      assert.deepEqual(await readdir(stateDir), []);

      const first = await create("first", [current, older]);
      assert.equal(first.ok, true, first.error?.message);
      assert.deepEqual(first.result.model, { provider, id: current });
      const [privateDir] = (await readdir(stateDir)).filter(name => name.startsWith(".account-models-"));
      const file = join(stateDir, privateDir, "models.json");
      assert.deepEqual(JSON.parse(await readFile(file, "utf8")), {
        providers: { [provider]: {
          baseUrl: "https://chatgpt.com/backend-api", api,
          models: [older, current].map(id => ({ id, name: id, ...metadata })),
        } },
      });
      assert.equal((await stat(file)).mode & 0o777, 0o600);
      assert.deepEqual(await readdir(dirname(file)), ["models.json"]);

      const second = await create("second", [older, current]);
      assert.equal(second.result.model.id, current);
      const switchTo = (model, account_models) =>
        request("session.set_model", { session_id: "first", model, account_models });
      reject(await switchTo(undefined, [older, current]), "model_not_in_account_catalog");
      const sentinel = join(root, "sentinel");
      if (process.platform !== "win32") {
        await writeFile(sentinel, "unchanged");
        await rm(file);
        await symlink(sentinel, file);
      }
      const switched = await switchTo(later, [later, current]);
      assert.equal(switched.result.model.id, later);
      if (process.platform !== "win32") assert.equal(await readFile(sentinel, "utf8"), "unchanged");
      const refreshed = JSON.parse(await readFile(file, "utf8")).providers[provider].models;
      assert.deepEqual(refreshed.map(row => [row.id, row.maxTokens]), [[current, 9000], [later, 7000]]);
      reject(await switchTo(unavailable, [current, later, unavailable]), "account_model_lookup_failed");
      reject(await create("unloadable", [unavailable], unavailable), "account_model_lookup_failed");
      reject(await create("refused", [refused], refused), "account_model_start_failed");
      reject(await switchTo(refused, [refused]), "account_model_switch_failed");
      reject(await create("sdk-error", [sdkError], sdkError), "account_model_start_failed");
      reject(await switchTo(sdkError, [sdkError]), "account_model_switch_failed");

      const registry = join(root, registryPath);
      const validRegistry = await readFile(registry);
      await writeFile(registry, "{");
      reject(await switchTo(current, [current]), "account_registry_load_failed");
      await writeFile(registry, validRegistry);
      assert.equal((await create("retry", [current])).result.model.id, current);
      assert.equal((await request("session.state", { session_id: "first" })).result.model.id, later);
      assert.equal((await request("session.state", { session_id: "second" })).result.model.id, current);

      const session_id = "context-fixture";
      const opened = await request("session.create", {
        session_id, account_models: [current], model: current,
      });
      assert.equal(opened.ok, true, opened.error?.code);
      const message = "Review the project note.";
      const skill = {
        skill: "fixture-skill", digest: "a".repeat(64), authority: "user_advisory_only",
        instructions: "Summarize the fixture note.",
      };
      const mention = {
        reference: { kind: "file", id: "fixture-note", digest: "b".repeat(64) },
        object: { kind: "file", excerpt: "Synthetic note excerpt." },
      };
      const args = {
        session_id, message, message_origin: "typed",
        attached_skill_context: [skill], mentioned_objects: [mention],
      };
      const supplied = await request("session.prompt", args);
      assert.equal(supplied.ok, true, supplied.error?.code);
      const [turn] = supplied.result.transcript;
      assert.equal(turn.content[0].text, message);
      const replay = { ...args, user_entry_id: turn.entry_id };
      for (const [key, value, code] of [
        ["attached_skill_context", [skill, skill], "skill_attachment_invalid"],
        ["attached_skill_context", null, "skill_attachment_invalid"],
        ["mentioned_objects", [{ reference: mention.reference }], "mention_invalid"],
        ["mentioned_objects", null, "mention_invalid"],
      ]) {
        for (const [method, params] of [["session.prompt", args], ["session.regenerate", replay]]) {
          const result = await request(method, { ...params, [key]: value });
          assert.equal(result.error?.code, code);
        }
        assert.deepEqual((await request("session.state", { session_id })).result.transcript, [turn]);
      }
      const regenerated = await request("session.regenerate", replay);
      assert.equal(regenerated.ok, true, regenerated.error?.code);
      assert.equal(regenerated.result.transcript[0].content[0].text, message);
      const laterTurn = await request("session.prompt", {
        session_id, message: "A separate question.", attached_skill_context: [], mentioned_objects: [],
      });
      assert.equal(laterTurn.ok, true, laterTurn.error?.code);
    } finally {
      child.stdin.end();
      await exited;
    }
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
