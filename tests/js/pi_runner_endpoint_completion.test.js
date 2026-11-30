const assert = require("node:assert/strict");
const { spawnSync } = require("node:child_process");
const path = require("node:path");
const test = require("node:test");

const fakeSession = `
  export class DefaultResourceLoader {
    async reload() {}
    getExtensions() { return { extensions: [] }; }
  }
  export const SettingsManager = { inMemory: () => ({}) };
  export const SessionManager = { inMemory: () => ({}) };
  export const ModelRuntime = {
    create: async () => ({ registerProvider() {}, getModel: () => ({}) }),
  };
  export async function createAgentSession({ customTools }) {
    const messages = [];
    let prompts = 0;
    return { session: {
      messages,
      async prompt() {
        await customTools[0].execute("call", {});
        messages.push({ role: "assistant", stopReason: "stop" });
        prompts += 1;
      },
      dispose() { process.stdout.write(String(prompts)); },
    } };
  }
`;

const fakeFs = `
  import fs from "node:fs";
  export default { ...fs, readFileSync(target, ...options) {
    if (target === "/pi_engine/tool_catalog.json") {
      return JSON.stringify([{ name: "pe_export_package", parameters: {} }]);
    }
    if (target === "/pi_engine/system_prompt.md") return "Synthetic session.";
    return fs.readFileSync(target, ...options);
  } };
`;

const fakeHttp = `
  import { EventEmitter } from "node:events";
  export default { request(options, callback) {
    const request = new EventEmitter();
    request.end = () => {
      const response = new EventEmitter();
      callback(response);
      response.emit("data", Buffer.from(process.env.SYNTHETIC_EXPORT_RESPONSE));
      response.emit("end");
    };
    return request;
  } };
`;

function runWithExport(response) {
  const sources = {
    "@earendil-works/pi-coding-agent": fakeSession,
    "node:fs": fakeFs,
    "node:http": fakeHttp,
  };
  const hook = `
    import { registerHooks } from "node:module";
    const sources = ${JSON.stringify(sources)};
    registerHooks({ resolve(specifier, context, next) {
      if (context.parentURL?.endsWith("/pi_runner.mjs") && sources[specifier]) {
        const url = "data:text/javascript," + encodeURIComponent(sources[specifier]);
        return { url, shortCircuit: true };
      }
      return next(specifier, context);
    } });
  `;
  const runner = path.resolve(__dirname, "../../tools/pi_engine/pi_runner.mjs");
  const { status, stdout, stderr } = spawnSync(
    process.execPath,
    ["--import", "data:text/javascript," + encodeURIComponent(hook), runner],
    {
      encoding: "utf8",
      input: "Synthetic session.",
      env: {
        ...process.env,
        PI_ENGINE_SUBAGENTS: "0",
        EASYICU_PI_SUBAGENT_EXTENSIONS: "",
        EASYICU_PI_TOOL_CATALOG: "/pi_engine/tool_catalog.json",
        PI_ENGINE_MAX_NUDGES: "1",
        SYNTHETIC_EXPORT_RESPONSE: JSON.stringify(response),
      },
    },
  );
  assert.equal(status, 0, stderr);
  return stdout;
}

test("runner ends on completed_not_estimable using the export feedback", () => {
  const response = {
    status: "ok",
    data: { analysis_status: "completed_not_estimable" },
    metadata: { analysis_status: "not_completed" },
  };
  assert.equal(runWithExport(response), "1");
});

test("runner retries an incomplete export despite metadata claiming completion", () => {
  const response = {
    status: "ok",
    data: { analysis_status: "not_completed" },
    metadata: { analysis_status: "completed" },
  };
  assert.equal(runWithExport(response), "2");
});
