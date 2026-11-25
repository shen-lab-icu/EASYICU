const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("the runner nudge preserves recovery guidance and asks for endpoint coverage", () => {
    const runner = fs.readFileSync(path.join(__dirname, "../../tools/pi_engine/pi_runner.mjs"), "utf8");
    const nudge = runner.match(/const INCOMPLETE_NUDGE\s*=\s*([\s\S]*?);[ \t]*$/m)?.[1] ?? "";
    assert.match(nudge, /pe_sandbox_run_python/);
    assert.match(nudge, /pe_literature_search/);
    assert.match(nudge, /citation_keys/);
    assert.match(nudge, /for each id in endpoints\.open or endpoints\.substituted, estimate it or record it not_estimable with a reason code/i);
});
