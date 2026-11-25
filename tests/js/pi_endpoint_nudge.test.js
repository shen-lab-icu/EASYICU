const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

test("the workflow prompt explains open and substituted endpoint recovery", () => {
  const prompt = fs.readFileSync(
    path.resolve(__dirname, "../../src/easyicu/pi_engine/system_prompt.md"),
    "utf8",
  );
  const skill = fs.readFileSync(
    path.resolve(__dirname, "../../src/easyicu/pi_engine/skills/easyicu-deliverables.md"),
    "utf8",
  );
  assert.match(skill, /completed_not_estimable/);
  assert.match(prompt, /for each id in endpoints\.open or endpoints\.substituted, estimate it or record it not_estimable with a reason code/);
});
