/* Large-catalog Skill Hub contract: truthfully render the actual registry. */
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
global.window = global;
global.t = en => en;
global.icon = () => '';
global.EU_HTML = { esc: value => String(value ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;') };
global.SCREENS = {};
global.EU_CAPABILITIES = { capabilities: { publication_skills: { enabled: true, items: [] } } };
global.EU_EXTENSIONS = { activation_sha256: 'a'.repeat(64), skills: Array.from({ length: 81 }, (_, i) => ({
  name: `skill-${String(i + 1).padStart(2, '0')}`,
  description: `A reviewed workflow for topic ${i + 1}.`,
  category: i % 2 ? 'Clinical Research' : 'Literature',
  digest: String(i % 10).repeat(64), stages: ['conversation'], enabled: i % 3 !== 0,
})) };
const pendingHubIntent = new Map();
global.sessionStorage = { setItem: (key, value) => pendingHubIntent.set(key, value),
  getItem: key => pendingHubIntent.get(key) || null };
global.EU_SKILL_WORKFLOWS = {
  render: () => '<p>Workflow library</p>', payload: () => ({}),
  handle: () => false, load: async () => {},
};
global.location = { hash: '#skills' };
global.history = { pushState(_state, _unused, address) { location.hash = address; } };
require(path.resolve(process.argv[2]));
const screen = global.SCREENS.skills;
const handlers = {};
const hub = { addEventListener: (name, handler) => { handlers[name] = handler; } };
global.__euRender = () => {};
global.requestAnimationFrame = () => {};
screen.afterRender({ querySelector: selector => selector === '.eusk-shell' ? hub : null });
const click = dataset => handlers.click({ target: { closest: selector => selector === 'button' ? { dataset } : null } });
let html = screen.render();
assert.match(html, /data-sk-mode="skills"[^>]*>Skills <span>81<\/span>/);
assert.match(html, /data-sk-mode="methods"[^>]*>Modules <span>0<\/span>/);
assert.match(html, /All <span>81<\/span>/);
assert.match(html, /Mine <span>81<\/span>/);
assert.equal((html.match(/class="eusk-card /g) || []).length, 81);
assert.match(html, /data-sk-search type="search" aria-label="Search research skills"/);
click({ skMode: 'methods' });
assert.match(screen.render(), /data-sk-search type="search" aria-label="Search modules"/);
assert.equal(location.hash, '#skills/catalog/methods');
click({ skMode: 'workflows' });
assert.equal(location.hash, '#skills/catalog/workflows');
assert.match(screen.render(), /Workflow library/);
location.hash = '#skills';
assert.match(screen.render(), /data-sk-search type="search" aria-label="Search research skills"/);
location.hash = '#skills/catalog/methods';
assert.match(screen.render(), /data-sk-search type="search" aria-label="Search modules"/);
click({ skMode: 'skills' });
assert.match(html, /Import skill/);
assert.match(html, /Create with EasyICU/);
handlers.input({ target: { matches: selector => selector === '[data-sk-search]', value: 'skill-42' } });
html = screen.render();
assert.match(html, /skill-42/);
assert.doesNotMatch(html, /skill-43/);
handlers.input({ target: { matches: selector => selector === '[data-sk-search]', value: '' } });
handlers.change({ target: { matches: selector => selector === '[data-sk-hide]', checked: true } });
html = screen.render();
assert.equal((html.match(/class="eusk-card /g) || []).length, 54);
handlers.change({ target: { matches: selector => selector === '[data-sk-category]', value: 'Clinical Research' } });
html = screen.render();
assert.equal((html.match(/class="eusk-card /g) || []).length, 27);
click({ skUpload: '' });
assert.match(screen.render(), /Upload a skill/);
assert.match(screen.render(), /SKILL.md and references/);
assert.match(screen.render(), /data-sk-folder/);
click({ skCancel: '' });
click({ skCreateWith: '' });
assert.equal(global.location.hash, '#guided');
assert.match(pendingHubIntent.get('easyicu.skillHub.question'), /reusable EasyICU Skill/);
assert.equal(JSON.parse(pendingHubIntent.get('easyicu.skillHub.builder')).mode, 'create');
process.stdout.write('Skill Hub and 81-item user-skill filters passed.\n');
