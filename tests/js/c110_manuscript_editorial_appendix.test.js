'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

test('the article renders editorial items in a dedicated escaped list', () => {
  const assets = path.resolve(__dirname, '../../src/easyicu/webserver/static/js');
  const window = { t: english => english, icon: () => '' };
  const context = vm.createContext({ window, Intl });
  for (const file of ['database-names.js', 'html-escape.js', 'screens-agent-report-reader.js']) {
    vm.runInContext(fs.readFileSync(path.join(assets, file), 'utf8'), context);
  }
  const article = window.AGENT_REPORT_READER.manuscriptProvenanceView({
    article_blocks: [
      { kind: 'paragraph', segments: [{ kind: 'text', text: 'The device was calibrated.' }] },
      { kind: 'editorial_appendix', title: 'Items for review', notice: 'Draft for review.',
        items: ['Verify the seal <mark>.'] },
    ],
  }, { artifactTable: () => '', manuscriptUnavailable: () => false });
  assert.match(article, /<aside class="gpi-editorial-appendix">[\s\S]*?<ul><li>Verify the seal &lt;mark&gt;\.<\/li><\/ul><\/aside>/);
  assert.doesNotMatch(article.split('<aside class="gpi-editorial-appendix">')[0], /Verify the seal/);
});
