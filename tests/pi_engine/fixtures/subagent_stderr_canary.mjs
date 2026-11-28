import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';
const [modules, extension, mode = 'single'] = process.argv.slice(2);
registerHooks({ resolve(spec, ctx, next) {
  if (/^(?:@earendil-works\/|typebox$)/.test(spec))
    ctx = { ...ctx, parentURL: pathToFileURL(modules + '/probe.mjs').href };
  return next(spec, ctx);
}});
let tool;
(await import(pathToFileURL(extension).href)).default({on() {}, registerTool(t) {tool = t;}});
const task = {agent: 'analyst', task: 'Synthetic probe'};
const params = mode === 'single' ? task : { [mode]: [task] };
const result = await tool.execute('call_pm7_stub_0', params,
                                  undefined, undefined, {cwd: process.cwd()});
console.log(JSON.stringify({failed: result.details.isError, text: result.content[0].text}));
