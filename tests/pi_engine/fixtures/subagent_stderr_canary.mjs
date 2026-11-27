import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';
const [modules, extension] = process.argv.slice(2);
registerHooks({ resolve(spec, ctx, next) {
  if (/^(?:@earendil-works\/|typebox$)/.test(spec))
    ctx = { ...ctx, parentURL: pathToFileURL(modules + '/probe.mjs').href };
  return next(spec, ctx);
}});
let tool;
(await import(pathToFileURL(extension).href)).default({on() {}, registerTool(t) {tool = t;}});
const result = await tool.execute('call_pm7_stub_0', {agent: 'analyst', task: 'Synthetic probe'},
                                  undefined, undefined, {cwd: process.cwd()});
console.log(JSON.stringify({failed: result.details.isError, text: result.content[0].text}));
