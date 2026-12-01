# Vendored Pi Subagent Extension

- **Source package:** `@earendil-works/pi-coding-agent`
- **Source version:** `1.6.0`
- **Source directory:** `node_modules/@earendil-works/pi-coding-agent/examples/extensions/subagent/`
- **Vendored date:** 2026-11-25

## Upstream vs Vendored SHA-256

| File | Upstream SHA-256 (pi 1.6.0) | Vendored SHA-256 | Diff summary |
|---|---|---|---|
| `README.md` | `f911b3a0d74675f2c6daa44e00ad91d92ae0254ed3053fb82eccc637330e1283` | `f911b3a0d74675f2c6daa44e00ad91d92ae0254ed3053fb82eccc637330e1283` | unchanged |
| `agents.ts` | `cc85ecd33b89aa575bea3d2a9a9da7654a6305da4de02e5041aa5342a1de29b4` | `952a5d7ebf2f3966539cc5b8e624f09092b350a7a3aba85e79458721a4b459a5` | paths only (+11 lines): discover bundled `../../agents` (or `EASYICU_PI_AGENTS_DIR`) before `~/.pi/agent/agents` |
| `index.ts` | `3b738fd10c1aaadfb5f96d0c683481faad916cd88544677efd7280eb38f425fe` | `a7b8021f7b8d1c71a500e0762f65d96ef61835be3c7a7d0d5dc0f55411b09c5c` | paths, guard default, process groups, and W5 review cap/receipt: `EASYICU_PI_CLI` path resolution in `getPiInvocation`; always prepend bundled `../guard_hook.ts` to `EASYICU_PI_SUBAGENT_EXTENSIONS` `-e` paths for spawned `pi` subprocesses; spawn each child in its own process group with `EASYICU_PI_SUBAGENT_TOOLS` and record it in the run's pid file for whole-tree cancel; cap advisory `reviewer`/`auditor` roles at 2 non-blocking rounds per session and log `review_rounds` / `review_cap_hits` in `run_receipt.json`. Local #149 changes require a verified guard hook before dispatch and preserve relative hook path resolution when a subagent uses a different working directory. Child failures expose fixed status codes to the parent provider. The writer records publication guidance after the first completed provider response. Local X166 change overlays per-session hosted guard env onto spawned child processes. |
| `agents/planner.md` | `452f21f65957753cec3b0772004209c108071be168e627fffd7191234c0ce64e` | `452f21f65957753cec3b0772004209c108071be168e627fffd7191234c0ce64e` | unchanged |
| `agents/reviewer.md` | `b5c3f13b67207e8e32de631f8cd52a373d9b956028e2f8c1fd8b737b5f239265` | `b5c3f13b67207e8e32de631f8cd52a373d9b956028e2f8c1fd8b737b5f239265` | unchanged |
| `agents/scout.md` | `3b84e8e01c6e05c8dfbff1c845c0c6371f4f16350735d4d1dbd02bfa98b1d4e6` | `3b84e8e01c6e05c8dfbff1c845c0c6371f4f16350735d4d1dbd02bfa98b1d4e6` | unchanged |
| `agents/worker.md` | `ca2b2298fcbd8bfafcfe61977dc8075001a64b9c4d8c289c3b5eaa896efe6238` | `ca2b2298fcbd8bfafcfe61977dc8075001a64b9c4d8c289c3b5eaa896efe6238` | unchanged |
| `prompts/implement-and-review.md` | `019ba4bf42d596ea03fc4564be5b2cc55a06227c95db19a4d5a5bb96697a75f9` | `019ba4bf42d596ea03fc4564be5b2cc55a06227c95db19a4d5a5bb96697a75f9` | unchanged |
| `prompts/implement.md` | `65462de33c97ac1372cfed270dad9af164605b05028c069dd4c013ff9792675b` | `65462de33c97ac1372cfed270dad9af164605b05028c069dd4c013ff9792675b` | unchanged |
| `prompts/scout-and-plan.md` | `9506399391e0d2c71826c45f26cc332175dd964465f99a8bb880e109f8ed89f4` | `9506399391e0d2c71826c45f26cc332175dd964465f99a8bb880e109f8ed89f4` | unchanged |
