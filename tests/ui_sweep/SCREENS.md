# EasyICU Web UI Screen Inventory (`tests/ui_sweep/SCREENS.md`)

This document inventories every screen, sub-route, desktop default viewport, UI state, unreachable state, and automated layout-check ignore rule used by `tests/ui_sweep`.

## Desktop App Default Window Size

Source: `desktop/src-tauri/tauri.conf.json` (`app.windows[0]`, label `main`, title `EasyICU`):
- **Default size**: `1440x940` (`width: 1440`, `height: 940`)
- **Minimum size**: `1080x680` (`minWidth: 1080`, `minHeight: 680`)
- **Resizable**: `true`, **Centered**: `true`

Sweep viewports:
1. `1280x800` (standard laptop)
2. `1440x900` (wide laptop)
3. `1440x940` (Tauri desktop default from `tauri.conf.json`)
4. `1024x700` (compact desktop, near `minWidth`/`minHeight`)

## Registered Screens & Sub-Routes

All static JS screen registrations (`S.<name> = {` in `src/easyicu/webserver/static/js/screens-*.js`) and hash routes from `app.js` and `tools/web_ui_audit_routes.py`:

| Screen ID | JS Registration File | Hash Route | Sub-Routes / Sections |
|---|---|---|---|
| `guided` | `screens-guided.js` | `/#guided` (also default `/` and aliases `#home`, `#entry`, `#agent`, `#assistant`, `#studies`) | Home entry (`.gpi-entry-home` / connect wall `[data-gpi-connection-page]`), project workspace (selected draft project with rail conversations), active conversation view |
| `dictionary` | `screens-dict.js` | `/#dictionary` | Default variables/concepts list (`data-dict-view="concepts"`) |
| `dictionary/studies` | `screens-dict-studies.js` (hosted by `dictionary`) | `/#dictionary/studies` (alias `#datamap`) | Study types / database-capability map (`[data-dst-root]`) |
| `dictionary/tables` | `screens-dict-tables.js` (hosted by `dictionary`) | `/#dictionary/tables` | Source tables & schema browser (`[data-dict-tables]`) |
| `extraction` | `screens-extraction.js` | `/#extraction` (alias `#icd` for cohort step) | Modules/features selection, cohort definition & export target |
| `patient` | `screens-viz-patient.js` | `/#patient` | Patient review source selector, overview, feature matrix, table preview |
| `cohort` | `screens-viz-cohort.js` | `/#cohort` (aliases `#audit`, `#sofareclass`) | Cohort statistics source selector, group contrast, survival & SOFA charts |
| `crossdb` | `screens-viz.js` | `/#crossdb` | Cross-database comparison source registry & comparison view |
| `skills` | `screens-skills.js` | `/#skills` | Research workflows, Skills catalog, Modules/tools tabs |
| `settings` | `screens-settings.js` | `/#settings` | Single scrollable page with jump sections: `set-language`, `set-storage`, `set-workspace`, `set-research-agent`, `set-capabilities`, `set-privacy`, `set-keys`, `set-account`, `set-about` |
| `tutorial` | `screens-help.js` | `/#tutorial` (alias `#help`) | Onboarding guide, workflow demo trigger, what's-new & update notice |

## Screen × State Matrix

Every screen is evaluated across its reachable states in both `zh` and `en` (switched via `POST /api/settings {"language": ...}` and `localStorage["easyicu_lang"]`). Error and loading states are produced via Playwright route interception (`page.route(...)`), never by modifying product code.

| Screen | `empty` | `loaded` | `long_text` | `error` | `loading` | Unreachable / Unswept States & Why |
|---|---|---|---|---|---|---|
| `guided` (home) | Fresh `EASYICU_HOME` (unauthenticated connect wall `[data-gpi-connection-page]`) and post-`[data-gpi-connect-later]` entry home (`Start an ICU research task`, 0 projects) | Seeded synthetic project opened in Guided rail with ≥32 bound conversations (`PiSessionRecord`) and `pi/status` ready (`runtime.shell_ready=true`) | Seeded project + ≥32 conversations carrying ≥80-char zh and en titles in the rail & project header | Intercept `/api/guided/drafts/list*` with HTTP 500 | Hold `/api/guided/drafts/list*` pending via `page.route(...)` until after capture (aborted on close) | Live streaming LLM turn & active conversation transcript replay via `GET /api/copilot/pi/sessions/{id}` require the external `pi` gateway binary (`pi_gateway_not_installed` returns 503 in offline test environments); conversation list and project workspace are fully exercised, while live agent execution is not run in offline sweeps. |
| `dictionary` | Filtered concept search with zero matches (typing a non-matching synthetic query into `#dictionary` search input) | Full concept catalog loaded from `/api/catalog` with all declared DB chips (`miiv`, `mimic`, `eicu`, `aumc`, `hirid`, `sic`, `nwicu`, `zhejiang_eicu`, `jinhua`, `zigong`) | Search `"crea"` on `"全部"` so the category column (`实验室-生化`, `SOFA-2 评分`) remains visible beside long DB chip names (`zhejiang_eicu`, `jinhua`, `zigong`) | Intercept `/api/catalog*` with HTTP 500 | Hold `/api/catalog*` pending until after capture | None (all 5 states reachable). |
| `dictionary/studies` | Intercept `/api/data-map*` with `{studies: []}` | Loaded from `/api/data-map` (includes long study descriptions across viewports) | Covered by `loaded` (read-only static capability map; no user-editable text fields) | Intercept `/api/data-map*` with HTTP 500 | Hold `/api/data-map*` pending until after capture | Dedicated separate `long_text` state omitted because the study capability matrix is server-defined static metadata already tested across all 4 viewports in `loaded`. |
| `dictionary/tables` | Filter table search (`[data-dtb-filter]`) to non-matching synthetic string | Loaded from `/api/catalog/source-map/*` | Covered by `loaded` (read-only table/column schema metadata) | Intercept `/api/catalog/source-map/*` with HTTP 500 | Hold `/api/catalog/source-map/*` pending until after capture | Dedicated separate `long_text` state omitted because table/column identifiers are server-defined schema metadata already tested across all 4 viewports in `loaded`. |
| `extraction` | N/A in seeded session (`loaded` + `long_text` share synthetic registry; empty registry covered on `patient`/`cohort`/`crossdb`) | Seeded home with 3 registered synthetic sources (`zhejiang_eicu`, `mimic_iv_demo`, `synthetic_long_database_identifier_40chr`) | Long synthetic export directory path & 40-char DB label displayed | Intercept `/api/catalog*` with HTTP 500 | Hold `/api/catalog*` pending until after capture | Running a real extraction job requires raw MIMIC/eICU source tables; excluded by synthetic-only rule. |
| `patient` | Intercept `/api/workspaces/registry*` with `{ok: true, sources: []}` | Seeded home with 3 registered synthetic sources (incl. 40-char DB label) listed in source picker | Covered by `loaded` (40-char DB label already seeded in source picker) | Intercept `/api/workspaces/registry*` with HTTP 500 | Hold `/api/workspaces/registry*` pending until after capture | Full patient-level time-series trajectory drilldown requires real or multi-table prepared ICU parquet exports; excluded to keep the sweep 100% synthetic/zero-patient-row. |
| `cohort` | Intercept `/api/workspaces/registry*` with `{ok: true, sources: []}` | Seeded home with registered synthetic sources (incl. 40-char DB label) | Covered by `loaded` (40-char DB label already seeded) | Intercept `/api/workspaces/registry*` with HTTP 500 | Hold `/api/workspaces/registry*` pending until after capture | Full survival/SOFA statistical plots require prepared cohort parquet exports; excluded to keep sweep synthetic-only. |
| `crossdb` | Intercept `/api/workspaces/registry*` with `{ok: true, sources: []}` (`NO DATA LOADED`) | Seeded home with 3 registered synthetic sources (`zhejiang_eicu`, `mimic_iv_demo`, `synthetic_long_database_identifier_40chr`) | Long 40-char synthetic DB label rendered in cross-DB source list | Intercept `/api/workspaces/registry*` with HTTP 500 | Hold `/api/workspaces/registry*` pending until after capture | Multi-database raw distribution charts require real multi-DB exports; excluded to keep sweep synthetic-only. |
| `skills` | Filter skills (`[data-sk-search]`) with non-matching synthetic query | Workflows, skills, and modules loaded from `/api/capabilities` & `/api/capabilities/research-workflows` | Covered by `loaded` (bundled capability descriptions across all 4 viewports) | Intercept `/api/capabilities*` with HTTP 500 | Hold `/api/capabilities*` pending until after capture | Dedicated `long_text` state omitted because capability cards are server-defined catalog text already rendered in `loaded`. |
| `settings` | N/A in seeded session (single scrollable settings form with seeded synthetic values) | Seeded settings (`ai_enabled: true`, custom synthetic `data_dir`/`project_dir`, registered sources) | Long synthetic paths (≥80 chars) in storage & workspace inputs; scrolled to inspect lower sections (`set-language` through `set-about`) | Intercept `/api/settings*` with HTTP 500 | Hold `/api/settings*` pending until after capture | Live Codex OAuth / OpenRouter credential login requires external network credentials; not exercised in offline sweep. |
| `tutorial` | N/A (static onboarding guide) | Loaded onboarding guide + `/api/help/whats-new` | Covered by `loaded` across all 4 viewports (incl. compact `1024x700`) | Intercept `/api/help/whats-new*` with HTTP 500 | Hold `/api/help/whats-new*` pending until after capture | `empty` state is not reachable because tutorial guide content is bundled static HTML/JS independent of backend data. |

## Automated Check Ignore Rules

Every ignore rule is documented here so findings stay high-signal without masking real defects:

1. **`text_overlap`** (pairwise visible text-leaf `getBoundingClientRect` intersection ≥ 4 px²):
   - Ignore pairs where one element is an ancestor/descendant of the other (`a.contains(b) || b.contains(a)`).
   - Ignore hidden/screen-reader-only elements (`display: none`, `visibility: hidden`, `opacity === 0`, `[hidden]`, `width <= 1 && height <= 1`, `.sr-only`, `.shell-sr-only`) and closed disclosure contents (`details:not([open])` descendants outside `<summary>`).
   - Ignore elements clipped completely out of sight by an `overflow: hidden/clip/scroll/auto` ancestor (`visibleRect` area = 0).
   - Ignore pairs inside `<svg>` (chart/icon labels managed by ECharts/SVG geometry) and native `<select>` / `<option>` internals.
   - Ignore intentional overlay backdrops/modals (`[role="dialog"]`, `.modal`, `[data-gpi-connect-backdrop]`, `[data-guided-startup-shield]`) overlapping background content underneath them — pairs are only compared when both elements share the same modal/overlay layer.
   - **Never** ignore sibling table cells, chips, badges, or category labels (so defect (b), DB chips overlapping category labels, is always flagged).

2. **`horizontal_overflow`** (`scrollWidth > clientWidth + 1`):
   - Ignore elements with `overflow-x: hidden` or `clip` that intentionally truncate text via `text-overflow: ellipsis` (those are tracked separately under `truncated_title` for headings/titles, or `clipped_text` via `audit_web_fit.JS` when truncated without ellipsis).
   - Ignore explicitly scrollable wide-content wrappers by design: `.dst-scroll`, `.dtb-scroll`, `pre`, `code`, `.table-wrap`, `.code-block` when their computed `overflow-x` is `auto` or `scroll` AND they are not inside fixed chrome (`.gd-rail`, `nav`, `header`, `.gpi-conversations-heading`).
   - **Never** ignore document-level overflow (`document.documentElement.scrollWidth > window.innerWidth + 1`) or overflow inside `.gd-rail` / `.gpi-conversations-heading` / `.gpi-conversations-main`.

3. **`chrome_scrollbar`** (unexpected scrollbars on fixed chrome — defect (a) class):
   - Inspects fixed navigation/rail/header containers: `.gd-rail`, `.gpi-global-nav`, `.gpi-conversations-main`, `.gpi-conversations`, `.gpi-conversations-heading`, `.eudata-rail`, `.euh-rail`, `header`, `.gpi-head`.
   - Flags **any** horizontal scrollbar (`scrollWidth > clientWidth + 1`) on rail/header chrome, AND flags vertical scrollbars (`scrollHeight > clientHeight + 1`) on fixed top headers or the outer `.gd-rail` container itself (vertical scroll inside an explicitly designated scrollable inner list `<nav>` is expected when 30+ conversations exist, whereas horizontal scroll on `.gpi-conversations-main` or outer `.gd-rail` scrolling is flagged as a defect).

4. **`truncated_title`** (warning-level):
   - Inspects headings (`h1, h2, h3, h4`), rail section headings (`.gpi-conversations-heading`, `.gd-rail-heading`, `.gd-project-heading`, `.gpi-head-title`, `.euh-title`), and nav tab headers where `scrollWidth > clientWidth + 1` (whether clipped or with `text-overflow: ellipsis`).

5. **`outside_viewport`**:
   - Flags visible interactive controls (`button, a, input, select, textarea`) or text leaves whose bounding box lies completely off the left/top edge (`right < 0 || bottom < 0`) or extends past the reachable horizontal scroll extent (`left >= Math.max(window.innerWidth, document.documentElement.scrollWidth)`), excluding off-screen `.sr-only` / `.shell-sr-only` accessibility nodes and collapsed/hidden drawers.

6. **`empty_page`** (defect (c) class):
   - Locates the primary main content container (`.gd-conv`, `.eudata-main`, `.eusk-main`, `.euh-settings-main`, `.euh-help-main`, `main`, `#app`).
   - Flags if the visible main content region has `< 10` non-whitespace characters AND `0` visible interactive controls (`button, input, textarea, select, a`) beyond navigation chrome (excluding the intentional `loading` state while the startup shield is active).

7. **`console_error` & `network_error`**:
   - Records `console.error`, uncaught `pageerror`, and HTTP `>= 400` responses / failed requests.
   - Excludes URLs deliberately intercepted to return HTTP 500 in the `error` state, and excludes `/api/copilot/pi/sessions/*` 503 (`pi_gateway_not_installed`) only when documented in offline mode (still counted in raw summary if unexpected on non-session routes).

8. **`axe_violation`**:
   - Runs vendored `axe-core` 4.14.1 (`axe.min.js`, verified against pinned sha256 `29348999450cdf2849a8e70b7912fc2da85a849da39c0d0d5394f51d4a9ed95c`).
   - Keeps only `impact in {"serious", "critical"}` violations.
