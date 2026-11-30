# ICU Data Root Resolver & Candidates API (X70-X75)

EasyICU never auto-selects implicit data directories (`~/data`, `/data`, `./data`)
or historical OS app-data folders (`~/Library/Application Support/easyicu`,
`%LOCALAPPDATA%/easyicu`, `%APPDATA%/easyicu`, `$XDG_DATA_HOME/easyicu`,
`~/.local/share/easyicu`).

## Python API (`easyicu.runtime.data_root`)

- `resolve_data_root(path=None, db=None, admitted=(), cfg=None, env=None, allow=None, exists=True)`
  Resolves strictly in precedence order:
  1. Explicit `path` (`origin="explicit"`) — fails closed on invalid/missing path.
  2. `EASYICU_DATA_PATH` env override (`origin="env"`) — fails closed if invalid.
  3. Already admitted source registrations (`origin="admitted_registration"`).
  4. Confirmed settings directory `cfg` (`origin="settings"`).
  Returns `{"path": Path, "origin": str, "database": str | None}` or `None`.
- `require_data_root(path=None, **kw)` raises `DataRootError` with code `data_root_not_configured` when unset.
- `historical_os_data_roots(system=None, home=None, env=None)` — returns historical OS picker roots (read-only).
- `discover_data_root_candidates(database=None, roots=None, admitted=(), allow=None)` — bounded depth-2 read-only scan.

## HTTP Picker Candidates API (`le_firstrun3` consumer)

- `GET /api/data/candidates?database=<optional>`
- Read-only; never creates folders, registers sources, or auto-selects (`selected: null`).
- Response:
  `{"ok": true, "selected": null, "candidates": [{"path", "origin", "database", "database_label", "parquet_count", "csv_count", "admitted"}]}`
- Privacy: returns recognised database labels and table counts only (no file lists, no row reads).
- Hosted mode (`EASYICU_HOSTED=1`) returns `candidates_unavailable_hosted` with empty candidates. Configured sources remain available through their existing entry points.
- Existing users: admitted registrations in `webserver_sources.json` continue resolving without migration.
