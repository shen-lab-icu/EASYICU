# Codex Executable Path API (X19)

Backend contract for mounting the Codex executable picker in **Settings → Model** and **first-run wizard step 1** (`le_firstrun3`).

## Setting & Resolution Order
- Store: `webserver_settings.json` key `codex_executable_path` (`string | null`, default `null`; hidden and blocked when `EASYICU_HOSTED=1`).
- Order: `EASYICU_CODEX_EXECUTABLE` env > `codex_executable_path` setting > bundled binary > ChatGPT app > `PATH` > installed/login-shell. When `codex_executable_path` is empty, default resolution is unchanged.
- Path normalization: trims whitespace, strips one matching quote pair (`"..."` / `'...'`), supports spaces and Windows `.exe` paths, requires an absolute path.

## Endpoints
| Method & Path | Body | Success (`200`) | Failure |
|---|---|---|---|
| `POST /api/settings/codex-path/validate` | `{"path": "..."}` | `{"code": "<code>", "version": "<str>\|null"}` | `403` when hosted |
| `POST /api/settings/codex-path` | `{"path": "..."}` | `{"code": "ok", "version": "<str>"}` | `400 {"detail": {"code": "<code>", "version": null}}`; `403` hosted |
| `POST /api/settings/codex-path/clear` (also `DELETE /api/settings/codex-path`) | none | `{"code": "ok", "version": null}` | `403` when hosted |

Responses return `code` and `version` only; paths and environment values are never echoed. Read the saved path from `GET /api/settings` (`codex_executable_path`). Setting or clearing stops cached App Server runtimes so the next call uses the new path.

## Result Codes & Bilingual Message Keys
| Code | Message key | en | zh |
|---|---|---|---|
| `ok` | `codexPath.ok` | Codex executable verified (`{version}`). | 已验证 Codex 可执行文件（`{version}`）。 |
| `not_found` | `codexPath.notFound` | File not found. Enter the full path to `codex`. | 未找到文件，请输入 `codex` 的完整路径。 |
| `not_executable` | `codexPath.notExecutable` | Path is not an executable file. | 该路径不是可执行文件。 |
| `no_version` | `codexPath.noVersion` | Program did not report a Codex version via `--version`. | 程序未能通过 `--version` 返回有效版本。 |
| `timeout` | `codexPath.timeout` | Version check timed out after 5 seconds. | 版本检查超时（超过 5 秒）。 |
| `codex_auth_executable_setting_invalid` | `codexPath.settingInvalid` | Saved Codex path is no longer valid. Update or clear it in Settings. | 已保存的 Codex 路径已失效，请在设置中更新或清除。 |
