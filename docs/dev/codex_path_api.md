# Codex executable picker (X19)

Test a local executable with `POST /api/settings/codex-path/validate` and save it with
`POST /api/settings/codex-path`. Both requests take exactly `{"path":"…"}`.
Both return `{"code":"ok","version":"1.2.3"}` on success. Only Test runs
`--version`. Save checks the file and requires the same normalized path and
resolved target from the most recent successful Test in this server process.
A failed Test clears that result. The selected Windows path must end in `.exe`.

A rejection returns HTTP 400 with `{"detail":{"code":"…","version":null}}`.
The codes are `invalid_request`, `not_found`, `not_executable`, `no_version`,
`timeout`, `test_required`, and `path_unavailable`. Test accepts a leading
`codex X.Y.Z` or `codex-cli X.Y.Z` line from the combined streams. The
probe stops at 4 KiB or five seconds. Responses contain no raw probe output.

Read the saved path as `codex_executable_path` from `GET /api/settings`.
`POST /api/settings/reset` clears it along with the other local preferences.
Generic settings writes reject `codex_executable_path`. Save and reset stop
cached App Server runtimes when the stored path changes.

The administrator's `EASYICU_CODEX_EXECUTABLE` override takes priority.
An invalid saved path raises `codex_auth_executable_setting_invalid`.
The bundled, ChatGPT app, PATH, and installed or login-shell candidates remain
the default discovery order. Hosted instances refuse Test and Save with HTTP
403 and exclude the local setting from both the settings response and resolution.
