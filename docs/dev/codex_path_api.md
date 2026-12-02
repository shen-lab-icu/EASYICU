# Codex executable picker (X19)

Test a local executable with `POST /api/settings/codex-path/validate` and save it with
`POST /api/settings/codex-path`. For a manually entered path, both requests
take exactly `{"path":"…"}`.
Both return `{"code":"ok","version":"1.2.3"}` on success. Only Test runs
`--version`. Save checks the file and requires the same normalized path and
resolved target from the most recent successful Test in this server process.
A failed Test clears that result. The selected Windows path must end in `.exe`.

A rejection returns HTTP 400 with `{"detail":{"code":"…","version":null}}`.
The codes are `invalid_request`, `not_found`, `not_executable`, `no_version`,
`timeout`, `test_required`, and `path_unavailable`. Test accepts a leading
`codex X.Y.Z` or `codex-cli X.Y.Z` line from the combined streams. The
probe stops at 4 KiB or five seconds. Responses contain no raw probe output.

For a user's explicit **Find installed Codex** action, send
`{"find_installed":true}` to `POST /api/settings/codex-path/validate`. It
checks known install locations. On POSIX, if those checks miss, it asks the
account's absolute login shell to run `command -v codex`, which can load the
user's shell startup files. This lookup has a five-second timeout.
Test checks the candidate's version and returns
`{"code":"ok","version":"1.2.3","path":"…"}`. Display the returned path and
send it in the existing Save request when the user chooses to activate it.

Read the saved path as `codex_executable_path` from `GET /api/settings`.
`GET /api/settings/codex-path` returns the saved `path` (or `null`) and
the `source` in effect (`environment`, `setting`, `default`, or
`unavailable`). If discovery reaches an invalid saved path, the response
retains the path for correction and reports `unavailable`.
`POST /api/settings/codex-path` with exactly `{"clear":true}` clears only the saved
Codex path and its Test result, and returns `{"code":"ok","version":null}`.
Clear uses the same 400 error envelope as Save.
`POST /api/settings/reset` clears it along with the other local preferences.
Generic settings writes reject `codex_executable_path`. Save, Clear and reset stop
cached App Server runtimes when the stored path changes.

The administrator's `EASYICU_CODEX_EXECUTABLE` override takes priority.
Automatic discovery checks bundled Codex, then the saved path, then PATH.
An invalid saved path raises `codex_auth_executable_setting_invalid` when
discovery reaches it. When discovery finds nothing, it reports the existing
Codex-not-found error. Hosted instances refuse picker reads and writes with HTTP 403
and exclude the local setting from both the settings response and resolution.
