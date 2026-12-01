# Desktop release process

## Publish the macOS installer script

For each `vX.Y.Z` tag, the desktop release job downloads the smoked installer
artifacts from that tag's build, verifies their build receipts against the tag
commit, and stages the installers and `SHA256SUMS.txt` in the release directory.
The macOS Apple Silicon artifact `EasyICU-macos-arm64` contains
`EasyICU_X.Y.Z_aarch64.dmg`. The Intel artifact `EasyICU-macos-x64` supplies
`EasyICU_X.Y.Z_x86_64.dmg` for tags that include the Intel build.

Copy `scripts/install_macos.sh` from the tag checkout into that release directory
as `install_macos.sh`. Append its SHA-256 to `SHA256SUMS.txt` as a lowercase
digest, two spaces, and `install_macos.sh`. Keep the checksum entry for each
published DMG, keyed by its exact release asset filename. Include the script,
checksum file, DMGs, Windows installer, and any generated updater assets in the
same `gh release create --draft` call. Keep `v0.*` tags marked as pre-releases.
Check the draft assets before publishing through the
[release checklist](release_checklist.md).

## Install from a published release

Run this in Terminal for the latest stable release.

```bash
curl -fsSL https://github.com/shen-lab-icu/EASYICU/releases/latest/download/install_macos.sh | bash
```

While only previews are available, replace both instances of `vX.Y.Z` with a
published tag that includes the installer script.

```bash
curl -fsSL https://github.com/shen-lab-icu/EASYICU/releases/download/vX.Y.Z/install_macos.sh | bash -s -- --version vX.Y.Z
```

To select the most recent pre-release automatically, load the script from a
published tag and pass `--prerelease` in place of `--version vX.Y.Z`. Add
`--dry-run` to print the plan without downloading installer assets. The installer
uses the native architecture under Rosetta, verifies the matching DMG using
`SHA256SUMS.txt`, and uses `~/Applications` if `/Applications` is unwritable.

## Enable platform signing when credentials are available

The signing steps are dormant until all secrets for the corresponding platform
are present. Add them after the platform build and before the smoke test. The
[optional signing recipe](release_checklist.md#optional-desktop-signing) includes
the command sequences and build receipt refresh.

- For each macOS architecture, require `APPLE_CERTIFICATE`,
  `APPLE_CERTIFICATE_PASSWORD`, `APPLE_ID`, `APPLE_TEAM_ID`, and
  `APPLE_APP_PASSWORD`. Import the Developer ID Application certificate into a
  temporary keychain. Sign nested code and the app with hardened runtime and
  the required entitlements. Verify the signature, notarize and staple the app,
  rebuild the DMG from the stapled app, then sign, notarize, staple, and validate
  the DMG. Remove the temporary keychain and certificate. If updater signing
  is enabled, rebuild and sign the app archive from the final stapled bundle.
- For Windows, require `WINDOWS_CERTIFICATE` and
  `WINDOWS_CERTIFICATE_PASSWORD`. Use SignTool to Authenticode-sign the final
  installer with SHA-256 and a timestamp, then verify it and remove the temporary
  PFX. If updater signing is enabled, regenerate the installer signature over
  the final signed EXE.
- Refresh each signed installer's receipt from the final bytes before its smoke
  test. Upload the smoke-tested installer and matching receipt, then generate
  `SHA256SUMS.txt` and any updater manifest from those verified release files.
