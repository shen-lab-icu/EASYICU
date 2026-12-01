# EasyICU Release Checklist

This checklist is a gate, not evidence itself. Every checked item needs a
concrete command result, receipt, or artifact path. If a required item lacks
evidence, the release remains blocked or its scope and claims must be reduced.

## 1. Candidate identity and scope

- [ ] Record the release version, exact commit SHA, branch, and intended tag.
- [ ] The tag is a strict `vX.Y.Z` (no suffix such as `-preview.1` or `-rc.1`)
      and above every published app tag: the desktop update check only offers
      a non-draft release whose tag is exactly `vX.Y.Z`. A release title may
      read differently (e.g. "EasyICU v0.1"). After the v0.1.6 clinician
      preview the next release tag must be `v0.1.7` or higher; `v0.1.5` is a
      retained internal draft tag and is never reused or moved.
- [ ] Freeze a clean candidate worktree; identify any deliberately excluded
      local or concurrent changes.
- [ ] List one owner for each shipped public contract and its typed consumers.
- [ ] Confirm the PR title and description match the actual change set.
- [ ] Confirm independently reviewable workstreams were split into separate PRs.
- [ ] Record migration and rollback instructions for public API changes.

## 2. Verification

- [ ] Run direct owner, negative/fail-closed, and boundary-contract tests.
- [ ] Run the supported Python and operating-system matrix.
- [ ] Windows path tests green at the RC sha.
- [ ] Run one full exact-head CI against the frozen candidate and retain its URL
      or exported result. Focused tests do not satisfy this gate.
- [ ] Publish only when L1 pytest, L2 Playwright web E2E, and L3 desktop `release_e2e` on both macOS and Windows are all green for the exact release SHA and a tester on a real Mac has completed every applicable HUMAN tick in [RELEASE_QA.md](release/RELEASE_QA.md). Attach the CI evidence and completed tick sheet to the release record.
- [ ] Dev9 final aggregate: batch in-scope merges first, then dispatch CI once
      with `checkpoint_reason: final_aggregate_merge` for the exact aggregate
      SHA, and retain that run URL in the release record. A green `nightly`
      checkpoint (`tools/dispatch_nightly_ci.sh`) on that exact SHA satisfies
      this item; do not dispatch it again.
- [ ] Build wheel and sdist, install each in a clean environment, and verify
      package data and console entry points.
- [ ] Rebuild and smoke-test the digest-bound Docker runner when its image,
      requirements, execution contract, or runtime code changed.

## 3. Dependency and supply-chain evidence

- [ ] Generate a validated dependency snapshot or constraints set for every
      supported Python/OS target; record the resolver and source inputs.
- [ ] Execute the compatibility matrix against that snapshot before freezing it.
- [ ] Run a dependency vulnerability audit and disposition every finding.
- [ ] Audit pip (`requirements*.lock`, runner `requirements.lock`), Cargo
      (`desktop/src-tauri/Cargo.lock`), and npm (`package-lock.json` files)
      on a weekly cadence; name the audit owner in the release record.
      Dependabot covers GitHub Actions only and does not replace this audit.
- [ ] Confirm external workflow actions use reviewed immutable commit SHAs and
      workflow permissions are least-privilege.
- [ ] Produce and retain an SBOM for release artifacts and the runner image.
- [ ] Attach artifact provenance binding the source commit, build inputs, hashes,
      and builder identity.
- [ ] Sign release artifacts, or record why signing is unavailable and keep the
      release blocked from channels that require it.
- [ ] Confirm repository CodeQL and secret-scanning results are reviewed. Platform
      settings must be verified directly; workflow files alone are not evidence.

## 4. Clinical and database evidence

- [ ] Record each database/concept state from the shipped clinical registry.
- [ ] Do not promote `mapping_only`, algorithm golden tests, or resolver tests to
      database-specific clinical validation.
- [ ] For each claimed validated mapping, retain source-variable, unit,
      conversion, time-window, missingness, and treatment-semantics evidence.
- [ ] Compare claimed database outputs with an independent implementation and
      report agreement, disagreement classes, and unresolved cases.
- [ ] Obtain approval from an independent clinical reviewer for clinical
      definitions and an independent ICU data reviewer for database mappings.
- [ ] Confirm no patient-level data or confidential paths entered source control,
      logs, demos, issues, or release artifacts.
- [ ] Run `python tools/check_unrounded_count_comments.py --strict` and require
      a successful exit (zero hits outside the documented allowlist).
- [ ] Run `python tools/check_unrounded_count_comments.py --broad` and require
      a successful exit (zero hits outside the documented allowlist).
- [ ] Known open item: `src/easyicu/research_agent/schema.py`: one unrounded
      count comment line, sealed; cleanup approved to merge into the next scheduled
      reseal (S2187). The reseal record must include an AST comparison showing the
      change is comment-only.
- [ ] Run `python tools/check_comment_identifiers.py` and require a successful
      provenance and unclassified-identifier check.

## 5. Research-agent and manuscript authority

- [ ] Label mock-provider, deterministic orchestration, and real-provider results
      separately; do not infer model robustness from mocks.
- [ ] Report which evaluation tiers ran: Tier 1 deterministic checks, Tier 2
      model jury, and Tier 3 clinician review.
- [ ] Limit manuscript claims to completed tiers and covered validators.
- [ ] Produce manuscript findings through the registered research-agent pipeline;
      hand-computed values may be retained only as oracle checks.
- [ ] Bind tables, figures, statistics, and prose claims to their exact evidence
      receipts and fail closed on stale or mismatched artifacts.
- [ ] Use offline manuscript-gate replay for saved prose gates only. All archived
      records replay as blocked because the archives lack the complete run plan and
      evidence authority required for delivery. Establish delivery only through
      end-to-end runs on the candidate image.
- [ ] Known limitation (S2210): the empty sensitivity cross-reference check reads the
      complete-case result only from a Results subsection whose heading names the
      complete-case analysis. A complete-case result placed under another heading can
      still be reported as missing. Watch for this class in the end-to-end runs.
- [ ] Retain cost, latency, provider/model identity, retry, and failure evidence
      for any real-provider benchmark claim.

## 6. Documentation and approval

- [ ] Synchronize English and Chinese public claims with the evidence ceiling.
- [ ] Update the relevant module CURRENT file and durable dashboard row only when
      a real milestone changed status.
- [ ] Link the release task log, CI evidence, SBOM, provenance, clinical review,
      and unresolved blockers from the release record.
- [ ] Obtain required independent domain approvals; the author cannot satisfy
      their own independent-review gate.
- [ ] Recheck all external links, citations, licenses, and third-party notices.
- [ ] Weekly pi-upstream check (standing item for every 0.1.x release): compare the
      pinned `@earendil-works/pi-*` versions in
      `src/easyicu/webserver/pi_copilot/node_app/package.json` with the latest upstream
      release (`npm view <pkg> version time`, read only), and record speed- or
      reliability-relevant upstream changes and any local patch that blocks an upgrade.

## macOS one-line installer

Follow the [desktop release process](RELEASE_PROCESS.md) for the current installer. The manual steps below apply to historical version-pinned scripts.

- [ ] Set the single `EASYICU_VERSION=` assignment in `scripts/install_macos.sh`
      to the release version without the leading `v`.
- [ ] Attach that script as `install_macos.sh` alongside the Apple Silicon DMG
      and `SHA256SUMS.txt`. Add the script's checksum line to `SHA256SUMS.txt`
      after finalizing the script and the DMG.
- [ ] Verify the command in `README.md` and `docs/installation.md` using the
      release tag in place of `vX.Y.Z` on an Apple Silicon Mac.

## Optional desktop signing

In `.github/workflows/desktop_windows_build.yml`, add `MAC_SIGN_READY` to the
`macos` job and `WINDOWS_SIGN_READY` to the `installer` job. Insert the matching
signing step and then the receipt refresh step immediately after that job's build
step, before its smoke step. Set absolute `MAC_APP`, `MAC_DMG`, and
`WINDOWS_INSTALLER` paths for the app and installer produced by those builds.
Certificates are base64-encoded PKCS#12 files. GitHub Actions evaluates the
secret expressions in `env` for use in the step conditions. Pass any required
target-specific entitlements when signing the corresponding app or helper.

Smoke the final signed DMG and EXE at those same paths, then upload those exact
bytes with their refreshed `build-inputs.json` receipts. The tag job verifies
the downloaded receipts and generates `SHA256SUMS.txt` from the verified bytes.
If updater artifacts are enabled, regenerate the Windows `.exe.sig` over the
final EXE and build and sign the macOS updater archive from the final stapled app
before uploading the updater assets with the installers.

```yaml
env:
  MAC_SIGN_READY: ${{ secrets.APPLE_CERTIFICATE != '' && secrets.APPLE_CERTIFICATE_PASSWORD != '' && secrets.APPLE_ID != '' && secrets.APPLE_TEAM_ID != '' && secrets.APPLE_APP_PASSWORD != '' }}
  WINDOWS_SIGN_READY: ${{ secrets.WINDOWS_CERTIFICATE != '' && secrets.WINDOWS_CERTIFICATE_PASSWORD != '' }}
steps:
  - name: Sign and notarize macOS desktop bundle
    if: ${{ runner.os == 'macOS' && env.MAC_SIGN_READY == 'true' }}
    shell: bash
    env:
      APPLE_CERTIFICATE: ${{ secrets.APPLE_CERTIFICATE }}
      APPLE_CERTIFICATE_PASSWORD: ${{ secrets.APPLE_CERTIFICATE_PASSWORD }}
      APPLE_ID: ${{ secrets.APPLE_ID }}
      APPLE_TEAM_ID: ${{ secrets.APPLE_TEAM_ID }}
      APPLE_APP_PASSWORD: ${{ secrets.APPLE_APP_PASSWORD }}
    run: |
      umask 077
      work=$(mktemp -d "$RUNNER_TEMP/easyicu-sign.XXXXXXXX")
      keychain="$work/build.keychain-db"
      trap 'security delete-keychain "$keychain" || true; rm -rf "$work"' EXIT
      password=$(openssl rand -hex 24)
      printf '%s' "$APPLE_CERTIFICATE" | base64 -D > "$work/cert.p12"
      security create-keychain -p "$password" "$keychain"
      security unlock-keychain -p "$password" "$keychain"
      security import "$work/cert.p12" -f pkcs12 -k "$keychain" \
        -P "$APPLE_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
      security set-key-partition-list -S apple-tool:,apple: -s -k "$password" "$keychain"
      identity=$(security find-identity -v -p codesigning "$keychain" |
        awk '/Developer ID Application:/ && !found {print $2; found=1}')
      test -n "$identity"
      while IFS= read -r -d '' item; do
        if [[ -f "$item" && $(file -b "$item") != *Mach-O* ]]; then continue; fi
        codesign --force --timestamp --options runtime --keychain "$keychain" --sign "$identity" "$item"
      done < <(find "$MAC_APP/Contents" -depth \( -type f -o \( -type d \( \
        -name '*.framework' -o -name '*.app' -o -name '*.xpc' -o -name '*.appex' \) \) \) -print0)
      codesign --force --timestamp --options runtime --keychain "$keychain" --sign "$identity" "$MAC_APP"
      codesign --verify --deep --strict "$MAC_APP"
      notarize() {
        xcrun notarytool submit "$1" --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" \
          --password "$APPLE_APP_PASSWORD" --wait
      }
      ditto -c -k --keepParent "$MAC_APP" "$work/EasyICU.zip"
      notarize "$work/EasyICU.zip"
      xcrun stapler staple "$MAC_APP"
      mkdir "$work/image"
      ditto "$MAC_APP" "$work/image/EasyICU.app"
      ln -s /Applications "$work/image/Applications"
      hdiutil create -ov -volname EasyICU -srcfolder "$work/image" -format UDZO "$MAC_DMG"
      codesign --force --timestamp --keychain "$keychain" --sign "$identity" "$MAC_DMG"
      notarize "$MAC_DMG"
      xcrun stapler staple "$MAC_DMG"
      xcrun stapler validate "$MAC_APP"
      xcrun stapler validate "$MAC_DMG"
  - name: Authenticode-sign Windows installer
    if: ${{ runner.os == 'Windows' && env.WINDOWS_SIGN_READY == 'true' }}
    shell: pwsh
    env:
      WINDOWS_CERTIFICATE: ${{ secrets.WINDOWS_CERTIFICATE }}
      WINDOWS_CERTIFICATE_PASSWORD: ${{ secrets.WINDOWS_CERTIFICATE_PASSWORD }}
    run: |
      $tool = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" |
        Sort-Object FullName -Descending | Select-Object -First 1
      if (!$tool) { throw 'Windows SDK SignTool is required' }
      $pfx = Join-Path $env:RUNNER_TEMP ("easyicu-" + [guid]::NewGuid() + ".pfx")
      try {
        [IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($env:WINDOWS_CERTIFICATE))
        & $tool.FullName sign /fd SHA256 /td SHA256 /tr http://timestamp.digicert.com `
          /f $pfx /p $env:WINDOWS_CERTIFICATE_PASSWORD $env:WINDOWS_INSTALLER
        if ($LASTEXITCODE -ne 0) { throw 'Authenticode signing failed' }
        & $tool.FullName verify /pa /v $env:WINDOWS_INSTALLER
        if ($LASTEXITCODE -ne 0) { throw 'Authenticode verification failed' }
      } finally {
        Remove-Item -LiteralPath $pfx -Force -ErrorAction SilentlyContinue
      }
  - name: Bind build receipt to the signed installer
    if: ${{ (runner.os == 'macOS' && env.MAC_SIGN_READY == 'true') || (runner.os == 'Windows' && env.WINDOWS_SIGN_READY == 'true') }}
    shell: python
    run: |
      import hashlib
      import json
      import os
      from pathlib import Path

      installer_vars = {"macOS": "MAC_DMG", "Windows": "WINDOWS_INSTALLER"}
      installer = Path(os.environ[installer_vars[os.environ["RUNNER_OS"]]])
      receipt_path = Path(os.environ["EASYICU_DESKTOP_BUILD_DIR"]) / "build-inputs.json"
      receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
      with installer.open("rb") as handle:
          digest = hashlib.file_digest(handle, "sha256").hexdigest()
      receipt["installer"] = {"name": installer.name, "sha256": digest}
      updated = receipt_path.with_suffix(".json.new")
      updated.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
      updated.replace(receipt_path)
```

## Release decision

- [ ] **Ready:** every required gate above has concrete evidence.
- [ ] **Blocked:** list the missing gate, owner, and next action.
- [ ] **Reduced scope:** state which feature, database, or claim was removed and
      rerun all affected gates for the reduced candidate.
