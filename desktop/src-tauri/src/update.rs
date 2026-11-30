use std::sync::atomic::{AtomicBool, Ordering};

use semver::Version;
use tauri::{AppHandle, Emitter, Manager, Url, WebviewWindow};
use tauri_plugin_updater::UpdaterExt;

use crate::{restore_backend, stop_backend};

const RELEASES: &str = "https://github.com/shen-lab-icu/EASYICU/releases/download";
static INSTALLING: AtomicBool = AtomicBool::new(false);

pub(super) struct BackendAddress {
    pub(super) port: u16,
    pub(super) token: String,
}

pub(super) fn grant_access(app: &tauri::App, port: u16) -> tauri::Result<()> {
    let capability = serde_json::json!({
        "identifier": "backend-updater",
        "local": false,
        "remote": { "urls": [format!("http://127.0.0.1:{port}/*")] },
        "windows": ["main"],
        "permissions": ["allow-install-update", "core:event:allow-listen", "core:event:allow-unlisten"]
    });
    app.add_capability(capability.to_string().as_str())
}

fn endpoint(version: &str, running: &Version) -> Result<Url, &'static str> {
    if version.split('.').count() != 3
        || !version.bytes().all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        return Err("invalid-version");
    }
    let requested = Version::parse(version).map_err(|_| "invalid-version")?;
    if requested <= *running {
        return Err("not-newer");
    }
    Url::parse(&format!("{RELEASES}/v{version}/latest.json")).map_err(|_| "invalid-endpoint")
}

#[tauri::command]
pub(super) async fn install_update(
    app: AppHandle,
    window: WebviewWindow,
    version: String,
) -> Result<(), &'static str> {
    let address = app.try_state::<BackendAddress>().ok_or("backend-unavailable")?;
    let origin = window.url().map_err(|_| "invalid-origin")?;
    if window.label() != "main"
        || origin.scheme() != "http"
        || origin.host_str() != Some("127.0.0.1")
        || origin.port() != Some(address.port)
    {
        return Err("invalid-origin");
    }
    let endpoint = endpoint(&version, &app.package_info().version)?;
    if INSTALLING.swap(true, Ordering::AcqRel) {
        return Err("already-installing");
    }
    let result = install(&app, &window, &version, endpoint).await;
    INSTALLING.store(false, Ordering::Release);
    result
}

async fn install(
    app: &AppHandle,
    window: &WebviewWindow,
    version: &str,
    endpoint: Url,
) -> Result<(), &'static str> {
    let updater = app
        .updater_builder()
        .endpoints(vec![endpoint])
        .map_err(|_| "invalid-endpoint")?
        .build()
        .map_err(|_| "updater-unavailable")?;
    let update = updater
        .check()
        .await
        .map_err(|_| "check-failed")?
        .ok_or("update-unavailable")?;
    let asset_prefix = format!("{RELEASES}/v{version}/");
    if update.version != version || !update.download_url.as_str().starts_with(&asset_prefix) {
        return Err("unexpected-release");
    }

    let mut downloaded = 0_u64;
    let bytes = update
        .download(
            |chunk, total| {
                downloaded += chunk as u64;
                let _ = app.emit_to(window.label(), "easyicu-update-progress", (downloaded, total));
            },
            || {},
        )
        .await
        .map_err(|_| "download-or-signature-failed")?;

    // Split download_and_install at the verified-download boundary to stop the backend.
    let backend_app = app.clone();
    tauri::async_runtime::spawn_blocking(move || stop_backend(&backend_app))
        .await
        .map_err(|_| "backend-stop-failed")??;
    if update.install(bytes).is_err() {
        let backend_app = app.clone();
        tauri::async_runtime::spawn_blocking(move || restore_backend(&backend_app))
            .await
            .map_err(|_| "backend-restore-failed")??;
        return Err("install-failed");
    }
    app.restart();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_newer_version_with_pinned_endpoint() {
        let running = Version::new(0, 1, 9);
        assert_eq!(
            endpoint("0.1.11", &running).unwrap().as_str(),
            "https://github.com/shen-lab-icu/EASYICU/releases/download/v0.1.11/latest.json"
        );
    }

    #[test]
    fn rejects_lower_and_equal_versions() {
        let running = Version::new(0, 1, 9);
        for version in ["0.1.8", "0.1.9"] {
            assert_eq!(endpoint(version, &running), Err("not-newer"));
        }
    }

    #[test]
    fn rejects_non_release_versions() {
        let running = Version::new(0, 1, 9);
        for version in ["garbage", "v0.1.11", "0.1.11-beta", "0.1.11/extra", "0.1.11+build"] {
            assert_eq!(endpoint(version, &running), Err("invalid-version"));
        }
    }
}
