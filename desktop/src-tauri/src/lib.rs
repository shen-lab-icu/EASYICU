use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, Url};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;
use uuid::Uuid;

#[cfg(windows)]
mod windows;

mod runtime_config;
mod update;

const DESKTOP_TOKEN_ENV: &str = "EASYICU_DESKTOP_SESSION_TOKEN";
const DOCKER_CONFIG_ERROR_JS: &str = "if (typeof window.easyicuDesktopStatus === 'function') { window.easyicuDesktopStatus('error', 'Docker 运行配置无效或不可读取，请检查 EasyICU 的 runtime/docker-runner.conf 后重新启动。'); }";
const READY_TIMEOUT: Duration = Duration::from_secs(120);

struct BackendProcess(Mutex<Option<CommandChild>>);
struct DockerConfigError;

fn available_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("cannot reserve a loopback port: {error}"))?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| format!("cannot inspect the reserved port: {error}"))
}

fn health_check(port: u16, token: &str) -> bool {
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_millis(500)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let request = format!(
        "GET /api/catalog HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         X-EasyICU-Desktop-Token: {token}\r\nConnection: close\r\n\r\n"
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut response = [0_u8; 128];
    let Ok(size) = stream.read(&mut response) else {
        return false;
    };
    let status = String::from_utf8_lossy(&response[..size]);
    status.starts_with("HTTP/1.1 200") || status.starts_with("HTTP/1.0 200")
}

fn node_binary(resource_dir: &Path) -> Result<PathBuf, String> {
    let filename = if cfg!(windows) { "node.exe" } else { "node" };
    let path = resource_dir.join("resources").join(filename);
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "bundled Node runtime is missing at {}",
            path.display()
        ))
    }
}

fn backend_binary(resource_dir: &Path) -> Result<PathBuf, String> {
    let filename = if cfg!(windows) {
        "easyicu-backend.exe"
    } else {
        "easyicu-backend"
    };
    let path = resource_dir
        .join("resources")
        .join("backend")
        .join(filename);
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!(
            "bundled EasyICU backend is missing at {}",
            path.display()
        ))
    }
}

fn log_sidecar_events(
    mut receiver: tauri::async_runtime::Receiver<CommandEvent>,
    log_path: PathBuf,
) {
    tauri::async_runtime::spawn(async move {
        let Ok(mut log) = OpenOptions::new().create(true).append(true).open(log_path) else {
            while receiver.recv().await.is_some() {}
            return;
        };
        while let Some(event) = receiver.recv().await {
            match event {
                CommandEvent::Stdout(bytes) | CommandEvent::Stderr(bytes) => {
                    let _ = log.write_all(&bytes);
                    let _ = log.write_all(b"\n");
                }
                CommandEvent::Error(message) => {
                    let _ = writeln!(log, "desktop-sidecar-error: {message}");
                }
                CommandEvent::Terminated(payload) => {
                    let _ = writeln!(
                        log,
                        "desktop-sidecar-terminated: code={:?} signal={:?}",
                        payload.code, payload.signal
                    );
                }
                _ => {}
            }
            let _ = log.flush();
        }
    });
}

fn spawn_backend(
    app: &tauri::AppHandle,
    port: u16,
    token: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(windows)]
    let app_data = windows::data_root()?;
    #[cfg(not(windows))]
    let app_data = app.path().app_data_dir()?;
    let state_dir = app_data.join("state");
    let runtime_dir = app_data.join("runtime");
    #[cfg(windows)]
    let log_dir = app_data.join("logs");
    #[cfg(not(windows))]
    let log_dir = app.path().app_log_dir()?;
    fs::create_dir_all(&state_dir)?;
    fs::create_dir_all(&runtime_dir)?;
    fs::create_dir_all(&log_dir)?;
    let docker_runtime = match runtime_config::load(&runtime_dir) {
        Ok(value) => value,
        Err(code) => {
            eprintln!("EasyICU desktop runtime configuration error: {code}");
            app.manage(DockerConfigError);
            // Covers the case where the page finished before this state existed;
            // the on_page_load handler covers the opposite ordering.
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.eval(DOCKER_CONFIG_ERROR_JS);
            }
            return Ok(());
        }
    };
    let resource_dir = app.path().resource_dir()?;
    let node = node_binary(&resource_dir)?;
    let backend = backend_binary(&resource_dir)?;

    let command = app
        .shell()
        .command(backend)
        .args([
            "--port".to_string(),
            port.to_string(),
            "--state-dir".to_string(),
            state_dir.to_string_lossy().into_owned(),
            "--runtime-dir".to_string(),
            runtime_dir.to_string_lossy().into_owned(),
            "--parent-pid".to_string(),
            std::process::id().to_string(),
            "--node-bin".to_string(),
            node.to_string_lossy().into_owned(),
        ])
        .env(DESKTOP_TOKEN_ENV, &token);
    let command = if let Some(runtime) = docker_runtime {
        command.env_clear().envs(runtime_config::child_environment(
            &runtime,
            std::env::vars_os(),
        )).env(DESKTOP_TOKEN_ENV, &token)
    } else {
        command
    };
    #[cfg(windows)]
    let command = command.env("PYTHONDONTWRITEBYTECODE", "1");
    let (receiver, child) = command.spawn()?;
    let process = app.state::<BackendProcess>();
    *process.0.lock().map_err(|_| "backend process lock poisoned")? = Some(child);
    log_sidecar_events(receiver, log_dir.join("desktop-backend.log"));

    Ok(())
}

fn start_backend(app: &tauri::App) -> Result<(), Box<dyn std::error::Error>> {
    let port = available_loopback_port()?;
    let token = Uuid::new_v4().simple().to_string() + &Uuid::new_v4().simple().to_string();
    update::grant_access(app, port)?;
    app.manage(BackendProcess(Mutex::new(None)));
    spawn_backend(app.handle(), port, &token)?;
    if app.try_state::<DockerConfigError>().is_some() {
        return Ok(());
    }
    app.manage(update::BackendAddress { port, token: token.clone() });

    let window = app
        .get_webview_window("main")
        .ok_or("EasyICU main window was not created")?;
    std::thread::spawn(move || {
        let deadline = Instant::now() + READY_TIMEOUT;
        while Instant::now() < deadline {
            if health_check(port, &token) {
                let url = format!("http://127.0.0.1:{port}/?desktop_token={token}");
                if let Ok(parsed) = Url::parse(&url) {
                    if window.navigate(parsed).is_ok() {
                        return;
                    }
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = window.eval(
            "window.easyicuDesktopStatus('error', '本地服务启动失败。请查看 EasyICU 日志后重试。')",
        );
    });
    Ok(())
}

fn stop_backend(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<BackendProcess>() {
        if let Ok(mut guard) = state.0.lock() {
            if let Some(child) = guard.take() {
                let _ = child.kill();
            }
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    #[cfg(windows)]
    if std::env::args_os().any(|arg| arg == "--smoke-test") {
        match windows::smoke_test() {
            Ok(()) => std::process::exit(0),
            Err(error) => {
                eprintln!("Windows desktop smoke test failed: {error}");
                std::process::exit(1);
            }
        }
    }
    #[cfg(windows)]
    windows::configure_webview_data().expect("cannot create the Windows WebView data directory");
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .invoke_handler(tauri::generate_handler![update::install_update])
        .on_page_load(|webview, payload| {
            if payload.event() == tauri::webview::PageLoadEvent::Finished
                && webview.try_state::<DockerConfigError>().is_some()
            {
                let _ = webview.eval(DOCKER_CONFIG_ERROR_JS);
            }
        })
        .setup(|app| {
            start_backend(app)?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building EasyICU Desktop");

    app.run(|app_handle, event| match event {
        RunEvent::Exit | RunEvent::ExitRequested { .. } => stop_backend(app_handle),
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { .. } => {
            if let Some(window) = app_handle.get_webview_window("main") {
                let _ = window.show();
                let _ = window.set_focus();
            }
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_port_is_dynamic_and_unprivileged() {
        let port = available_loopback_port().expect("port");
        assert!(port >= 1024);
    }

    #[test]
    fn node_resource_path_is_platform_specific() {
        let root = Path::new("/tmp/easyicu-resources");
        let expected = if cfg!(windows) { "node.exe" } else { "node" };
        assert!(root.join("resources").join(expected).ends_with(expected));
    }

    #[test]
    fn backend_resource_path_is_platform_specific() {
        let root = Path::new("/tmp/easyicu-resources");
        let expected = if cfg!(windows) {
            "easyicu-backend.exe"
        } else {
            "easyicu-backend"
        };
        assert!(root
            .join("resources")
            .join("backend")
            .join(expected)
            .ends_with(expected));
    }
}
