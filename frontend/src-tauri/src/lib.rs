use std::sync::Mutex;
use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

struct BackendProcess(Mutex<Option<CommandChild>>);

fn spawn_backend(app: &tauri::AppHandle) -> Result<CommandChild, String> {
    let cmd = match app.shell().sidecar("muse-backend") {
        Ok(c) => c,
        Err(sidecar_err) => {
            log::warn!(
                "sidecar not found ({sidecar_err}); falling back to dev python3"
            );
            let backend_dir = std::env::current_dir()
                .map_err(|e| format!("current_dir: {e}"))?
                .join("..")
                .join("..")
                .join("backend");
            app.shell()
                .command("python3")
                .args(["muse_app_entry.py"])
                .current_dir(backend_dir)
        }
    };

    let (mut rx, child) = cmd.spawn().map_err(|e| format!("spawn: {e}"))?;

    tauri::async_runtime::spawn(async move {
        while let Some(event) = rx.recv().await {
            match event {
                CommandEvent::Stdout(line) => {
                    log::info!("[backend] {}", String::from_utf8_lossy(&line).trim_end());
                }
                CommandEvent::Stderr(line) => {
                    log::warn!("[backend] {}", String::from_utf8_lossy(&line).trim_end());
                }
                CommandEvent::Terminated(payload) => {
                    log::warn!("[backend] exited: {:?}", payload.code);
                    break;
                }
                _ => {}
            }
        }
    });

    Ok(child)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .manage(BackendProcess(Mutex::new(None)))
        .setup(|app| {
            app.handle().plugin(
                tauri_plugin_log::Builder::default()
                    .level(if cfg!(debug_assertions) {
                        log::LevelFilter::Info
                    } else {
                        log::LevelFilter::Warn
                    })
                    .build(),
            )?;

            let handle = app.handle().clone();
            match spawn_backend(&handle) {
                Ok(child) => {
                    handle
                        .state::<BackendProcess>()
                        .0
                        .lock()
                        .unwrap()
                        .replace(child);
                }
                Err(e) => log::error!("failed to spawn backend: {e}"),
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|handle, event| {
            if let RunEvent::ExitRequested { .. } = event {
                if let Some(child) = handle
                    .state::<BackendProcess>()
                    .0
                    .lock()
                    .unwrap()
                    .take()
                {
                    let _ = child.kill();
                }
            }
        });
}
