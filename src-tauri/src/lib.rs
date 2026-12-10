use serde::Serialize;
use serde_json::Value;
use std::{
    env,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};
use tauri::{Manager, path::BaseDirectory};
use uuid::Uuid;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

mod runtime;

struct BackendRuntime {
    base_url: String,
    child: Option<Child>,
    port: Option<u16>,
    shutdown_token: Option<String>,
    startup_error: Option<String>,
    log_path: Option<String>,
    runtime_diagnostics: Option<Value>,
}

impl Default for BackendRuntime {
    fn default() -> Self {
        Self {
            base_url: String::new(),
            child: None,
            port: None,
            shutdown_token: None,
            startup_error: None,
            log_path: None,
            runtime_diagnostics: None,
        }
    }
}

#[tauri::command]
fn runtime_diagnostics(state: tauri::State<'_, BackendState>) -> Result<Value, String> {
    let runtime = state
        .0
        .lock()
        .map_err(|error| format!("Backend state is unavailable: {error}"))?;
    runtime
        .runtime_diagnostics
        .clone()
        .ok_or_else(|| "Runtime diagnostics are not available yet.".to_string())
}

#[tauri::command]
fn runtime_provision_status(
    state: tauri::State<'_, runtime::provision::ProvisioningState>,
) -> runtime::provision::ProvisionStatus {
    runtime::provision::snapshot(state.inner())
}

#[tauri::command]
fn runtime_provision_start(
    state: tauri::State<'_, runtime::provision::ProvisioningState>,
) -> runtime::provision::ProvisionStatus {
    runtime::provision::start(state.inner())
}

#[tauri::command]
fn runtime_provision_cancel(
    state: tauri::State<'_, runtime::provision::ProvisioningState>,
) -> runtime::provision::ProvisionStatus {
    runtime::provision::cancel(state.inner())
}

#[tauri::command]
fn runtime_provision_log() -> Result<runtime::provision::RuntimeLogSnapshot, String> {
    runtime::provision::log_snapshot()
}

#[tauri::command]
fn runtime_data_directory() -> Result<String, String> {
    runtime::provision::data_directory()
}

#[tauri::command]
fn comfyui_install_status(
    state: tauri::State<'_, runtime::comfyui::ComfyUiInstallState>,
) -> runtime::comfyui::ComfyUiInstallStatus {
    runtime::comfyui::snapshot(state.inner())
}

#[tauri::command]
fn comfyui_install_start(
    state: tauri::State<'_, runtime::comfyui::ComfyUiInstallState>,
) -> runtime::comfyui::ComfyUiInstallStatus {
    runtime::comfyui::start(state.inner())
}

#[tauri::command]
fn comfyui_install_cancel(
    state: tauri::State<'_, runtime::comfyui::ComfyUiInstallState>,
) -> runtime::comfyui::ComfyUiInstallStatus {
    runtime::comfyui::cancel(state.inner())
}

fn hide_child_console(command: &mut Command) {
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    #[cfg(not(windows))]
    let _ = command;
}

#[derive(Default)]
struct BackendState(Mutex<BackendRuntime>);

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendConnection {
    base_url: String,
    status: String,
    message: Option<String>,
    log_path: Option<String>,
}

#[tauri::command]
fn backend_connection(state: tauri::State<'_, BackendState>) -> Result<BackendConnection, String> {
    let mut runtime = state
        .0
        .lock()
        .map_err(|error| format!("Backend state is unavailable: {error}"))?;

    if let Some(error) = &runtime.startup_error {
        return Ok(BackendConnection {
            base_url: runtime.base_url.clone(),
            status: "error".to_string(),
            message: Some(error.clone()),
            log_path: runtime.log_path.clone(),
        });
    }

    let status = match runtime.child.as_mut() {
        Some(child) => match child.try_wait() {
            Ok(None) => "starting",
            Ok(Some(exit_status)) => {
                runtime.child = None;
                runtime.startup_error = Some(format!(
                    "The local backend exited with {exit_status}. Check the backend log for details."
                ));
                return Ok(BackendConnection {
                    base_url: runtime.base_url.clone(),
                    status: "error".to_string(),
                    message: runtime.startup_error.clone(),
                    log_path: runtime.log_path.clone(),
                });
            }
            Err(error) => {
                runtime.startup_error = Some(format!(
                    "Could not check the local backend process: {error}"
                ));
                return Ok(BackendConnection {
                    base_url: runtime.base_url.clone(),
                    status: "error".to_string(),
                    message: runtime.startup_error.clone(),
                    log_path: runtime.log_path.clone(),
                });
            }
        },
        None => "error",
    };

    Ok(BackendConnection {
        base_url: runtime.base_url.clone(),
        status: status.to_string(),
        message: None,
        log_path: runtime.log_path.clone(),
    })
}

#[tauri::command]
fn backend_retry_startup(
    app: tauri::AppHandle,
    state: tauri::State<'_, BackendState>,
) -> Result<(), String> {
    {
        let mut runtime = state
            .0
            .lock()
            .map_err(|error| format!("Backend state is unavailable: {error}"))?;
        let child_exited = match runtime.child.as_mut() {
            Some(child) => match child.try_wait() {
                Ok(None) => return Ok(()),
                Ok(Some(_)) => true,
                Err(error) => {
                    return Err(format!(
                        "Could not check the local backend process: {error}"
                    ));
                }
            },
            None => false,
        };
        if child_exited {
            runtime.child = None;
        }
    }

    let (startup, diagnostics) = start_backend(&app);
    let mut runtime = state
        .0
        .lock()
        .map_err(|error| format!("Backend state is unavailable: {error}"))?;
    match startup {
        Ok((child, base_url, log_path, port, shutdown_token)) => {
            runtime.child = Some(child);
            runtime.base_url = base_url;
            runtime.log_path = Some(log_path);
            runtime.port = Some(port);
            runtime.shutdown_token = Some(shutdown_token);
            runtime.startup_error = None;
            runtime.runtime_diagnostics = Some(diagnostics);
            Ok(())
        }
        Err(error) => {
            runtime.startup_error = Some(error.clone());
            runtime.runtime_diagnostics = Some(diagnostics);
            Err(error)
        }
    }
}

#[tauri::command]
fn open_main_after_startup(app: tauri::AppHandle) -> Result<(), String> {
    let main = app
        .get_webview_window("main")
        .ok_or_else(|| "The main application window is unavailable.".to_string())?;
    main.show()
        .map_err(|error| format!("Could not show the application window: {error}"))?;
    main.set_focus()
        .map_err(|error| format!("Could not focus the application window: {error}"))?;
    if let Some(splash) = app.get_webview_window("splash") {
        let _ = splash.close();
    }
    Ok(())
}

fn app_data_directory(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    if let Some(configured) = env::var_os("FISALIA_APP_DATA_DIR") {
        let configured = PathBuf::from(configured);
        if !configured.as_os_str().is_empty() {
            return Ok(configured);
        }
    }

    let repository_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    if let Some(data_root) = runtime::data_root(&repository_root) {
        return Ok(data_root.join("app-data"));
    }

    app.path()
        .app_data_dir()
        .map_err(|error| format!("Could not locate application data: {error}"))
}

#[tauri::command]
fn open_gallery_directory(app: tauri::AppHandle) -> Result<(), String> {
    let gallery_directory = match env::var("FISALIA_GALLERY_DIR") {
        Ok(configured) if !configured.trim().is_empty() => PathBuf::from(configured),
        _ => app_data_directory(&app)?.join("gallery"),
    };
    fs::create_dir_all(&gallery_directory).map_err(|error| {
        format!(
            "Could not create gallery directory {}: {error}",
            gallery_directory.display()
        )
    })?;

    #[cfg(target_os = "windows")]
    {
        Command::new("explorer.exe")
            .arg(&gallery_directory)
            .spawn()
            .map_err(|error| {
                format!(
                    "Could not open gallery directory {} in File Explorer: {error}",
                    gallery_directory.display()
                )
            })?;
        Ok(())
    }

    #[cfg(not(target_os = "windows"))]
    {
        Err("Opening the gallery directory is currently supported on Windows.".to_string())
    }
}

#[tauri::command]
fn open_gallery_image(app: tauri::AppHandle, job_id: String) -> Result<(), String> {
    if job_id.len() != 32 || !job_id.bytes().all(|value| value.is_ascii_hexdigit()) {
        return Err("The requested gallery image identifier is invalid.".to_string());
    }
    let gallery_directory = match env::var("FISALIA_GALLERY_DIR") {
        Ok(configured) if !configured.trim().is_empty() => PathBuf::from(configured),
        _ => app_data_directory(&app)?.join("gallery"),
    };
    let image_path = gallery_directory.join(format!("{job_id}.png"));
    if !image_path.is_file() {
        return Err(format!(
            "The generated image is no longer available at {}.",
            image_path.display()
        ));
    }

    #[cfg(target_os = "windows")]
    {
        Command::new("explorer.exe")
            .arg(format!("/select,{}", image_path.display()))
            .spawn()
            .map_err(|error| {
                format!(
                    "Could not open {} in File Explorer: {error}",
                    image_path.display()
                )
            })?;
        Ok(())
    }

    #[cfg(not(target_os = "windows"))]
    {
        Err("Opening an image location is currently supported on Windows.".to_string())
    }
}

fn backend_directory(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let source_directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("backend");
    if cfg!(debug_assertions) && source_directory.is_dir() {
        return Ok(source_directory);
    }

    app.path()
        .resolve("backend", BaseDirectory::Resource)
        .map_err(|error| format!("Could not locate the bundled backend: {error}"))
}

fn reserve_local_port() -> Result<u16, String> {
    let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))
        .map_err(|error| format!("Could not reserve a local backend port: {error}"))?;
    listener
        .local_addr()
        .map(|address| address.port())
        .map_err(|error| format!("Could not read the local backend port: {error}"))
}

fn relay_backend_output<R: Read + Send + 'static>(
    stream: R,
    log_path: PathBuf,
    is_stderr: bool,
    echo_to_console: bool,
) {
    thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut line = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if let Ok(mut log) =
                        OpenOptions::new().create(true).append(true).open(&log_path)
                    {
                        let _ = log.write_all(&line);
                    }
                    if echo_to_console {
                        let line = String::from_utf8_lossy(&line);
                        if is_stderr {
                            eprint!("[backend] {line}");
                            let _ = std::io::stderr().flush();
                        } else {
                            print!("[backend] {line}");
                            let _ = std::io::stdout().flush();
                        }
                    }
                }
            }
        }
    });
}

fn start_backend(
    app: &tauri::AppHandle,
) -> (Result<(Child, String, String, u16, String), String>, Value) {
    let repository_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .canonicalize()
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."));
    let selection = runtime::selection_for_app(&repository_root);
    if selection.discovery_error.is_some() {
        let report = runtime::collect_diagnostics(&selection);
        let message = runtime::startup_message(&report);
        return (Err(message), report);
    }

    let mut viable_candidates = Vec::new();
    let mut latest_report = Value::Null;
    for python in &selection.python_candidates {
        let mut candidate = selection.clone();
        candidate.python_candidates = vec![python.clone()];
        let report = runtime::collect_diagnostics(&candidate);
        if runtime::can_start_backend(&report) {
            viable_candidates.push((python.clone(), report.clone()));
        }
        latest_report = report;
        if selection.mode == runtime::RuntimeMode::Installed {
            break;
        }
    }
    if viable_candidates.is_empty() {
        let message = runtime::startup_message(&latest_report);
        return (Err(message), latest_report);
    }

    let backend_dir = match backend_directory(app) {
        Ok(directory) => directory,
        Err(error) => {
            return (Err(error), viable_candidates[0].1.clone());
        }
    };
    if !backend_dir.is_dir() {
        return (
            Err(format!(
                "Backend files were not found at {}.",
                backend_dir.display()
            )),
            viable_candidates[0].1.clone(),
        );
    }

    let app_data_dir = match app_data_directory(app) {
        Ok(path) => path,
        Err(error) => {
            return (Err(error), viable_candidates[0].1.clone());
        }
    };
    if let Err(error) = fs::create_dir_all(&app_data_dir) {
        return (
            Err(format!(
                "Could not create {}: {error}",
                app_data_dir.display()
            )),
            viable_candidates[0].1.clone(),
        );
    }
    let model_storage_dir = env::var("FISALIA_MODEL_STORAGE_DIR")
        .ok()
        .filter(|path| !path.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| app_data_dir.join("models"));
    if let Err(error) = fs::create_dir_all(&model_storage_dir) {
        return (
            Err(format!(
                "Could not create model storage at {}: {error}",
                model_storage_dir.display()
            )),
            viable_candidates[0].1.clone(),
        );
    }
    let model_storage_dir = match model_storage_dir.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            return (
                Err(format!(
                    "Could not resolve model storage at {}: {error}",
                    model_storage_dir.display()
                )),
                viable_candidates[0].1.clone(),
            );
        }
    };

    let data_root = app_data_dir.parent().unwrap_or(&app_data_dir);
    let temp_dir = data_root.join("temp");
    if let Err(error) = fs::create_dir_all(&temp_dir) {
        return (
            Err(format!(
                "Could not create runtime temporary directory {}: {error}",
                temp_dir.display()
            )),
            viable_candidates[0].1.clone(),
        );
    }
    let hf_home = app_data_dir.join("huggingface");
    let torch_home = app_data_dir.join("torch");

    let log_dir = app_data_dir.join("logs");
    if let Err(error) = fs::create_dir_all(&log_dir) {
        return (
            Err(format!("Could not create {}: {error}", log_dir.display())),
            viable_candidates[0].1.clone(),
        );
    }
    let log_path = log_dir.join("backend.log");
    let port = match reserve_local_port() {
        Ok(port) => port,
        Err(error) => return (Err(error), viable_candidates[0].1.clone()),
    };
    let shutdown_token = Uuid::new_v4().to_string();
    let _log_file = match OpenOptions::new().create(true).append(true).open(&log_path) {
        Ok(file) => file,
        Err(error) => {
            return (
                Err(format!("Could not open {}: {error}", log_path.display())),
                viable_candidates[0].1.clone(),
            );
        }
    };

    let mut errors = Vec::new();
    for (python, report) in viable_candidates {
        let mut command = Command::new(&python);
        command
            .args(["-m", "app.main"])
            .current_dir(&backend_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("FISALIA_APP_DATA_DIR", &app_data_dir)
            .env("FISALIA_MODEL_STORAGE_DIR", &model_storage_dir)
            .env("HF_HOME", &hf_home)
            .env("HUGGINGFACE_HUB_CACHE", hf_home.join("hub"))
            .env("TORCH_HOME", &torch_home)
            .env("TEMP", &temp_dir)
            .env("TMP", &temp_dir)
            .env("FISALIA_BACKEND_PORT", port.to_string())
            .env("FISALIA_BACKEND_SHUTDOWN_TOKEN", &shutdown_token)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        hide_child_console(&mut command);
        let result = command.spawn();

        match result {
            Ok(mut child) => {
                let echo_to_console =
                    env::var("FISALIA_CONSOLE_LOGS").is_ok_and(|value| value == "1");
                if let Some(stdout) = child.stdout.take() {
                    relay_backend_output(stdout, log_path.clone(), false, echo_to_console);
                }
                if let Some(stderr) = child.stderr.take() {
                    relay_backend_output(stderr, log_path.clone(), true, echo_to_console);
                }
                return (
                    Ok((
                        child,
                        format!("http://127.0.0.1:{port}"),
                        log_path.display().to_string(),
                        port,
                        shutdown_token,
                    )),
                    report,
                );
            }
            Err(_) => errors.push(python.display().to_string()),
        }
    }

    (
        Err(format!(
            "Could not start the validated Python interpreter(s): {}",
            errors.join("; ")
        )),
        latest_report,
    )
}

fn request_backend_shutdown(port: u16, token: &str) -> Result<(), String> {
    let address = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_millis(300))
        .map_err(|error| format!("Could not reach the local backend: {error}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(1)))
        .map_err(|error| format!("Could not configure backend shutdown: {error}"))?;
    write!(
        stream,
        "POST /api/v1/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Fisalia-Shutdown-Token: {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
    .map_err(|error| format!("Could not request backend shutdown: {error}"))?;

    let mut response = Vec::new();
    stream
        .read_to_end(&mut response)
        .map_err(|error| format!("Could not confirm backend shutdown request: {error}"))?;
    if !String::from_utf8_lossy(&response).starts_with("HTTP/1.1 202") {
        return Err("The backend did not accept the shutdown request.".to_string());
    }

    Ok(())
}

fn stop_backend(state: &BackendState) {
    let mut runtime = match state.0.lock() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("Could not access backend process during shutdown: {error}");
            return;
        }
    };

    if let Some(mut child) = runtime.child.take() {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut shutdown_requested = false;
        while Instant::now() < deadline {
            if !shutdown_requested {
                if let (Some(port), Some(token)) = (runtime.port, runtime.shutdown_token.as_deref())
                {
                    shutdown_requested = request_backend_shutdown(port, token).is_ok();
                }
            }

            match child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => thread::sleep(Duration::from_millis(100)),
                Err(error) => {
                    eprintln!("Could not check backend process during shutdown: {error}");
                    break;
                }
            }
        }

        if !shutdown_requested {
            eprintln!("Backend did not accept a graceful shutdown request.");
        }
        if let Err(error) = child.kill() {
            eprintln!("Could not stop backend process after shutdown timeout: {error}");
        }
        if let Err(error) = child.wait() {
            eprintln!("Could not wait for backend process to exit: {error}");
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .manage(BackendState::default())
        .manage(runtime::provision::ProvisioningState::default())
        .manage(runtime::comfyui::ComfyUiInstallState::default())
        .setup(|app| {
            runtime::provision::recover(
                app.state::<runtime::provision::ProvisioningState>().inner(),
            );
            let state = app.state::<BackendState>();
            let (startup, diagnostics) = start_backend(app.handle());
            match startup {
                Ok((child, base_url, log_path, port, shutdown_token)) => {
                    let mut runtime = state.0.lock().map_err(|error| {
                        std::io::Error::other(format!("Backend state is unavailable: {error}"))
                    })?;
                    runtime.child = Some(child);
                    runtime.base_url = base_url;
                    runtime.log_path = Some(log_path);
                    runtime.port = Some(port);
                    runtime.shutdown_token = Some(shutdown_token);
                    runtime.runtime_diagnostics = Some(diagnostics);
                }
                Err(error) => {
                    eprintln!("Local backend startup failed: {error}");
                    let mut runtime = state.0.lock().map_err(|lock_error| {
                        std::io::Error::other(format!("Backend state is unavailable: {lock_error}"))
                    })?;
                    runtime.startup_error = Some(error);
                    runtime.runtime_diagnostics = Some(diagnostics);
                }
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            backend_connection,
            backend_retry_startup,
            open_main_after_startup,
            runtime_diagnostics,
            runtime_provision_status,
            runtime_provision_start,
            runtime_provision_cancel,
            runtime_provision_log,
            runtime_data_directory,
            comfyui_install_status,
            comfyui_install_start,
            comfyui_install_cancel,
            open_gallery_directory,
            open_gallery_image
        ])
        .build(tauri::generate_context!())
        .expect("error while building Fisalia Image Studio");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            stop_backend(app_handle.state::<BackendState>().inner());
        }
    });
}
