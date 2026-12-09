use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};
use zip::ZipArchive;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const CPYTHON_LOCK: &str = include_str!("../../../backend/runtime-lock.json");
const DIAGNOSTICS_SCRIPT: &str = include_str!("../../../backend/app/runtime/diagnostics.py");
const RUNTIME_ID: &str = "cpython-3-14-10-win-x64-cu128";
const BACKEND_RUNTIME_API_VERSION: u32 = 1;
const ESTIMATED_DISK_BYTES: u64 = 12 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeDownloadProgress {
    pub id: String,
    pub file_name: String,
    pub status: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ProvisionStatus {
    pub job_id: String,
    pub status: String,
    pub phase: String,
    pub step: String,
    pub message: String,
    pub runtime_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub downloads: Vec<RuntimeDownloadProgress>,
    pub available_disk_bytes: Option<u64>,
    pub estimated_disk_bytes: u64,
    pub cancel_requested: bool,
    pub error_code: Option<String>,
}

impl Default for ProvisionStatus {
    fn default() -> Self {
        Self {
            job_id: String::new(),
            status: "idle".to_string(),
            phase: "idle".to_string(),
            step: "idle".to_string(),
            message: "No runtime provisioning job is active.".to_string(),
            runtime_id: RUNTIME_ID.to_string(),
            downloaded_bytes: 0,
            total_bytes: 0,
            downloads: Vec::new(),
            available_disk_bytes: None,
            estimated_disk_bytes: ESTIMATED_DISK_BYTES,
            cancel_requested: false,
            error_code: None,
        }
    }
}

#[derive(Clone)]
pub struct ProvisioningState {
    status: Arc<Mutex<ProvisionStatus>>,
    cancel: Arc<AtomicBool>,
    child: Arc<Mutex<Option<Child>>>,
}

impl Default for ProvisioningState {
    fn default() -> Self {
        Self {
            status: Arc::new(Mutex::new(ProvisionStatus::default())),
            child: Arc::new(Mutex::new(None)),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl ProvisioningState {
    pub fn snapshot(&self) -> ProvisionStatus {
        self.status
            .lock()
            .map(|status| status.clone())
            .unwrap_or_else(|_| ProvisionStatus::default())
    }

    fn update(&self, update: impl FnOnce(&mut ProvisionStatus)) {
        if let Ok(mut status) = self.status.lock() {
            update(&mut status);
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.update(|status| {
            status.cancel_requested = true;
            status.status = "cancelling".to_string();
            status.message =
                "Cancellation requested. The incomplete runtime is being stopped.".to_string();
        });
        if let Ok(mut child) = self.child.lock() {
            if let Some(process) = child.as_mut() {
                let _ = process.kill();
            }
        }
    }

    fn clear_child(&self) {
        if let Ok(mut child) = self.child.lock() {
            *child = None;
        }
    }

    fn set_child(&self, child: Child) {
        if let Ok(mut slot) = self.child.lock() {
            *slot = Some(child);
        }
    }
}

#[derive(Clone)]
struct Paths {
    runtime_root: PathBuf,
    temp_root: PathBuf,
}

fn paths_for_app() -> Result<Paths, String> {
    let repository_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    if let Some(data_root) = super::data_root(&repository_root) {
        return Ok(Paths {
            runtime_root: data_root.join("runtime"),
            temp_root: data_root.join("temp"),
        });
    }

    let local_app_data = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| "Windows Local AppData is unavailable.".to_string())?;
    let base = local_app_data.join("Fisalia").join("FisaImage");
    Ok(Paths {
        runtime_root: base.join("Runtime"),
        temp_root: base.join("Temp"),
    })
}

pub fn data_directory() -> Result<String, String> {
    let paths = paths_for_app()?;
    paths
        .runtime_root
        .parent()
        .map(|path| path.display().to_string())
        .ok_or_else(|| "Could not determine the runtime data directory.".to_string())
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeLogSnapshot {
    pub path: String,
    pub contents: String,
}

pub fn log_snapshot() -> Result<RuntimeLogSnapshot, String> {
    let paths = paths_for_app()?;
    let log_path = paths.runtime_root.join("logs").join("provisioning.log");
    let contents = match fs::read_to_string(&log_path) {
        Ok(contents) => contents
            .chars()
            .rev()
            .take(16_000)
            .collect::<String>()
            .chars()
            .rev()
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            "Runtime setup log is empty. Start installation to see progress here.".to_string()
        }
        Err(error) => return Err(format!("Could not read runtime setup log: {error}")),
    };
    Ok(RuntimeLogSnapshot {
        path: log_path.display().to_string(),
        contents,
    })
}

fn hide_child_console(command: &mut Command) {
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    #[cfg(not(windows))]
    let _ = command;
}

fn runtime_id() -> &'static str {
    RUNTIME_ID
}

fn write_json_atomic(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create {}: {error}", parent.display()))?;
    }
    let temporary = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or("json")
    ));
    let json = serde_json::to_vec_pretty(value)
        .map_err(|error| format!("Could not serialize runtime JSON: {error}"))?;
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&temporary)
        .map_err(|error| {
            format!(
                "Could not open temporary runtime file {}: {error}",
                temporary.display()
            )
        })?;
    file.write_all(&json)
        .map_err(|error| format!("Could not write runtime JSON: {error}"))?;
    file.write_all(b"\n")
        .map_err(|error| format!("Could not finalize runtime JSON: {error}"))?;
    file.sync_all()
        .map_err(|error| format!("Could not flush runtime JSON: {error}"))?;
    drop(file);
    atomic_replace(&temporary, path)
}

fn atomic_replace(source: &Path, destination: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
        };

        let source: Vec<u16> = source.as_os_str().encode_wide().chain(Some(0)).collect();
        let destination_wide: Vec<u16> = destination
            .as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect();
        let result = unsafe {
            MoveFileExW(
                source.as_ptr(),
                destination_wide.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if result == 0 {
            return Err(format!(
                "Could not atomically replace {}",
                destination.display()
            ));
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        fs::rename(source, destination)
            .map_err(|error| format!("Could not atomically replace runtime file: {error}"))
    }
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut file =
        File::open(path).map_err(|error| format!("Could not open {}: {error}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn verify_sha256(path: &Path, expected: &str) -> Result<(), String> {
    let actual = file_sha256(path)?;
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(format!(
            "Integrity check failed for {}.",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("download")
        ));
    }
    Ok(())
}

fn read_lock() -> Result<Value, String> {
    let lock: Value = serde_json::from_str(CPYTHON_LOCK)
        .map_err(|error| format!("The bundled runtime lock is invalid: {error}"))?;
    if lock.get("lock_schema_version").and_then(Value::as_u64) != Some(1) {
        return Err("The bundled runtime lock uses an unsupported schema.".to_string());
    }
    if lock.get("python_version").and_then(Value::as_str) != Some("3.14.10") {
        return Err("The bundled runtime lock has an unexpected Python version.".to_string());
    }
    Ok(lock)
}

fn available_disk_bytes(path: &Path) -> Option<u64> {
    fs::create_dir_all(path).ok()?;
    fs2::available_space(path).ok()
}

fn download_file(
    id: &str,
    file_name: &str,
    url: &str,
    destination: &Path,
    expected_sha256: &str,
    state: &ProvisioningState,
) -> Result<(), String> {
    state.update(|status| {
        if let Some(file) = status.downloads.iter_mut().find(|file| file.id == id) {
            file.status = "downloading".to_string();
            file.downloaded_bytes = 0;
            file.total_bytes = 0;
        } else {
            status.downloads.push(RuntimeDownloadProgress {
                id: id.to_string(),
                file_name: file_name.to_string(),
                status: "downloading".to_string(),
                downloaded_bytes: 0,
                total_bytes: 0,
            });
        }
    });
    if destination.is_file() {
        if verify_sha256(destination, expected_sha256).is_ok() {
            let size = fs::metadata(destination)
                .map(|metadata| metadata.len())
                .unwrap_or(0);
            state.update(|status| {
                status.downloaded_bytes = size;
                status.total_bytes = size;
                if let Some(file) = status.downloads.iter_mut().find(|file| file.id == id) {
                    file.status = "completed".to_string();
                    file.downloaded_bytes = size;
                    file.total_bytes = size;
                }
            });
            return Ok(());
        }
        fs::remove_file(destination).map_err(|error| {
            format!(
                "Could not replace incomplete download {}: {error}",
                destination.display()
            )
        })?;
    }

    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create download directory: {error}"))?;
    }

    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(20 * 60))
        .build()
        .map_err(|error| format!("Could not create download client: {error}"))?;
    let mut response = client
        .get(url)
        .send()
        .map_err(|error| format!("The runtime download could not start: {error}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "The runtime download returned HTTP {}.",
            response.status().as_u16()
        ));
    }
    let total = response.content_length().unwrap_or(0);
    state.update(|status| {
        status.downloaded_bytes = 0;
        status.total_bytes = total;
        if let Some(file) = status.downloads.iter_mut().find(|file| file.id == id) {
            file.total_bytes = total;
        }
    });

    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(destination)
        .map_err(|error| format!("Could not create download file: {error}"))?;
    let mut downloaded = 0_u64;
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        if state.cancel.load(Ordering::SeqCst) {
            drop(file);
            let _ = fs::remove_file(destination);
            return Err("Runtime provisioning was cancelled.".to_string());
        }
        let read = response
            .read(&mut buffer)
            .map_err(|error| format!("The runtime download failed: {error}"))?;
        if read == 0 {
            break;
        }
        file.write_all(&buffer[..read])
            .map_err(|error| format!("Could not write runtime download: {error}"))?;
        downloaded += read as u64;
        state.update(|status| {
            status.downloaded_bytes = downloaded;
            status.total_bytes = total;
            if let Some(file) = status.downloads.iter_mut().find(|file| file.id == id) {
                file.downloaded_bytes = downloaded;
                file.total_bytes = total;
            }
        });
    }
    file.sync_all()
        .map_err(|error| format!("Could not flush runtime download: {error}"))?;
    drop(file);
    verify_sha256(destination, expected_sha256)?;
    state.update(|status| {
        if let Some(file) = status.downloads.iter_mut().find(|file| file.id == id) {
            file.status = "completed".to_string();
            file.downloaded_bytes = downloaded;
            file.total_bytes = total.max(downloaded);
        }
    });
    Ok(())
}

fn run_command(
    state: &ProvisioningState,
    executable: &Path,
    arguments: &[&str],
    log_path: &Path,
    current_dir: Option<&Path>,
) -> Result<(), String> {
    if state.cancel.load(Ordering::SeqCst) {
        return Err("Runtime provisioning was cancelled.".to_string());
    }
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Could not create runtime log directory: {error}"))?;
    }
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(|error| format!("Could not open runtime provisioning log: {error}"))?;
    let mut command = Command::new(executable);
    command
        .args(arguments)
        .stdout(Stdio::from(log.try_clone().map_err(|error| {
            format!("Could not prepare runtime provisioning log: {error}")
        })?))
        .stderr(Stdio::from(log));
    hide_child_console(&mut command);
    if let Some(directory) = current_dir {
        command.current_dir(directory);
    }
    let child = command.spawn().map_err(|error| {
        format!(
            "Could not start {}: {error}",
            executable
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("runtime process")
        )
    })?;
    state.set_child(child);
    loop {
        if state.cancel.load(Ordering::SeqCst) {
            if let Ok(mut child) = state.child.lock() {
                if let Some(process) = child.as_mut() {
                    let _ = process.kill();
                }
            }
            state.clear_child();
            return Err("Runtime provisioning was cancelled.".to_string());
        }
        let finished = {
            if let Ok(mut child) = state.child.lock() {
                child
                    .as_mut()
                    .and_then(|process| process.try_wait().ok())
                    .flatten()
            } else {
                None
            }
        };
        if let Some(status) = finished {
            state.clear_child();
            if !status.success() {
                return Err(format!(
                    "A runtime installation process failed. See {}.",
                    log_path.display()
                ));
            }
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn run_probe(
    state: &ProvisioningState,
    python: &Path,
    runtime_root: &Path,
    active_pointer: &Path,
    log_path: &Path,
) -> Result<Value, String> {
    let lock_text = CPYTHON_LOCK.to_string();
    let mut command = Command::new(python);
    command
        .arg("-c")
        .arg("exec(compile(__import__('sys').stdin.read(), '<runtime-probe>', 'exec'))")
        .arg("--mode")
        .arg("installed")
        .arg("--runtime-root")
        .arg(runtime_root)
        .arg("--active-runtime")
        .arg(active_pointer)
        .arg("--expected-lock-json")
        .arg(&lock_text)
        .arg("--backend-api-version")
        .arg(BACKEND_RUNTIME_API_VERSION.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    hide_child_console(&mut command);
    let mut child = command
        .spawn()
        .map_err(|error| format!("Could not start the managed runtime health probe: {error}"))?;
    if let Some(mut input) = child.stdin.take() {
        input
            .write_all(DIAGNOSTICS_SCRIPT.as_bytes())
            .map_err(|error| format!("Could not send the runtime health probe: {error}"))?;
    }
    state.set_child(child);
    loop {
        if state.cancel.load(Ordering::SeqCst) {
            if let Ok(mut child) = state.child.lock() {
                if let Some(process) = child.as_mut() {
                    let _ = process.kill();
                }
            }
            state.clear_child();
            return Err("Runtime provisioning was cancelled.".to_string());
        }
        let finished = {
            if let Ok(mut child) = state.child.lock() {
                child
                    .as_mut()
                    .and_then(|process| process.try_wait().ok())
                    .flatten()
            } else {
                None
            }
        };
        if finished.is_some() {
            let output = if let Ok(mut child) = state.child.lock() {
                child
                    .take()
                    .and_then(|process| process.wait_with_output().ok())
            } else {
                None
            };
            let output = output.ok_or_else(|| {
                format!(
                    "The managed runtime health probe produced no result. See {}.",
                    log_path.display()
                )
            })?;
            if !output.status.success() {
                return Err("The managed runtime health probe failed.".to_string());
            }
            let report: Value = serde_json::from_slice(&output.stdout).map_err(|_| {
                "The managed runtime returned an invalid health diagnostic response.".to_string()
            })?;
            return Ok(report);
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn hash_required_files(runtime_directory: &Path) -> Result<Map<String, Value>, String> {
    let mut required = Map::new();
    let candidates = [
        "python/python.exe",
        "venv/Scripts/python.exe",
        "venv/pyvenv.cfg",
        "venv/Lib/site-packages/torch/__init__.py",
        "venv/Lib/site-packages/diffusers/__init__.py",
        "venv/Lib/site-packages/transformers/__init__.py",
        "venv/Lib/site-packages/accelerate/__init__.py",
        "venv/Lib/site-packages/peft/__init__.py",
        "venv/Lib/site-packages/safetensors/__init__.py",
    ];
    for relative in candidates {
        let path = runtime_directory.join(relative);
        if path.is_file() {
            required.insert(relative.to_string(), json!(file_sha256(&path)?));
        }
    }
    Ok(required)
}

fn write_active_pointer(path: &Path, runtime_id: &str) -> Result<(), String> {
    write_json_atomic(
        path,
        &json!({
            "schema_version": 1,
            "runtime_id": runtime_id,
        }),
    )
}

fn save_previous_runtime(runtime_root: &Path) -> Result<(), String> {
    let active = runtime_root.join("active-runtime.json");
    if !active.is_file() {
        let previous = runtime_root.join("previous-runtime.json");
        if previous.is_file() {
            fs::remove_file(&previous).map_err(|error| {
                format!("Could not clear the previous runtime pointer: {error}")
            })?;
        }
        return Ok(());
    }
    let text = fs::read_to_string(&active)
        .map_err(|error| format!("Could not read the current active runtime: {error}"))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| format!("Could not parse the current active runtime: {error}"))?;
    let runtime_id = value
        .get("runtime_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "The current active runtime pointer has no runtime ID.".to_string())?;
    write_json_atomic(
        &runtime_root.join("previous-runtime.json"),
        &json!({
            "schema_version": 1,
            "runtime_id": runtime_id,
        }),
    )
}

fn write_state(paths: &Paths, status: &str, stage: &str, runtime_id: &str) -> Result<(), String> {
    write_json_atomic(
        &paths
            .temp_root
            .join("runtime-install")
            .join("provision-state.json"),
        &json!({
            "schema_version": 1,
            "status": status,
            "stage": stage,
            "runtime_id": runtime_id,
        }),
    )
}

fn provision_locked_runtime(state: &ProvisioningState) -> Result<(), String> {
    let paths = paths_for_app()?;
    fs::create_dir_all(&paths.runtime_root)
        .map_err(|error| format!("Could not create managed runtime root: {error}"))?;
    fs::create_dir_all(&paths.temp_root)
        .map_err(|error| format!("Could not create managed temp root: {error}"))?;

    let available = available_disk_bytes(&paths.runtime_root);
    state.update(|status| {
        status.available_disk_bytes = available;
    });
    if available.unwrap_or(0) < ESTIMATED_DISK_BYTES {
        return Err(format!(
            "Insufficient disk space. FisaImage estimates {} bytes are required.",
            ESTIMATED_DISK_BYTES
        ));
    }

    let lock = read_lock()?;
    let python_distribution = lock
        .get("python_distribution")
        .ok_or_else(|| "The runtime lock does not define a CPython distribution.".to_string())?;
    let python_url = python_distribution
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| "The CPython distribution URL is missing.".to_string())?;
    let python_hash = python_distribution
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| "The CPython distribution checksum is missing.".to_string())?;
    let python_filename = python_distribution
        .get("filename")
        .and_then(Value::as_str)
        .unwrap_or("python-3.14.10-amd64.zip");
    let torch_wheel = lock
        .get("torch_wheel")
        .ok_or_else(|| "The runtime lock does not define a CUDA Torch wheel.".to_string())?;
    let torch_url = torch_wheel
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| "The CUDA Torch wheel URL is missing.".to_string())?;
    let torch_hash = torch_wheel
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| "The CUDA Torch wheel checksum is missing.".to_string())?;
    let torch_filename = torch_wheel
        .get("filename")
        .and_then(Value::as_str)
        .unwrap_or("torch-2.11.0+cu128-cp314-cp314-win_amd64.whl");

    write_state(&paths, "provisioning", "disk_preflight", runtime_id())?;
    state.update(|status| {
        status.status = "running".to_string();
        status.phase = "preflight".to_string();
        status.step = "disk_space".to_string();
        status.message = "Checking Windows x64 runtime disk requirements.".to_string();
    });

    let download_dir = paths.temp_root.join("downloads");
    fs::create_dir_all(&download_dir)
        .map_err(|error| format!("Could not create runtime download directory: {error}"))?;
    let python_zip = download_dir.join(python_filename);
    let torch_wheel_path = download_dir.join(torch_filename);
    let runtime_directory = paths.runtime_root.join("versions").join(runtime_id());
    if runtime_directory.exists() {
        fs::remove_dir_all(&runtime_directory).map_err(|error| {
            format!(
                "Could not clear the incomplete runtime directory {}: {error}",
                runtime_directory.display()
            )
        })?;
    }
    fs::create_dir_all(&runtime_directory)
        .map_err(|error| format!("Could not create runtime version directory: {error}"))?;

    state.update(|status| {
        status.phase = "download".to_string();
        status.step = "cpython".to_string();
        status.message =
            "Downloading the official Windows x64 CPython 3.14.10 distribution.".to_string();
    });
    write_state(&paths, "provisioning", "downloading_cpython", runtime_id())?;
    download_file(
        "cpython",
        python_filename,
        python_url,
        &python_zip,
        python_hash,
        state,
    )?;

    state.update(|status| {
        status.phase = "download".to_string();
        status.step = "torch_wheel".to_string();
        status.message = "Downloading the verified CUDA 12.8 Torch wheel.".to_string();
    });
    write_state(&paths, "provisioning", "downloading_torch", runtime_id())?;
    download_file(
        "torch",
        torch_filename,
        torch_url,
        &torch_wheel_path,
        torch_hash,
        state,
    )?;

    state.update(|status| {
        status.phase = "install".to_string();
        status.step = "extract_cpython".to_string();
        status.message = "Installing CPython into the final runtime version directory.".to_string();
    });
    let python_directory = runtime_directory.join("python");
    fs::create_dir_all(&python_directory)
        .map_err(|error| format!("Could not create base Python directory: {error}"))?;
    let zip_file = File::open(&python_zip)
        .map_err(|error| format!("Could not open CPython archive: {error}"))?;
    let mut archive = ZipArchive::new(zip_file)
        .map_err(|error| format!("The CPython archive is invalid: {error}"))?;
    archive
        .extract(&python_directory)
        .map_err(|error| format!("Could not extract CPython: {error}"))?;
    let python_executable = python_directory.join("python.exe");
    if !python_executable.is_file() {
        return Err("The CPython archive did not contain python.exe.".to_string());
    }

    state.update(|status| {
        status.phase = "install".to_string();
        status.step = "virtual_environment".to_string();
        status.message = "Creating the isolated virtual environment.".to_string();
    });
    write_state(
        &paths,
        "provisioning",
        "creating_virtual_environment",
        runtime_id(),
    )?;
    let venv_directory = runtime_directory.join("venv");
    let log_path = paths.runtime_root.join("logs").join("provisioning.log");
    run_command(
        state,
        &python_executable,
        &["-m", "venv", venv_directory.to_str().unwrap_or("venv")],
        &log_path,
        Some(&runtime_directory),
    )?;
    let venv_python = venv_directory.join("Scripts").join("python.exe");
    if !venv_python.is_file() {
        return Err("Virtual environment creation did not produce python.exe.".to_string());
    }

    state.update(|status| {
        status.phase = "install".to_string();
        status.step = "ensurepip".to_string();
        status.message = "Preparing pip in the isolated virtual environment.".to_string();
    });
    run_command(
        state,
        &venv_python,
        &["-m", "ensurepip", "--upgrade"],
        &log_path,
        Some(&runtime_directory),
    )?;

    state.update(|status| {
        status.phase = "install".to_string();
        status.step = "torch".to_string();
        status.message = "Installing the pinned CUDA-enabled PyTorch wheel.".to_string();
    });
    write_state(&paths, "provisioning", "installing_torch", runtime_id())?;
    run_command(
        state,
        &venv_python,
        &[
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-input",
            "--no-cache-dir",
            "--no-deps",
            torch_wheel_path
                .to_str()
                .ok_or_else(|| "The Torch wheel path is not valid UTF-8.".to_string())?,
        ],
        &log_path,
        Some(&runtime_directory),
    )?;

    state.update(|status| {
        status.phase = "install".to_string();
        status.step = "dependencies".to_string();
        status.message = "Installing the exact pinned backend dependency set.".to_string();
    });
    write_state(
        &paths,
        "provisioning",
        "installing_dependencies",
        runtime_id(),
    )?;
    let packages = lock
        .get("packages")
        .and_then(Value::as_object)
        .ok_or_else(|| "The runtime lock has no package map.".to_string())?;
    let mut package_arguments = vec![
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
        "--no-cache-dir",
        "--no-deps",
    ];
    let mut package_specs = Vec::with_capacity(packages.len());
    for (name, version) in packages {
        if name == "torch" {
            continue;
        }
        let version = version
            .as_str()
            .ok_or_else(|| format!("Invalid lock version for {name}."))?;
        package_specs.push(format!("{name}=={version}"));
    }
    package_specs.sort();
    let package_refs: Vec<&str> = package_specs.iter().map(String::as_str).collect();
    package_arguments.extend(package_refs);
    run_command(
        state,
        &venv_python,
        &package_arguments,
        &log_path,
        Some(&runtime_directory),
    )?;

    state.update(|status| {
        status.phase = "manifest".to_string();
        status.step = "hashes".to_string();
        status.message = "Generating runtime manifest and required-file hashes.".to_string();
    });
    write_state(&paths, "provisioning", "generating_manifest", runtime_id())?;

    let lock_hash = format!("{:x}", Sha256::digest(CPYTHON_LOCK.as_bytes()));
    let mut python_version_command = Command::new(&venv_python);
    python_version_command
        .arg("-c")
        .arg("import sys; print('.'.join(map(str, sys.version_info[:3])))");
    hide_child_console(&mut python_version_command);
    let python_version_output = python_version_command
        .output()
        .map_err(|error| format!("Could not determine the managed Python version: {error}"))?;
    if !python_version_output.status.success() {
        return Err("Could not determine the managed Python version.".to_string());
    }
    let python_version = String::from_utf8_lossy(&python_version_output.stdout)
        .trim()
        .to_string();
    if python_version != "3.14.10" {
        return Err(format!(
            "The provisioned Python is {}, but 3.14.10 was required.",
            python_version
        ));
    }

    let required_files = hash_required_files(&runtime_directory)?;
    let manifest = json!({
        "manifest_schema_version": 1,
        "runtime_id": runtime_id(),
        "platform": "win_amd64",
        "architecture": "x86_64",
        "python_version": python_version,
        "python_executable": "venv/Scripts/python.exe",
        "dependency_lock_sha256": lock_hash,
        "dependencies": packages,
        "backend_compatibility": {
            "min_api": 1,
            "max_api": 1,
        },
        "required_files": required_files,
    });
    write_json_atomic(&runtime_directory.join("runtime-manifest.json"), &manifest)?;

    state.update(|status| {
        status.phase = "health".to_string();
        status.step = "validation".to_string();
        status.message =
            "Running runtime integrity, dependency, GPU, and CUDA validation.".to_string();
    });
    write_state(&paths, "provisioning", "awaiting_activation", runtime_id())?;
    let activation_pointer = paths
        .temp_root
        .join("runtime-install")
        .join("active-runtime.json");
    write_active_pointer(&activation_pointer, runtime_id())?;
    let report = run_probe(
        state,
        &venv_python,
        &paths.runtime_root,
        &activation_pointer,
        &log_path,
    )?;
    if report.get("status").and_then(Value::as_str) != Some("healthy") {
        return Err(
            "The new runtime failed its post-install health validation and was not activated."
                .to_string(),
        );
    }

    state.update(|status| {
        status.phase = "activate".to_string();
        status.step = "atomic_pointer".to_string();
        status.message = "Activating the fully validated runtime.".to_string();
    });
    save_previous_runtime(&paths.runtime_root)?;
    write_active_pointer(
        &paths.runtime_root.join("active-runtime.json"),
        runtime_id(),
    )?;
    write_state(&paths, "complete", "activated", runtime_id())?;

    state.update(|status| {
        status.status = "complete".to_string();
        status.phase = "complete".to_string();
        status.step = "complete".to_string();
        status.message =
            "Managed runtime installed, validated, and activated successfully.".to_string();
        status.cancel_requested = false;
        status.error_code = None;
    });
    Ok(())
}

pub fn start(state: &ProvisioningState) -> ProvisionStatus {
    let snapshot = state.snapshot();
    if snapshot.status == "running" || snapshot.status == "cancelling" {
        return snapshot;
    }

    state.cancel.store(false, Ordering::SeqCst);
    let job_id = uuid::Uuid::new_v4().to_string();
    state.update(|status| {
        *status = ProvisionStatus {
            job_id: job_id.clone(),
            status: "running".to_string(),
            phase: "starting".to_string(),
            step: "preflight".to_string(),
            message: "Starting managed runtime provisioning.".to_string(),
            runtime_id: RUNTIME_ID.to_string(),
            downloaded_bytes: 0,
            total_bytes: 0,
            downloads: vec![
                RuntimeDownloadProgress {
                    id: "cpython".to_string(),
                    file_name: "python-3.14.10-amd64.zip".to_string(),
                    status: "pending".to_string(),
                    downloaded_bytes: 0,
                    total_bytes: 0,
                },
                RuntimeDownloadProgress {
                    id: "torch".to_string(),
                    file_name: "torch-2.11.0+cu128-cp314-cp314-win_amd64.whl".to_string(),
                    status: "pending".to_string(),
                    downloaded_bytes: 0,
                    total_bytes: 0,
                },
            ],
            available_disk_bytes: None,
            estimated_disk_bytes: ESTIMATED_DISK_BYTES,
            cancel_requested: false,
            error_code: None,
        };
    });

    let worker_state = state.clone();
    thread::Builder::new()
        .name("fisalia-runtime-provision".to_string())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
        if let Err(error) = provision_locked_runtime(&worker_state) {
            if worker_state.cancel.load(Ordering::SeqCst) {
                worker_state.update(|status| {
                    for file in &mut status.downloads {
                        if file.status == "downloading" {
                            file.status = "cancelled".to_string();
                        }
                    }
                    status.status = "cancelled".to_string();
                    status.phase = "cancelled".to_string();
                    status.step = "cancelled".to_string();
                    status.message =
                        "Runtime provisioning was cancelled. Existing runtime and data are untouched."
                            .to_string();
                    status.cancel_requested = true;
                    status.error_code = Some("provisioning_cancelled".to_string());
                });
            } else {
                worker_state.update(|status| {
                    for file in &mut status.downloads {
                        if file.status == "downloading" {
                            file.status = "failed".to_string();
                        }
                    }
                    status.status = "failed".to_string();
                    status.phase = "failed".to_string();
                    status.step = "failed".to_string();
                    status.message = "Managed runtime provisioning failed.".to_string();
                    status.cancel_requested = false;
                    status.error_code = Some(error);
                });
            }
            worker_state.clear_child();
        }
        })
        .map_err(|error| {
            state.update(|status| {
                status.status = "failed".to_string();
                status.phase = "failed".to_string();
                status.step = "worker_start".to_string();
                status.message = "Could not start the runtime provisioning worker.".to_string();
                status.error_code = Some(format!("worker_start_failed: {error}"));
            });
        })
        .ok();

    state.snapshot()
}

pub fn cancel(state: &ProvisioningState) -> ProvisionStatus {
    state.cancel();
    state.snapshot()
}

pub fn snapshot(state: &ProvisioningState) -> ProvisionStatus {
    state.snapshot()
}

pub fn recover(state: &ProvisioningState) {
    let Ok(paths) = paths_for_app() else {
        return;
    };
    let state_path = paths
        .temp_root
        .join("runtime-install")
        .join("provision-state.json");
    let Ok(text) = fs::read_to_string(&state_path) else {
        return;
    };
    let Ok(value) = serde_json::from_str::<Value>(&text) else {
        state.update(|status| {
            status.status = "failed".to_string();
            status.error_code = Some("provision_state_corrupted".to_string());
            status.message =
                "Runtime provisioning recovery state is unreadable. No runtime was activated."
                    .to_string();
        });
        return;
    };
    let stage = value
        .get("stage")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let runtime_id = value
        .get("runtime_id")
        .and_then(Value::as_str)
        .unwrap_or(RUNTIME_ID);
    if stage == "awaiting_activation" {
        state.update(|status| {
            status.status = "interrupted".to_string();
            status.phase = "recovery".to_string();
            status.step = "awaiting_activation".to_string();
            status.message =
                "A validated runtime installation was interrupted before activation.".to_string();
            status.runtime_id = runtime_id.to_string();
            status.error_code = None;
        });
    } else if stage != "activated" {
        state.update(|status| {
            status.status = "interrupted".to_string();
            status.phase = "recovery".to_string();
            status.step = stage.to_string();
            status.message =
                "Runtime provisioning was interrupted. Existing runtime and data remain unchanged."
                    .to_string();
            status.runtime_id = runtime_id.to_string();
            status.error_code = Some("provisioning_interrupted".to_string());
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_lock_is_exact_and_windows_x64() {
        let lock = read_lock().expect("runtime lock");
        assert_eq!(lock["platform"], "win_amd64");
        assert_eq!(lock["python_version"], "3.14.10");
        assert_eq!(
            lock["python_distribution"]["sha256"],
            "cc28026a650970cc1570bb127312f1f9634eb67abfe157ae6ca1acbbc627d091"
        );
        assert_eq!(
            lock["torch_wheel"]["sha256"],
            "d6c21797ff75271b4fbdd905e2d703be4ecea5ea5bbdde4d1c201e9c71bc411d"
        );
    }

    #[test]
    fn status_cancel_and_start_are_exposed() {
        let state = ProvisioningState::default();
        assert_eq!(state.snapshot().status, "idle");
        state.cancel();
        assert_eq!(state.snapshot().status, "cancelling");
    }

    #[test]
    fn manifest_hash_helper_accepts_critical_files() {
        let directory =
            std::env::temp_dir().join(format!("fisalia-manifest-{}", uuid::Uuid::new_v4()));
        let python = directory.join("python");
        fs::create_dir_all(&python).expect("create python directory");
        fs::write(python.join("python.exe"), b"python").expect("write python");
        let required = hash_required_files(&directory).expect("hash required files");
        assert!(required.get("python/python.exe").is_some());
        fs::remove_dir_all(directory).expect("remove test directory");
    }

    #[test]
    #[ignore = "Real Windows managed-runtime provisioning test"]
    fn provision_real_managed_runtime() {
        thread::Builder::new()
            .name("real-runtime-provision-test".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                let state = ProvisioningState::default();
                let initial = start(&state);
                assert_eq!(initial.status, "running");

                let deadline = std::time::Instant::now() + Duration::from_secs(45 * 60);
                loop {
                    let status = state.snapshot();
                    if status.status == "complete" {
                        break;
                    }
                    if status.status == "failed" || status.status == "cancelled" {
                        panic!(
                            "Real managed runtime provisioning failed: {}",
                            status.error_code.unwrap_or(status.message)
                        );
                    }
                    if std::time::Instant::now() >= deadline {
                        panic!("Real managed runtime provisioning timed out.");
                    }
                    thread::sleep(Duration::from_secs(2));
                }

                let final_status = state.snapshot();
                assert_eq!(final_status.status, "complete");
                assert_eq!(final_status.runtime_id, RUNTIME_ID);
            })
            .expect("create real provisioning test thread")
            .join()
            .expect("join real provisioning test thread");
    }
}
