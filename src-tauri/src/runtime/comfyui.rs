use fs2::available_space;
use reqwest::blocking::Client;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};
use uuid::Uuid;

const VERSION: &str = "v0.48.0";
const ARCHIVE_URL: &str = "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.48.0/ComfyUI_windows_portable_nvidia.7z";
const ARCHIVE_SHA256: &str = "66356e4e1bf2271f1198c52c6b4260ed6efbc7b606c951aac53df21ab41d3d08";
const ARCHIVE_BYTES: u64 = 2_049_102_226;
const ESTIMATED_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComfyUiInstallStatus {
    pub status: String,
    pub phase: String,
    pub message: String,
    pub version: String,
    pub installed_path: Option<String>,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
    pub available_disk_bytes: Option<u64>,
    pub estimated_disk_bytes: u64,
    pub cancel_requested: bool,
}

impl Default for ComfyUiInstallStatus {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            phase: "idle".into(),
            message: "ComfyUI runtime is optional and is not installed.".into(),
            version: VERSION.into(),
            installed_path: None,
            downloaded_bytes: 0,
            total_bytes: ARCHIVE_BYTES,
            available_disk_bytes: None,
            estimated_disk_bytes: ESTIMATED_BYTES,
            cancel_requested: false,
        }
    }
}

#[derive(Clone)]
pub struct ComfyUiInstallState {
    status: Arc<Mutex<ComfyUiInstallStatus>>,
    cancel: Arc<AtomicBool>,
}

impl Default for ComfyUiInstallState {
    fn default() -> Self {
        Self {
            status: Arc::new(Mutex::new(ComfyUiInstallStatus::default())),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Clone)]
struct Paths {
    root: PathBuf,
    install: PathBuf,
    download: PathBuf,
}

fn paths() -> Result<Paths, String> {
    let repository_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let data_root = super::data_root(&repository_root).ok_or_else(|| {
        "Could not determine the Fisalimage data folder for the optional ComfyUI runtime.".to_string()
    })?;
    let root = data_root.join("runtime").join("comfyui");
    Ok(Paths {
        install: root.join("versions").join(VERSION),
        download: data_root.join("downloads").join("comfyui"),
        root,
    })
}

fn find_comfy_root(root: &Path) -> Option<PathBuf> {
    let mut pending = vec![(root.to_path_buf(), 0usize)];
    while let Some((directory, depth)) = pending.pop() {
        if depth > 4 {
            continue;
        }
        let python = directory.join("python_embeded").join("python.exe");
        let main = directory.join("ComfyUI").join("main.py");
        if python.is_file() && main.is_file() {
            return Some(directory);
        }
        let entries = fs::read_dir(&directory).ok()?;
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                pending.push((entry.path(), depth + 1));
            }
        }
    }
    None
}

fn installed_path(paths: &Paths) -> Option<PathBuf> {
    find_comfy_root(&paths.install)
}

fn disk_space(path: &Path) -> Option<u64> {
    let mut current = Some(path);
    while let Some(candidate) = current {
        if candidate.exists() {
            return available_space(candidate).ok();
        }
        current = candidate.parent();
    }
    None
}

fn update(state: &ComfyUiInstallState, change: impl FnOnce(&mut ComfyUiInstallStatus)) {
    if let Ok(mut status) = state.status.lock() {
        change(&mut status);
    }
}

pub fn snapshot(state: &ComfyUiInstallState) -> ComfyUiInstallStatus {
    let paths = paths().ok();
    let mut status = state
        .status
        .lock()
        .map(|value| value.clone())
        .unwrap_or_default();
    if let Some(paths) = paths {
        status.available_disk_bytes = disk_space(&paths.root);
        if let Some(installed) = installed_path(&paths) {
            if !matches!(status.status.as_str(), "running" | "cancelling") {
                status.status = "installed".into();
                status.phase = "ready".into();
                status.message = "ComfyUI runtime is installed and ready to configure.".into();
                status.installed_path = Some(installed.display().to_string());
            }
        }
    }
    status
}

pub fn start(state: &ComfyUiInstallState) -> ComfyUiInstallStatus {
    if matches!(snapshot(state).status.as_str(), "running" | "cancelling") {
        return snapshot(state);
    }
    let paths = match paths() {
        Ok(paths) => paths,
        Err(error) => {
            update(state, |status| {
                status.status = "failed".into();
                status.phase = "failed".into();
                status.message = error;
            });
            return snapshot(state);
        }
    };
    if let Some(installed) = installed_path(&paths) {
        update(state, |status| {
            status.status = "installed".into();
            status.phase = "ready".into();
            status.message = "ComfyUI runtime is already installed.".into();
            status.installed_path = Some(installed.display().to_string());
        });
        return snapshot(state);
    }
    let available = disk_space(&paths.root);
    if available.is_some_and(|bytes| bytes < ESTIMATED_BYTES) {
        update(state, |status| {
            status.status = "failed".into();
            status.phase = "disk_space".into();
            status.message = "ComfyUI needs about 8 GiB of free space for download and extraction.".into();
            status.available_disk_bytes = available;
        });
        return snapshot(state);
    }
    state.cancel.store(false, Ordering::SeqCst);
    update(state, |status| {
        *status = ComfyUiInstallStatus::default();
        status.status = "running".into();
        status.phase = "download".into();
        status.message = "Downloading the pinned ComfyUI NVIDIA runtime…".into();
        status.available_disk_bytes = available;
    });
    let worker_state = state.clone();
    thread::spawn(move || install(worker_state, paths));
    snapshot(state)
}

pub fn cancel(state: &ComfyUiInstallState) -> ComfyUiInstallStatus {
    state.cancel.store(true, Ordering::SeqCst);
    update(state, |status| {
        if status.status == "running" {
            status.status = "cancelling".into();
            status.cancel_requested = true;
            status.message = "Cancelling the ComfyUI runtime download…".into();
        }
    });
    snapshot(state)
}

fn install(state: ComfyUiInstallState, paths: Paths) {
    let result = install_inner(&state, &paths);
    match result {
        Ok(root) => update(&state, |status| {
            status.status = "installed".into();
            status.phase = "ready".into();
            status.message = "ComfyUI runtime installed. It is not started until selected for inference.".into();
            status.installed_path = Some(root.display().to_string());
            status.cancel_requested = false;
        }),
        Err(error) if state.cancel.load(Ordering::SeqCst) => update(&state, |status| {
            status.status = "cancelled".into();
            status.phase = "cancelled".into();
            status.message = "ComfyUI runtime setup was cancelled.".into();
            status.cancel_requested = true;
            let _ = error;
        }),
        Err(error) => update(&state, |status| {
            status.status = "failed".into();
            status.phase = "failed".into();
            status.message = error;
            status.cancel_requested = false;
        }),
    }
}

fn install_inner(state: &ComfyUiInstallState, paths: &Paths) -> Result<PathBuf, String> {
    fs::create_dir_all(&paths.download)
        .map_err(|error| format!("Could not create ComfyUI download directory: {error}"))?;
    fs::create_dir_all(paths.install.parent().unwrap_or(&paths.root))
        .map_err(|error| format!("Could not create ComfyUI runtime directory: {error}"))?;
    if paths.install.exists() {
        return Err(format!(
            "ComfyUI target folder already exists but is incomplete. Review it before retrying: {}",
            paths.install.display()
        ));
    }

    let download_id = Uuid::new_v4();
    let partial = paths.download.join(format!("{VERSION}-{download_id}.7z.part"));
    let archive = paths.download.join(format!("{VERSION}-{download_id}.7z"));
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(60 * 60))
        .user_agent("Fisalimage-ComfyUI-Runtime")
        .build()
        .map_err(|error| format!("Could not initialize runtime downloader: {error}"))?;
    let mut response = client
        .get(ARCHIVE_URL)
        .send()
        .and_then(reqwest::blocking::Response::error_for_status)
        .map_err(|error| format!("Could not download ComfyUI runtime: {error}"))?;
    let response_size = response.content_length().unwrap_or(ARCHIVE_BYTES);
    if response_size != ARCHIVE_BYTES {
        return Err(format!("ComfyUI release size changed (expected {ARCHIVE_BYTES} bytes, received {response_size})."));
    }
    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&partial)
        .map_err(|error| format!("Could not create temporary ComfyUI archive: {error}"))?;
    let mut digest = Sha256::new();
    let mut downloaded = 0u64;
    let mut buffer = [0u8; 1024 * 1024];
    let download_result = (|| -> Result<(), String> {
        loop {
            if state.cancel.load(Ordering::SeqCst) {
                return Err("Cancelled".into());
            }
            let count = response
                .read(&mut buffer)
                .map_err(|error| format!("ComfyUI runtime download interrupted: {error}"))?;
            if count == 0 {
                break;
            }
            output
                .write_all(&buffer[..count])
                .map_err(|error| format!("Could not save ComfyUI archive: {error}"))?;
            if downloaded.saturating_add(count as u64) > ARCHIVE_BYTES {
                return Err("The ComfyUI archive exceeded the expected pinned release size.".into());
            }
            digest.update(&buffer[..count]);
            downloaded += count as u64;
            let progress = downloaded;
            update(state, |status| status.downloaded_bytes = progress);
        }
        output
            .sync_all()
            .map_err(|error| format!("Could not flush ComfyUI archive: {error}"))?;
        Ok(())
    })();
    drop(output);
    if let Err(error) = download_result {
        let _ = fs::remove_file(&partial);
        return Err(error);
    }
    let actual_digest = format!("{:x}", digest.finalize());
    if actual_digest != ARCHIVE_SHA256 {
        let _ = fs::remove_file(&partial);
        return Err("The ComfyUI archive failed SHA-256 verification and was discarded.".into());
    }
    fs::rename(&partial, &archive)
        .map_err(|error| {
            let _ = fs::remove_file(&partial);
            format!("Could not finalize ComfyUI archive: {error}")
        })?;

    let stage = paths.root.join(format!(".staging-{}", Uuid::new_v4()));
    if let Err(error) = fs::create_dir_all(&stage) {
        let _ = fs::remove_file(&archive);
        return Err(format!("Could not create ComfyUI extraction folder: {error}"));
    }
    update(state, |status| {
        status.phase = "extract".into();
        status.message = "Verifying archive and extracting the ComfyUI runtime…".into();
    });
    // sevenz-rust's default extractor joins archive entry names directly to
    // the destination. Validate every name before writing so an archive path
    // cannot escape the staging directory.
    let stage_for_extract = stage.clone();
    let extraction = sevenz_rust::decompress_file_with_extract_fn(
        &archive,
        &stage,
        move |entry, reader, archive_destination| {
            let relative = archive_destination
                .strip_prefix(&stage_for_extract)
                .map_err(|_| sevenz_rust::Error::other("Archive entry escaped staging directory"))?;
            if relative.components().any(|component| {
                !matches!(component, std::path::Component::Normal(_))
            }) {
                return Err(sevenz_rust::Error::other("Archive contains an unsafe entry path"));
            }
            let safe_destination = stage_for_extract.join(relative);
            sevenz_rust::default_entry_extract_fn(entry, reader, &safe_destination)
        },
    )
    .map_err(|error| format!("Could not safely extract ComfyUI runtime: {error}"));
    if let Err(error) = extraction {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err(error);
    }
    if state.cancel.load(Ordering::SeqCst) {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err("Cancelled".into());
    }
    let stage_canonical = match stage.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            let _ = fs::remove_dir_all(&stage);
            let _ = fs::remove_file(&archive);
            return Err(format!("Could not resolve ComfyUI staging path: {error}"));
        }
    };
    let Some(extracted_root) = find_comfy_root(&stage) else {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err("The ComfyUI release archive did not contain the expected portable runtime files.".into());
    };
    let canonical_extracted = match extracted_root.canonicalize() {
        Ok(path) => path,
        Err(error) => {
            let _ = fs::remove_dir_all(&stage);
            let _ = fs::remove_file(&archive);
            return Err(format!("Could not validate extracted ComfyUI path: {error}"));
        }
    };
    if !canonical_extracted.starts_with(&stage_canonical) {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err("The ComfyUI archive resolved outside its staging directory.".into());
    }
    if paths.install.exists() {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err("ComfyUI target folder appeared during installation; refusing to replace it.".into());
    }
    if let Err(error) = fs::rename(&extracted_root, &paths.install) {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&archive);
        return Err(format!("Could not activate extracted ComfyUI runtime: {error}"));
    }
    let _ = fs::remove_dir_all(&stage);
    let _ = fs::remove_file(&archive);
    Ok(paths.install.clone())
}
