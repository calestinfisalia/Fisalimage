use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    env,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

pub mod provision;
pub mod comfyui;

const DIAGNOSTICS_SCRIPT: &str = include_str!("../../backend/app/runtime/diagnostics.py");
const RUNTIME_LOCK_JSON: &str = include_str!("../../backend/runtime-lock.json");
const BACKEND_RUNTIME_API_VERSION: u32 = 1;

fn hide_child_console(command: &mut Command) {
    #[cfg(windows)]
    command.creation_flags(0x0800_0000);
    #[cfg(not(windows))]
    let _ = command;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeMode {
    Development,
    Installed,
}

impl RuntimeMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Development => "development",
            Self::Installed => "installed",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RuntimeSelection {
    pub mode: RuntimeMode,
    pub runtime_root: Option<PathBuf>,
    pub active_runtime_path: Option<PathBuf>,
    pub python_candidates: Vec<PathBuf>,
    pub discovery_error: Option<(String, String)>,
}

/// Returns the explicit application data directory, the source-workspace data
/// directory in development, or writable data storage beside a release app.
pub fn data_root(repository_root: &Path) -> Option<PathBuf> {
    if let Some(configured) =
        env::var_os("FISALIA_DATA_DIR").or_else(|| env::var_os("FISALIA_PORTABLE_DATA_DIR"))
    {
        let configured = PathBuf::from(configured);
        if !configured.as_os_str().is_empty() {
            return Some(configured);
        }
    }

    let executable_directory = env::current_exe()
        .ok()
        .and_then(|executable| executable.parent().map(Path::to_path_buf));
    let first_existing = |root: &Path| {
        let current = root.join("data");
        if current.is_dir() {
            return Some(current);
        }
        let legacy = root.join("portable-data");
        legacy.is_dir().then_some(legacy)
    };
    let executable_data = executable_directory.as_deref().and_then(first_existing);
    let repository_data = first_existing(repository_root);

    if cfg!(debug_assertions) {
        repository_data.or(executable_data)
    } else {
        executable_data.or_else(|| {
            let application_data = executable_directory?.join("data");
            std::fs::create_dir(&application_data).ok()?;
            Some(application_data)
        })
    }
}

#[derive(Deserialize)]
struct ActiveRuntime {
    schema_version: u32,
    runtime_id: String,
}

pub fn resolve_runtime_paths(
    mode: RuntimeMode,
    local_app_data: Option<&Path>,
    repository_root: &Path,
    python_override: Option<PathBuf>,
) -> RuntimeSelection {
    match mode {
        RuntimeMode::Development => {
            let python_candidates = if let Some(python) = python_override {
                vec![python]
            } else {
                let mut candidates = vec![
                    repository_root
                        .join(".venv")
                        .join("Scripts")
                        .join("python.exe"),
                ];
                candidates.push(PathBuf::from("python"));
                candidates
            };
            RuntimeSelection {
                mode,
                runtime_root: None,
                active_runtime_path: None,
                python_candidates,
                discovery_error: None,
            }
        }
        RuntimeMode::Installed => {
            let runtime_root = data_root(repository_root)
                .map(|portable_root| portable_root.join("runtime"))
                .or_else(|| {
                    local_app_data.map(|local_app_data| {
                        local_app_data
                            .join("Fisalia")
                            .join("FisaImage")
                            .join("Runtime")
                    })
                });
            let Some(runtime_root) = runtime_root else {
                return RuntimeSelection {
                    mode,
                    runtime_root: None,
                    active_runtime_path: None,
                    python_candidates: Vec::new(),
                    discovery_error: Some((
                        "runtime_missing".to_string(),
            "Neither an application data directory nor Windows Local AppData is available."
                            .to_string(),
                    )),
                };
            };
            let active_runtime_path = runtime_root.join("active-runtime.json");
            let active_text = match std::fs::read_to_string(&active_runtime_path) {
                Ok(text) => text,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    return RuntimeSelection {
                        mode,
                        runtime_root: Some(runtime_root),
                        active_runtime_path: Some(active_runtime_path),
                        python_candidates: Vec::new(),
                        discovery_error: Some((
                            "runtime_missing".to_string(),
                            "No active managed Python runtime is installed.".to_string(),
                        )),
                    };
                }
                Err(_) => {
                    return RuntimeSelection {
                        mode,
                        runtime_root: Some(runtime_root),
                        active_runtime_path: Some(active_runtime_path),
                        python_candidates: Vec::new(),
                        discovery_error: Some((
                            "runtime_corrupted".to_string(),
                            "The active runtime pointer cannot be read.".to_string(),
                        )),
                    };
                }
            };
            let active: ActiveRuntime = match serde_json::from_str(&active_text) {
                Ok(active) => active,
                Err(_) => {
                    return RuntimeSelection {
                        mode,
                        runtime_root: Some(runtime_root),
                        active_runtime_path: Some(active_runtime_path),
                        python_candidates: Vec::new(),
                        discovery_error: Some((
                            "runtime_corrupted".to_string(),
                            "The active runtime pointer is invalid.".to_string(),
                        )),
                    };
                }
            };
            if active.schema_version != 1 || !valid_runtime_id(&active.runtime_id) {
                return RuntimeSelection {
                    mode,
                    runtime_root: Some(runtime_root),
                    active_runtime_path: Some(active_runtime_path),
                    python_candidates: Vec::new(),
                    discovery_error: Some((
                        "runtime_corrupted".to_string(),
                        "The active runtime pointer uses an unsupported schema or ID.".to_string(),
                    )),
                };
            }
            let version_directory = runtime_root.join("versions").join(&active.runtime_id);
            let python = version_directory
                .join("venv")
                .join("Scripts")
                .join("python.exe");
            if !python.is_file() {
                return RuntimeSelection {
                    mode,
                    runtime_root: Some(runtime_root),
                    active_runtime_path: Some(active_runtime_path),
                    python_candidates: vec![python],
                    discovery_error: Some((
                        "runtime_missing".to_string(),
                        "The active runtime Python executable is missing.".to_string(),
                    )),
                };
            }
            let canonical_version_directory = version_directory.canonicalize();
            let canonical_python = python.canonicalize();
            if !matches!(
                (canonical_version_directory, canonical_python),
                (Ok(ref version_directory), Ok(ref python))
                    if python.starts_with(version_directory)
            ) {
                return RuntimeSelection {
                    mode,
                    runtime_root: Some(runtime_root),
                    active_runtime_path: Some(active_runtime_path),
                    python_candidates: Vec::new(),
                    discovery_error: Some((
                        "runtime_corrupted".to_string(),
                        "The active Python executable resolves outside its runtime version."
                            .to_string(),
                    )),
                };
            }
            RuntimeSelection {
                mode,
                runtime_root: Some(runtime_root),
                active_runtime_path: Some(active_runtime_path),
                python_candidates: vec![python],
                discovery_error: None,
            }
        }
    }
}

fn valid_runtime_id(runtime_id: &str) -> bool {
    !runtime_id.is_empty()
        && runtime_id.len() <= 96
        && runtime_id
            .bytes()
            .all(|value| value.is_ascii_alphanumeric() || value == b'-' || value == b'_')
}

fn failed_diagnostic(mode: RuntimeMode, status: &str, code: &str, message: &str) -> Value {
    json!({
        "mode": mode.as_str(),
        "status": status,
        "runtime_id": null,
        "runtime_integrity": if status == "runtime_missing" { "missing" } else { "invalid" },
        "manifest_schema_version": null,
        "python": {
            "executable": null,
            "version": null,
            "architecture": null
        },
        "dependencies": {
            "status": "not_checked",
            "versions": {},
            "missing": [],
            "mismatched": {}
        },
        "pytorch": {
            "version": null,
            "cuda_version": null
        },
        "gpu": {
            "detected": false,
            "nvidia_smi_available": false,
            "devices": [],
            "driver_version": null,
            "total_vram_bytes": null,
            "available_vram_bytes": null
        },
        "cuda": {
            "initialization": "not_attempted",
            "allocation_test": "not_attempted",
            "available_vram_bytes": null
        },
        "system_memory": {
            "total_bytes": null,
            "available_bytes": null
        },
        "errors": [{
            "code": code,
            "message": message
        }]
    })
}

pub fn collect_diagnostics(selection: &RuntimeSelection) -> Value {
    if let Some((status, message)) = &selection.discovery_error {
        return failed_diagnostic(
            selection.mode,
            status,
            if status == "runtime_missing" {
                "runtime_missing"
            } else {
                "runtime_discovery_failed"
            },
            message,
        );
    }

    let Some(python) = selection.python_candidates.first() else {
        return failed_diagnostic(
            selection.mode,
            "runtime_missing",
            "python_not_found",
            "No Python interpreter was discovered.",
        );
    };

    let mut command = Command::new(python);
    command
        .arg("-c")
        .arg("exec(compile(__import__('sys').stdin.read(), '<runtime-probe>', 'exec'))")
        .arg("--mode")
        .arg(selection.mode.as_str())
        .arg("--expected-lock-json")
        .arg(RUNTIME_LOCK_JSON)
        .arg("--backend-api-version")
        .arg(BACKEND_RUNTIME_API_VERSION.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    if let Some(runtime_root) = &selection.runtime_root {
        command.arg("--runtime-root").arg(runtime_root);
    }
    if let Some(active_runtime_path) = &selection.active_runtime_path {
        command.arg("--active-runtime").arg(active_runtime_path);
    }
    hide_child_console(&mut command);

    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return failed_diagnostic(
                selection.mode,
                "runtime_missing",
                "python_executable_missing",
                "The selected Python executable could not be found.",
            );
        }
        _ => {
            return failed_diagnostic(
                selection.mode,
                "runtime_corrupted",
                "diagnostic_probe_failed",
                "The Python runtime diagnostic probe could not be completed.",
            );
        }
    };
    let write_result = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("Python diagnostic input is unavailable."))
        .and_then(|mut input| input.write_all(DIAGNOSTICS_SCRIPT.as_bytes()));
    if write_result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
        return failed_diagnostic(
            selection.mode,
            "runtime_corrupted",
            "diagnostic_probe_failed",
            "The Python runtime diagnostic probe could not be completed.",
        );
    }
    let output = match child.wait_with_output() {
        Ok(output) if output.status.success() => output,
        _ => {
            return failed_diagnostic(
                selection.mode,
                "runtime_corrupted",
                "diagnostic_probe_failed",
                "The Python runtime diagnostic probe could not be completed.",
            );
        }
    };

    match serde_json::from_slice::<Value>(&output.stdout) {
        Ok(report) => report,
        Err(_) => failed_diagnostic(
            selection.mode,
            "runtime_corrupted",
            "diagnostic_response_invalid",
            "The Python runtime returned an invalid diagnostic response.",
        ),
    }
}

pub fn selection_for_app(repository_root: &Path) -> RuntimeSelection {
    // The source launcher can opt into the same portable managed runtime used
    // by installed builds. Normal development keeps its isolated .venv/PATH
    // behavior unless run.bat explicitly requests managed runtime mode.
    let use_managed_runtime =
        env::var_os("FISALIA_USE_MANAGED_RUNTIME").is_some_and(|value| value == "1");
    if cfg!(debug_assertions) && !use_managed_runtime {
        return resolve_runtime_paths(
            RuntimeMode::Development,
            None,
            repository_root,
            env::var_os("FISALIA_PYTHON").map(PathBuf::from),
        );
    }
    resolve_runtime_paths(
        RuntimeMode::Installed,
        env::var_os("LOCALAPPDATA").map(PathBuf::from).as_deref(),
        repository_root,
        None,
    )
}

pub fn can_start_backend(report: &Value) -> bool {
    !matches!(
        report.get("status").and_then(Value::as_str),
        Some("runtime_missing" | "runtime_corrupted" | "dependency_mismatch")
    )
}

pub fn startup_message(report: &Value) -> String {
    match report.get("status").and_then(Value::as_str) {
        Some("runtime_missing") => {
            "The managed Python runtime is missing. Runtime setup or repair is required.".into()
        }
        Some("runtime_corrupted") => {
            "The managed Python runtime failed integrity validation. Runtime repair is required."
                .into()
        }
        Some("dependency_mismatch") => {
            "The Python runtime dependencies do not match the application lock.".into()
        }
        _ => "The local Python backend could not start.".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::{RuntimeMode, collect_diagnostics, resolve_runtime_paths};
    use serde_json::Value;
    use std::{
        env,
        path::{Path, PathBuf},
    };

    fn temporary_local_app_data() -> PathBuf {
        std::env::temp_dir().join(format!("fisalia-runtime-test-{}", uuid::Uuid::new_v4()))
    }

    #[test]
    fn development_uses_override_without_global_fallback() {
        let paths = resolve_runtime_paths(
            RuntimeMode::Development,
            None,
            Path::new("D:\\repo"),
            Some(PathBuf::from("custom-python.exe")),
        );
        assert_eq!(
            paths.python_candidates,
            vec![PathBuf::from("custom-python.exe")]
        );
    }

    #[test]
    fn development_preserves_repository_venv_then_path_python() {
        let paths =
            resolve_runtime_paths(RuntimeMode::Development, None, Path::new("D:\\repo"), None);
        assert_eq!(
            paths.python_candidates,
            vec![
                PathBuf::from("D:\\repo\\.venv\\Scripts\\python.exe"),
                PathBuf::from("python")
            ]
        );
    }

    #[test]
    fn installed_mode_uses_fixed_managed_runtime_root() {
        let paths = resolve_runtime_paths(
            RuntimeMode::Installed,
            Some(Path::new("C:\\Users\\user\\AppData\\Local")),
            Path::new("D:\\repo"),
            Some(PathBuf::from("ignored-python.exe")),
        );
        assert_eq!(
            paths.runtime_root,
            Some(PathBuf::from(
                "C:\\Users\\user\\AppData\\Local\\Fisalia\\FisaImage\\Runtime"
            ))
        );
        assert!(paths.python_candidates.is_empty());
    }

    #[test]
    fn installed_mode_reports_missing_active_runtime() {
        let local_app_data = temporary_local_app_data();
        let paths = resolve_runtime_paths(
            RuntimeMode::Installed,
            Some(&local_app_data),
            Path::new("D:\\repo"),
            None,
        );
        assert_eq!(
            paths.discovery_error.as_ref().map(|error| error.0.as_str()),
            Some("runtime_missing")
        );
    }

    #[test]
    fn installed_mode_reports_missing_python_executable() {
        let local_app_data = temporary_local_app_data();
        let runtime_root = local_app_data
            .join("Fisalia")
            .join("FisaImage")
            .join("Runtime");
        std::fs::create_dir_all(&runtime_root).expect("create test runtime root");
        std::fs::write(
            runtime_root.join("active-runtime.json"),
            r#"{"schema_version":1,"runtime_id":"runtime-test"}"#,
        )
        .expect("write active pointer");

        let paths = resolve_runtime_paths(
            RuntimeMode::Installed,
            Some(&local_app_data),
            Path::new("D:\\repo"),
            None,
        );

        assert_eq!(
            paths.discovery_error.as_ref().map(|error| error.0.as_str()),
            Some("runtime_missing")
        );
        assert!(paths.python_candidates[0].ends_with("runtime-test\\venv\\Scripts\\python.exe"));
        std::fs::remove_dir_all(local_app_data).expect("remove test runtime root");
    }

    #[test]
    fn installed_mode_rejects_runtime_path_traversal() {
        let local_app_data = temporary_local_app_data();
        let runtime_root = local_app_data
            .join("Fisalia")
            .join("FisaImage")
            .join("Runtime");
        std::fs::create_dir_all(&runtime_root).expect("create test runtime root");
        std::fs::write(
            runtime_root.join("active-runtime.json"),
            r#"{"schema_version":1,"runtime_id":".._outside"}"#,
        )
        .expect("write active pointer");

        let paths = resolve_runtime_paths(
            RuntimeMode::Installed,
            Some(&local_app_data),
            Path::new("D:\\repo"),
            None,
        );

        assert_eq!(
            paths.discovery_error.as_ref().map(|error| error.0.as_str()),
            Some("runtime_corrupted")
        );
        assert!(paths.python_candidates.is_empty());
        std::fs::remove_dir_all(local_app_data).expect("remove test runtime root");
    }

    #[test]
    #[ignore = "Real installed Windows managed-runtime discovery test"]
    fn installed_mode_discovers_real_managed_runtime_and_is_healthy() {
        let local_app_data = PathBuf::from(env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA"));
        let paths = resolve_runtime_paths(
            RuntimeMode::Installed,
            Some(&local_app_data),
            Path::new("D:\\repo"),
            None,
        );
        assert!(paths.discovery_error.is_none());
        let report = collect_diagnostics(&paths);
        assert_eq!(
            report.get("status").and_then(Value::as_str),
            Some("healthy")
        );
        assert_eq!(
            report.get("runtime_id").and_then(Value::as_str),
            Some("cpython-3-14-10-win-x64-cu128")
        );
    }
}
