from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib
from importlib import metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import subprocess
import struct
import sys
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
ACTIVE_SCHEMA_VERSION = 1
BACKEND_RUNTIME_API_VERSION = 1
EXPECTED_PYTHON_EXECUTABLE = "venv/Scripts/python.exe"
REQUIRED_DEVELOPMENT_DISTRIBUTIONS = (
    "fastapi",
    "uvicorn",
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "peft",
    "safetensors",
    "pillow",
)


def _package_name(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _version_string(version: Any | None = None) -> str:
    if version is None:
        version = sys.version_info
    return ".".join(str(part) for part in version[:3])


def _architecture_name(machine: str | None = None) -> str:
    machine = (machine or platform.machine()).lower()
    if machine in {"amd64", "x86_64", "x64"}:
        return "x86_64"
    if machine in {"arm64", "aarch64"}:
        return "aarch64"
    return machine


def _read_active_runtime(
    runtime_root: Path,
    active_runtime_path: Path | None,
) -> tuple[str | None, Path | None, list[dict[str, str]]]:
    active_path = active_runtime_path or runtime_root / "active-runtime.json"
    if not active_path.is_file():
        return None, None, [
            {
                "code": "active_runtime_missing",
                "message": "No active managed runtime is configured.",
            }
        ]

    try:
        active = json.loads(active_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, None, [
            {
                "code": "active_runtime_invalid",
                "message": "The active runtime pointer is unreadable or invalid.",
            }
        ]

    if not isinstance(active, dict) or active.get("schema_version") != ACTIVE_SCHEMA_VERSION:
        return None, None, [
            {
                "code": "active_runtime_schema_unsupported",
                "message": "The active runtime pointer uses an unsupported schema.",
            }
        ]

    runtime_id = active.get("runtime_id")
    if (
        not isinstance(runtime_id, str)
        or not runtime_id
        or len(runtime_id) > 96
        or runtime_id in {".", ".."}
        or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in runtime_id)
    ):
        return None, None, [
            {
                "code": "runtime_id_invalid",
                "message": "The active runtime ID is invalid.",
            }
        ]

    runtime_directory = (runtime_root / "versions" / runtime_id).resolve()
    resolved_root = runtime_root.resolve()
    if not _path_is_within(runtime_directory, resolved_root):
        return None, None, [
            {
                "code": "runtime_id_invalid",
                "message": "The active runtime path escapes the managed runtime directory.",
            }
        ]
    return runtime_id, runtime_directory, []


def _validate_installed_runtime(
    runtime_root: Path,
    active_runtime_path: Path | None,
    expected_lock_json: str | None,
    backend_api_version: int,
    architecture: str,
    platform_name: str,
    process_bits: int,
    python_version: str,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    runtime_id, runtime_directory, errors = _read_active_runtime(
        runtime_root, active_runtime_path
    )
    if errors:
        return {
            "runtime_id": runtime_id,
            "runtime_directory": None,
            "manifest_path": None,
            "manifest_schema_version": None,
            "integrity": "invalid",
        }, errors

    assert runtime_directory is not None
    manifest_path = runtime_directory / "runtime-manifest.json"
    if not runtime_directory.is_dir():
        return {
            "runtime_id": runtime_id,
            "runtime_directory": str(runtime_directory),
            "manifest_path": str(manifest_path),
            "manifest_schema_version": None,
            "integrity": "missing",
        }, [
            {
                "code": "runtime_directory_missing",
                "message": "The active runtime directory is missing.",
            }
        ]
    if not manifest_path.is_file():
        return {
            "runtime_id": runtime_id,
            "runtime_directory": str(runtime_directory),
            "manifest_path": str(manifest_path),
            "manifest_schema_version": None,
            "integrity": "invalid",
        }, [
            {
                "code": "runtime_manifest_missing",
                "message": "The active runtime manifest is missing.",
            }
        ]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {
            "runtime_id": runtime_id,
            "runtime_directory": str(runtime_directory),
            "manifest_path": str(manifest_path),
            "manifest_schema_version": None,
            "integrity": "invalid",
        }, [
            {
                "code": "runtime_manifest_invalid",
                "message": "The runtime manifest is unreadable or invalid.",
            }
        ]

    if not isinstance(manifest, dict):
        errors.append(
            {
                "code": "runtime_manifest_invalid",
                "message": "The runtime manifest has an invalid structure.",
            }
        )
    elif manifest.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        errors.append(
            {
                "code": "manifest_schema_unsupported",
                "message": "The runtime manifest schema is not supported.",
            }
        )
    else:
        if manifest.get("runtime_id") != runtime_id:
            errors.append(
                {
                    "code": "runtime_id_mismatch",
                    "message": "The runtime manifest does not match the active runtime ID.",
                }
            )
        if manifest.get("architecture") != architecture:
            errors.append(
                {
                    "code": "wrong_architecture",
                    "message": "The runtime architecture does not match this application.",
                }
            )
        if platform_name != "Windows" or process_bits != 64:
            errors.append(
                {
                    "code": "wrong_architecture",
                    "message": "The managed runtime requires 64-bit Windows.",
                }
            )
        if manifest.get("python_version") != python_version:
            errors.append(
                {
                    "code": "python_version_mismatch",
                    "message": "The runtime Python version does not match its manifest.",
                }
            )
        try:
            locked_python_version = json.loads(expected_lock_json or "{}").get(
                "python_version"
            )
        except (json.JSONDecodeError, AttributeError):
            locked_python_version = None
        if manifest.get("python_version") != locked_python_version:
            errors.append(
                {
                    "code": "python_lock_mismatch",
                    "message": "The runtime Python version does not match the application lock.",
                }
            )
        if manifest.get("python_executable") != EXPECTED_PYTHON_EXECUTABLE:
            errors.append(
                {
                    "code": "python_executable_invalid",
                    "message": "The runtime manifest names an unexpected Python executable.",
                }
            )

        compatibility = manifest.get("backend_compatibility")
        if (
            not isinstance(compatibility, dict)
            or not isinstance(compatibility.get("min_api"), int)
            or not isinstance(compatibility.get("max_api"), int)
            or compatibility["min_api"] > backend_api_version
            or compatibility["max_api"] < backend_api_version
        ):
            errors.append(
                {
                    "code": "backend_runtime_incompatible",
                    "message": "The runtime does not support this backend compatibility API.",
                }
            )

        if expected_lock_json is None:
            errors.append(
                {
                    "code": "dependency_lock_missing",
                    "message": "The application dependency lock is unavailable.",
                }
            )
        else:
            try:
                lock = json.loads(expected_lock_json)
                report_schema = lock.get("lock_schema_version")
                lock_packages = lock.get("packages")
                if manifest.get("platform") != lock.get("platform"):
                    errors.append(
                        {
                            "code": "wrong_architecture",
                            "message": "The runtime platform does not match the application lock.",
                        }
                    )
                if report_schema != 1:
                    errors.append(
                        {
                            "code": "dependency_lock_invalid",
                            "message": "The application dependency lock schema is unsupported.",
                        }
                    )
                if not isinstance(lock_packages, dict):
                    errors.append(
                        {
                            "code": "dependency_lock_invalid",
                            "message": "The application dependency lock has no package map.",
                        }
                    )
                expected_hash = hashlib.sha256(
                    expected_lock_json.encode("utf-8")
                ).hexdigest()
                if manifest.get("dependency_lock_sha256") != expected_hash:
                    errors.append(
                        {
                            "code": "dependency_lock_mismatch",
                            "message": "The runtime was built from a different dependency lock.",
                        }
                    )
                if manifest.get("dependencies") != lock_packages:
                    errors.append(
                        {
                            "code": "dependency_manifest_mismatch",
                            "message": "The runtime dependency list does not match the application lock.",
                        }
                    )
            except (TypeError, AttributeError, json.JSONDecodeError):
                errors.append(
                    {
                        "code": "dependency_lock_invalid",
                        "message": "The application dependency lock is invalid.",
                    }
                )

        required_files = manifest.get("required_files")
        if not isinstance(required_files, dict) or not required_files:
            errors.append(
                {
                    "code": "required_files_invalid",
                    "message": "The runtime manifest has no required-file hashes.",
                }
            )
        else:
            required_paths = {
                "python/python.exe",
                "venv/Scripts/python.exe",
                "venv/pyvenv.cfg",
            }
            if not required_paths.issubset(required_files):
                errors.append(
                    {
                        "code": "required_files_incomplete",
                        "message": "The runtime manifest omits required Python runtime files.",
                    }
                )
            for relative_name, expected_hash in required_files.items():
                if (
                    not isinstance(relative_name, str)
                    or not isinstance(expected_hash, str)
                    or len(expected_hash) != 64
                    or any(char not in "0123456789abcdef" for char in expected_hash.lower())
                ):
                    errors.append(
                        {
                            "code": "required_files_invalid",
                            "message": "A required-file entry in the runtime manifest is invalid.",
                        }
                    )
                    break

                relative_path = PurePosixPath(relative_name)
                if relative_path.is_absolute() or any(
                    part in {"", ".", ".."} for part in relative_path.parts
                ):
                    errors.append(
                        {
                            "code": "required_file_path_invalid",
                            "message": "A required-file path is not a safe relative path.",
                        }
                    )
                    break
                target = (runtime_directory / Path(*relative_path.parts)).resolve()
                if not _path_is_within(target, runtime_directory.resolve()):
                    errors.append(
                        {
                            "code": "required_file_path_invalid",
                            "message": "A required-file path escapes the runtime directory.",
                        }
                    )
                    break
                try:
                    actual_hash = _file_hash(target)
                except OSError:
                    errors.append(
                        {
                            "code": (
                                "python_executable_missing"
                                if relative_name == EXPECTED_PYTHON_EXECUTABLE
                                else "required_file_missing"
                            ),
                            "message": "A required runtime file is missing or unreadable.",
                        }
                    )
                    break
                if actual_hash.lower() != expected_hash.lower():
                    errors.append(
                        {
                            "code": "required_file_hash_mismatch",
                            "message": "A required runtime file failed its integrity check.",
                        }
                    )
                    break

    return {
        "runtime_id": runtime_id,
        "runtime_directory": str(runtime_directory),
        "manifest_path": str(manifest_path),
        "manifest_schema_version": (
            manifest.get("manifest_schema_version")
            if isinstance(manifest, dict)
            else None
        ),
        "integrity": "invalid" if errors else "valid",
    }, errors


def _installed_versions(
    expected_packages: dict[str, str],
    required_packages: tuple[str, ...] = (),
) -> tuple[dict[str, str], list[str], dict[str, str]]:
    versions: dict[str, str] = {}
    missing: list[str] = []
    mismatched: dict[str, str] = {}
    installed_by_name = {
        _package_name(dist.metadata.get("Name", "")): dist.version
        for dist in metadata.distributions()
    }

    packages_to_check = expected_packages or {
        package: "" for package in required_packages
    }
    for package, expected_version in packages_to_check.items():
        actual_version = installed_by_name.get(_package_name(package))
        if actual_version is None:
            missing.append(package)
            continue
        versions[package] = actual_version
        if expected_version and actual_version != expected_version:
            mismatched[package] = actual_version
    return versions, missing, mismatched


def _query_nvidia_smi() -> dict[str, Any]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "gpus": []}
    if result.returncode != 0:
        return {"available": False, "gpus": []}

    gpus: list[dict[str, Any]] = []
    for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
        if len(row) != 4:
            continue
        try:
            total_mib = int(row[2].strip())
            free_mib = int(row[3].strip())
        except ValueError:
            continue
        gpus.append(
            {
                "name": row[0].strip(),
                "driver_version": row[1].strip(),
                "total_vram_bytes": total_mib * 1024**2,
                "available_vram_bytes": free_mib * 1024**2,
            }
        )
    return {"available": bool(gpus), "gpus": gpus}


def _is_windows() -> bool:
    return os.name == "nt"


def _system_memory() -> dict[str, int | None]:
    if _is_windows():
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "total_bytes": int(status.ullTotalPhys),
                "available_bytes": int(status.ullAvailPhys),
            }
        return {"total_bytes": None, "available_bytes": None}

    sysconf = getattr(os, "sysconf", None)
    if not callable(sysconf):
        return {"total_bytes": None, "available_bytes": None}
    try:
        page_size = sysconf("SC_PAGE_SIZE")
        if not isinstance(page_size, int):
            return {"total_bytes": None, "available_bytes": None}
        total_pages = sysconf("SC_PHYS_PAGES")
        if not isinstance(total_pages, int):
            return {"total_bytes": None, "available_bytes": None}
        available_pages = sysconf("SC_AVPHYS_PAGES")
        if not isinstance(available_pages, int):
            return {"total_bytes": None, "available_bytes": None}
    except (AttributeError, OSError, ValueError):
        return {"total_bytes": None, "available_bytes": None}
    return {
        "total_bytes": int(page_size * total_pages),
        "available_bytes": int(page_size * available_pages),
    }


def _cuda_diagnostics(torch_module: Any, nvidia: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "build_version": getattr(getattr(torch_module, "version", None), "cuda", None),
        "initialization": "not_attempted",
        "allocation_test": "not_attempted",
        "available_vram_bytes": None,
    }
    if result["build_version"] is None:
        result["initialization"] = "cpu_only"
        result["allocation_test"] = "not_applicable"
        return result

    try:
        is_available = bool(torch_module.cuda.is_available())
    except Exception:
        result["initialization"] = "failed"
        result["initialization_error"] = "CUDA availability check failed."
        return result
    if not is_available and not nvidia["available"]:
        result["initialization"] = "driver_unavailable"
        result["initialization_error"] = "No NVIDIA driver/GPU was detected."
        return result

    try:
        torch_module.cuda.init()
    except Exception:
        result["initialization"] = "failed"
        result["initialization_error"] = "CUDA initialization failed."
        return result
    result["initialization"] = "passed"

    tensor: Any = None
    try:
        tensor = torch_module.empty((8,), device="cuda")
        tensor.fill_(1)
        tensor.sum().item()
    except Exception:
        result["allocation_test"] = "failed"
        result["allocation_error"] = "The CUDA tensor allocation test failed."
        return result
    finally:
        if tensor is not None:
            del tensor

    result["allocation_test"] = "passed"
    try:
        free_bytes, _ = torch_module.cuda.mem_get_info()
        result["available_vram_bytes"] = int(free_bytes)
    except Exception:
        if nvidia["gpus"]:
            result["available_vram_bytes"] = nvidia["gpus"][0]["available_vram_bytes"]
    return result


def collect_diagnostics(
    *,
    mode: str,
    runtime_root: str | Path | None,
    active_runtime_path: str | Path | None = None,
    expected_lock_json: str | None = None,
    backend_api_version: int = BACKEND_RUNTIME_API_VERSION,
    python_executable: str | None = None,
    python_version: str | None = None,
    architecture: str | None = None,
    platform_name: str | None = None,
    process_bits: int | None = None,
) -> dict[str, Any]:
    if mode not in {"development", "installed"}:
        raise ValueError("Runtime mode must be development or installed.")

    actual_python = python_version or _version_string()
    actual_architecture = _architecture_name(architecture)
    actual_platform = platform_name or platform.system()
    actual_process_bits = process_bits or struct.calcsize("P") * 8
    report: dict[str, Any] = {
        "mode": mode,
        "status": "healthy",
        "runtime_id": "development" if mode == "development" else None,
        "runtime_integrity": "not_checked" if mode == "development" else "invalid",
        "manifest_schema_version": None,
        "python": {
            "executable": python_executable or sys.executable,
            "version": actual_python,
            "architecture": actual_architecture,
            "bits": actual_process_bits,
        },
        "dependencies": {
            "status": "not_checked",
            "versions": {},
            "missing": [],
            "mismatched": {},
        },
        "pytorch": {"version": None, "cuda_version": None},
        "gpu": {
            "detected": False,
            "nvidia_smi_available": False,
            "devices": [],
            "driver_version": None,
            "total_vram_bytes": None,
            "available_vram_bytes": None,
        },
        "cuda": {
            "initialization": "not_attempted",
            "allocation_test": "not_attempted",
            "available_vram_bytes": None,
        },
        "system_memory": _system_memory(),
        "errors": [],
    }

    runtime_directory: Path | None = None
    expected_packages: dict[str, str] = {}
    if mode == "installed":
        if runtime_root is None:
            report["status"] = "runtime_missing"
            report["errors"] = [
                {
                    "code": "runtime_root_missing",
                    "message": "The managed runtime directory is unavailable.",
                }
            ]
            return report
        validation, validation_errors = _validate_installed_runtime(
            Path(runtime_root),
            Path(active_runtime_path) if active_runtime_path else None,
            expected_lock_json,
            backend_api_version,
            actual_architecture,
            actual_platform,
            actual_process_bits,
            actual_python,
        )
        report["runtime_id"] = validation["runtime_id"]
        report["runtime_integrity"] = validation["integrity"]
        report["manifest_path"] = validation["manifest_path"]
        report["manifest_schema_version"] = validation["manifest_schema_version"]
        report["errors"].extend(validation_errors)
        if validation["integrity"] == "missing":
            report["status"] = "runtime_missing"
            return report
        if any(
            error["code"] == "python_executable_missing"
            for error in validation_errors
        ):
            report["status"] = "runtime_missing"
            report["runtime_integrity"] = "missing"
            return report
        if validation["runtime_id"] is None:
            report["status"] = (
                "runtime_missing"
                if any(error["code"] == "active_runtime_missing" for error in validation_errors)
                else "runtime_corrupted"
            )
            if report["status"] == "runtime_missing":
                report["runtime_integrity"] = "missing"
            return report
        runtime_directory = Path(validation["runtime_directory"])
        try:
            lock = json.loads(expected_lock_json or "{}")
            if isinstance(lock.get("packages"), dict):
                expected_packages = lock["packages"]
        except (json.JSONDecodeError, AttributeError):
            expected_packages = {}
        if validation_errors:
            if any(error["code"].startswith("dependency_") for error in validation_errors):
                report["status"] = "dependency_mismatch"
            else:
                report["status"] = "runtime_corrupted"

    if mode == "installed":
        assert runtime_directory is not None
        expected_python = runtime_directory / Path(*EXPECTED_PYTHON_EXECUTABLE.split("/"))
        try:
            resolved_python = Path(python_executable or sys.executable).resolve()
            if resolved_python != expected_python.resolve():
                report["errors"].append(
                    {
                        "code": "python_executable_mismatch",
                        "message": "The running Python executable is not the active runtime interpreter.",
                    }
                )
                report["runtime_integrity"] = "invalid"
                if report["status"] == "healthy":
                    report["status"] = "runtime_corrupted"
        except OSError:
            report["errors"].append(
                {
                    "code": "python_executable_missing",
                    "message": "The active runtime Python executable is missing.",
                }
            )
            report["runtime_integrity"] = "invalid"
            if report["status"] == "healthy":
                report["status"] = "runtime_missing"

    versions, missing, mismatched = _installed_versions(
        expected_packages,
        REQUIRED_DEVELOPMENT_DISTRIBUTIONS if mode == "development" else (),
    )
    report["dependencies"] = {
        "status": "matched" if not missing and not mismatched else "mismatch",
        "versions": versions,
        "missing": missing,
        "mismatched": mismatched,
    }
    if missing or mismatched:
        report["errors"].append(
            {
                "code": "dependency_versions_mismatch",
                "message": "One or more locked Python dependencies are missing or have a different version.",
            }
        )
        if report["status"] == "healthy":
            report["status"] = "dependency_mismatch"

    nvidia = _query_nvidia_smi()
    devices = nvidia["gpus"]
    report["gpu"] = {
        "detected": bool(devices),
        "nvidia_smi_available": nvidia["available"],
        "devices": devices,
        "driver_version": devices[0]["driver_version"] if devices else None,
        "total_vram_bytes": devices[0]["total_vram_bytes"] if devices else None,
        "available_vram_bytes": devices[0]["available_vram_bytes"] if devices else None,
    }

    try:
        torch_module = importlib.import_module("torch")
    except Exception:
        report["errors"].append(
            {
                "code": "torch_import_failed",
                "message": "PyTorch could not be imported by the active Python environment.",
            }
        )
        report["pytorch"] = {"version": versions.get("torch"), "cuda_version": None}
        if report["status"] in {"healthy", "cpu_only"}:
            report["status"] = "dependency_mismatch"
        return report

    torch_version = versions.get("torch")
    cuda_version = getattr(getattr(torch_module, "version", None), "cuda", None)
    report["pytorch"] = {
        "version": torch_version,
        "cuda_version": cuda_version,
    }
    cuda = _cuda_diagnostics(torch_module, nvidia)
    report["cuda"] = cuda
    if cuda["initialization"] == "cpu_only":
        if report["status"] in {"healthy", "dependency_mismatch"} and not (
            missing
            or any(package != "torch" for package in mismatched)
        ):
            report["status"] = "cpu_only"
        report["errors"].append(
            {
                "code": "cpu_only_torch",
                "message": "The installed PyTorch build does not include CUDA support.",
            }
        )
    elif cuda["initialization"] == "driver_unavailable":
        if report["status"] == "healthy":
            report["status"] = "nvidia_driver_unavailable"
        report["errors"].append(
            {
                "code": "nvidia_driver_unavailable",
                "message": "A compatible NVIDIA driver and CUDA device were not detected.",
            }
        )
    elif cuda["initialization"] == "failed":
        if report["status"] == "healthy":
            report["status"] = "cuda_initialization_failure"
        report["errors"].append(
            {
                "code": "cuda_initialization_failure",
                "message": cuda.get("initialization_error", "CUDA initialization failed."),
            }
        )
    elif cuda["allocation_test"] == "failed":
        if report["status"] == "healthy":
            report["status"] = "cuda_allocation_failure"
        report["errors"].append(
            {
                "code": "cuda_allocation_failure",
                "message": cuda.get("allocation_error", "CUDA allocation failed."),
            }
        )
    elif report["status"] == "healthy":
        report["status"] = "healthy"
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("development", "installed"))
    parser.add_argument("--runtime-root")
    parser.add_argument("--active-runtime")
    parser.add_argument("--expected-lock-json")
    parser.add_argument("--backend-api-version", type=int, default=BACKEND_RUNTIME_API_VERSION)
    args = parser.parse_args()
    print(
        json.dumps(
            collect_diagnostics(
                mode=args.mode,
                runtime_root=args.runtime_root,
                active_runtime_path=args.active_runtime,
                expected_lock_json=args.expected_lock_json,
                backend_api_version=args.backend_api_version,
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
