import hashlib
import json
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.runtime import diagnostics

LOCK_PATH = Path(__file__).parents[1] / "runtime-lock.json"
LOCK_JSON = LOCK_PATH.read_text(encoding="utf-8")
LOCK: dict[str, Any] = json.loads(LOCK_JSON)
LOCK_PACKAGES: dict[str, str] = LOCK["packages"]
RUNTIME_ID = "cpython-3-14-10-win-x64-cu128-test"


class FakeTensor:
    def fill_(self, _value: int) -> "FakeTensor":
        return self

    def sum(self) -> "FakeTensor":
        return self

    def item(self) -> int:
        return 8


class FakeCuda:
    def __init__(
        self,
        *,
        available: bool = True,
        initialization_fails: bool = False,
        allocation_fails: bool = False,
    ) -> None:
        self.available = available
        self.initialization_fails = initialization_fails
        self.allocation_fails = allocation_fails

    def is_available(self) -> bool:
        return self.available

    def init(self) -> None:
        if self.initialization_fails:
            raise RuntimeError("private CUDA runtime detail")

    def mem_get_info(self) -> tuple[int, int]:
        return 6 * 1024**3, 8 * 1024**3

    def empty(self, _shape: tuple[int, ...], device: str) -> FakeTensor:
        assert device == "cuda"
        if self.allocation_fails:
            raise RuntimeError("private allocation detail")
        return FakeTensor()


def fake_torch(
    *,
    cuda_build: str | None = "12.8",
    cuda: FakeCuda | None = None,
) -> SimpleNamespace:
    cuda_runtime = cuda or FakeCuda()
    return SimpleNamespace(
        version=SimpleNamespace(cuda=cuda_build),
        cuda=cuda_runtime,
        empty=cuda_runtime.empty,
    )


def make_runtime(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    runtime_root = tmp_path / "Runtime"
    runtime_directory = runtime_root / "versions" / RUNTIME_ID
    files = {
        "python/python.exe": b"managed-python",
        "venv/Scripts/python.exe": b"venv-python",
        "venv/pyvenv.cfg": b"home = ../python",
    }
    required_hashes: dict[str, str] = {}
    for relative_name, content in files.items():
        file_path = runtime_directory.joinpath(*relative_name.split("/"))
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
        required_hashes[relative_name] = hashlib.sha256(content).hexdigest()

    active_runtime_path = runtime_root / "active-runtime.json"
    active_runtime_path.parent.mkdir(parents=True, exist_ok=True)
    active_runtime_path.write_text(
        json.dumps({"schema_version": 1, "runtime_id": RUNTIME_ID}),
        encoding="utf-8",
    )
    manifest: dict[str, Any] = {
        "manifest_schema_version": 1,
        "runtime_id": RUNTIME_ID,
        "platform": "win_amd64",
        "architecture": "x86_64",
        "python_version": "3.14.10",
        "python_executable": diagnostics.EXPECTED_PYTHON_EXECUTABLE,
        "dependency_lock_sha256": hashlib.sha256(LOCK_JSON.encode("utf-8")).hexdigest(),
        "dependencies": LOCK_PACKAGES,
        "backend_compatibility": {"min_api": 1, "max_api": 1},
        "required_files": required_hashes,
    }
    manifest_path = runtime_directory / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    python_executable = runtime_directory / "venv" / "Scripts" / "python.exe"
    return runtime_root, active_runtime_path, python_executable, manifest


@pytest.fixture
def healthy_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    installed = [
        SimpleNamespace(metadata={"Name": name}, version=version)
        for name, version in LOCK_PACKAGES.items()
    ]
    monkeypatch.setattr(metadata, "distributions", lambda: installed)
    monkeypatch.setattr(
        diagnostics,
        "_query_nvidia_smi",
        lambda: {
            "available": True,
            "gpus": [
                {
                    "name": "NVIDIA GeForce RTX 5060",
                    "driver_version": "621.47",
                    "total_vram_bytes": 8 * 1024**3,
                    "available_vram_bytes": 7 * 1024**3,
                }
            ],
        },
    )
    monkeypatch.setattr(
        diagnostics,
        "_system_memory",
        lambda: {"total_bytes": 32 * 1024**3, "available_bytes": 24 * 1024**3},
    )
    monkeypatch.setattr(
        diagnostics.importlib,
        "import_module",
        lambda name: fake_torch() if name == "torch" else None,
    )


def installed_diagnostics(
    runtime_root: Path,
    active_runtime_path: Path,
    python_executable: Path,
) -> dict[str, Any]:
    return diagnostics.collect_diagnostics(
        mode="installed",
        runtime_root=runtime_root,
        active_runtime_path=active_runtime_path,
        expected_lock_json=LOCK_JSON,
        python_executable=str(python_executable),
        python_version="3.14.10",
        architecture="x86_64",
        platform_name="Windows",
        process_bits=64,
    )


def test_missing_active_runtime_is_reported(healthy_probe: None, tmp_path: Path) -> None:
    report = diagnostics.collect_diagnostics(
        mode="installed",
        runtime_root=tmp_path / "Runtime",
        expected_lock_json=LOCK_JSON,
        python_version="3.14.10",
        architecture="x86_64",
    )

    assert report["status"] == "runtime_missing"
    assert report["runtime_integrity"] == "missing"


def test_missing_python_executable_is_reported_as_missing(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, _manifest = make_runtime(tmp_path)
    python.unlink()

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_missing"
    assert any(
        error["code"] == "python_executable_missing" for error in report["errors"]
    )


def test_corrupted_manifest_is_reported(healthy_probe: None, tmp_path: Path) -> None:
    runtime_root, active_path, _python, _manifest = make_runtime(tmp_path)
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text("{", encoding="utf-8")

    report = diagnostics.collect_diagnostics(
        mode="installed",
        runtime_root=runtime_root,
        active_runtime_path=active_path,
        expected_lock_json=LOCK_JSON,
        python_version="3.14.10",
        architecture="x86_64",
    )

    assert report["status"] == "runtime_corrupted"


def test_invalid_required_file_hash_is_reported(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    hashes = manifest["required_files"]
    hashes["venv/Scripts/python.exe"] = "0" * 64
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_corrupted"
    assert any(
        error["code"] == "required_file_hash_mismatch" for error in report["errors"]
    )


def test_unsupported_manifest_schema_is_reported(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    manifest["manifest_schema_version"] = 2
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_corrupted"
    assert any(
        error["code"] == "manifest_schema_unsupported" for error in report["errors"]
    )


def test_incompatible_backend_runtime_pair_is_reported(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    manifest["backend_compatibility"] = {"min_api": 2, "max_api": 3}
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_corrupted"
    assert any(
        error["code"] == "backend_runtime_incompatible"
        for error in report["errors"]
    )


def test_wrong_architecture_is_reported(healthy_probe: None, tmp_path: Path) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    manifest["architecture"] = "aarch64"
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_corrupted"
    assert any(error["code"] == "wrong_architecture" for error in report["errors"])


def test_python_version_mismatch_is_reported(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    manifest["python_version"] = "3.14.9"
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "runtime_corrupted"
    assert any(
        error["code"] == "python_version_mismatch" for error in report["errors"]
    )


def test_dependency_lock_mismatch_is_reported(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, manifest = make_runtime(tmp_path)
    manifest["dependency_lock_sha256"] = "0" * 64
    manifest_path = runtime_root / "versions" / RUNTIME_ID / "runtime-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "dependency_mismatch"
    assert any(
        error["code"] == "dependency_lock_mismatch" for error in report["errors"]
    )


def test_missing_dependency_is_reported(
    healthy_probe: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installed = [
        SimpleNamespace(metadata={"Name": name}, version=version)
        for name, version in LOCK_PACKAGES.items()
        if name != "safetensors"
    ]
    monkeypatch.setattr(metadata, "distributions", lambda: installed)
    runtime_root, active_path, python, _manifest = make_runtime(tmp_path)

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "dependency_mismatch"
    assert "safetensors" in report["dependencies"]["missing"]


def test_cpu_only_pytorch_is_distinct(healthy_probe: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        diagnostics.importlib,
        "import_module",
        lambda name: fake_torch(cuda_build=None) if name == "torch" else None,
    )

    report = diagnostics.collect_diagnostics(
        mode="development",
        runtime_root=None,
        expected_lock_json=LOCK_JSON,
        python_version="3.11.9",
    )

    assert report["status"] == "cpu_only"
    assert report["cuda"]["initialization"] == "cpu_only"


def test_nvidia_driver_unavailable_is_distinct(
    healthy_probe: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        diagnostics,
        "_query_nvidia_smi",
        lambda: {"available": False, "gpus": []},
    )
    monkeypatch.setattr(
        diagnostics.importlib,
        "import_module",
        lambda name: fake_torch(cuda=FakeCuda(available=False)) if name == "torch" else None,
    )

    report = diagnostics.collect_diagnostics(
        mode="development",
        runtime_root=None,
        expected_lock_json=LOCK_JSON,
    )

    assert report["status"] == "nvidia_driver_unavailable"


def test_cuda_initialization_failure_is_distinct(
    healthy_probe: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        diagnostics.importlib,
        "import_module",
        lambda name: fake_torch(
            cuda=FakeCuda(initialization_fails=True)
        ) if name == "torch" else None,
    )

    report = diagnostics.collect_diagnostics(
        mode="development",
        runtime_root=None,
        expected_lock_json=LOCK_JSON,
    )

    assert report["status"] == "cuda_initialization_failure"
    assert "private CUDA runtime detail" not in json.dumps(report)


def test_cuda_allocation_failure_is_distinct(
    healthy_probe: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        diagnostics.importlib,
        "import_module",
        lambda name: fake_torch(
            cuda=FakeCuda(allocation_fails=True)
        ) if name == "torch" else None,
    )

    report = diagnostics.collect_diagnostics(
        mode="development",
        runtime_root=None,
        expected_lock_json=LOCK_JSON,
    )

    assert report["status"] == "cuda_allocation_failure"
    assert "private allocation detail" not in json.dumps(report)


def test_healthy_runtime_includes_hardware_and_memory(
    healthy_probe: None, tmp_path: Path
) -> None:
    runtime_root, active_path, python, _manifest = make_runtime(tmp_path)

    report = installed_diagnostics(runtime_root, active_path, python)

    assert report["status"] == "healthy"
    assert report["runtime_integrity"] == "valid"
    assert report["dependencies"]["status"] == "matched"
    assert report["gpu"]["devices"][0]["name"] == "NVIDIA GeForce RTX 5060"
    assert report["cuda"]["initialization"] == "passed"
    assert report["cuda"]["allocation_test"] == "passed"
    assert report["system_memory"]["total_bytes"] == 32 * 1024**3


def test_development_mode_does_not_require_manifest(
    healthy_probe: None,
) -> None:
    report = diagnostics.collect_diagnostics(
        mode="development",
        runtime_root=None,
        expected_lock_json=LOCK_JSON,
        python_version="3.11.9",
    )

    assert report["status"] == "healthy"
    assert report["runtime_integrity"] == "not_checked"
    assert report["python"]["version"] == "3.11.9"
