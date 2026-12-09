import json
import logging
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.models.manager import ModelManager, ModelManagerError, ModelValidationError

logger = logging.getLogger(__name__)
ACTIVE_STATUSES = {"queued", "running", "cancelling"}


class StorageMigrationManager:
    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="fisalia-storage-migration",
        )
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, object]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._initialize()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def _initialize(self) -> None:
        try:
            with self.model_manager._connect() as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS storage_migrations (
                        id TEXT PRIMARY KEY,
                        destination TEXT NOT NULL,
                        model_count INTEGER NOT NULL,
                        total_size_bytes INTEGER NOT NULL,
                        copied_bytes INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        error TEXT,
                        target_paths_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                interrupted = connection.execute(
                    """
                    SELECT id, destination, target_paths_json
                    FROM storage_migrations
                    WHERE status IN ('queued', 'running', 'cancelling')
                    """
                ).fetchall()
                timestamp = self._now()
                connection.execute(
                    """
                    UPDATE storage_migrations
                    SET status = 'failed',
                        error = 'Application stopped during migration. Original model paths were preserved; retry the migration.',
                        updated_at = ?
                    WHERE status IN ('queued', 'running', 'cancelling')
                    """,
                    (timestamp,),
                )
                connection.commit()
            for row in interrupted:
                self._cleanup_interrupted_targets(
                    Path(row["destination"]),
                    json.loads(row["target_paths_json"]),
                )
            with self.model_manager._connect() as connection:
                rows = connection.execute(
                    "SELECT * FROM storage_migrations ORDER BY created_at, id"
                ).fetchall()
            self._jobs = {row["id"]: self._response(row) for row in rows}
        except (OSError, sqlite3.Error, ValueError, TypeError) as error:
            raise ModelManagerError(
                f"Could not recover model storage migrations: {error}"
            ) from error

    @staticmethod
    def _response(row: sqlite3.Row) -> dict[str, object]:
        return {
            "id": row["id"],
            "destination": row["destination"],
            "model_count": row["model_count"],
            "total_size_bytes": row["total_size_bytes"],
            "copied_bytes": row["copied_bytes"],
            "status": row["status"],
            "error": row["error"],
        }

    @staticmethod
    def _cleanup_interrupted_targets(
        destination: Path,
        target_paths: list[str],
    ) -> None:
        resolved_destination = destination.resolve(strict=False)
        for value in target_paths:
            target = Path(value)
            try:
                resolved_target = target.resolve(strict=False)
                resolved_target.relative_to(resolved_destination)
            except (OSError, ValueError):
                logger.warning(
                    "Skipping migration recovery cleanup outside %s: %s",
                    destination,
                    target,
                )
                continue
            if target.is_symlink() or not target.is_file():
                continue
            try:
                target.unlink()
                if target.parent != destination:
                    target.parent.rmdir()
            except OSError:
                logger.exception(
                    "Could not remove interrupted migration copy %s",
                    target,
                )

    def _persist(self, job_id: str, **values: object) -> dict[str, object]:
        allowed = {"copied_bytes", "status", "error"}
        if not values or not values.keys() <= allowed:
            raise ValueError("Unsupported storage migration update.")
        values["updated_at"] = self._now()
        assignments = ", ".join(f"{key} = ?" for key in values)
        try:
            with self.model_manager._connect() as connection:
                connection.execute(
                    f"UPDATE storage_migrations SET {assignments} WHERE id = ?",
                    (*values.values(), job_id),
                )
                row = connection.execute(
                    "SELECT * FROM storage_migrations WHERE id = ?",
                    (job_id,),
                ).fetchone()
                connection.commit()
        except sqlite3.Error as error:
            raise ModelManagerError(
                f"Could not update storage migration {job_id}: {error}"
            ) from error
        if row is None:
            raise ModelManagerError("Storage migration was not found.")
        job = self._response(row)
        with self._lock:
            self._jobs[job_id] = job
        return job.copy()

    def start(self, destination: str) -> dict[str, object]:
        preview = self.model_manager.storage_migration_preview(destination)
        if not preview["sufficient_space"]:
            raise ModelValidationError(
                "The destination does not have enough free space for all registered models."
            )
        targets = self.model_manager.storage_migration_targets(destination)
        with self._lock:
            if any(job["status"] in ACTIVE_STATUSES for job in self._jobs.values()):
                raise ModelValidationError("A model storage migration is already in progress.")
            job_id = uuid4().hex
            cancel_event = threading.Event()
            now = self._now()
            job: dict[str, object] = {
                "id": job_id,
                "destination": preview["destination"],
                "model_count": preview["model_count"],
                "total_size_bytes": preview["total_size_bytes"],
                "copied_bytes": 0,
                "status": "queued",
                "error": None,
            }
            try:
                with self.model_manager._connect() as connection:
                    connection.execute(
                        """
                        INSERT INTO storage_migrations (
                            id, destination, model_count, total_size_bytes,
                            copied_bytes, status, error, target_paths_json,
                            created_at, updated_at
                        ) VALUES (?, ?, ?, ?, 0, 'queued', NULL, ?, ?, ?)
                        """,
                        (
                            job_id,
                            preview["destination"],
                            preview["model_count"],
                            preview["total_size_bytes"],
                            json.dumps([str(target) for target in targets]),
                            now,
                            now,
                        ),
                    )
                    connection.commit()
            except sqlite3.Error as error:
                raise ModelManagerError(
                    f"Could not create storage migration: {error}"
                ) from error
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_event
            try:
                self._executor.submit(self._run, job_id, cancel_event)
            except RuntimeError as error:
                self._cancel_events.pop(job_id, None)
                self._persist(
                    job_id,
                    status="failed",
                    error=f"Could not start migration: {error}",
                )
                raise ModelManagerError(
                    "The storage migration worker could not be started."
                ) from error
        return job.copy()

    def get(self, job_id: str) -> dict[str, object]:
        try:
            with self.model_manager._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM storage_migrations WHERE id = ?",
                    (job_id,),
                ).fetchone()
        except sqlite3.Error as error:
            raise ModelManagerError(
                f"Could not read storage migration {job_id}: {error}"
            ) from error
        if row is None:
            raise ModelManagerError("Storage migration was not found.")
        job = self._response(row)
        with self._lock:
            self._jobs[job_id] = job
        return job.copy()

    def cancel(self, job_id: str) -> dict[str, object]:
        with self._lock:
            job = self.get(job_id)
            cancel_event = self._cancel_events.get(job_id)
            if job["status"] not in ACTIVE_STATUSES or cancel_event is None:
                return job
            cancel_event.set()
            return self._persist(job_id, status="cancelling")

    def _run(self, job_id: str, cancel_event: threading.Event) -> None:
        job = self._persist(job_id, status="running")
        destination = str(job["destination"])
        try:
            self.model_manager.migrate_storage(
                destination,
                cancelled=cancel_event.is_set,
                progress=lambda copied, _total: self._persist(
                    job_id,
                    copied_bytes=copied,
                ),
                migration_id=job_id,
            )
            self.get(job_id)
        except ModelValidationError as error:
            if cancel_event.is_set():
                self._persist(job_id, status="cancelled", error=None)
            else:
                self._persist(job_id, status="failed", error=str(error))
        except Exception as error:
            logger.exception("Storage migration %s failed", job_id)
            self._persist(
                job_id,
                status="failed",
                error=str(error) or "Storage migration failed.",
            )
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)

    def shutdown(self) -> None:
        with self._lock:
            for event in self._cancel_events.values():
                event.set()
            queued_jobs = [
                job_id
                for job_id, job in self._jobs.items()
                if job["status"] == "queued"
            ]
            for job_id in queued_jobs:
                self._persist(job_id, status="cancelled", error=None)
        self._executor.shutdown(wait=True, cancel_futures=True)
