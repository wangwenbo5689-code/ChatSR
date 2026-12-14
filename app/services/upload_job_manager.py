"""异步上传任务管理器，挂载于 AppContext，避免路由层模块级全局状态。"""

from __future__ import annotations

import io
import threading
import uuid
from collections import OrderedDict
from typing import Any


class BufferedUpload:
    """将 UploadFile 缓冲到内存，供后台线程安全读取。"""

    def __init__(self, filename: str, data: bytes):
        self.filename = filename
        self.file = io.BytesIO(data)


class UploadJobManager:
    """线程安全的有界异步上传任务注册表。"""

    def __init__(self, max_jobs: int = 40):
        self._max_jobs = max(1, int(max_jobs))
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _prune_locked(self) -> None:
        while len(self._jobs) > self._max_jobs:
            self._jobs.popitem(last=False)

    def start_job(
        self,
        *,
        corpus_service: Any,
        kb_service: Any,
        model: Any,
        rag_lock: threading.Lock,
        buffered: list[BufferedUpload],
        owner_id: str = "",
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job_record: dict[str, Any] = {
            "job_id": job_id,
            "owner_id": str(owner_id or ""),
            "status": "running",
            "total": len(buffered),
            "processed": 0,
            "current_file": buffered[0].filename if buffered else "",
            "added": 0,
            "skipped": 0,
            "failed": [],
            "error": "",
        }
        with self._lock:
            self._jobs[job_id] = job_record
            self._prune_locked()

        def _worker() -> None:
            try:
                for idx, item in enumerate(buffered):
                    with self._lock:
                        job_record["current_file"] = item.filename
                    try:
                        res = corpus_service.ingest_uploads(
                            files=[item],
                            model=model,
                            rag_lock=rag_lock,
                        )
                        with self._lock:
                            job_record["added"] += int(res.get("added") or 0)
                            skipped_count = (
                                int(res.get("skipped_duplicate") or 0)
                                + int(res.get("skipped_type") or 0)
                                + int(res.get("skipped_size") or 0)
                            )
                            job_record["skipped"] += skipped_count
                    except Exception as exc:  # noqa: BLE001 - 单文件失败不阻断整批
                        with self._lock:
                            job_record["failed"].append(
                                {"filename": item.filename, "detail": str(exc)}
                            )
                    finally:
                        with self._lock:
                            job_record["processed"] = idx + 1
                kb_service.invalidate_storage_cache()
                with self._lock:
                    job_record["current_file"] = ""
                    job_record["status"] = "done"
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job_record["status"] = "error"
                    job_record["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "job_id": job_id, "total": len(buffered)}

    def get_job(self, job_id: str, *, owner_id: str = "") -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            # 任务按用户隔离：非归属人轮询一律视为不存在，避免泄露文件名与失败详情。
            if owner_id and str(job.get("owner_id") or "") != owner_id:
                return None
            return {
                **job,
                "failed": list(job.get("failed") or []),
            }
