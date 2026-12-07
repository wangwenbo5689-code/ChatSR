r"""预下载离线模型：Docling（版面/表格/RapidOCR）与跨语种 Embedding / Rerank 模型。

模型默认落盘到项目内 `models/` 目录，配合 `config.ini` 即可完全离线运行。

常用示例：
    # 1. 下载 Docling 版面 + 表格 + 中文 OCR
    .\.venv\Scripts\python.exe scripts\prefetch_models.py

    # 2. 仅下载 4GB 显存友好的纯离线满血轻量版（BGE-M3 + Jina 多语种重排，FP16 合计 ~1.7 GB 显存）
    .\.venv\Scripts\python.exe scripts\prefetch_models.py --skip-docling --embedding bge-m3 --rerank jina-reranker-v2-base-multilingual

    # 3. 仅下载 BGE-M3（沿用本地已有的 bge-reranker-base）
    .\.venv\Scripts\python.exe scripts\prefetch_models.py --skip-docling --embedding bge-m3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCLING_OUTPUT = ROOT / "models" / "docling"
MODELS_ROOT = ROOT / "models"

EMBEDDING_REPOS: dict[str, tuple[str, str]] = {
    "bge-m3": ("BAAI/bge-m3", "bge-m3"),
    "all-MiniLM-L12-v2": ("sentence-transformers/all-MiniLM-L12-v2", "all-MiniLM-L12-v2"),
}

RERANK_REPOS: dict[str, tuple[str, str]] = {
    "bge-reranker-base": ("BAAI/bge-reranker-base", "bge-reranker-base"),
    "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", "bge-reranker-v2-m3"),
    "jina-reranker-v2-base-multilingual": (
        "jinaai/jina-reranker-v2-base-multilingual",
        "jina-reranker-v2-base-multilingual",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预下载 Docling 及离线 Embedding / Rerank 模型")
    parser.add_argument(
        "-o", "--output-dir", default=str(DEFAULT_DOCLING_OUTPUT), help="Docling 模型落盘目录"
    )
    parser.add_argument(
        "--lang", default="onnxruntime:ch", help="RapidOCR 语言，如 onnxruntime:ch（中文）"
    )
    parser.add_argument(
        "--model-size", default="small", choices=("tiny", "small", "medium"), help="OCR 模型尺寸"
    )
    parser.add_argument(
        "--with-formula", action="store_true", help="同时下载 Docling 公式 LaTeX 解码模型 (code_formula)"
    )
    parser.add_argument(
        "--skip-docling", action="store_true", help="跳过 Docling 模型下载，只下检索模型"
    )
    parser.add_argument(
        "--embedding",
        default="none",
        choices=("none", *EMBEDDING_REPOS.keys()),
        help="下载离线 Embedding 模型到 models/<name>",
    )
    parser.add_argument(
        "--rerank",
        default="none",
        choices=("none", *RERANK_REPOS.keys()),
        help="下载离线 Rerank 模型到 models/<name>",
    )
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    return parser.parse_args()


def _download_hf_repo(repo_id: str, target_dir: Path, *, force: bool = False) -> None:
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"正在从 {os.environ.get('HF_ENDPOINT', 'HuggingFace')} 下载 {repo_id} → {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        force_download=force,
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*", "onnx/*"],
    )
    print(f"完成: {target_dir}")


def main() -> int:
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    if not args.skip_docling:
        output = Path(args.output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-m",
            "docling.cli.tools",
            "models",
            "download",
            "layout",
            "tableformer",
            "rapidocr",
            "--rapidocr-backend-lang",
            args.lang,
            "--rapidocr-model-size",
            args.model_size,
            "-o",
            str(output),
        ]
        if args.with_formula:
            command.insert(command.index("--rapidocr-backend-lang"), "code_formula")
        if args.force:
            command.append("--force")

        print("执行:", " ".join(command))
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            print(f"Docling 模型下载失败：{exc}", file=sys.stderr)
            return exc.returncode or 1
        print(f"\nDocling 模型已下载到: {output}")

    if args.embedding != "none":
        repo_id, dirname = EMBEDDING_REPOS[args.embedding]
        _download_hf_repo(repo_id, MODELS_ROOT / dirname, force=args.force)

    if args.rerank != "none":
        repo_id, dirname = RERANK_REPOS[args.rerank]
        _download_hf_repo(repo_id, MODELS_ROOT / dirname, force=args.force)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
