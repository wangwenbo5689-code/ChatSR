"""预下载 Docling 版面 / 表格模型与 RapidOCR 中文识别模型。

模型默认落盘到项目内 `models/docling`，整个目录可直接拷贝到另一台机器，
配合环境变量 `DOCLING_ARTIFACTS_PATH`（默认自动使用该目录）实现完全离线解析。

用法：
    .\.venv\Scripts\python.exe scripts\prefetch_models.py
    .\.venv\Scripts\python.exe scripts\prefetch_models.py -o D:\chatsr-models\docling --force
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "models" / "docling"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预下载 Docling 与 RapidOCR 模型")
    parser.add_argument("-o", "--output-dir", default=str(DEFAULT_OUTPUT), help="模型落盘目录")
    parser.add_argument("--lang", default="onnxruntime:ch", help="RapidOCR 语言，如 onnxruntime:ch（中文）")
    parser.add_argument("--model-size", default="small", choices=("tiny", "small", "medium"), help="OCR 模型尺寸")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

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
    if args.force:
        command.append("--force")

    print("执行:", " ".join(command))
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"模型下载失败：{exc}", file=sys.stderr)
        return exc.returncode or 1

    print(f"\n模型已下载到: {output}")
    print("离线部署时将该目录整体拷贝，并设置环境变量：")
    print(f'  $env:DOCLING_ARTIFACTS_PATH="{output}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
