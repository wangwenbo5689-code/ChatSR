"""
基于 Docling 的文档提取器
- 统一结构化提取接口
- 兼容不同 Docling 版本的属性差异
- 支持按参数启用/禁用 OCR
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from loguru import logger

# Docling 首次转换会从 HuggingFace Hub 拉取版面/表格模型；国内直连常超时。
# 默认走镜像，已缓存后即可离线运行（可用 HF_ENDPOINT 覆盖）。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def default_artifacts_dir() -> Path:
    """Docling 模型的本机缓存目录：优先环境变量，其次项目内 models/docling。"""
    configured = os.environ.get("DOCLING_ARTIFACTS_PATH", "").strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "models" / "docling"


def _dir_has_weights(root: Path) -> bool:
    if not root.exists():
        return False
    for pattern in ("*.safetensors", "*.onnx", "*.bin", "*.pt"):
        for weight in root.rglob(pattern):
            try:
                if weight.stat().st_size > 1_000_000:
                    return True
            except OSError:
                continue
    return False


def _find_model_dirs(root: Path, token: str) -> list[Path]:
    if not root.exists():
        return []
    return [entry for entry in root.iterdir() if entry.is_dir() and token in entry.name.lower()]


def has_local_docling_models() -> bool:
    """项目本地模型目录里是否同时有版面模型与 RapidOCR 模型。"""
    root = default_artifacts_dir()
    layouts = _find_model_dirs(root, "docling-layout")
    ocr = _find_model_dirs(root, "rapidocr")
    return bool(layouts) and any(_dir_has_weights(item) for item in layouts) and bool(ocr)


def docling_artifacts_ready() -> bool:
    """判断 Docling 版面模型是否已在本地缓存。

    Docling 首个转换会联网拉取版面模型（数百 MB），在无法访问 HuggingFace 的
    环境中会长时间阻塞。这里只做本地缓存探测，未就绪时调用方应改用纯文本兜底。
    """
    if os.environ.get("CHATSR_DOCLING_ALLOW_DOWNLOAD", "").strip() in {"1", "true", "yes"}:
        return True
    if has_local_docling_models():
        return True
    hub_root = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    for layout_dir in _find_model_dirs(hub_root, "docling-layout"):
        if _dir_has_weights(layout_dir):
            return True
    return False


def normalize_ocr_language(language: str) -> str:
    """把 BCP-47 语言标记映射为 Docling/RapidOCR 接受的 PP-OCR 代码。

    Docling 2.x 的 RapidOCR 引擎只接受 PP-OCR 原生语言代码（ch / chinese_cht /
    japan / korean / latin ...），BCP-47 写法（zh-CN、en-US）会解析失败。
    """
    value = str(language or "").strip()
    if not value:
        return "en"
    aliases = {
        "zh": "ch",
        "zh-cn": "ch",
        "zh_hans": "ch",
        "zh-hans": "ch",
        "chinese": "ch",
        "zh-tw": "chinese_cht",
        "zh-hant": "chinese_cht",
        "zh_hk": "chinese_cht",
        "zh_hant": "chinese_cht",
        "en-us": "en",
        "en-gb": "en",
        "ja-jp": "japan",
        "ja": "japan",
        "ko-kr": "korean",
        "ko": "korean",
        "de-de": "de",
        "fr-fr": "fr",
        "es-es": "es",
        "ru-ru": "eslav",
        "pt-br": "pt",
    }
    return aliases.get(value.lower(), value)


def load_docling_components():
    """加载 Docling 组件

    Returns:
        tuple: DocumentConverter, PdfFormatOption, InputFormat, PdfPipelineOptions

    Raises:
        ImportError: 当 Docling 未安装时
    """
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise ImportError("Docling 未安装") from exc
    return DocumentConverter, PdfFormatOption, InputFormat, PdfPipelineOptions


class DoclingExtractor:
    """基于 Docling 的文档提取器"""

    def __init__(
        self,
        use_ocr: bool = True,
        ocr_language: str = "zh-CN",
        enable_table_structure: bool = True,
        table_structure_mode: str = "accurate",
    ):
        """初始化提取器

        Args:
            use_ocr: 是否启用 OCR
            ocr_language: OCR 识别语言
            enable_table_structure: 是否启用表格结构识别
            table_structure_mode: 表格结构识别模式
        """
        self.use_ocr = bool(use_ocr)
        self.ocr_language = ocr_language
        self.converter: Any | None = None
        self.enable_table_structure = bool(enable_table_structure)
        self.table_structure_mode = (table_structure_mode or "").strip().lower()
        self._last_convert_cache_key: str | None = None
        self._last_convert_result: Any = None

        try:
            components = load_docling_components()
        except ImportError:
            logger.warning("Docling 未可用，提取器将无法工作")
            return
        self._converter_components = components
        self._build_converter()

    def _build_converter(self):
        """按当前配置（OCR/表格结构）重建 DocumentConverter。"""
        try:
            (
                document_converter_cls,
                pdf_format_option_cls,
                input_format_cls,
                pdf_pipeline_options_cls,
            ) = self._converter_components
        except (AttributeError, TypeError):
            self.converter = None
            return

        try:
            pipeline_options = pdf_pipeline_options_cls()
            pipeline_options.do_ocr = self.use_ocr

            # 本地模型目录齐全时走完全离线模式（便于整目录拷贝部署）
            artifacts_dir = default_artifacts_dir()
            if has_local_docling_models():
                pipeline_options.artifacts_path = str(artifacts_dir)
                logger.info(f"Docling 使用本地模型目录: {artifacts_dir}")

            # 设置 OCR 语言，支持列表或单个字符串
            if hasattr(pipeline_options, "ocr_options"):
                # 新版本 Docling 使用 ocr_options
                if self.ocr_language:
                    raw_langs = (
                        [self.ocr_language]
                        if isinstance(self.ocr_language, str)
                        else list(self.ocr_language)
                    )
                    langs = [normalize_ocr_language(item) for item in raw_langs]
                    pipeline_options.ocr_options.lang = langs
            elif hasattr(pipeline_options, "ocr_language"):
                pipeline_options.ocr_language = normalize_ocr_language(self.ocr_language)

            # 默认关闭强制全文 OCR 模式，使 Docling 仅在必要时（如图片、表格或无文本层页面）触发 OCR
            if hasattr(pipeline_options, "force_full_page_ocr"):
                pipeline_options.force_full_page_ocr = False

            if hasattr(pipeline_options, "do_table_structure"):
                pipeline_options.do_table_structure = self.enable_table_structure
            elif hasattr(pipeline_options, "enable_table_structure"):
                pipeline_options.enable_table_structure = self.enable_table_structure

            # 生成图片位图，供检索结果附带原图；只做位图导出，不启用 VLM 图注生成。
            if hasattr(pipeline_options, "generate_picture_images"):
                pipeline_options.generate_picture_images = True
            if hasattr(pipeline_options, "images_scale"):
                pipeline_options.images_scale = max(
                    float(getattr(pipeline_options, "images_scale", 1.0) or 1.0), 2.0
                )

            if self.enable_table_structure and hasattr(pipeline_options, "table_structure_options"):
                table_structure_options = getattr(pipeline_options, "table_structure_options", None)
                if table_structure_options is not None:
                    if hasattr(table_structure_options, "do_cell_matching"):
                        table_structure_options.do_cell_matching = True
                    if self.table_structure_mode and hasattr(table_structure_options, "mode"):
                        mode_value: Any = self.table_structure_mode
                        try:
                            from docling.datamodel.pipeline_options import (
                                TableFormerMode,
                            )

                            upper_mode = self.table_structure_mode.upper()
                            if hasattr(TableFormerMode, upper_mode):
                                mode_value = getattr(TableFormerMode, upper_mode)
                        except Exception:
                            mode_value = self.table_structure_mode
                        table_structure_options.mode = mode_value

            self.converter = document_converter_cls(
                format_options={
                    input_format_cls.PDF: pdf_format_option_cls(pipeline_options=pipeline_options)
                }
            )
            logger.info(
                "Docling 提取器初始化完成 "
                f"(OCR: {'启用' if self.use_ocr else '禁用'}, "
                f"表格结构: {'启用' if self.enable_table_structure else '禁用'}, "
                f"表格模式: {self.table_structure_mode or '默认'})"
            )
        except Exception as e:
            self.converter = None
            logger.warning(f"Docling 转换器初始化失败: {e}")

    @staticmethod
    def _is_ocr_language_error(error: Exception) -> bool:
        """判断异常是否由 OCR 语言不受支持引起。"""
        text = f"{type(error).__name__}: {error}"
        return "OcrLanguageNotSupported" in text or "OCR language" in text

    def _ensure_ready(self):
        """确保 Docling 组件已准备就绪

        Raises:
            ImportError: 当 Docling 未安装时
            RuntimeError: 当转换器未初始化时
        """
        try:
            load_docling_components()
        except ImportError as exc:
            raise ImportError("Docling 未安装。请通过以下命令安装: pip install docling") from exc
        if not self.converter:
            raise RuntimeError("Docling 转换器未初始化")

    @staticmethod
    def _safe_page(item: Any) -> int | None:
        """安全获取页码信息

        Args:
            item: 要提取页码的对象

        Returns:
            Optional[int]: 页码
        """
        for attr in ("page_no", "page"):
            value = getattr(item, attr, None)
            if isinstance(value, int):
                return value
        prov_entries = getattr(item, "prov", None)
        if isinstance(prov_entries, (list, tuple)):
            for prov in prov_entries:
                if isinstance(prov, dict):
                    value = prov.get("page_no")
                else:
                    value = getattr(prov, "page_no", None)
                if isinstance(value, int):
                    return value
        return None

    def _convert(self, file_path: str):
        """转换文件

        Args:
            file_path: 文件路径

        Returns:
            Any: 转换结果

        Raises:
            FileNotFoundError: 当文件不存在时
            RuntimeError: 当转换器未初始化时
        """
        self._ensure_ready()
        converter = self.converter
        if converter is None:
            raise RuntimeError("Docling 转换器未初始化")
        path_obj = Path(file_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        if not docling_artifacts_ready():
            raise RuntimeError(
                "Docling 版面模型尚未缓存到本地；为避免阻塞，跳过在线下载。"
                "如需下载模型，请设置环境变量 CHATSR_DOCLING_ALLOW_DOWNLOAD=1 后重试。"
            )
        stat = path_obj.stat()
        cache_key = f"{path_obj.resolve()}::{stat.st_size}::{stat.st_mtime_ns}"
        if cache_key == self._last_convert_cache_key and self._last_convert_result is not None:
            return self._last_convert_result
        try:
            result = converter.convert(path_obj)
        except Exception as exc:
            if self.use_ocr and self._is_ocr_language_error(exc):
                logger.warning(
                    f"当前 OCR 引擎不支持语言 {self.ocr_language}，退回无 OCR 模式重试: {file_path}"
                )
                self.use_ocr = False
                self._build_converter()
                converter = self.converter
                if converter is None:
                    raise
                result = converter.convert(path_obj)
            else:
                raise
        self._last_convert_cache_key = cache_key
        self._last_convert_result = result
        return result

    def extract_document(self, file_path: str):
        """提取文档

        返回 Docling Document 对象（用于高级分块器）

        Args:
            file_path: 文件路径

        Returns:
            Any: Docling Document 对象

        Raises:
            RuntimeError: 当文档为空时
        """
        result = self._convert(file_path)
        if not result or not getattr(result, "document", None):
            raise RuntimeError(f"空文档: {file_path}")
        return result.document


def create_docling_extractor(
    use_ocr: bool = True,
    ocr_language: Any = None,
    enable_table_structure: bool = True,
    table_structure_mode: str = "accurate",
) -> DoclingExtractor | None:
    """创建 Docling 提取器工厂函数

    Args:
        use_ocr: 是否启用 OCR
        ocr_language: OCR 识别语言，默认为 ["en", "zh"]
        enable_table_structure: 是否启用表格结构识别
        table_structure_mode: 表格结构识别模式

    Returns:
        Optional[DoclingExtractor]: Docling 提取器实例，若 Docling 不可用则返回 None
    """
    try:
        load_docling_components()
    except ImportError:
        logger.warning("Docling 不可用，返回 None")
        return None

    # 默认支持中英文
    if ocr_language is None:
        ocr_language = ["en", "zh"]

    return DoclingExtractor(
        use_ocr=use_ocr,
        ocr_language=ocr_language,
        enable_table_structure=enable_table_structure,
        table_structure_mode=table_structure_mode,
    )
