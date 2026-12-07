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


def has_local_formula_model() -> bool:
    """项目本地模型目录里是否已缓存 Docling 公式识别模型。"""
    root = default_artifacts_dir()
    candidates = _find_model_dirs(root, "formula") + _find_model_dirs(root, "codeformula")
    return any(_dir_has_weights(item) for item in candidates)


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


def pdf_needs_ocr(
    file_path: str | Path,
    *,
    sample_pages: int = 5,
    min_avg_chars_per_page: int = 80,
) -> bool:
    """快速探测 PDF 是否缺少原生文本层（扫描件/纯图 PDF），以决定是否按需触发 OCR。

    对绝大多数 arXiv / 学术论文 PDF（含完整原生文本层）直接返回 False，
    从而跳过 RapidOCR 的逐页 CPU 空跑，将解析耗时降低 3–5 倍。
    探测失败或非 PDF 异常情况保守返回 True（若非 .pdf 则直接返回 False）。
    """
    path_obj = Path(file_path)
    if path_obj.suffix.lower() != ".pdf" or not path_obj.is_file():
        return False

    page_char_counts: list[int] = []
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path_obj))
        try:
            total = len(pdf)
            if total <= 0:
                return True
            if total <= sample_pages:
                indices = list(range(total))
            else:
                step = max(1, total // sample_pages)
                indices = list(range(0, total, step))[:sample_pages]
            for idx in indices:
                page = pdf[idx]
                textpage = page.get_textpage()
                try:
                    raw_text = textpage.get_text_range() or ""
                finally:
                    textpage.close()
                    page.close()
                cleaned = "".join(raw_text.split())
                page_char_counts.append(len(cleaned))
        finally:
            pdf.close()
    except Exception:
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path_obj))
            total = len(reader.pages)
            if total <= 0:
                return True
            step = max(1, total // sample_pages) if total > sample_pages else 1
            indices = list(range(0, total, step))[:sample_pages]
            for idx in indices:
                raw_text = reader.pages[idx].extract_text() or ""
                page_char_counts.append(len("".join(raw_text.split())))
        except Exception:
            return True

    if not page_char_counts:
        return True
    avg_chars = sum(page_char_counts) / len(page_char_counts)
    sparse_pages = sum(1 for count in page_char_counts if count < 30)
    # 绝大多数页面具备原生文本层且平均密度足够 -> 跳过 OCR
    if avg_chars >= min_avg_chars_per_page and sparse_pages * 2 < len(page_char_counts):
        return False
    return True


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
        enable_formula_enrichment: bool = False,
    ):
        """初始化提取器

        Args:
            use_ocr: 是否启用 OCR
            ocr_language: OCR 识别语言
            enable_table_structure: 是否启用表格结构识别
            table_structure_mode: 表格结构识别模式
            enable_formula_enrichment: 是否启用 Docling 公式 LaTeX 解码
        """
        self.use_ocr = bool(use_ocr)
        self.auto_ocr = True
        self.ocr_language = ocr_language
        self.converter: Any | None = None
        self._default_converter: Any | None = None
        self._no_ocr_converter: Any | None = None
        self.enable_table_structure = bool(enable_table_structure)
        self.table_structure_mode = (table_structure_mode or "").strip().lower()
        self.enable_formula_enrichment = bool(enable_formula_enrichment)
        self._last_convert_cache_key: str | None = None
        self._last_convert_result: Any = None

        try:
            components = load_docling_components()
        except ImportError:
            logger.warning("Docling 未可用，提取器将无法工作")
            return
        self._converter_components = components
        self._build_converter()

    def _create_converter(self, *, use_ocr: bool):
        """按指定 OCR 开关构造一个 DocumentConverter 实例。"""
        try:
            (
                document_converter_cls,
                pdf_format_option_cls,
                input_format_cls,
                pdf_pipeline_options_cls,
            ) = self._converter_components
        except (AttributeError, TypeError):
            return None

        pipeline_options = pdf_pipeline_options_cls()
        pipeline_options.do_ocr = bool(use_ocr)

        # 本地模型目录齐全时走完全离线模式（便于整目录拷贝部署）
        artifacts_dir = default_artifacts_dir()
        if has_local_docling_models():
            pipeline_options.artifacts_path = str(artifacts_dir)
            logger.info(f"Docling 使用本地模型目录: {artifacts_dir}")

        # 设置 OCR 语言，支持列表或单个字符串
        if use_ocr:
            if hasattr(pipeline_options, "ocr_options"):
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

        # 默认关闭强制全文 OCR 模式
        if hasattr(pipeline_options, "force_full_page_ocr"):
            pipeline_options.force_full_page_ocr = False

        if hasattr(pipeline_options, "do_table_structure"):
            pipeline_options.do_table_structure = self.enable_table_structure
        elif hasattr(pipeline_options, "enable_table_structure"):
            pipeline_options.enable_table_structure = self.enable_table_structure

        if self.enable_formula_enrichment and hasattr(
            pipeline_options, "do_formula_enrichment"
        ):
            pipeline_options.do_formula_enrichment = True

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

        return document_converter_cls(
            format_options={
                input_format_cls.PDF: pdf_format_option_cls(pipeline_options=pipeline_options)
            }
        )

    def _build_converter(self):
        """按当前配置（OCR/表格结构）重建 DocumentConverter。"""
        try:
            self.converter = self._create_converter(use_ocr=self.use_ocr)
            self._default_converter = self.converter
            if not self.use_ocr:
                self._no_ocr_converter = self.converter
            logger.info(
                "Docling 提取器初始化完成 "
                f"(OCR: {'按需启用' if (self.use_ocr and self.auto_ocr) else ('启用' if self.use_ocr else '禁用')}, "
                f"表格结构: {'启用' if self.enable_table_structure else '禁用'}, "
                f"公式 LaTeX 解码: {'启用' if self.enable_formula_enrichment else '禁用'}, "
                f"表格模式: {self.table_structure_mode or '默认'})"
            )
        except Exception as e:
            self.converter = None
            self._default_converter = None
            logger.warning(f"Docling 转换器初始化失败: {e}")

    def _get_no_ocr_converter(self):
        if self._no_ocr_converter is None:
            try:
                self._no_ocr_converter = self._create_converter(use_ocr=False)
            except Exception as exc:
                logger.warning(f"初始化无 OCR 加速转换器失败，回退默认转换器: {exc}")
                return self.converter
        return self._no_ocr_converter or self.converter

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

        active_converter = converter
        use_fast_no_ocr = (
            self.use_ocr
            and getattr(self, "auto_ocr", True)
            and converter is getattr(self, "_default_converter", None)
            and path_obj.suffix.lower() == ".pdf"
            and not pdf_needs_ocr(path_obj)
        )
        if use_fast_no_ocr:
            logger.info(f"检测到原生文本 PDF，跳过 OCR 加速解析: {path_obj.name}")
            active_converter = self._get_no_ocr_converter()
        try:
            result = active_converter.convert(path_obj)
        except Exception as exc:
            if self.use_ocr and not use_fast_no_ocr and self._is_ocr_language_error(exc):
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
    enable_formula_enrichment: bool = False,
) -> DoclingExtractor | None:
    """创建 Docling 提取器工厂函数"""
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
        enable_formula_enrichment=enable_formula_enrichment,
    )
