# ============================================================
# 运行时配置文件加载器
#
# 功能：
# - 自动加载项目根目录的 .env 文件（若存在，零依赖纯 Python 解析）
# - 从项目根目录的 config.ini（或 CHATSR_CONFIG 指定路径）读取参数
# - 提供带类型转换与默认值回退的读取接口
# - 相对路径统一相对项目根目录解析
#
# 加载优先级由调用方（app_config.parse_runtime_args）组织：
#     命令行参数 > 环境变量 > .env 文件 > config.ini > 内置默认值
# 本模块只负责"读 .env + 读 config.ini"，不参与优先级裁决。
# ============================================================
import configparser
import os
from pathlib import Path
from typing import Any

# 项目根目录：app/core/config_loader.py -> 向上两级
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_NAME = "config.ini"
_DOTENV_NAME = ".env"

# 标记：确保整个进程内 .env 只加载一次（避免反复覆盖已被用户显式设置的环境变量）
_dotenv_loaded = False


def load_dotenv(env_path: Path | None = None) -> bool:
    """加载 .env 文件到 os.environ（只补全缺失项，不覆盖已有值）。

    解析规则：
    - 跳过空行和 # 注释
    - 支持 KEY=value / KEY='value' / KEY="value"
    - value 两端空格自动 strip
    - 行尾 # 之后的内容视为注释（引号内除外）

    返回是否实际执行了加载（方便调用方判断 .env 是否存在）。
    """
    global _dotenv_loaded
    if _dotenv_loaded:
        return False
    path = env_path or (PROJECT_ROOT / _DOTENV_NAME)
    if not path.is_file():
        _dotenv_loaded = True
        return False
    try:
        with open(path, encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                # 去掉行尾注释（简单启发式：无引号包裹的 #）
                if not (value.startswith('"') or value.startswith("'")):
                    hash_idx = value.find(" #")
                    if hash_idx >= 0:
                        value = value[:hash_idx].strip()
                # 去引号
                if len(value) >= 2 and (
                    (value[0] == value[-1] == '"') or (value[0] == value[-1] == "'")
                ):
                    value = value[1:-1]
                # 只补全不覆盖（环境变量优先级更高）
                if key not in os.environ and value:
                    os.environ[key] = value
    except OSError:
        pass
    _dotenv_loaded = True
    return True


def plaintext_key_warnings(config: dict[str, Any]) -> list[str]:
    """扫描 config.ini 中的 API Key 是否为明文，返回告警列表。

    检测逻辑：config.ini 里对应 key 非空，但没有任何匹配的环境变量覆盖它。
    告警触发后建议：把 Key 移到 .env 或环境变量中。
    """
    warnings: list[str] = []
    checks = [
        # (config_key, env_names, display_label)
        ("api_key", ("CHATSR_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"), "LLM 生成"),
        (
            "embedding_api_key",
            ("CHATSR_EMBEDDING_API_KEY", "SILICONFLOW_API_KEY", "DASHSCOPE_API_KEY", "JINA_API_KEY"),
            "Embedding",
        ),
        (
            "rerank_api_key",
            ("CHATSR_RERANK_API_KEY",),
            "Rerank",
        ),
    ]
    for cfg_key, env_names, label in checks:
        value = str(config.get(cfg_key) or "").strip()
        if not value:
            continue
        # 检查是否有环境变量覆盖
        has_env = any(os.getenv(name) for name in env_names)
        if not has_env:
            masked = value[:4] + "…" + value[-4:] if len(value) > 12 else "***"
            warnings.append(
                f"[config.ini] [{label}] 检测到明文 API Key（{masked}），"
                f"建议移到 .env 或环境变量中（参考 .env.example），并清空 config.ini 对应字段。"
            )
    return warnings

# 需要相对项目根目录解析的路径类参数（ini 中的 key 名）
_PATH_KEYS = {"chroma_persist_directory"}

_TRUE_SET = {"1", "true", "yes", "on"}
_FALSE_SET = {"0", "false", "no", "off"}


def resolve_config_path(explicit_path: str | None = None) -> Path:
    """确定配置文件路径：显式参数 > CHATSR_CONFIG 环境变量 > 项目根/config.ini。"""
    if explicit_path:
        return Path(explicit_path)
    env_path = os.getenv("CHATSR_CONFIG")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / DEFAULT_CONFIG_NAME


def load_config(explicit_path: str | None = None) -> dict[str, Any]:
    """读取配置文件并扁平化为 {key: 值} 字典。

    - 文件不存在时返回空字典（调用方回退到内置默认值）。
    - 各 section 下的同名 key 不允许冲突；此处按"后读覆盖前读"合并。
    """
    path = resolve_config_path(explicit_path)
    if not path.is_file():
        return {}

    parser = configparser.ConfigParser()
    # 保留 key 原始大小写（默认会 lower()），保证与 argparse dest 一致
    parser.optionxform = str
    parser.read(path, encoding="utf-8")

    flat: dict[str, Any] = {}
    for section in parser.sections():
        for key, value in parser.items(section):
            flat[key] = value.strip()
    return flat


def _resolve_path(value: str) -> str:
    """将相对路径相对项目根目录解析为绝对路径字符串。"""
    p = Path(value)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return str(p)


def get_str(
    config: dict[str, Any],
    key: str,
    default: str | None = None,
    *,
    as_path: bool = False,
) -> str | None:
    raw = config.get(key)
    if raw is None or raw == "":
        return default
    return _resolve_path(raw) if as_path or key in _PATH_KEYS else raw


def get_int(config: dict[str, Any], key: str, default: int) -> int:
    raw = config.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def get_bool(config: dict[str, Any], key: str, default: bool) -> bool:
    raw = config.get(key)
    if raw is None or raw == "":
        return default
    low = str(raw).strip().lower()
    if low in _TRUE_SET:
        return True
    if low in _FALSE_SET:
        return False
    return default
