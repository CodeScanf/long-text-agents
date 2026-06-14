"""
配置加载工具：读取 config.yaml 和 model_config.yaml
"""
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


def load_config(config_name: str = "config.yaml") -> dict:
    """加载 YAML 配置文件，自动替换 ${ENV_VAR} 引用"""
    config_path = CONFIG_DIR / config_name
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return _resolve_env_vars(config)


def get_model_config() -> dict:
    """获取模型配置（优先读取本地覆盖配置）"""
    local_config = CONFIG_DIR / "model_config.local.yaml"
    if local_config.exists():
        return load_config("model_config.local.yaml")
    return load_config("model_config.yaml")


def _resolve_env_vars(config):
    """递归解析 ${ENV_VAR} 形式的环境变量引用"""
    if isinstance(config, dict):
        return {k: _resolve_env_vars(v) for k, v in config.items()}
    if isinstance(config, list):
        return [_resolve_env_vars(item) for item in config]
    if isinstance(config, str) and config.startswith("${") and config.endswith("}"):
        return os.getenv(config[2:-1], "")
    return config
