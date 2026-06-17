"""
Qwen API 客户端：封装 openai SDK 对接阿里云百炼 dashscope 兼容接口

合规约束:
  - ✅ 仅对接阿里云百炼 dashscope 兼容接口
  - ✅ 仅调用 Qwen 系列模型（白名单校验）
  - ❌ 不引入任何非 Qwen LLM SDK
  - ❌ 不引入任何 Embedding 模型
"""
import time
import threading
import random
from dataclasses import dataclass
from openai import OpenAI
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# ── 合法模型白名单 ──
ALLOWED_MODELS = {
    "qwen3.6-plus",
    "qwen-plus",
    "qwen-plus-latest",
    "qwen-turbo",
    "qwen-max",
    "qwen-max-longcontext",
}


@dataclass
class TokenUsage:
    """单次 API 调用的 Token 用量"""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class QwenResponse:
    """结构化 LLM 响应"""
    content: str = ""
    usage: TokenUsage | None = None

    @property
    def prompt_tokens(self) -> int:
        return self.usage.prompt_tokens if self.usage else 0

    @property
    def completion_tokens(self) -> int:
        return self.usage.completion_tokens if self.usage else 0

    @property
    def total_tokens(self) -> int:
        return self.usage.total_tokens if self.usage else 0


class TokenBucket:
    """Token bucket 速率控制器 — RPM ≤ 120，并发 ≤ 5"""

    def __init__(self, rpm: int = 120, max_concurrent: int = 5):
        self.interval = 60.0 / rpm
        self.max_concurrent = max_concurrent
        self._last_request_time = 0.0
        self._semaphore = threading.Semaphore(max_concurrent)
        self._lock = threading.Lock()

    def acquire(self):
        self._semaphore.acquire()
        with self._lock:
            now = time.monotonic()
            wait = self._last_request_time + self.interval - now
            if wait > 0:
                time.sleep(wait)
            self._last_request_time = time.monotonic()

    def release(self):
        self._semaphore.release()


class QwenClient:
    """Qwen 系列模型 API 客户端

    封装 openai SDK，对接阿里云百炼 dashscope 兼容接口。
    仅允许 Qwen 系列模型（白名单 + embedding 关键词双重校验）。

    Usage:
        client = QwenClient(api_key="sk-xxx")
        resp = client.chat(
            messages=[{"role": "user", "content": "你好"}],
            model="qwen-plus",
        )
        print(resp.content)   # 模型回复文本
        print(resp.usage)     # TokenUsage(prompt_tokens=..., completion_tokens=...)
    """

    BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    DEFAULT_MAX_RETRIES = 4
    DEFAULT_TIMEOUT = 120.0

    def __init__(
        self,
        api_key: str,
        base_url: str = BASE_URL,
        rpm: int = 120,
        max_concurrent: int = 5,
    ):
        if not api_key or api_key == "your_api_key_here":
            raise ValueError("请设置有效的 DASHSCOPE_API_KEY，复制 config/model_config.yaml "
                             "为 model_config.local.yaml 并填入真实 key")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.DEFAULT_TIMEOUT,
            max_retries=0,
        )
        self.bucket = TokenBucket(rpm=rpm, max_concurrent=max_concurrent)

    # ── 公共接口 ──────────────────────────────────────────────

    def chat(
        self,
        messages: list[dict],
        model: str = "qwen-plus",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        enable_thinking: bool = False,
    ) -> QwenResponse:
        """发送 chat completion 请求"""
        self._validate_model(model)
        return self._call_with_retry(
            messages=messages, model=model, temperature=temperature,
            max_tokens=max_tokens, enable_thinking=enable_thinking,
        )

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        model: str = "qwen-plus",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        enable_thinking: bool = False,
    ) -> tuple["QwenResponse", list[dict] | None]:
        """发送 tool-calling chat 请求，返回 (response, tool_calls)"""
        self._validate_model(model)
        last_error = None
        for attempt in range(self.DEFAULT_MAX_RETRIES + 1):
            try:
                return self._do_tool_call(
                    messages=messages, tools=tools, model=model,
                    temperature=temperature, max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                )
            except Exception as exc:
                last_error = exc
                if attempt < self.DEFAULT_MAX_RETRIES:
                    wait = self._backoff(attempt, exc)
                    logger.warning(f"API 失败 (retry {attempt+1}): {exc}")
                    time.sleep(wait)
        logger.error(f"API 彻底失败: {last_error}")
        return QwenResponse(content="", usage=TokenUsage(0, 0)), None

    # ── 内部实现 ──────────────────────────────────────────────

    @staticmethod
    def _validate_model(model: str):
        if model not in ALLOWED_MODELS:
            raise ValueError(
                f"模型 '{model}' 不在白名单。仅允许: {sorted(ALLOWED_MODELS)}"
            )
        if "embedding" in model.lower() or "emb" in model.lower():
            raise ValueError(f"模型 '{model}' 疑似 Embedding 模型，全场景禁止！")

    def _call_with_retry(
        self, messages, model, temperature, max_tokens, enable_thinking
    ) -> QwenResponse:
        last_error = None
        for attempt in range(self.DEFAULT_MAX_RETRIES + 1):
            try:
                return self._do_call(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                )
            except Exception as exc:
                last_error = exc
                if attempt < self.DEFAULT_MAX_RETRIES:
                    wait = self._backoff(attempt, exc)
                    logger.warning(
                        f"API 失败 (retry {attempt+1}/{self.DEFAULT_MAX_RETRIES+1}): "
                        f"{exc} — {wait:.1f}s 后重试"
                    )
                    time.sleep(wait)

        logger.error(f"API 彻底失败 ({self.DEFAULT_MAX_RETRIES+1} attempts): {last_error}")
        return QwenResponse(content="", usage=TokenUsage(0, 0))

    def _do_call(self, messages, model, temperature, max_tokens, enable_thinking) -> QwenResponse:
        self.bucket.acquire()
        try:
            kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if not enable_thinking:
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }

            completion = self.client.chat.completions.create(**kwargs)
            choice = completion.choices[0]
            content = choice.message.content or ""

            usage = TokenUsage(
                prompt_tokens=completion.usage.prompt_tokens if completion.usage else 0,
                completion_tokens=completion.usage.completion_tokens if completion.usage else 0,
            )
            return QwenResponse(content=content, usage=usage)
        finally:
            self.bucket.release()

    def _backoff(self, attempt: int, exc: Exception) -> float:
        exc_str = str(exc).lower()
        if "rate" in exc_str or "429" in exc_str:
            base = 5.0
        elif "timeout" in exc_str:
            base = 2.0
        else:
            base = 1.0
        wait = base * (2 ** attempt) + random.uniform(0, base * 0.1)
        return min(wait, 60.0)

    def _do_tool_call(self, messages, tools, model, temperature,
                      max_tokens, enable_thinking) -> tuple:
        """执行工具调用请求"""
        self.bucket.acquire()
        try:
            kwargs = {
                "model": model,
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if not enable_thinking:
                kwargs["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }

            completion = self.client.chat.completions.create(**kwargs)
            choice = completion.choices[0]
            msg = choice.message

            usage = TokenUsage(
                prompt_tokens=completion.usage.prompt_tokens if completion.usage else 0,
                completion_tokens=completion.usage.completion_tokens if completion.usage else 0,
            )
            response = QwenResponse(
                content=msg.content or "",
                usage=usage,
            )

            tool_calls = None
            if msg.tool_calls:
                tool_calls = [
                    {"id": tc.id,
                     "name": tc.function.name,
                     "arguments": tc.function.arguments}
                    for tc in msg.tool_calls
                ]

            return response, tool_calls
        finally:
            self.bucket.release()
