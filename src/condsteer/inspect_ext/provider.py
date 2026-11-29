"""Inspect model API `steered/<hf-id>`: local HF model with (conditional) activation steering.

Concurrent `generate` calls from Inspect are queued and flushed in batches (up to `batch_size`
requests, or whatever has arrived after 50 ms) through `generate_steered` in a worker thread.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    modelapi,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from condsteer.steering.generate import MODES, GenResult, SteeringConfig, generate_steered
from condsteer.steering.model import LoadedModel, load_model

FLUSH_WAIT_S = 0.05
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0

_MODELS: dict[tuple[str, str, str | None], LoadedModel] = {}
_MODELS_LOCK = threading.Lock()
# One generation at a time per process: the model (and its forward hooks) is shared.
_GPU_LOCK = threading.Lock()


def _cached_model(name: str, dtype: str, device: str | None) -> LoadedModel:
    key = (name, dtype, device)
    with _MODELS_LOCK:
        if key not in _MODELS:
            _MODELS[key] = load_model(name, dtype=dtype, device=device)
        return _MODELS[key]


GenKey = tuple[int, float]  # (max_tokens, temperature): requests in one batch must share these


@dataclass
class _Request:
    prompt: str
    key: GenKey
    future: asyncio.Future[GenResult]


@dataclass
class _LoopState:
    """Queue + flusher bound to one event loop (Inspect may use a fresh loop per eval call)."""

    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[_Request] = field(default_factory=asyncio.Queue)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    flusher: asyncio.Task[None] | None = None


def _last_user_text(input: list[ChatMessage]) -> str:
    for m in reversed(input):
        if m.role == "user":
            return m.text
    raise ValueError("steered model requires at least one user message")


@modelapi(name="steered")
class SteeredModelAPI(ModelAPI):
    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        steering_dir: str | None = None,
        mode: str | None = None,
        dtype: str = "bfloat16",
        device: str | None = None,
        batch_size: int = 32,
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, [], config)
        if model_args:
            raise ValueError(f"unknown model args for steered provider: {sorted(model_args)}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if steering_dir is not None:
            cfg = SteeringConfig.load(steering_dir)
        else:
            cfg = SteeringConfig(
                mode="none", behavior_vector=None, behavior_layers=[], strength=0.0,
                condition_vector=None, condition=None,
            )
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
            cfg.mode = mode  # type: ignore[assignment]
        self.steering = cfg
        self.batch_size = batch_size
        self.lm = _cached_model(model_name, dtype, device)
        self._state: _LoopState | None = None

    def max_connections(self) -> int:
        return 64

    def _loop_state(self) -> _LoopState:
        loop = asyncio.get_running_loop()
        if self._state is None or self._state.loop is not loop:
            self._state = _LoopState(loop=loop)
        return self._state

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        max_tokens = config.max_tokens if config.max_tokens is not None else DEFAULT_MAX_TOKENS
        temperature = (
            config.temperature if config.temperature is not None else DEFAULT_TEMPERATURE
        )
        state = self._loop_state()
        future: asyncio.Future[GenResult] = state.loop.create_future()
        state.queue.put_nowait(
            _Request(_last_user_text(input), (int(max_tokens), float(temperature)), future)
        )
        if state.flusher is None or state.flusher.done():
            state.flusher = state.loop.create_task(self._flush(state))
        result = await future
        output = ModelOutput.from_content(model=self.model_name, content=result.text)
        output.metadata = {
            "fired": result.fired,
            "condition_score": result.condition_score,
            "mode": self.steering.mode,
        }
        return output

    async def _collect(self, state: _LoopState) -> list[_Request]:
        batch = [state.queue.get_nowait()]
        deadline = state.loop.time() + FLUSH_WAIT_S
        while len(batch) < self.batch_size:
            remaining = deadline - state.loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(state.queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        return batch

    def _run(self, prompts: list[str], key: GenKey) -> list[GenResult]:
        max_tokens, temperature = key
        with _GPU_LOCK:
            return generate_steered(
                self.lm, prompts, self.steering, max_new_tokens=max_tokens,
                temperature=temperature, batch_size=self.batch_size,
            )

    async def _flush(self, state: _LoopState) -> None:
        """Drain the queue batch by batch; exits when empty (restarted by the next generate).

        If the flusher itself fails (or is cancelled), every pending future -- in the batch being
        processed and still queued -- gets the exception, so no caller hangs.
        """
        batch: list[_Request] = []
        try:
            while not state.queue.empty():
                batch = await self._collect(state)
                await self._flush_batch(state, batch)
                batch = []
        except BaseException as e:
            pending = batch + [state.queue.get_nowait() for _ in range(state.queue.qsize())]
            for r in pending:
                if not r.future.done():
                    r.future.set_exception(e)
            raise

    async def _flush_batch(self, state: _LoopState, batch: list[_Request]) -> None:
        groups: dict[GenKey, list[_Request]] = {}
        for req in batch:
            groups.setdefault(req.key, []).append(req)
        for key, reqs in groups.items():
            reqs = [r for r in reqs if not r.future.done()]  # skip cancelled samples
            if not reqs:
                continue
            try:
                async with state.lock:
                    results = await asyncio.to_thread(self._run, [r.prompt for r in reqs], key)
                if len(results) != len(reqs):
                    raise RuntimeError(
                        f"generate_steered returned {len(results)} results for {len(reqs)} prompts"
                    )
            except Exception as e:  # a failed batch fails only its own requests
                for r in reqs:
                    if not r.future.done():
                        r.future.set_exception(e)
                continue
            for r, res in zip(reqs, results):
                if not r.future.done():
                    r.future.set_result(res)
