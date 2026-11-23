"""Abstract KV transfer contract and an in-memory simulated network link."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

Direction = Literal["upload", "fetch"]
CompletionCallback = Callable[["TransferReceipt"], None | Awaitable[None]]
FailureCallback = Callable[["TransferFailure"], None | Awaitable[None]]
FailureInjector = Callable[[Direction, str], Exception | None]


@dataclass(frozen=True)
class TransferReceipt:
    key: str
    direction: Direction
    size_bytes: int
    queue_wait_s: float
    service_time_s: float


class TransferFailure(Exception):
    """A transfer failure, with its operation, key, and original cause."""

    def __init__(self, direction: Direction, key: str, cause: Exception) -> None:
        super().__init__(f"{direction} failed for {key!r}: {cause}")
        self.direction = direction
        self.key = key
        self.cause = cause


class TransferNotFoundError(KeyError):
    """Raised when a simulated fetch references a missing key."""


class KVTransferBackend(ABC):
    """Async transfer interface for a future remote KV tier."""

    @abstractmethod
    async def upload(
        self,
        key: str,
        payload: bytes,
        *,
        completion_callback: CompletionCallback | None = None,
        failure_callback: FailureCallback | None = None,
    ) -> TransferReceipt:
        """Upload KV bytes and report completion or failure."""

    @abstractmethod
    async def fetch(
        self,
        key: str,
        *,
        completion_callback: CompletionCallback | None = None,
        failure_callback: FailureCallback | None = None,
    ) -> bytes:
        """Fetch KV bytes and report completion or failure."""

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Return whether the backend contains the key."""

    @property
    @abstractmethod
    def Q_up(self) -> float:
        """Current uplink backlog in seconds."""

    @property
    @abstractmethod
    def Q_down(self) -> float:
        """Current downlink backlog in seconds."""


class _SimulatedQueue:
    def __init__(self, bandwidth_bytes_s: float, latency_s: float) -> None:
        if not math.isfinite(bandwidth_bytes_s) or bandwidth_bytes_s <= 0:
            raise ValueError("link bandwidth must be positive")
        if not math.isfinite(latency_s) or latency_s < 0:
            raise ValueError("link latency must be non-negative")
        self.bandwidth_bytes_s = bandwidth_bytes_s
        self.latency_s = latency_s
        self._available_at = time.monotonic()

    def estimate_service_time(self, size_bytes: int) -> float:
        if size_bytes < 0:
            raise ValueError("transfer size must be non-negative")
        return self.latency_s + size_bytes / self.bandwidth_bytes_s

    @property
    def queued_s(self) -> float:
        return max(0.0, self._available_at - time.monotonic())

    def reserve(self, size_bytes: int) -> tuple[float, float, float]:
        now = time.monotonic()
        start_at = max(now, self._available_at)
        queue_wait_s = start_at - now
        service_time_s = self.estimate_service_time(size_bytes)
        self._available_at = start_at + service_time_s
        return queue_wait_s, service_time_s, queue_wait_s + service_time_s


class SimulatedLinkBackend(KVTransferBackend):
    """Simulate independent uplink/downlink queues without network or disk I/O.

    Payloads are retained in a process-local dictionary solely to support
    upload/fetch/exists semantics. Transfer delay is modeled from link latency
    and bandwidth; ``Q_up`` and ``Q_down`` include in-flight and queued work.
    """

    def __init__(
        self,
        *,
        uplink_bandwidth_bytes_s: float,
        downlink_bandwidth_bytes_s: float,
        uplink_latency_s: float = 0.0,
        downlink_latency_s: float = 0.0,
        failure_injector: FailureInjector | None = None,
    ) -> None:
        self._uplink = _SimulatedQueue(uplink_bandwidth_bytes_s, uplink_latency_s)
        self._downlink = _SimulatedQueue(downlink_bandwidth_bytes_s, downlink_latency_s)
        self._objects: dict[str, bytes] = {}
        self._failure_injector = failure_injector

    @property
    def Q_up(self) -> float:
        return self._uplink.queued_s

    @property
    def Q_down(self) -> float:
        return self._downlink.queued_s

    @property
    def q_up_s(self) -> float:
        return self.Q_up

    @property
    def q_down_s(self) -> float:
        return self.Q_down

    def estimate_transfer_time(self, direction: Direction, size_bytes: int) -> float:
        """Estimate link service time without queue delay for JIT scheduling."""
        link = self._uplink if direction == "upload" else self._downlink
        return link.estimate_service_time(size_bytes)

    async def upload(
        self,
        key: str,
        payload: bytes,
        *,
        completion_callback: CompletionCallback | None = None,
        failure_callback: FailureCallback | None = None,
    ) -> TransferReceipt:
        return await self._transfer("upload", key, payload, completion_callback, failure_callback)

    async def fetch(
        self,
        key: str,
        *,
        completion_callback: CompletionCallback | None = None,
        failure_callback: FailureCallback | None = None,
    ) -> bytes:
        if key not in self._objects:
            error = TransferNotFoundError(key)
            failure = TransferFailure("fetch", key, error)
            await self._notify_failure(failure_callback, failure)
            raise failure from error
        payload = self._objects[key]
        await self._transfer("fetch", key, payload, completion_callback, failure_callback)
        return payload

    async def exists(self, key: str) -> bool:
        return key in self._objects

    async def _transfer(
        self,
        direction: Direction,
        key: str,
        payload: bytes,
        completion_callback: CompletionCallback | None,
        failure_callback: FailureCallback | None,
    ) -> TransferReceipt:
        if not isinstance(payload, bytes):
            raise TypeError("simulated transfer payload must be bytes")
        link = self._uplink if direction == "upload" else self._downlink
        queue_wait_s, service_time_s, total_wait_s = link.reserve(len(payload))
        try:
            await asyncio.sleep(total_wait_s)
            injected = (
                self._failure_injector(direction, key)
                if self._failure_injector is not None
                else None
            )
            if injected is not None:
                raise injected
            if direction == "upload":
                self._objects[key] = payload
            receipt = TransferReceipt(
                key,
                direction,
                len(payload),
                queue_wait_s,
                service_time_s,
            )
            await self._notify_completion(completion_callback, receipt)
            return receipt
        except asyncio.CancelledError:
            raise
        except Exception as cause:
            failure = TransferFailure(direction, key, cause)
            await self._notify_failure(failure_callback, failure)
            raise failure from cause

    @staticmethod
    async def _notify_completion(
        callback: CompletionCallback | None, receipt: TransferReceipt
    ) -> None:
        if callback is None:
            return
        try:
            result = callback(receipt)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("KV transfer completion callback failed")

    @staticmethod
    async def _notify_failure(callback: FailureCallback | None, failure: TransferFailure) -> None:
        if callback is None:
            return
        try:
            result = callback(failure)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("KV transfer failure callback failed")
