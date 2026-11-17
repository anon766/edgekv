"""Client-side options for EdgeKV tool instrumentation."""

from dataclasses import dataclass, replace
from math import isfinite
from threading import Lock

from edgekv_client.events import EventSink, RecordingEventSink


@dataclass(frozen=True)
class EdgeKVConfig:
    enabled: bool = True
    base_url: str | None = None
    event_timeout_s: float = 0.05
    start_ack_timeout_s: float = 2.0
    event_queue_size: int = 128
    event_retries: int = 2
    retry_backoff_s: float = 0.05
    max_duration_s: float | None = None
    learned_duration_alpha: float = 0.3
    # kv_transfer_params fallback when nothing is declared or learned: 0 = "the next request
    # follows at once", which the EdgeKV plugin treats as retain (edgekv_client.kv_transfer)
    default_wait_s: float = 0.0

    def __post_init__(self) -> None:
        if not isfinite(self.default_wait_s) or self.default_wait_s < 0:
            raise ValueError("default_wait_s must be finite and non-negative")
        if not isfinite(self.event_timeout_s) or self.event_timeout_s <= 0:
            raise ValueError("event_timeout_s must be positive")
        if not isfinite(self.start_ack_timeout_s) or self.start_ack_timeout_s <= 0:
            raise ValueError("start_ack_timeout_s must be positive")
        if self.event_queue_size < 1:
            raise ValueError("event_queue_size must be positive")
        if self.event_retries < 0:
            raise ValueError("event_retries must be non-negative")
        if not isfinite(self.retry_backoff_s) or self.retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be finite and non-negative")
        if self.max_duration_s is not None and (
            not isfinite(self.max_duration_s) or self.max_duration_s < 0
        ):
            raise ValueError("max_duration_s must be non-negative")
        if not isfinite(self.learned_duration_alpha) or not (0 < self.learned_duration_alpha <= 1):
            raise ValueError("learned_duration_alpha must be in (0, 1]")


class EdgeKVClient:
    """Client settings and event sink used by an ``edgekv_session``."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        sink: EventSink | None = None,
        config: EdgeKVConfig | None = None,
    ) -> None:
        if config is not None and base_url is not None and config.base_url is None:
            config = replace(config, base_url=base_url)
        self.config = config or EdgeKVConfig(base_url=base_url)
        self._duration_averages: dict[tuple[str, str], float] = {}
        self._duration_counts: dict[tuple[str, str], int] = {}
        self._duration_lock = Lock()
        if sink is not None:
            self.sink = sink
        elif self.config.base_url:
            from edgekv_client.events import HttpEventSink

            self.sink = HttpEventSink(
                self.config.base_url,
                timeout_s=self.config.event_timeout_s,
                start_ack_timeout_s=self.config.start_ack_timeout_s,
                queue_size=self.config.event_queue_size,
                retries=self.config.event_retries,
                retry_backoff_s=self.config.retry_backoff_s,
            )
        else:
            self.sink = RecordingEventSink()

    def learned_duration(self, key: tuple[str, str]) -> float | None:
        with self._duration_lock:
            return self._duration_averages.get(key)

    def observe_duration(self, key: tuple[str, str], duration_s: float) -> None:
        with self._duration_lock:
            previous = self._duration_averages.get(key)
            alpha = self.config.learned_duration_alpha
            self._duration_averages[key] = (
                duration_s if previous is None else alpha * duration_s + (1 - alpha) * previous
            )
            self._duration_counts[key] = self._duration_counts.get(key, 0) + 1

    def close(self, timeout_s: float = 1.0) -> None:
        close = getattr(self.sink, "close", None)
        if close is not None:
            close(timeout_s=timeout_s)
