"""When a running instance is declared failed: one rule for every engine, applied by the watch loop.

Evidence that an instance is gone or stuck:
- its process ended: failed at once, with the exit code or the signal;
- its health endpoint stayed silent, while the process lives, for UNRESPONSIVE_LIMIT_S: failed as stuck.
Inside that bound a silent endpoint is only logged, once per missed probe: the HTTP server shares its
process with the work (ComfyUI loads and stages models in the process that serves /system_stats), so
one slow answer is not evidence. A job that runs too long while the endpoint answers is the engine's
own max_run_minutes rule (measure), not this one.

UNRESPONSIVE_LIMIT_S is 300 s: longer than a whole cold prompt on a real L4 (171.73 s, every model of
qwen-image-2.1-uc read from disk for the first time), 20 probes at the 15 s heartbeat
(protocol.HEARTBEAT_INTERVAL_S), and at most 0.2 units of an L4's 2.33 units/h billed on an instance
that is truly stuck before it is failed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from agent.proc_exit import describe_exit

UNRESPONSIVE_LIMIT_S = 300.0


@dataclass(frozen=True)
class HealthVerdict:
    answered: bool  # the endpoint answered this round, so the instance can be measured
    failed: str | None  # the reason once the instance is declared failed; it stays failed
    note: str | None  # a line for the agent log this round: a missed probe or a recovery


class InstanceHealth:
    """The health of one running instance across watch rounds."""

    def __init__(self, entry_id: str, *, answered_at: float, limit_s: float = UNRESPONSIVE_LIMIT_S) -> None:
        self._entry_id = entry_id
        self._answered_at = answered_at  # the instance answered when it became ready
        self._limit_s = limit_s
        self._misses = 0
        self._failed: str | None = None

    def observe(
        self,
        *,
        now: float,
        exit_code: int | None,
        probe: Callable[[], str | None],
    ) -> HealthVerdict:
        """Judge one round: exit_code is the process's (None while it runs or when no process is
        watched); probe returns None when the endpoint answered, else what it saw. A process that
        ended is not probed."""
        if self._failed is not None:
            return HealthVerdict(answered=False, failed=self._failed, note=None)
        eid = self._entry_id
        if exit_code is not None:
            self._failed = f"实例 {eid} 的进程已退出（{describe_exit(exit_code)}）"
            return HealthVerdict(answered=False, failed=self._failed, note=None)
        problem = probe()
        silent_s = now - self._answered_at
        if problem is None:
            note = (
                f"实例 {eid} 健康检查恢复（此前连续 {self._misses} 次未响应，约 {silent_s:.0f} 秒）"
                if self._misses
                else None
            )
            self._misses = 0
            self._answered_at = now
            return HealthVerdict(answered=True, failed=None, note=note)
        self._misses += 1
        if silent_s >= self._limit_s:
            self._failed = (
                f"实例 {eid} 健康检查连续 {silent_s:.0f} 秒未响应（{self._misses} 次，"
                f"进程未退出），判定卡死：{problem}"
            )
            return HealthVerdict(answered=False, failed=self._failed, note=None)
        note = (
            f"实例 {eid} 健康检查未响应（第 {self._misses} 次，已约 {silent_s:.0f} 秒，进程未退出；"
            f"连续 {self._limit_s:.0f} 秒未响应才判定失败）：{problem}"
        )
        return HealthVerdict(answered=False, failed=None, note=note)
