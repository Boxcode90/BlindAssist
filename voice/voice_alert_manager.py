"""
Voice alert manager for BlindAssist.

Emits spoken alerts based on the confirmed ``risk_level`` from
``RiskAssessor``. Does NOT reinterpret ``risk_score``, alter thresholds,
or touch the risk algorithm.

Design
------
- Backend abstraction (``VoiceOutputBackend``) so PC TTS can be replaced
  by a future Android backend without changing the alert policy or
  ``main.py``.
- A dedicated worker thread + bounded queue. ``update()`` is non-blocking.
- Backend lifecycle (warmup / speak / close) runs ENTIRELY on the worker
  thread. The main thread never calls into the backend.
- Worker starts on ``__enter__``, not in ``__init__`` — so ``create_voice_manager(...)``
  returns a not-yet-started manager suitable for ``with ... as voice_manager:``.
- Optional per-video CSV event logger (``voice_alerts.csv``) records
  QUEUED / SPOKEN / DROPPED / ERROR events. Linked by ``event_id``.
- Alert policy (state machine):
    * HIGH takes priority over MEDIUM.
    * MEDIUM -> HIGH is announced immediately (no cooldown on escalation).
    * After HIGH is confirmed, MEDIUM is suppressed for a grace period.
    * Per-level cooldowns prevent repeated same-severity announcements.
    * LOW, UNCERTAIN and empty assessments are silent.
    * Aggregation across multiple pedestrians takes the highest confirmed
      level only.
- Empty / ``None`` assessments and TTS failures are handled without
  raising.
"""

from __future__ import annotations

import csv
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from risks.risk_assessor import (
    RISK_LOW,
    RISK_MEDIUM,
    RISK_HIGH,
    RISK_UNCERTAIN,
)


# ---- Spoken messages ------------------------------------------------------

MEDIUM_MESSAGE = "Caution. Potential collision ahead."
HIGH_MESSAGE = "Warning. Collision risk ahead."


# ---- CSV schema for the voice-event log ----------------------------------

VOICE_ALERT_FIELDS = [
    "event_id",
    "event_type",
    "frame_index",
    "video_timestamp",
    "event_timestamp_utc",
    "event_monotonic_s",
    "risk_level",
    "track_ids",
    "message",
    "queue_delay_ms",
    "backend",
    "details",
]


# ---- Output backend abstraction -------------------------------------------

class VoiceOutputBackend:
    """Abstract TTS backend. Subclasses must implement ``speak``.

    All methods are called ONLY from the worker thread — including
    ``close``. The main thread never invokes backend methods directly.

    ``warmup()`` and ``speak()`` MUST raise on failure so the worker can
    log an ERROR instead of silently pretending the alert was spoken.
    """

    backend_name: str = "unknown"

    def warmup(self) -> None:
        """Called once from the worker thread before the first ``speak``.

        Must raise if the backend cannot be used at all.
        """
        pass

    def speak(self, text: str) -> None:
        """Speak ``text``. Must raise on failure. Never returns silently
        without speaking."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class PcTtsBackend(VoiceOutputBackend):
    """Offline PC TTS using ``pyttsx3``.

    The engine is lazily initialised inside the worker thread (via
    ``warmup``). Initialisation, playback and close ALL happen on that
    thread — ``pyttsx3`` requires this.
    """

    backend_name = "pc"

    def __init__(self, rate: int = 180, volume: float = 0.9):
        self._rate = int(rate)
        self._volume = float(volume)
        self._engine = None
        self._init_attempted = False

    def warmup(self) -> None:
        if self._init_attempted:
            return
        self._init_attempted = True
        # Let import / init errors propagate — the worker logs them.
        import pyttsx3  # optional dependency, imported lazily
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", self._rate)
        self._engine.setProperty("volume", self._volume)

    def speak(self, text: str) -> None:
        if self._engine is None:
            raise RuntimeError("TTS engine not initialized")
        # Let say / runAndWait errors propagate — the worker logs them.
        self._engine.say(text)
        self._engine.runAndWait()

    def close(self) -> None:
        try:
            if self._engine is not None:
                self._engine.stop()
        except Exception:
            pass
        self._engine = None


class MobileTtsBackend(VoiceOutputBackend):
    """Reserved for future Android native ``TextToSpeech`` integration.

    Not implemented in this build. Silent. PC fallback is NOT used
    automatically.
    """

    backend_name = "mobile"

    def __init__(self):
        print(
            "[VOICE_INIT_WARN] Mobile voice backend not implemented in "
            "this build; voice alerts will be silent. PC fallback is NOT "
            "used automatically."
        )

    def warmup(self) -> None:
        pass

    def speak(self, text: str) -> None:
        pass

    def close(self) -> None:
        pass


def create_backend(mode: str) -> Optional[VoiceOutputBackend]:
    """Map ``VOICE_OUTPUT_MODE`` to a backend instance, or ``None``."""
    if mode == "pc":
        return PcTtsBackend()
    if mode == "mobile":
        return MobileTtsBackend()
    print(
        f"[VOICE_INIT_WARN] Unknown VOICE_OUTPUT_MODE={mode!r}; "
        f"voice alerts disabled."
    )
    return None


# ---- Thread-safe CSV event logger -----------------------------------------

class VoiceEventLogger:
    """Thread-safe CSV writer for voice events.

    File is opened lazily via ``open()`` (called from manager.__enter__)
    so that ``create_voice_manager(...)`` doesn't touch the filesystem
    until the manager is actually entered. Closed by ``close()`` after
    the worker has been joined.
    """

    def __init__(self, path: Path):
        self._path = Path(path)
        self._file = None
        self._writer = None
        self._lock = threading.Lock()
        self._closed = False

    def open(self) -> None:
        with self._lock:
            if self._file is not None or self._closed:
                return
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._file = open(self._path, "w", newline="")
                self._writer = csv.writer(self._file)
                self._writer.writerow(VOICE_ALERT_FIELDS)
                self._file.flush()
            except Exception as exc:
                print(
                    f"[VOICE_LOG_WARN] cannot open {self._path}: "
                    f"{type(exc).__name__}: {exc}"
                )
                self._file = None
                self._writer = None

    def log(self, row: dict) -> None:
        if self._closed:
            return
        try:
            with self._lock:
                if self._writer is None:
                    return
                self._writer.writerow(
                    [row.get(f, "") for f in VOICE_ALERT_FIELDS]
                )
                # Event log — flush per event is fine (events are rare).
                self._file.flush()
        except Exception as exc:
            print(
                f"[VOICE_LOG_WARN] write failed: "
                f"{type(exc).__name__}: {exc}"
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._file is not None:
                    self._file.flush()
                    self._file.close()
            except Exception as exc:
                print(
                    f"[VOICE_LOG_CLOSE_WARN] {type(exc).__name__}: {exc}"
                )
            self._file = None
            self._writer = None


# ---- Queue item -----------------------------------------------------------

@dataclass
class _QueueItem:
    event_id: int
    message: str
    frame_index: Optional[int]
    video_timestamp: Optional[float]
    risk_level: str
    track_ids: str
    queued_monotonic_s: float


# ---- Alert manager --------------------------------------------------------

_LEVEL_SEVERITY = {
    RISK_HIGH: 3,
    RISK_MEDIUM: 2,
    RISK_LOW: 1,
    RISK_UNCERTAIN: 0,
}


class VoiceAlertManager:
    """Stateful alert policy + async speech output + event logging.

    Not thread-safe for concurrent ``update`` calls. Call ``update`` only
    from the frame-processing thread. Implements context-manager protocol
    so it can be prepended to the existing ``with open(...)`` chain in
    ``main.py``.

    Lifecycle:
        create_voice_manager(...)   -> manager with backend, no worker yet
        with manager as m:          -> __enter__: opens log, starts worker
            ...
        manager.close() on exit     -> __exit__: stops worker, drains,
                                        closes log, joins thread
    """

    def __init__(
        self,
        backend: Optional[VoiceOutputBackend],
        *,
        event_logger: Optional[VoiceEventLogger] = None,
        backend_name: str = "unknown",
        medium_cooldown_s: float = 5.0,
        high_cooldown_s: float = 3.0,
        high_grace_s: float = 5.0,
        queue_maxsize: int = 4,
    ):
        self._backend = backend
        self._event_logger = event_logger
        self._backend_name = backend_name
        self.medium_cooldown_s = float(medium_cooldown_s)
        self.high_cooldown_s = float(high_cooldown_s)
        self.high_grace_s = float(high_grace_s)

        self._queue: "queue.Queue" = queue.Queue(maxsize=int(queue_maxsize))
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._worker_started = False
        self._worker_failed = False

        self._last_attempt_time: float = float("-inf")
        self._last_attempt_level: Optional[str] = None
        self._last_high_time: float = float("-inf")
        self._dropped_count: int = 0
        self._closed: bool = False
        self._next_event_id: int = 0

    # ------------------------------------------------------------------ #
    # Context manager — worker starts on __enter__
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "VoiceAlertManager":
        if self._event_logger is not None:
            try:
                self._event_logger.open()
            except Exception as exc:
                print(
                    f"[VOICE_LOG_WARN] logger open failed: "
                    f"{type(exc).__name__}: {exc}"
                )
        self._start_worker()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _start_worker(self) -> None:
        if self._worker_started:
            return
        self._worker_started = True
        if self._backend is None:
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="VoiceAlertWorker",
            daemon=True,
        )
        self._worker.start()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def update(
        self,
        risk_assessments: Optional[Dict[int, Any]],
        *,
        frame_index: Optional[int] = None,
        video_timestamp: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        """Process one frame's risk assessments. Never blocks, never raises.

        Parameters
        ----------
        risk_assessments : dict or None
            ``risk_assessor.update(...)`` result. Passed through, never
            mutated.
        frame_index : int, optional
            Frame index for event logging. Must match what was passed to
            ``risk_assessor.update(...)``.
        video_timestamp : float, optional
            Video timestamp for event logging. Must match what was passed
            to ``risk_assessor.update(...)``.
        now : float, optional
            Monotonic timestamp (seconds). Defaults to ``time.monotonic()``.
            Tests pass explicit values for determinism.
        """
        if self._closed or self._backend is None:
            return
        if now is None:
            now = time.monotonic()

        try:
            current, track_ids = self._aggregate_level_with_ids(
                risk_assessments
            )
        except Exception as exc:
            print(
                f"[VOICE_WARN] aggregate failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return

        if current == RISK_HIGH:
            # Grace window starts when HIGH is DETECTED, not only when
            # successfully spoken, so a backed-up queue still suppresses
            # MEDIUM follow-ups.
            self._last_high_time = now
            if self._should_speak(now, RISK_HIGH, self.high_cooldown_s):
                self._enqueue_and_log(
                    HIGH_MESSAGE, RISK_HIGH, track_ids,
                    frame_index, video_timestamp, now,
                )
        elif current == RISK_MEDIUM:
            if (now - self._last_high_time) < self.high_grace_s:
                return
            if self._should_speak(now, RISK_MEDIUM, self.medium_cooldown_s):
                self._enqueue_and_log(
                    MEDIUM_MESSAGE, RISK_MEDIUM, track_ids,
                    frame_index, video_timestamp, now,
                )
        # LOW, UNCERTAIN, empty, None → silent.

    def close(self) -> None:
        """Signal the worker to exit, join it, drain remaining items,
        then close the event logger. Backend cleanup happens on the
        WORKER thread (in its ``finally``), not here. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)  # fast-path sentinel
        except queue.Full:
            # Queue full: worker will exit via _stop_event polling.
            pass
        if self._worker is not None:
            try:
                self._worker.join(timeout=2.0)
            except Exception:
                pass
        # Drain any items still in the queue — they were queued but
        # never spoken. Log as ERROR so the gap is detectable.
        drained = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                continue
            if isinstance(item, _QueueItem):
                drained += 1
                self._log_event(
                    event_id=str(item.event_id),
                    event_type="ERROR",
                    frame_index=item.frame_index,
                    video_timestamp=item.video_timestamp,
                    event_timestamp_utc=datetime.now(
                        timezone.utc
                    ).isoformat(),
                    event_monotonic_s=time.monotonic(),
                    risk_level=item.risk_level,
                    track_ids=item.track_ids,
                    message=item.message,
                    queue_delay_ms="",
                    details="shutdown_before_spoken",
                )
        if drained:
            print(
                f"[VOICE_SHUTDOWN] {drained} alert(s) not spoken at "
                f"shutdown"
            )
        # Close log AFTER draining (so drain ERROR rows land in the CSV).
        if self._event_logger is not None:
            try:
                self._event_logger.close()
            except Exception as exc:
                print(
                    f"[VOICE_LOG_CLOSE_WARN] {type(exc).__name__}: {exc}"
                )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _aggregate_level_with_ids(
        self, risk_assessments: Optional[Dict[int, Any]]
    ) -> Tuple[Optional[str], str]:
        """Highest confirmed risk level + track IDs that contributed.

        Returns ``(None, "")`` for empty / ``None`` input. Never averages,
        never uses ``risk_score``, never uses ``confidence``.
        """
        if not risk_assessments:
            return None, ""
        max_sev = -1
        max_level: Optional[str] = None
        max_tids: List[int] = []
        for tid, assessment in risk_assessments.items():
            if assessment is None:
                continue
            level = getattr(assessment, "risk_level", None)
            sev = _LEVEL_SEVERITY.get(level, -1)
            if sev > max_sev:
                max_sev = sev
                max_level = level
                max_tids = [tid]
            elif sev == max_sev and sev >= 0:
                max_tids.append(tid)
        if not max_tids:
            return None, ""
        try:
            sorted_tids = sorted(int(t) for t in max_tids)
        except (TypeError, ValueError):
            sorted_tids = sorted(str(t) for t in max_tids)
        return max_level, ";".join(str(t) for t in sorted_tids)

    def _should_speak(
        self, now: float, level: str, cooldown: float
    ) -> bool:
        """Level change → allow. Same level → enforce cooldown."""
        if self._last_attempt_level != level:
            return True
        return (now - self._last_attempt_time) >= cooldown

    def _next_id(self) -> int:
        # Only main thread calls this (QUEUED/DROPPED paths). No lock
        # needed — worker uses the event_id from the queue item.
        self._next_event_id += 1
        return self._next_event_id

    def _enqueue(self, item: _QueueItem) -> bool:
        """Non-blocking enqueue. Returns True iff the item was queued."""
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self._dropped_count += 1
            if self._dropped_count == 1 or self._dropped_count % 10 == 0:
                print(
                    f"[VOICE_DROP] queue full, dropped alert "
                    f"({self._dropped_count} total)"
                )
            return False

    def _enqueue_and_log(
        self,
        message: str,
        risk_level: str,
        track_ids: str,
        frame_index: Optional[int],
        video_timestamp: Optional[float],
        now: float,
    ) -> None:
        # Worker failed → log ERROR once per cooldown period (state
        # updates prevent every-frame ERROR spam).
        if self._worker_failed:
            self._last_attempt_time = now
            self._last_attempt_level = risk_level
            self._log_event(
                event_id=str(self._next_id()),
                event_type="ERROR",
                frame_index=frame_index,
                video_timestamp=video_timestamp,
                event_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                event_monotonic_s=now,
                risk_level=risk_level,
                track_ids=track_ids,
                message=message,
                queue_delay_ms="",
                details="worker_failed_previous_error",
            )
            return

        event_id = self._next_id()
        item = _QueueItem(
            event_id=event_id,
            message=message,
            frame_index=frame_index,
            video_timestamp=video_timestamp,
            risk_level=risk_level,
            track_ids=track_ids,
            queued_monotonic_s=now,
        )
        queued = self._enqueue(item)

        # Update state regardless of outcome so DROPPED / ERROR paths
        # are cooldown-throttled. Without this, a full queue would log
        # one DROPPED per frame.
        self._last_attempt_time = now
        self._last_attempt_level = risk_level

        if queued:
            self._log_event(
                event_id=str(event_id),
                event_type="QUEUED",
                frame_index=frame_index,
                video_timestamp=video_timestamp,
                event_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                event_monotonic_s=now,
                risk_level=risk_level,
                track_ids=track_ids,
                message=message,
                queue_delay_ms="",
                details="",
            )
        else:
            self._log_event(
                event_id=str(event_id),
                event_type="DROPPED",
                frame_index=frame_index,
                video_timestamp=video_timestamp,
                event_timestamp_utc=datetime.now(timezone.utc).isoformat(),
                event_monotonic_s=now,
                risk_level=risk_level,
                track_ids=track_ids,
                message=message,
                queue_delay_ms="",
                details="queue_full",
            )

    def _log_event(
        self,
        *,
        event_id: str,
        event_type: str,
        frame_index: Optional[int],
        video_timestamp: Optional[float],
        event_timestamp_utc: str,
        event_monotonic_s: float,
        risk_level: str,
        track_ids: str,
        message: str,
        queue_delay_ms: str,
        details: str,
    ) -> None:
        if self._event_logger is None:
            return
        try:
            self._event_logger.log({
                "event_id": event_id,
                "event_type": event_type,
                "frame_index": (
                    "" if frame_index is None else str(frame_index)
                ),
                "video_timestamp": (
                    "" if video_timestamp is None
                    else f"{video_timestamp:.6f}"
                ),
                "event_timestamp_utc": event_timestamp_utc,
                "event_monotonic_s": f"{event_monotonic_s:.6f}",
                "risk_level": risk_level or "",
                "track_ids": track_ids or "",
                "message": message or "",
                "queue_delay_ms": queue_delay_ms or "",
                "backend": self._backend_name,
                "details": details or "",
            })
        except Exception as exc:
            print(
                f"[VOICE_LOG_WARN] {type(exc).__name__}: {exc}"
            )

    def _worker_loop(self) -> None:
        assert self._backend is not None
        try:
            try:
                self._backend.warmup()
            except Exception as exc:
                self._worker_failed = True
                self._log_event(
                    event_id="",
                    event_type="ERROR",
                    frame_index=None,
                    video_timestamp=None,
                    event_timestamp_utc=datetime.now(
                        timezone.utc
                    ).isoformat(),
                    event_monotonic_s=time.monotonic(),
                    risk_level="",
                    track_ids="",
                    message="",
                    queue_delay_ms="",
                    details=f"warmup: {type(exc).__name__}: {exc}",
                )
                return  # finally still closes the backend
            while not self._stop_event.is_set():
                try:
                    item = self._queue.get(timeout=0.25)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pick_up_monotonic = time.monotonic()
                pick_up_utc = datetime.now(timezone.utc).isoformat()
                queue_delay_ms = (
                    pick_up_monotonic - item.queued_monotonic_s
                ) * 1000.0
                try:
                    self._backend.speak(item.message)
                except Exception as exc:
                    self._log_event(
                        event_id=str(item.event_id),
                        event_type="ERROR",
                        frame_index=item.frame_index,
                        video_timestamp=item.video_timestamp,
                        event_timestamp_utc=datetime.now(
                            timezone.utc
                        ).isoformat(),
                        event_monotonic_s=time.monotonic(),
                        risk_level=item.risk_level,
                        track_ids=item.track_ids,
                        message=item.message,
                        queue_delay_ms="",
                        details=f"speak: {type(exc).__name__}: {exc}",
                    )
                else:
                    self._log_event(
                        event_id=str(item.event_id),
                        event_type="SPOKEN",
                        frame_index=item.frame_index,
                        video_timestamp=item.video_timestamp,
                        event_timestamp_utc=pick_up_utc,
                        event_monotonic_s=pick_up_monotonic,
                        risk_level=item.risk_level,
                        track_ids=item.track_ids,
                        message=item.message,
                        queue_delay_ms=f"{queue_delay_ms:.3f}",
                        details="",
                    )
        finally:
            # Backend cleanup runs ON THE WORKER THREAD so that the
            # pyttsx3 engine is initialised, used and closed on the same
            # thread — required by pyttsx3's threading model.
            try:
                if self._backend is not None:
                    self._backend.close()
            except Exception as exc:
                print(
                    f"[VOICE_CLOSE_WARN] backend close failed: "
                    f"{type(exc).__name__}: {exc}"
                )


# ---- Factory --------------------------------------------------------------

def create_voice_manager(
    mode: str = "pc",
    *,
    log_path: Optional[Path] = None,
    backend: Optional[VoiceOutputBackend] = None,
    medium_cooldown_s: float = 5.0,
    high_cooldown_s: float = 3.0,
    high_grace_s: float = 5.0,
    queue_maxsize: int = 4,
) -> VoiceAlertManager:
    """Create a ``VoiceAlertManager`` with the requested backend.

    The returned manager's worker is NOT started yet — it starts when
    the manager enters its ``with`` context. Callers should use:

        with create_voice_manager(mode="pc", log_path=...) as voice_manager:
            ...

    Pass ``backend=...`` to inject a custom backend (used by tests).
    Otherwise ``mode`` is resolved through :func:`create_backend`.
    """
    if backend is None:
        backend = create_backend(mode)
    logger = (
        VoiceEventLogger(log_path) if log_path is not None else None
    )
    return VoiceAlertManager(
        backend=backend,
        event_logger=logger,
        backend_name=mode,
        medium_cooldown_s=medium_cooldown_s,
        high_cooldown_s=high_cooldown_s,
        high_grace_s=high_grace_s,
        queue_maxsize=queue_maxsize,
    )