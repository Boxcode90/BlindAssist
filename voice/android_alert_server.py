"""
Android alert WebSocket server for BlindAssist.

The main video-processing thread calls ``enqueue_alert()`` — non-blocking,
thread-safe, never touches the network. A dedicated background thread owns
an asyncio event loop that runs:

    * the WebSocket server (``websockets.serve``)
    * a *sender loop* that drains a bounded priority queue and sends one
      alert at a time to the single connected Android client

Design goals
------------
* **Non-blocking for the video thread.** All socket I/O lives in the
  background thread. ``enqueue_alert()`` acquires at most three short
  locks and posts a signal via ``loop.call_soon_threadsafe``. Logging
  goes through an injectable ``log_callback`` so callers can avoid console
  I/O in the video thread.
* **Strict single-client.** If a client is already connected, a new
  connection is rejected with WebSocket close code 1008. The existing
  client is never replaced. READY from a non-active connection cannot
  change the active client's readiness state.
* **Bounded priority queue with severity-safe overflow.** HIGH beats
  MEDIUM. HIGH arrival when the queue is full evicts the oldest MEDIUM
  (never the reverse). All drops are logged with a reason.
* **Readiness gate.** Alerts are not sent until the Android client sends
  ``{"type": "READY"}``. A reconnect resets readiness — the client must
  re-send READY.
* **Send-failure cap.** ``max_send_attempts`` is the TOTAL number of send
  attempts including the initial one. With ``max_send_attempts=2``, an
  alert is sent at most twice (initial + 1 retry); if the second attempt
  fails it is dropped with ``reason=max_send_attempts``. Requeue preserves
  HIGH over MEDIUM.
* **Clean lifecycle.** ``start()`` blocks until the socket is bound and
  returns ``True``/``False``. On failure ``_started`` is reset so a retry
  can succeed. ``stop()`` clears all asyncio state so a subsequent
  ``start()`` creates fresh loop objects. ``_abort_startup()`` keeps the
  thread reference when the worker is still alive so a subsequent
  ``start()`` refuses to spawn a second worker.

Message schema sent to Android
------------------------------
    {
      "type": "ALERT",
      "event_id": "BA-000042",
      "risk_level": "HIGH",
      "message": "Warning. Collision risk ahead.",
      "frame_index": 620,
      "video_timestamp": 20.667,
      "pc_timestamp_utc": "2026-12-23T10:00:00Z"
    }

Android response types accepted: READY, RECEIVED, SPEAK_STARTED,
SPEAK_COMPLETED, SPEAK_ERROR, HEARTBEAT.

NOTE on ALERT_SENT
------------------
``ALERT_SENT`` is logged when ``await websocket.send(payload)`` returns
without error. It means the WebSocket send completed on the PC side — it
does **not** mean Android has received or spoken the message. Android
speaks asynchronously; the ``RECEIVED`` / ``SPEAK_STARTED`` /
``SPEAK_COMPLETED`` / ``SPEAK_ERROR`` ack messages are the authoritative
signal for what actually played.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import websockets
    from websockets.exceptions import ConnectionClosed
except ImportError as _ws_import_error:  # pragma: no cover
    raise ImportError(
        "The 'websockets' package is required. Install with: "
        "pip install websockets==12.0"
    ) from _ws_import_error


# ---- Constants ------------------------------------------------------------

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
DEFAULT_MAX_QUEUE = 32
DEFAULT_PING_INTERVAL = 20.0
DEFAULT_PING_TIMEOUT = 20.0
DEFAULT_MAX_SEND_ATTEMPTS = 3

_HIGH_PRIORITY = 0     # lower number == higher priority
_MEDIUM_PRIORITY = 1

_ALLOWED_RISK_LEVELS = frozenset({"HIGH", "MEDIUM"})

_ANDROID_ACK_TYPES = frozenset({
    "RECEIVED",
    "SPEAK_STARTED",
    "SPEAK_COMPLETED",
    "SPEAK_ERROR",
    "HEARTBEAT",
})


# ---- Helpers --------------------------------------------------------------

def _utc_iso_now(timespec: str = "seconds") -> str:
    """ISO 8601 UTC timestamp, e.g. '2026-12-23T10:00:00Z'."""
    dt = datetime.now(timezone.utc)
    return dt.isoformat(timespec=timespec).replace("+00:00", "Z")


def _default_log(tag: str, msg: str = "") -> None:
    """Default logger — flushed print. Thread-safe via Python's stdout
    locking but may briefly block on a slow pipe. Production callers
    should pass a non-blocking ``log_callback`` to the server."""
    ts = _utc_iso_now(timespec="milliseconds")
    if msg:
        print(f"[{ts}] {tag} {msg}", flush=True)
    else:
        print(f"[{ts}] {tag}", flush=True)


# ---- Bounded priority alert queue -----------------------------------------

class _AlertQueue:
    """Thread-safe bounded priority queue for alerts.

    Priority rules (higher severity wins; no silent downgrade):
      * HIGH has higher priority than MEDIUM.
      * Within the same priority, FIFO order is preserved via a monotonic
        sequence number.

    Overflow rules (never silently replace HIGH with MEDIUM):
      * On ``put`` when the queue is full:
          - non-HIGH → reject the NEW item (drop it)
          - HIGH → evict the oldest MEDIUM already in the queue; if no
            MEDIUM exists, reject the NEW HIGH (all slots already HIGH)
      * Every rejected or evicted item is returned to the caller so the
        server can log it as ``ALERT_DROPPED`` with a reason string.
    """

    def __init__(self, maxsize: int):
        if not isinstance(maxsize, int) or maxsize < 1:
            raise ValueError(
                f"maxsize must be int >= 1, got {maxsize!r}"
            )
        self._maxsize = int(maxsize)
        self._lock = threading.Lock()
        self._items: List[Tuple[int, int, Dict[str, Any]]] = []
        self._seq = 0

    def put(
        self, alert: Dict[str, Any]
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Try to enqueue ``alert``.

        Returns
        -------
        (accepted, evicted_or_rejected)
          * accepted is True  → alert is in the queue; evicted is either
            ``None`` (no eviction) or the evicted MEDIUM alert dict.
          * accepted is False → alert was rejected; the second element
            is the rejected alert dict (for logging).
        """
        with self._lock:
            pri = self._priority(alert)
            if len(self._items) < self._maxsize:
                self._items.append((pri, self._seq, alert))
                self._seq += 1
                return (True, None)
            # Queue is full
            if pri == _HIGH_PRIORITY:
                # Evict the oldest MEDIUM (lowest priority, smallest seq)
                evict_idx = -1
                evict_seq: Optional[int] = None
                for i, (p, s, _a) in enumerate(self._items):
                    if p == _MEDIUM_PRIORITY:
                        if evict_seq is None or s < evict_seq:
                            evict_seq = s
                            evict_idx = i
                if evict_idx >= 0:
                    _p, _s, evicted = self._items.pop(evict_idx)
                    self._items.append((pri, self._seq, alert))
                    self._seq += 1
                    return (True, evicted)
                # All slots are HIGH — cannot downgrade; reject the new HIGH
                return (False, alert)
            # Non-HIGH when full — reject the new item
            return (False, alert)

    def get_nowait(self) -> Optional[Dict[str, Any]]:
        """Return the highest-priority, oldest alert, or None if empty."""
        with self._lock:
            if not self._items:
                return None
            self._items.sort(key=lambda t: (t[0], t[1]))
            _pri, _seq, alert = self._items.pop(0)
            return alert

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @staticmethod
    def _priority(alert: Dict[str, Any]) -> int:
        if alert.get("risk_level") == "HIGH":
            return _HIGH_PRIORITY
        return _MEDIUM_PRIORITY


# ---- Server ---------------------------------------------------------------

class AndroidAlertServer:
    """Async WebSocket server for sending JSON alerts to Android.

    Usage
    -----
    ::

        server = AndroidAlertServer(host="0.0.0.0", port=8765)
        server.start()
        server.enqueue_alert(
            event_id="BA-000042",
            risk_level="HIGH",
            message="Warning. Collision risk ahead.",
            frame_index=620,
            video_timestamp=20.667,
        )
        server.stop()

    All public methods are thread-safe. ``enqueue_alert`` never blocks and
    never waits for Android acknowledgements. Sending is one-at-a-time per
    connected client; a second client is rejected while the first is
    connected (see ``_handler``).
    """

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        max_queue_size: int = DEFAULT_MAX_QUEUE,
        ping_interval: float = DEFAULT_PING_INTERVAL,
        ping_timeout: float = DEFAULT_PING_TIMEOUT,
        max_send_attempts: int = DEFAULT_MAX_SEND_ATTEMPTS,
        log_callback: Optional[Callable[[str, str], None]] = None,
    ):
        # --- Validation ---
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError(f"port must be int, got {port!r}")
        if not (0 <= port <= 65535):
            raise ValueError(f"port must be 0..65535, got {port}")
        if isinstance(max_queue_size, bool) or not isinstance(
            max_queue_size, int
        ):
            raise ValueError(
                f"max_queue_size must be int, got {max_queue_size!r}"
            )
        if max_queue_size < 1:
            raise ValueError(
                f"max_queue_size must be >= 1, got {max_queue_size}"
            )
        if isinstance(max_send_attempts, bool) or not isinstance(
            max_send_attempts, int
        ):
            raise ValueError(
                f"max_send_attempts must be int, got "
                f"{max_send_attempts!r}"
            )
        if max_send_attempts < 1:
            raise ValueError(
                f"max_send_attempts must be >= 1, got "
                f"{max_send_attempts}"
            )
        if ping_interval is not None and ping_interval < 0:
            raise ValueError(
                f"ping_interval must be >= 0, got {ping_interval}"
            )
        if ping_timeout is not None and ping_timeout < 0:
            raise ValueError(
                f"ping_timeout must be >= 0, got {ping_timeout}"
            )

        # --- Config ---
        self._host = host
        self._port = int(port)
        self._max_queue_size = int(max_queue_size)
        self._ping_interval = (
            None if ping_interval is None else float(ping_interval)
        )
        self._ping_timeout = (
            None if ping_timeout is None else float(ping_timeout)
        )
        # max_send_attempts = maximum TOTAL send attempts INCLUDING the
        # initial attempt. With max_send_attempts=2: attempt 1 fails →
        # requeue, attempt 2 fails → drop. With max_send_attempts=1: the
        # first failure drops the alert with no retry.
        self._max_send_attempts = int(max_send_attempts)
        self._log_callback: Callable[[str, str], None] = (
            log_callback if log_callback is not None else _default_log
        )

        self._queue = _AlertQueue(self._max_queue_size)

        # --- Lifecycle state (all guarded by _lifecycle_lock unless noted) ---
        self._lifecycle_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event = threading.Event()
        self._stop_async: Optional[asyncio.Event] = None
        self._alert_wakeup: Optional[asyncio.Event] = None
        self._started = False
        self._bind_event = threading.Event()
        self._bind_ok = False
        self._bound_port: Optional[int] = None
        self._ws_server = None

        # --- Client state (guarded by _client_lock) ---
        self._client_lock = threading.Lock()
        self._client = None                 # websocket object or None
        self._client_ready = False

        # --- Event IDs (guarded by _event_id_lock) ---
        self._event_id_lock = threading.Lock()
        self._event_counter = 0

        # --- Send-attempt tracking (guarded by _send_attempts_lock) ---
        # Touched by: enqueue_alert (eviction), _send_alert (success),
        # _requeue_or_drop (retry/drop), stop (cleanup). Never held
        # across network I/O.
        self._send_attempts_lock = threading.Lock()
        self._send_attempts: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # Logging helper
    # ------------------------------------------------------------------ #
    def _log(self, tag: str, msg: str = "") -> None:
        try:
            self._log_callback(tag, msg)
        except Exception:
            # Logging must never raise into the video pipeline.
            pass

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def start(self, bind_timeout: float = 5.0) -> bool:
        """Start the server in a background thread.

        Blocks until the socket is bound, the bind fails, or
        ``bind_timeout`` elapses. Returns ``True`` if the socket is bound
        and ready to accept connections, ``False`` otherwise. On failure
        ``_started`` is reset so a retry can succeed.

        Idempotent: calling ``start()`` when already started returns the
        current ``_bind_ok`` state. Refuses to start a second worker if a
        previous one is still alive.
        """
        with self._lifecycle_lock:
            if self._started:
                return self._bind_ok
            if self._thread is not None and self._thread.is_alive():
                self._log(
                    "SERVER_START_BLOCKED",
                    "previous_thread_still_alive",
                )
                return False

            self._stop_event.clear()
            self._bind_event = threading.Event()
            self._bind_ok = False
            self._bound_port = None
            self._started = True
            self._thread = threading.Thread(
                target=self._run_thread,
                name="AndroidAlertServer",
                daemon=True,
            )
            self._thread.start()

        # Wait for bind completion
        if not self._bind_event.wait(timeout=bind_timeout):
            self._log("SERVER_START_TIMEOUT", f"waited={bind_timeout}s")
            self._abort_startup()
            return False
        if not self._bind_ok:
            self._log("SERVER_START_FAILED", "bind_error_see_above")
            self._abort_startup()
            return False
        self._log("SERVER_STARTED", f"port={self._bound_port}")
        return True

    def _abort_startup(self) -> None:
        """Clean up after a failed/timed-out start so retry works.

        IMPORTANT: if the worker thread is still alive after the join
        timeout, its reference is **preserved** so the next ``start()``
        sees ``_thread.is_alive() == True`` and refuses to spawn a second
        worker. Only when the thread is confirmed dead do we clear the
        thread reference and the asyncio state.
        """
        self._stop_event.set()
        try:
            loop = self._loop
            stop_async = self._stop_async
            if loop is not None and stop_async is not None:
                loop.call_soon_threadsafe(stop_async.set)
        except Exception:
            pass

        with self._lifecycle_lock:
            self._started = False

        if self._thread is not None:
            try:
                self._thread.join(timeout=2.0)
            except Exception:
                pass
            if not self._thread.is_alive():
                self._thread = None
                # Thread is dead — safe to clear stale asyncio state so
                # a subsequent start() uses fresh objects.
                self._loop = None
                self._stop_async = None
                self._alert_wakeup = None
                self._ws_server = None
            # else: thread still alive — keep references. A subsequent
            # start() will see _thread.is_alive() and return False with
            # SERVER_START_BLOCKED. The caller must wait or call stop().
        else:
            # No thread was ever created — clear stale asyncio state.
            self._loop = None
            self._stop_async = None
            self._alert_wakeup = None
            self._ws_server = None

    def stop(self, timeout: float = 5.0) -> None:
        """Signal shutdown and join the background thread.

        Idempotent. Logs ``SERVER_STOPPED`` **only if** the worker thread
        exited within ``timeout``; otherwise logs ``SERVER_STOP_TIMEOUT``
        and does not claim success.
        """
        with self._lifecycle_lock:
            if not self._started and self._thread is None:
                return
            self._stop_event.set()
            loop = self._loop
            stop_async = self._stop_async

        if loop is not None and stop_async is not None:
            try:
                loop.call_soon_threadsafe(stop_async.set)
            except RuntimeError:
                pass  # loop already closed

        alive = False
        if self._thread is not None:
            try:
                self._thread.join(timeout=timeout)
            except Exception:
                pass
            alive = self._thread.is_alive()
            if alive:
                self._log(
                    "SERVER_STOP_TIMEOUT",
                    f"thread_still_alive=true timeout={timeout}s",
                )
            else:
                self._thread = None

        # Clear lifecycle state so a subsequent start() reuses nothing
        with self._lifecycle_lock:
            self._started = False
        with self._client_lock:
            self._client = None
            self._client_ready = False
        if not alive:
            self._loop = None
            self._stop_async = None
            self._alert_wakeup = None
            self._ws_server = None
            with self._send_attempts_lock:
                self._send_attempts.clear()

        remaining = len(self._queue)
        if remaining > 0:
            self._log("QUEUE_ITEMS_AT_SHUTDOWN", f"count={remaining}")
        if not alive:
            self._log("SERVER_STOPPED")

    def enqueue_alert(
        self,
        event_id: Optional[str],
        risk_level: str,
        message: str,
        frame_index: Optional[int] = None,
        video_timestamp: Optional[float] = None,
    ) -> None:
        """Non-blocking. Called from the main video-processing thread.

        Never waits for queue space, never waits for Android.
        Bounded-queue overflow is logged via ``ALERT_DROPPED``.

        Risk-level validation: the level is normalised to uppercase and
        stripped; only ``HIGH`` and ``MEDIUM`` are accepted. Any other
        value (including LOW / UNCERTAIN) is rejected with
        ``ALERT_REJECTED``.
        """
        level = str(risk_level or "").strip().upper()
        if level not in _ALLOWED_RISK_LEVELS:
            self._log(
                "ALERT_REJECTED",
                f"event_id={event_id!r} risk_level={risk_level!r} "
                f"reason=invalid_risk_level",
            )
            return

        if not event_id:
            event_id = self._generate_event_id()
        alert = {
            "type": "ALERT",
            "event_id": str(event_id),
            "risk_level": level,
            "message": str(message),
            "frame_index": frame_index,
            "video_timestamp": video_timestamp,
            "pc_timestamp_utc": _utc_iso_now(timespec="seconds"),
        }
        accepted, evicted = self._queue.put(alert)
        if accepted:
            self._log(
                "ALERT_QUEUED",
                f"event_id={alert['event_id']} "
                f"risk={alert['risk_level']} "
                f"frame={frame_index}",
            )
            if evicted is not None:
                ev_eid = str(evicted.get("event_id", ""))
                with self._send_attempts_lock:
                    self._send_attempts.pop(ev_eid, None)
                self._log(
                    "ALERT_DROPPED",
                    f"event_id={evicted['event_id']} "
                    f"risk={evicted['risk_level']} "
                    f"reason=evicted_for_high",
                )
            self._signal_sender()
        else:
            self._log(
                "ALERT_DROPPED",
                f"event_id={alert['event_id']} "
                f"risk={alert['risk_level']} "
                f"reason=queue_full",
            )

    def send_test_alert(self, risk_level: str = "HIGH") -> None:
        """Send a synthetic alert — useful for exercising the Android side."""
        level = str(risk_level or "").strip().upper()
        if level == "HIGH":
            message = "Warning. Collision risk ahead."
        elif level == "MEDIUM":
            message = "Caution. Potential collision ahead."
        else:
            message = f"Test alert. Level {level or risk_level}."
        self.enqueue_alert(
            event_id=self._generate_event_id(),
            risk_level=level,
            message=message,
            frame_index=0,
            video_timestamp=0.0,
        )

    def is_client_ready(self) -> bool:
        """True iff a client is connected and has sent READY."""
        with self._client_lock:
            return self._client_ready and self._client is not None

    # ------------------------------------------------------------------ #
    # Internal: thread + event loop
    # ------------------------------------------------------------------ #
    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            with self._lifecycle_lock:
                self._loop = loop
            loop.run_until_complete(self._serve())
        except Exception as exc:
            self._log(
                "SERVER_LOOP_ERROR",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._lifecycle_lock:
                self._loop = None
            try:
                loop.close()
            except Exception:
                pass

    async def _serve(self) -> None:
        self._alert_wakeup = asyncio.Event()
        self._stop_async = asyncio.Event()
        # Bind
        try:
            self._ws_server = await websockets.serve(
                self._handler,
                self._host,
                self._port,
                ping_interval=self._ping_interval,
                ping_timeout=self._ping_timeout,
            )
        except Exception as exc:
            self._bind_ok = False
            self._log(
                "SERVER_BIND_ERROR",
                f"{type(exc).__name__}: {exc}",
            )
            self._bind_event.set()
            return
        # Determine actual port (needed for port=0 in tests)
        try:
            self._bound_port = self._ws_server.sockets[0].getsockname()[1]
        except Exception:
            self._bound_port = self._port
        self._bind_ok = True
        self._bind_event.set()

        # Run until stop
        sender_task = asyncio.create_task(self._sender_loop())
        stop_task = asyncio.create_task(self._stop_async.wait())
        try:
            _done, pending = await asyncio.wait(
                {sender_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        finally:
            if self._ws_server is not None:
                try:
                    self._ws_server.close()
                except Exception:
                    pass
                try:
                    await self._ws_server.wait_closed()
                except Exception:
                    pass
                self._ws_server = None

    async def _sender_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    await asyncio.wait_for(
                        self._alert_wakeup.wait(), timeout=0.5,
                    )
                except asyncio.TimeoutError:
                    pass
                if self._stop_event.is_set():
                    return
                self._alert_wakeup.clear()
                # Drain while client is connected AND ready.
                while True:
                    if self._stop_event.is_set():
                        return
                    with self._client_lock:
                        client = self._client
                        ready = self._client_ready
                    if client is None or not ready:
                        break
                    alert = self._queue.get_nowait()
                    if alert is None:
                        break
                    try:
                        await self._send_alert(client, alert)
                    except ConnectionClosed as exc:
                        # Connection is gone — the handler will clear the
                        # client on its own. Requeue and stop draining.
                        self._log(
                            "ALERT_SEND_ERROR",
                            f"event_id={alert['event_id']} "
                            f"reason=connection_closed "
                            f"{type(exc).__name__}: {exc}",
                        )
                        self._requeue_or_drop(alert)
                        break
                    except Exception as exc:
                        # Non-connection error. Keep the client connected
                        # but requeue the alert; the attempt counter
                        # prevents infinite retry.
                        self._log(
                            "ALERT_SEND_ERROR",
                            f"event_id={alert['event_id']} "
                            f"{type(exc).__name__}: {exc}",
                        )
                        self._requeue_or_drop(alert)
                        break
        except asyncio.CancelledError:
            return

    async def _send_alert(self, client, alert: Dict[str, Any]) -> None:
        payload = json.dumps(alert, separators=(",", ":"))
        await client.send(payload)
        # Successful send on the PC side. NOT confirmation that Android
        # has received or spoken the message — see the ack handling.
        eid = str(alert.get("event_id", ""))
        with self._send_attempts_lock:
            self._send_attempts.pop(eid, None)
        self._log(
            "ALERT_SENT",
            f"event_id={alert['event_id']} "
            f"risk={alert['risk_level']}",
        )

    def _requeue_or_drop(self, alert: Dict[str, Any]) -> None:
        """Called after a failed send attempt.

        ``_send_attempts[eid]`` tracks the TOTAL number of failed attempts
        so far (starting from 1 on the first failure). When the count
        reaches ``max_send_attempts`` the alert is dropped — meaning
        ``max_send_attempts`` total sends have been attempted
        (initial + retries). With ``max_send_attempts=2`` the second
        failed attempt drops the alert.
        """
        eid = str(alert.get("event_id", ""))
        # --- Locked section: read-modify-write attempt counter ---
        with self._send_attempts_lock:
            attempts = self._send_attempts.get(eid, 0) + 1
            if attempts >= self._max_send_attempts:
                self._send_attempts.pop(eid, None)
                drop_due_to_max = True
            else:
                self._send_attempts[eid] = attempts
                drop_due_to_max = False

        # --- Unlocked section: log + queue ops (no lock held) ---
        if drop_due_to_max:
            self._log(
                "ALERT_DROPPED",
                f"event_id={eid} reason=max_send_attempts "
                f"attempts={attempts}",
            )
            return

        accepted, evicted = self._queue.put(alert)
        if accepted:
            self._log(
                "ALERT_REQUEUED",
                f"event_id={eid} attempts={attempts}",
            )
            if evicted is not None:
                ev_eid = str(evicted.get("event_id", ""))
                with self._send_attempts_lock:
                    self._send_attempts.pop(ev_eid, None)
                self._log(
                    "ALERT_DROPPED",
                    f"event_id={evicted['event_id']} "
                    f"risk={evicted['risk_level']} "
                    f"reason=evicted_on_requeue",
                )
        else:
            with self._send_attempts_lock:
                self._send_attempts.pop(eid, None)
            self._log(
                "ALERT_DROPPED",
                f"event_id={eid} reason=requeue_full",
            )

    async def _handler(
        self, websocket, path: Optional[str] = None
    ) -> None:
        # websockets 12: handler(websocket, path)
        remote = getattr(websocket, "remote_address", None)

        # --- Strict single-client enforcement ---
        with self._client_lock:
            if self._client is not None:
                reject = True
            else:
                self._client = websocket
                self._client_ready = False
                reject = False

        if reject:
            self._log(
                "CLIENT_REJECTED",
                f"remote={remote} reason=already_connected",
            )
            try:
                await websocket.close(code=1008, reason="already_connected")
            except Exception:
                pass
            return

        self._log("CLIENT_CONNECTED", f"remote={remote}")
        try:
            async for raw in websocket:
                self._handle_android_message(websocket, raw)
        except ConnectionClosed:
            pass
        except Exception as exc:
            self._log(
                "CLIENT_HANDLER_ERROR",
                f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._log("CLIENT_DISCONNECTED", f"remote={remote}")
            with self._client_lock:
                if self._client is websocket:
                    self._client = None
                    self._client_ready = False

    def _handle_android_message(self, websocket, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except Exception:
            self._log(
                "ANDROID_MSG_INVALID",
                f"raw={str(raw)[:120]!r}",
            )
            return
        if not isinstance(msg, dict):
            self._log(
                "ANDROID_MSG_INVALID",
                f"not_dict={type(msg).__name__}",
            )
            return
        msg_type = str(msg.get("type", ""))
        event_id = msg.get("event_id", "")

        if msg_type == "READY":
            # Only the currently-active client can set readiness.
            with self._client_lock:
                if self._client is websocket:
                    self._client_ready = True
                    accepted = True
                else:
                    accepted = False
            if accepted:
                self._log(
                    "ANDROID_ACK", f"type=READY event_id={event_id}",
                )
                self._signal_sender()
            else:
                self._log(
                    "ANDROID_ACK_IGNORED",
                    f"type=READY from_non_active_client",
                )
        elif msg_type in _ANDROID_ACK_TYPES:
            self._log(
                "ANDROID_ACK",
                f"type={msg_type} event_id={event_id}",
            )
        else:
            self._log("ANDROID_MSG_UNKNOWN", f"type={msg_type}")

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _signal_sender(self) -> None:
        with self._lifecycle_lock:
            loop = self._loop
        wakeup = self._alert_wakeup
        if loop is not None and wakeup is not None:
            try:
                loop.call_soon_threadsafe(wakeup.set)
            except RuntimeError:
                pass  # loop already closed

    def _generate_event_id(self) -> str:
        with self._event_id_lock:
            self._event_counter += 1
            return f"BA-{self._event_counter:06d}"


# ---- Standalone test mode -------------------------------------------------

def _run_standalone(args: argparse.Namespace) -> None:
    server = AndroidAlertServer(host=args.host, port=args.port)
    if not server.start():
        print("Server failed to bind. Exiting.")
        return
    print(f"Server listening on {args.host}:{server._bound_port}")
    if args.test_alerts:
        print(
            f"Sending test alerts every {args.interval}s "
            "(alternating HIGH/MEDIUM). Alerts queue until an Android "
            "client connects and sends READY. Ctrl+C to stop."
        )
        i = 0
        try:
            while True:
                time.sleep(args.interval)
                level = "HIGH" if i % 2 == 0 else "MEDIUM"
                server.send_test_alert(level)
                i += 1
        except KeyboardInterrupt:
            print("\nShutting down...")
    else:
        print("Waiting for Android client. Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nShutting down...")
    server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Android alert WebSocket server for BlindAssist.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--test-alerts",
        action="store_true",
        help="Send a test alert every --interval seconds.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=3.0,
        help="Seconds between test alerts (only with --test-alerts).",
    )
    args = parser.parse_args()
    _run_standalone(args)