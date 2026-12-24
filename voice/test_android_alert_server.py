"""Tests for android_alert_server. Uses a real WebSocket client on
localhost with an ephemeral port. No Android device required."""

import asyncio
import json
import os
import socket
import sys

# --- Import path fix ------------------------------------------------------
# File lives at backend/voice/test_android_alert_server.py.
# backend/ must be on sys.path so `voice.android_alert_server` resolves.
_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.abspath(os.path.join(_HERE, ".."))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import websockets  # noqa: E402

from voice.android_alert_server import (  # noqa: E402
    AndroidAlertServer,
    _AlertQueue,
)


# ---- Helpers --------------------------------------------------------------

def _make_server(**kwargs):
    """Create + start a server on an ephemeral port. Returns (server, port)."""
    kwargs.setdefault("log_callback", lambda tag, msg: None)
    server = AndroidAlertServer(host="127.0.0.1", port=0, **kwargs)
    ok = server.start()
    assert ok, "server failed to bind"
    assert server._bound_port is not None
    return server, server._bound_port


async def _send_ready(ws):
    await ws.send(json.dumps({"type": "READY"}))
    await asyncio.sleep(0.1)


def _occupy_port() -> socket.socket:
    """Bind a socket to an ephemeral port to simulate a busy port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock


# ---- Existing tests -------------------------------------------------------

async def test_connect_and_ready():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            assert not server.is_client_ready()
            await _send_ready(ws)
            assert server.is_client_ready()
    finally:
        server.stop()


async def test_send_high_alert():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _send_ready(ws)
            server.enqueue_alert(
                event_id="BA-000001",
                risk_level="HIGH",
                message="Warning. Collision risk ahead.",
                frame_index=42,
                video_timestamp=1.4,
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
            msg = json.loads(raw)
            assert msg["type"] == "ALERT", msg
            assert msg["event_id"] == "BA-000001", msg
            assert msg["risk_level"] == "HIGH", msg
            assert msg["message"] == "Warning. Collision risk ahead.", msg
            assert msg["frame_index"] == 42, msg
            assert msg["video_timestamp"] == 1.4, msg
            assert "pc_timestamp_utc" in msg, msg
            assert msg["pc_timestamp_utc"].endswith("Z"), msg
    finally:
        server.stop()


async def test_no_send_before_ready():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await asyncio.sleep(0.2)
            server.enqueue_alert("BA-000100", "HIGH", "Test", 0, 0.0)
            try:
                await asyncio.wait_for(ws.recv(), timeout=0.5)
                raise AssertionError(
                    "alert was sent before READY — readiness gate broken"
                )
            except asyncio.TimeoutError:
                pass
    finally:
        server.stop()


async def test_disconnect_detection():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _send_ready(ws)
            assert server.is_client_ready()
        await asyncio.sleep(0.5)
        assert not server.is_client_ready(), (
            "server did not detect disconnect"
        )
    finally:
        server.stop()


async def test_reconnection():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
            await _send_ready(ws1)
            assert server.is_client_ready()
        await asyncio.sleep(0.5)

        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws2:
            await asyncio.sleep(0.1)
            assert not server.is_client_ready(), (
                "readiness leaked across reconnect"
            )
            await _send_ready(ws2)
            assert server.is_client_ready()
            server.enqueue_alert("BA-000099", "HIGH", "Test", 0, 0.0)
            raw = await asyncio.wait_for(ws2.recv(), timeout=2.0)
            msg = json.loads(raw)
            assert msg["event_id"] == "BA-000099", msg
    finally:
        server.stop()


async def test_android_ack_handling():
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _send_ready(ws)
            for ack in (
                "RECEIVED",
                "SPEAK_STARTED",
                "SPEAK_COMPLETED",
                "SPEAK_ERROR",
                "HEARTBEAT",
            ):
                await ws.send(json.dumps({
                    "type": ack,
                    "event_id": "BA-000001",
                }))
            await asyncio.sleep(0.2)
            assert server.is_client_ready()
    finally:
        server.stop()


async def test_multiple_alerts_drain_in_order():
    """HIGH must precede MEDIUM when both are queued before delivery.

    Connect WITHOUT sending READY first. Enqueue all alerts while the
    sender is gated by the readiness check (so none are transmitted yet).
    Send READY, then verify delivery order: HIGH first, then MEDIUMs in
    FIFO order.
    """
    server, port = _make_server(max_queue_size=8)
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            # Do NOT send READY — sender cannot transmit yet.
            server.enqueue_alert("BA-000010", "MEDIUM", "m1", 1, 0.1)
            server.enqueue_alert("BA-000011", "MEDIUM", "m2", 2, 0.2)
            server.enqueue_alert("BA-000012", "MEDIUM", "m3", 3, 0.3)
            server.enqueue_alert("BA-000013", "HIGH", "h1", 4, 0.4)

            # Give the sender a moment to wake and check readiness (it
            # should find not-ready and stop without sending).
            await asyncio.sleep(0.2)
            # Sanity: nothing has been delivered yet.
            try:
                await asyncio.wait_for(ws.recv(), timeout=0.3)
                raise AssertionError(
                    "alert sent before READY — cannot test ordering"
                )
            except asyncio.TimeoutError:
                pass

            # Now send READY. Sender wakes and drains.
            await _send_ready(ws)

            received = []
            for _ in range(4):
                raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                received.append(json.loads(raw))
            ids = [m["event_id"] for m in received]
            assert ids[0] == "BA-000013", (
                f"expected HIGH first, got {ids}"
            )
            assert received[0]["risk_level"] == "HIGH", received
            assert ids[1:] == [
                "BA-000010", "BA-000011", "BA-000012",
            ], f"MEDIUMs not FIFO: {ids[1:]}"
    finally:
        server.stop()


# ---- Sync queue tests -----------------------------------------------------

def test_queue_high_evicts_medium():
    q = _AlertQueue(maxsize=2)
    med1 = {"risk_level": "MEDIUM", "event_id": "M1"}
    med2 = {"risk_level": "MEDIUM", "event_id": "M2"}
    high = {"risk_level": "HIGH", "event_id": "H1"}
    assert q.put(med1) == (True, None)
    assert q.put(med2) == (True, None)
    accepted, evicted = q.put(high)
    assert accepted is True
    assert evicted == med1
    med3 = {"risk_level": "MEDIUM", "event_id": "M3"}
    accepted, rejected = q.put(med3)
    assert accepted is False
    assert rejected == med3


def test_queue_high_full_rejects_new_high():
    q = _AlertQueue(maxsize=2)
    h1 = {"risk_level": "HIGH", "event_id": "H1"}
    h2 = {"risk_level": "HIGH", "event_id": "H2"}
    h3 = {"risk_level": "HIGH", "event_id": "H3"}
    assert q.put(h1) == (True, None)
    assert q.put(h2) == (True, None)
    accepted, rejected = q.put(h3)
    assert accepted is False
    assert rejected == h3


def test_queue_priority_ordering():
    q = _AlertQueue(maxsize=10)
    for i in range(3):
        q.put({"risk_level": "MEDIUM", "event_id": f"M{i}"})
    for i in range(3):
        q.put({"risk_level": "HIGH", "event_id": f"H{i}"})
    out = [q.get_nowait() for _ in range(6)]
    assert [a["event_id"] for a in out] == [
        "H0", "H1", "H2", "M0", "M1", "M2",
    ], out


# ---- New tests (this revision) --------------------------------------------

async def test_single_client_rejection():
    """Second client must be rejected while first is connected."""
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
            await _send_ready(ws1)
            assert server.is_client_ready()

            try:
                async with websockets.connect(
                    f"ws://127.0.0.1:{port}"
                ) as ws2:
                    try:
                        await asyncio.wait_for(ws2.recv(), timeout=1.0)
                        raise AssertionError(
                            "server accepted a second client"
                        )
                    except websockets.exceptions.ConnectionClosed as exc:
                        assert exc.code == 1008 or exc.rcvd is not None, (
                            f"unexpected close: {exc}"
                        )
                    except asyncio.TimeoutError:
                        raise AssertionError(
                            "second client not rejected within 1s"
                        )
            except websockets.exceptions.InvalidStatusCode:
                pass

            assert server.is_client_ready()
    finally:
        server.stop()


async def test_existing_client_preserved_on_second_connect():
    """The active client keeps receiving after a rejected connection."""
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
            await _send_ready(ws1)

            try:
                async with websockets.connect(
                    f"ws://127.0.0.1:{port}"
                ) as ws2:
                    await asyncio.sleep(0.2)
            except Exception:
                pass

            server.enqueue_alert(
                "BA-AFTER-REJECT", "HIGH", "still ok", 0, 0.0,
            )
            raw = await asyncio.wait_for(ws1.recv(), timeout=2.0)
            msg = json.loads(raw)
            assert msg["event_id"] == "BA-AFTER-REJECT", msg
    finally:
        server.stop()


async def test_ready_isolation():
    """Readiness is reset on reconnect."""
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
            await _send_ready(ws1)
            assert server.is_client_ready()
        await asyncio.sleep(0.5)
        assert not server.is_client_ready()
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws2:
            await asyncio.sleep(0.1)
            assert not server.is_client_ready()
            await _send_ready(ws2)
            assert server.is_client_ready()
    finally:
        server.stop()


async def test_rejected_client_cannot_set_ready():
    """A rejected second client cannot set the server's readiness state.

    Client 1 connects without sending READY. Client 2 attempts a second
    connection and — if the socket allows it — sends READY. The server's
    readiness must remain False until client 1 sends READY.
    """
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws1:
            # Client 1 connects WITHOUT sending READY.
            await asyncio.sleep(0.1)
            assert not server.is_client_ready(), (
                "server became ready without any READY message"
            )
            # Client 2 attempts connection. Server may reject at the
            # handshake or immediately after — either way, client 2's
            # READY must not affect readiness.
            ws2 = None
            try:
                ws2 = await websockets.connect(
                    f"ws://127.0.0.1:{port}"
                )
                # Attempt to send READY from client 2.
                try:
                    await ws2.send(json.dumps({"type": "READY"}))
                except Exception:
                    pass  # expected if server closes immediately
                await asyncio.sleep(0.2)
            except websockets.exceptions.InvalidStatusCode:
                # Handshake rejected — also fine
                pass
            finally:
                if ws2 is not None:
                    try:
                        await ws2.close()
                    except Exception:
                        pass
            # Server must STILL be not-ready — client 1 hasn't sent READY.
            assert not server.is_client_ready(), (
                "rejected client 2 set server ready"
            )
            # Now client 1 sends READY — server becomes ready.
            await _send_ready(ws1)
            assert server.is_client_ready()
    finally:
        server.stop()


async def test_startup_bind_failure():
    """Binding to an occupied port must return False and reset _started."""
    sock = _occupy_port()
    try:
        port = sock.getsockname()[1]
        server = AndroidAlertServer(
            host="127.0.0.1", port=port,
            log_callback=lambda tag, msg: None,
        )
        ok = server.start(bind_timeout=3.0)
        assert ok is False, "start() should return False on bind failure"
        assert server._started is False, (
            "_started must be reset after failed start"
        )
    finally:
        sock.close()


async def test_startup_retry():
    """After a bind failure, releasing the port and retrying must succeed."""
    sock = _occupy_port()
    port = sock.getsockname()[1]
    server = AndroidAlertServer(
        host="127.0.0.1", port=port,
        log_callback=lambda tag, msg: None,
    )
    try:
        ok1 = server.start(bind_timeout=3.0)
        assert ok1 is False
        sock.close()
        sock = None
        ok2 = server.start(bind_timeout=3.0)
        assert ok2 is True, "retry after bind failure should succeed"
        server.stop()
    finally:
        if sock is not None:
            sock.close()


async def test_stop_and_restart():
    """Stop then start the same server object; both phases must work."""
    server, port = _make_server()
    try:
        server.stop()
        assert server._started is False
        ok = server.start(bind_timeout=5.0)
        assert ok is True, "restart after stop should succeed"
        new_port = server._bound_port
        assert new_port is not None
        async with websockets.connect(
            f"ws://127.0.0.1:{new_port}"
        ) as ws:
            await _send_ready(ws)
            server.enqueue_alert(
                "BA-RESTART", "HIGH", "after restart", 0, 0.0,
            )
            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
            msg = json.loads(raw)
            assert msg["event_id"] == "BA-RESTART", msg
    finally:
        server.stop()


async def test_invalid_risk_levels_rejected():
    """LOW / UNCERTAIN / invalid risk levels must be rejected."""
    server, port = _make_server()
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _send_ready(ws)
            for bad in (
                "LOW", "UNCERTAIN", "low", "uncertain",
                "", None, "INVALID", "UNKNOWN", "CRITICAL",
            ):
                server.enqueue_alert(
                    "BA-BAD", bad, "should not send", 0, 0.0,
                )
            await asyncio.sleep(0.3)
            try:
                await asyncio.wait_for(ws.recv(), timeout=0.3)
                raise AssertionError("invalid risk level was sent")
            except asyncio.TimeoutError:
                pass
            server.enqueue_alert("BA-OK1", "medium", "ok1", 1, 0.1)
            server.enqueue_alert("BA-OK2", "High", "ok2", 2, 0.2)
            received = []
            for _ in range(2):
                raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                received.append(json.loads(raw))
            assert len(received) == 2
            levels = {m["risk_level"] for m in received}
            assert levels == {"MEDIUM", "HIGH"}, levels
    finally:
        server.stop()


async def test_send_failure_requeue_and_drop():
    """Send failures eventually drop the alert after max_send_attempts
    TOTAL attempts (including the initial attempt).

    With max_send_attempts=2:
        attempt 1 fails → requeue (1 attempt recorded)
        attempt 2 fails → drop (2 attempts = max, no more retries)
    """
    log_lines = []

    class FailingServer(AndroidAlertServer):
        async def _send_alert(self, client, alert):
            raise Exception("simulated send failure")

    server = FailingServer(
        host="127.0.0.1", port=0,
        max_queue_size=8,
        max_send_attempts=2,
        log_callback=lambda tag, msg: log_lines.append(f"{tag} {msg}"),
    )
    assert server.start()
    port = server._bound_port
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await _send_ready(ws)
            server.enqueue_alert("BA-FAIL", "HIGH", "msg", 0, 0.0)
            # Attempt 1 fails → requeue. Attempt 2 fails → drop.
            await asyncio.sleep(3.0)
            dropped = [
                line for line in log_lines
                if "ALERT_DROPPED" in line and "BA-FAIL" in line
            ]
            assert dropped, (
                f"expected ALERT_DROPPED, got {log_lines[-30:]}"
            )
            assert any("max_send_attempts" in line for line in dropped), (
                dropped
            )
            assert len(server._queue) == 0, (
                f"queue not empty: {len(server._queue)}"
            )
            # Verify exactly 1 requeue then 1 drop
            requeued = [
                line for line in log_lines
                if "ALERT_REQUEUED" in line and "BA-FAIL" in line
            ]
            assert len(requeued) == 1, (
                f"expected 1 ALERT_REQUEUED, got {requeued}"
            )
    finally:
        server.stop()


# ---- Runner ---------------------------------------------------------------

async def _async_main():
    await test_connect_and_ready()
    print("PASS: test_connect_and_ready")
    await test_send_high_alert()
    print("PASS: test_send_high_alert")
    await test_no_send_before_ready()
    print("PASS: test_no_send_before_ready")
    await test_disconnect_detection()
    print("PASS: test_disconnect_detection")
    await test_reconnection()
    print("PASS: test_reconnection")
    await test_android_ack_handling()
    print("PASS: test_android_ack_handling")
    await test_multiple_alerts_drain_in_order()
    print("PASS: test_multiple_alerts_drain_in_order")
    await test_single_client_rejection()
    print("PASS: test_single_client_rejection")
    await test_existing_client_preserved_on_second_connect()
    print("PASS: test_existing_client_preserved_on_second_connect")
    await test_ready_isolation()
    print("PASS: test_ready_isolation")
    await test_rejected_client_cannot_set_ready()
    print("PASS: test_rejected_client_cannot_set_ready")
    await test_startup_bind_failure()
    print("PASS: test_startup_bind_failure")
    await test_startup_retry()
    print("PASS: test_startup_retry")
    await test_stop_and_restart()
    print("PASS: test_stop_and_restart")
    await test_invalid_risk_levels_rejected()
    print("PASS: test_invalid_risk_levels_rejected")
    await test_send_failure_requeue_and_drop()
    print("PASS: test_send_failure_requeue_and_drop")


def main():
    asyncio.run(_async_main())
    test_queue_high_evicts_medium()
    print("PASS: test_queue_high_evicts_medium")
    test_queue_high_full_rejects_new_high()
    print("PASS: test_queue_high_full_rejects_new_high")
    test_queue_priority_ordering()
    print("PASS: test_queue_priority_ordering")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()