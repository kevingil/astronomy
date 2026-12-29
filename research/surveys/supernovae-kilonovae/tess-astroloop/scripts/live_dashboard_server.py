#!/usr/bin/env python3
"""Real-time HTTP + RFC 6455 WebSocket Dashboard Server for AstroCubeST.

Zero external dependencies (pure Python stdlib asyncio), zero PyTorch/MPS import
(<25 MB RSS), and zero client-side polling timers:
  - GET / or /training   -> AstroCubeST Training & Benchmark Dashboard (live WS)
  - GET /discovery       -> Autonomous Discovery & Accuracy Dashboard (live WS)
  - GET /api/training    -> JSON training telemetry snapshot
  - GET /api/discovery   -> JSON discovery telemetry snapshot
  - GET /health          -> JSON server health + active WebSocket client counts
  - GET /ws?channel=...  -> RFC 6455 WebSocket push stream (training | discovery | all)

Watches training logs, step_stream.jsonl, live_progress.json, train_log.jsonl,
experiment_contract.json, discovery_hub.db, ffi_coordinator.db, and vm_stat,
pushing incremental updates in-place immediately when files change.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import datetime as dt
import hashlib
import json
import os
import struct
import sys
import urllib.parse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import render_scanning_dashboard as scan_dash
import render_training_dashboard as train_dash

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
ARTIFACT_DIR = train_dash.ARTIFACT_DIR


def _encode_ws_frame(payload: bytes, opcode: int = 0x1) -> bytes:
    """Encode an unmasked server->client RFC 6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


async def _read_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes] | None:
    """Read one RFC 6455 client->server frame. Returns (opcode, payload) or None on EOF."""
    try:
        head = await reader.readexactly(2)
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        return None
    b1, b2 = head[0], head[1]
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    try:
        if length == 126:
            length = struct.unpack("!H", await reader.readexactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", await reader.readexactly(8))[0]
        if length > 4 * 1024 * 1024:
            return None
        mask_key = await reader.readexactly(4) if masked else b""
        data = await reader.readexactly(length) if length else b""
    except (asyncio.IncompleteReadError, ConnectionError, OSError):
        return None
    if masked and data:
        data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
    return opcode, data


class WSClient:
    def __init__(self, writer: asyncio.StreamWriter, channel: str) -> None:
        self.writer = writer
        self.channel = channel
        self.closed = False
        self._lock = asyncio.Lock()

    async def send_json(self, obj: dict[str, Any]) -> bool:
        if self.closed:
            return False
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return await self.send_frame(raw, opcode=0x1)

    async def send_frame(self, payload: bytes, opcode: int = 0x1) -> bool:
        if self.closed:
            return False
        async with self._lock:
            if self.closed:
                return False
            try:
                self.writer.write(_encode_ws_frame(payload, opcode=opcode))
                await asyncio.wait_for(self.writer.drain(), timeout=5.0)
                return True
            except Exception:
                self.closed = True
                return False

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            try:
                self.writer.close()
            except Exception:
                pass


def _stat_sig(paths: list[Path]) -> tuple[tuple[str, int, int], ...]:
    sig: list[tuple[str, int, int]] = []
    for p in paths:
        try:
            st = p.stat()
            sig.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((str(p), 0, 0))
    return tuple(sig)


class LiveDashboardServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8787) -> None:
        self.host = host
        self.port = port
        self.clients: set[WSClient] = set()
        self._last_train_sig: tuple[Any, ...] = ()
        self._last_disc_sig: tuple[Any, ...] = ()
        self._last_hw_sig: tuple[Any, ...] = ()
        self._cached_train: dict[str, Any] = {}
        self._cached_disc: dict[str, Any] = {}
        self._start_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        self._broadcast_count = 0
        self._cached_train_log: Path | None = None
        self._last_log_scan_ts: float = 0.0

    def _resolve_active_train_log(self) -> Path | None:
        now = asyncio.get_running_loop().time()
        if self._cached_train_log is not None and (now - self._last_log_scan_ts) < 30.0:
            return self._cached_train_log
        self._last_log_scan_ts = now
        contract = train_dash._load_json(ROOT / "runs" / "astro_cube_st_v09" / "experiment_contract.json")
        c_hash = str(contract.get("manifest_hash", ""))
        logs_dir = ARTIFACT_DIR / ".system_generated" / "tasks"
        if logs_dir.exists():
            try:
                for p in sorted(logs_dir.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
                    head = p.read_text(errors="ignore")[:800]
                    if c_hash and f"hash={c_hash}" not in head:
                        continue
                    if "[AstroCubeST v0.9.0]" in head and ("79,616" in head or "120,064" in head):
                        self._cached_train_log = p
                        return p
            except OSError:
                pass
        return self._cached_train_log

    def _training_watch_paths(self) -> list[Path]:
        v09_dir = ROOT / "runs" / "astro_cube_st_v09"
        v10a_dir = ROOT / "runs" / "astro_cube_st_v10_stage_a"
        v10b_dir = ROOT / "runs" / "astro_cube_st_v10_stage_b"
        v11a_dir = ROOT / "runs" / "astro_cube_st_v11_stage_a"
        paths = [
            v11a_dir / "step_stream.jsonl",
            v11a_dir / "live_progress.json",
            ROOT / "runs" / "v011_stage_a_gates.json",
            ROOT / "runs" / "v011_nano_eval.json",
            v10b_dir / "step_stream.jsonl",
            v10b_dir / "live_progress.json",
            v10b_dir / "train_log.jsonl",
            v10b_dir / "experiment_contract.json",
            v10b_dir / "stage_b_final_report.json",
            ROOT / "runs" / "v0104_snkn_progress.json",
            ROOT / "runs" / "v0104_snkn_step_stream.jsonl",
            ROOT / "runs" / "v0104_snkn_lockbox_eval.json",
            ROOT / "runs" / "v0103_snkn_progress.json",
            ROOT / "runs" / "v0103_snkn_lockbox_eval.json",
            ROOT / "runs" / "v0101_snkn_lockbox_eval.json",
            ROOT / "runs" / "v0102_causal_grpo_eval.json",
            ROOT / "runs" / "v073_v0102_hybrid_ensemble_eval.json",
            v10a_dir / "step_stream.jsonl",
            v10a_dir / "live_progress.json",
            v10a_dir / "stage_a_gate_report.json",
            v09_dir / "step_stream.jsonl",
            v09_dir / "live_progress.json",
            v09_dir / "train_log.jsonl",
            v09_dir / "experiment_contract.json",
        ]
        tr_log = self._resolve_active_train_log()
        if tr_log is not None:
            paths.append(tr_log)
        return paths

    def _discovery_watch_paths(self) -> list[Path]:
        r = ROOT / "runs"
        return [
            r / "discovery_hub.db",
            r / "discovery_hub.db-wal",
            r / "discovery_hub.db-shm",
            r / "ffi_coordinator.db",
            r / "ffi_coordinator.db-wal",
            r / "ffi_coordinator.db-shm",
            r / "ffi_completeness_log.jsonl",
        ]

    async def broadcast(self, channel: str, msg: dict[str, Any]) -> None:
        targets = [c for c in list(self.clients) if not c.closed and c.channel in (channel, "all")]
        if not targets:
            return
        self._broadcast_count += 1
        results = await asyncio.gather(*(c.send_json(msg) for c in targets), return_exceptions=True)
        for c, ok in zip(targets, results):
            if ok is not True:
                c.close()
                self.clients.discard(c)

    async def watcher_loop(self) -> None:
        """Watch files cleanly (<1% CPU) and push WebSocket frames immediately on change."""
        loop_i = 0
        while True:
            try:
                # 1. Training telemetry watcher (every 0.4s — instant step push, zero idle CPU)
                t_sig = _stat_sig(self._training_watch_paths())
                if t_sig != self._last_train_sig:
                    self._last_train_sig = t_sig
                    payload = await asyncio.to_thread(train_dash.gather_payload)
                    self._cached_train = payload
                    await self.broadcast(
                        "training",
                        {"type": "training_update", "data": payload},
                    )

                # 2. Discovery DB & completeness watcher (debounced to 2.0s so WAL writes don't spam SQLite)
                if loop_i % 5 == 0 and any(c.channel in ("discovery", "all") for c in self.clients):
                    d_sig = _stat_sig(self._discovery_watch_paths())
                    if d_sig != self._last_disc_sig:
                        self._last_disc_sig = d_sig
                        payload = await asyncio.to_thread(scan_dash.gather_payload)
                        self._cached_disc = payload
                        await self.broadcast(
                            "discovery",
                            {"type": "discovery_update", "data": payload},
                        )

                # 3. Live M5 Max RAM/wired telemetry every 4s (lightweight delta frame)
                if loop_i % 10 == 0 and any(c.channel in ("training", "all") for c in self.clients):
                    hw = await asyncio.to_thread(
                        train_dash.gather_live_hw,
                        self._cached_train.get("v09_prog", {}),
                    )
                    hw_sig = (hw.get("avail_gb"), hw.get("wired_gb"), hw.get("mps_drv_gb"))
                    if hw_sig != self._last_hw_sig:
                        self._last_hw_sig = hw_sig
                        if self._cached_train:
                            self._cached_train["hw"] = hw
                        await self.broadcast(
                            "training",
                            {
                                "type": "hw_update",
                                "hw": hw,
                                "ts": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S PT"),
                            },
                        )

                # 4. Keepalive ping every 24s
                if loop_i % 60 == 0 and self.clients:
                    for c in list(self.clients):
                        ok = await c.send_frame(b"ping", opcode=0x9)
                        if not ok:
                            c.close()
                            self.clients.discard(c)
            except Exception as exc:
                print(f"[dashboard-server] watcher error: {exc}", flush=True)
            loop_i += 1
            await asyncio.sleep(0.4)

    def _http_response(
        self,
        status: str,
        body: bytes,
        content_type: str = "text/html; charset=utf-8",
        extra_headers: dict[str, str] | None = None,
    ) -> bytes:
        hdrs = [
            f"HTTP/1.1 {status}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(body)}",
            "Cache-Control: no-store, no-cache, must-revalidate",
            "Access-Control-Allow-Origin: *",
            "Connection: close",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                hdrs.append(f"{k}: {v}")
        return ("\r\n".join(hdrs) + "\r\n\r\n").encode("utf-8") + body

    async def _handle_ws(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
        channel: str,
    ) -> None:
        ws_key = headers.get("sec-websocket-key", "").strip()
        if not ws_key:
            writer.write(self._http_response("400 Bad Request", b"Missing Sec-WebSocket-Key", "text/plain"))
            await writer.drain()
            writer.close()
            return

        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("utf-8")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("utf-8")
        writer.write(handshake)
        await writer.drain()

        client = WSClient(writer, channel=channel)
        self.clients.add(client)

        try:
            # Send immediate initial snapshot on connect
            if channel in ("training", "all"):
                if not self._cached_train:
                    self._cached_train = await asyncio.to_thread(train_dash.gather_payload)
                await client.send_json({"type": "training_update", "initial": True, "data": self._cached_train})
            if channel in ("discovery", "all"):
                if not self._cached_disc:
                    self._cached_disc = await asyncio.to_thread(scan_dash.gather_payload)
                await client.send_json({"type": "discovery_update", "initial": True, "data": self._cached_disc})

            while not client.closed:
                frame = await _read_ws_frame(reader)
                if frame is None:
                    break
                opcode, data = frame
                if opcode == 0x8:  # Close
                    await client.send_frame(b"", opcode=0x8)
                    break
                elif opcode == 0x9:  # Ping -> Pong
                    await client.send_frame(data, opcode=0xA)
                elif opcode == 0x1:  # Text command (optional manual sync request)
                    try:
                        req = json.loads(data.decode("utf-8"))
                        if req.get("cmd") == "sync":
                            if channel in ("training", "all"):
                                p = await asyncio.to_thread(train_dash.gather_payload)
                                self._cached_train = p
                                await client.send_json({"type": "training_update", "data": p})
                            if channel in ("discovery", "all"):
                                p = await asyncio.to_thread(scan_dash.gather_payload)
                                self._cached_disc = p
                                await client.send_json({"type": "discovery_update", "data": p})
                    except Exception:
                        pass
        finally:
            client.close()
            self.clients.discard(client)

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return

        lines = raw_head.decode("utf-8", errors="ignore").split("\r\n")
        if not lines or not lines[0]:
            writer.close()
            return

        parts = lines[0].split(" ")
        if len(parts) < 2:
            writer.close()
            return
        method, target = parts[0].upper(), parts[1]
        parsed = urllib.parse.urlsplit(target)
        path = parsed.path or "/"
        qs = urllib.parse.parse_qs(parsed.query)

        headers: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        # WebSocket upgrade route
        if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
            ch = (qs.get("channel", ["training"])[0] or "training").lower()
            if ch not in ("training", "discovery", "all"):
                ch = "training"
            await self._handle_ws(reader, writer, headers, channel=ch)
            return

        if method != "GET":
            writer.write(self._http_response("405 Method Not Allowed", b"GET only", "text/plain"))
            await writer.drain()
            writer.close()
            return

        try:
            if path in ("/", "/training"):
                payload = await asyncio.to_thread(train_dash.gather_payload)
                self._cached_train = payload
                html = train_dash.render_html(payload, server_port=self.port)
                writer.write(self._http_response("200 OK", html.encode("utf-8")))
            elif path == "/discovery":
                payload = await asyncio.to_thread(scan_dash.gather_payload)
                self._cached_disc = payload
                html = scan_dash.render_html(payload, server_port=self.port)
                writer.write(self._http_response("200 OK", html.encode("utf-8")))
            elif path == "/api/training":
                payload = await asyncio.to_thread(train_dash.gather_payload)
                self._cached_train = payload
                writer.write(self._http_response("200 OK", json.dumps(payload).encode("utf-8"), "application/json"))
            elif path == "/api/discovery":
                payload = await asyncio.to_thread(scan_dash.gather_payload)
                self._cached_disc = payload
                writer.write(self._http_response("200 OK", json.dumps(payload).encode("utf-8"), "application/json"))
            elif path == "/health":
                health = {
                    "ok": True,
                    "started_utc": self._start_utc,
                    "ws_clients": len(self.clients),
                    "ws_training": sum(1 for c in self.clients if c.channel in ("training", "all")),
                    "ws_discovery": sum(1 for c in self.clients if c.channel in ("discovery", "all")),
                    "broadcasts": self._broadcast_count,
                    "pid": os.getpid(),
                    "step": self._cached_train.get("v09_prog", {}).get("step"),
                }
                writer.write(self._http_response("200 OK", json.dumps(health).encode("utf-8"), "application/json"))
            else:
                writer.write(self._http_response("404 Not Found", b"Not found", "text/plain"))
            await writer.drain()
        except Exception as exc:
            try:
                writer.write(self._http_response("500 Internal Server Error", str(exc).encode("utf-8"), "text/plain"))
                await writer.drain()
            except Exception:
                pass
        finally:
            writer.close()

    async def serve(self) -> None:
        # Warm caches once at boot
        self._cached_train = await asyncio.to_thread(train_dash.gather_payload)
        self._cached_disc = await asyncio.to_thread(scan_dash.gather_payload)
        self._last_train_sig = _stat_sig(self._training_watch_paths())
        self._last_disc_sig = _stat_sig(self._discovery_watch_paths())

        server = await asyncio.start_server(self.handle_client, self.host, self.port)
        watcher = asyncio.create_task(self.watcher_loop())
        print(
            f"=== AstroCubeST Live WebSocket Dashboard Server ===\n"
            f"  Training Dashboard : http://{self.host}:{self.port}/\n"
            f"  Discovery Dashboard: http://{self.host}:{self.port}/discovery\n"
            f"  WebSocket Endpoint : ws://{self.host}:{self.port}/ws?channel=training|discovery\n"
            f"  Health Check       : http://{self.host}:{self.port}/health\n",
            flush=True,
        )
        try:
            async with server:
                await server.serve_forever()
        finally:
            watcher.cancel()


def main() -> None:
    ap = argparse.ArgumentParser(description="AstroCubeST Real-Time WebSocket Dashboard Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    args = ap.parse_args()
    srv = LiveDashboardServer(host=args.host, port=args.port)
    asyncio.run(srv.serve())


if __name__ == "__main__":
    main()
