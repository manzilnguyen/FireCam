"""
FireGuard Mobile Pro — Real-Time FastAPI + Server-Sent Events (SSE) Backend
============================================================================
Streams live annotated fire/smoke frames and CRITICAL alarm incidents to any
mobile phone browser / PWA Web App connected over LAN WiFi or HTTPS tunnel.
"""

import asyncio
import base64
import glob
import json
import os
import queue
import socket
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MOBILE_DIR = ROOT_DIR / "mobile_app"
SAMPLES_DIR = ROOT_DIR / "samples"
BENCH_IMG_DIR = ROOT_DIR / "outputs" / "benchmark_test_suite" / "test" / "images"


def get_lan_ip():
    """Returns the active LAN/WiFi IPv4 address for mobile phone pairing."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    finally:
        sock.close()
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except Exception:
        pass
    return "127.0.0.1"


def _encode_b64(frame_bgr, max_w=780, quality=76):
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if w > max_w:
        nh = max(1, int(round(h * max_w / w)))
        frame_bgr = cv2.resize(frame_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


class MobileAlertHub:
    """Thread-safe hub distributing real-time camera frames and CRITICAL fire alerts to SSE clients."""

    def __init__(self, incident_cooldown_sec=8.0, frame_interval_sec=0.18, max_incidents=50):
        self._lock = threading.Lock()
        self._subscribers = set()
        self._last_frame_ts = 0.0
        self._last_inc_ts = 0.0
        self._last_threat = "IDLE"
        self.incident_cooldown_sec = float(incident_cooldown_sec)
        self.frame_interval_sec = float(frame_interval_sec)
        self.max_incidents = int(max_incidents)

        self.state = {
            "threat": "IDLE",
            "fire_count": 0,
            "smoke_count": 0,
            "accuracy_pct": None,
            "fps": 0.0,
            "source": "Standby — Waiting for Camera",
            "updated_at": datetime.now().strftime("%H:%M:%S"),
            "latest_frame_b64": None,
        }
        self.incidents = []
        self._inc_seq = 0
        self.server_url = None
        self.server_started = False
        self._tg_notifier = None

    def attach_telegram_notifier(self, notifier):
        self._tg_notifier = notifier

    def subscribe(self):
        q = queue.Queue(maxsize=24)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            self._subscribers.discard(q)

    def subscriber_count(self):
        with self._lock:
            return len(self._subscribers)

    def _broadcast(self, event_name, payload):
        msg = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"
        with self._lock:
            dead = []
            for q in list(self._subscribers):
                try:
                    if q.full():
                        try:
                            q.get_nowait()
                        except queue.Empty:
                            pass
                    q.put_nowait(msg)
                except Exception:
                    dead.append(q)
            for q in dead:
                self._subscribers.discard(q)

    def get_snapshot(self):
        with self._lock:
            snap = {
                **self.state,
                "incidents": list(self.incidents),
                "clients": len(self._subscribers),
                "unacked_count": sum(1 for x in self.incidents if not x.get("acknowledged")),
            }
        if self._tg_notifier is not None:
            snap["telegram_status"] = getattr(self._tg_notifier, "last_status", "Ready")
            snap["telegram_sent_count"] = int(getattr(self._tg_notifier, "sent_count", 0))
        return snap

    def publish_frame_update(
        self,
        frame_bgr,
        fire_count=0,
        smoke_count=0,
        accuracy_pct=None,
        threat="NORMAL",
        fps=0.0,
        source_name="CCTV Feed",
        verified=None,
        force_incident=False,
    ):
        now = time.time()
        norm_threat = str(threat or "NORMAL").upper()
        f_cnt = int(fire_count or 0)
        s_cnt = int(smoke_count or 0)
        has_hazard = (f_cnt + s_cnt) > 0
        acc_val = round(float(accuracy_pct), 1) if (accuracy_pct is not None and has_hazard) else None

        with self._lock:
            threat_changed = norm_threat != self._last_threat
            should_push_frame = force_incident or threat_changed or (now - self._last_frame_ts) >= self.frame_interval_sec
            should_create_inc = (
                force_incident
                or (
                    norm_threat == "CRITICAL"
                    and has_hazard
                    and (threat_changed or (now - self._last_inc_ts) >= self.incident_cooldown_sec)
                )
            )

        if not should_push_frame and not should_create_inc:
            return None

        b64_live = _encode_b64(frame_bgr, max_w=760, quality=74) if frame_bgr is not None else None
        ts_full = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_short = ts_full.split(" ")[1]

        new_incident = None
        with self._lock:
            self._last_frame_ts = now
            self._last_threat = norm_threat
            self.state.update({
                "threat": norm_threat,
                "fire_count": f_cnt,
                "smoke_count": s_cnt,
                "accuracy_pct": acc_val,
                "fps": round(float(fps or 0.0), 1),
                "source": str(source_name),
                "updated_at": ts_short,
            })
            if b64_live is not None:
                self.state["latest_frame_b64"] = b64_live

            if should_create_inc:
                self._last_inc_ts = now
                self._inc_seq += 1
                tags = ", ".join(
                    v.get("instance_tag", v.get("label", "Hazard")) for v in (verified or [])[:6]
                ) or (f"{f_cnt} Fire" if f_cnt else "Smoke Plume")
                new_incident = {
                    "id": self._inc_seq,
                    "time": ts_short,
                    "timestamp": ts_full,
                    "source": str(source_name),
                    "fire_count": f_cnt,
                    "smoke_count": s_cnt,
                    "accuracy_pct": acc_val or 91.5,
                    "targets": tags,
                    "kind": "Fire" if f_cnt > 0 else "Smoke",
                    "image_b64": b64_live,
                    "acknowledged": False,
                }
                self.incidents.insert(0, new_incident)
                del self.incidents[self.max_incidents :]

            state_payload = {
                **self.state,
                "clients": len(self._subscribers),
                "unacked_count": sum(1 for x in self.incidents if not x.get("acknowledged")),
            }
        if self._tg_notifier is not None:
            state_payload["telegram_status"] = getattr(self._tg_notifier, "last_status", "Ready")
            state_payload["telegram_sent_count"] = int(getattr(self._tg_notifier, "sent_count", 0))

        self._broadcast("state", state_payload)
        if new_incident is not None:
            self._broadcast("incident", new_incident)
        return new_incident

    def push_test_alert(self):
        """Generates a real annotated fire photo alert and pushes immediately to all mobile apps."""
        sample_candidates = [
            SAMPLES_DIR / "quet_02_nha_xuong_chay_ket_cau_lua_khoi.jpg",
            ROOT_DIR / "docs" / "figures" / "fig3_16_cam01_warehouse_gt.jpg",
            ROOT_DIR / "docs" / "figures" / "fig3_21_scene02_factory_structural_blaze.jpg",
            BENCH_IMG_DIR / "cam01_warehouse_3fires_smoke.jpg",
        ]

        frame = None
        for sp in sample_candidates:
            if sp.exists():
                im = cv2.imread(str(sp))
                if im is not None:
                    frame = im
                    break

        if frame is None:
            frame = np.zeros((420, 740, 3), dtype=np.uint8)
            frame[:] = (22, 27, 45)
            cv2.rectangle(frame, (170, 95), (560, 345), (0, 65, 255), 3)
            cv2.putText(frame, "FIREGUARD MOBILE TEST ALARM", (105, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, "FIRE #1: 94.6% [TEST]", (185, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 140, 255), 2)

        return self.publish_frame_update(
            frame_bgr=frame,
            fire_count=2,
            smoke_count=1,
            accuracy_pct=94.6,
            threat="CRITICAL",
            fps=30.0,
            source_name="CAM-01 TEST DRILL",
            verified=[{"instance_tag": "FIRE #1"}, {"instance_tag": "FIRE #2"}, {"instance_tag": "SMOKE #1"}],
            force_incident=True,
        )

    def acknowledge_incident(self, inc_id):
        found = None
        with self._lock:
            for item in self.incidents:
                if item["id"] == int(inc_id):
                    item["acknowledged"] = True
                    found = dict(item)
                    break
            still_unacked = sum(1 for x in self.incidents if not x.get("acknowledged"))
            if still_unacked == 0 and self.state["threat"] == "CRITICAL":
                self.state["threat"] = "NORMAL"
                self._last_threat = "NORMAL"
        if found is None:
            return None
        self._broadcast("ack", {"id": int(inc_id), "unacked_count": still_unacked})
        return found

    def acknowledge_all(self):
        with self._lock:
            for item in self.incidents:
                item["acknowledged"] = True
            if self.state["threat"] == "CRITICAL":
                self.state["threat"] = "NORMAL"
                self._last_threat = "NORMAL"
        self._broadcast("ack", {"all": True, "unacked_count": 0})
        return True

    def clear_incidents(self):
        with self._lock:
            self.incidents.clear()
            self.state["threat"] = "IDLE"
            self.state["fire_count"] = 0
            self.state["smoke_count"] = 0
            self.state["accuracy_pct"] = None
            self.state["fps"] = 0.0
            self.state["source"] = "Standby — Waiting for Camera"
            self.state["latest_frame_b64"] = None
            self._last_threat = "IDLE"
        self._broadcast("clear", {"unacked_count": 0})


mobile_hub = MobileAlertHub()

app = FastAPI(title="FireGuard Mobile Companion Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def attach_mobile_routes(target_app, prefix=""):
    """Registers Mobile Web App (PWA) & SSE endpoints onto any FastAPI app (standalone or Gradio)."""
    px = prefix.rstrip("/")
    before_count = len(target_app.router.routes)

    def _serve_index():
        idx = MOBILE_DIR / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="mobile_app/index.html missing")
        raw = idx.read_text(encoding="utf-8")
        if px:
            raw = (
                raw.replace('href="./manifest.json"', f'href="{px}/manifest.json"')
                .replace('href="/manifest.json"', f'href="{px}/manifest.json"')
                .replace('href="./icon.svg"', f'href="{px}/icon.svg"')
                .replace('href="/icon.svg"', f'href="{px}/icon.svg"')
            )
        return HTMLResponse(raw)

    target_app.add_api_route(px or "/", _serve_index, methods=["GET"])
    if px:
        target_app.add_api_route(f"{px}/", _serve_index, methods=["GET"])

    @target_app.get(f"{px}/manifest.json")
    def _manifest():
        raw = json.loads((MOBILE_DIR / "manifest.json").read_text(encoding="utf-8"))
        raw["start_url"] = f"{px}/" if px else "/"
        raw["icons"] = [{"src": f"{px}/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}]
        return JSONResponse(raw, media_type="application/manifest+json")

    @target_app.get(f"{px}/sw.js")
    def _sw():
        from fastapi.responses import Response
        js = (MOBILE_DIR / "sw.js").read_text(encoding="utf-8")
        if px:
            js = js.replace("openWindow('/')", f"openWindow('{px}/')")
        return Response(js, media_type="application/javascript")

    @target_app.get(f"{px}/icon.svg")
    def _icon():
        return FileResponse(str(MOBILE_DIR / "icon.svg"), media_type="image/svg+xml")

    @target_app.get(f"{px}/api/state")
    def _state():
        return JSONResponse(mobile_hub.get_snapshot())

    @target_app.post(f"{px}/api/test")
    def _test_alert():
        inc = mobile_hub.push_test_alert()
        return JSONResponse({"ok": True, "incident": inc})

    @target_app.post(f"{px}/api/ack/{{inc_id}}")
    def _ack(inc_id: int):
        res = mobile_hub.acknowledge_incident(inc_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        return JSONResponse({"ok": True, "incident": res})

    @target_app.post(f"{px}/api/ack_all")
    def _ack_all():
        mobile_hub.acknowledge_all()
        return JSONResponse({"ok": True, "unacked_count": 0})

    @target_app.post(f"{px}/api/test_telegram")
    def _test_tg():
        inc = mobile_hub.push_test_alert()
        tg = mobile_hub._tg_notifier
        if tg is None:
            return JSONResponse({"ok": False, "detail": "Telegram manager not attached"})
        tok, cid, wh = tg.resolve_creds()
        b64_img = inc.get("image_b64") if inc else None
        frame_bgr = None
        if b64_img:
            arr = np.frombuffer(base64.b64decode(b64_img), dtype=np.uint8)
            frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        cap = (
            "<b>\U0001f6a8 FIREGUARD AI — TEST BÁO CHÁY TỪ MOBILE APP</b>\n"
            "<code>\U0001f7e5\U0001f7e5\U0001f7e5\U0001f7e5\U0001f7e5 (TEST DRILL)</code>\n"
            "<b>Nguồn:</b> FireGuard Mobile (/mobile)\n"
            f"<b>Thời gian:</b> {datetime.now():%Y-%m-%d %H:%M:%S}"
        )
        ok, msg = tg.send_now(tok, cid, cap, frame_bgr=frame_bgr, reply_markup=tg.build_reply_markup(inc_id=inc["id"] if inc else None))
        if ok:
            with tg._lock:
                tg.sent_count += 1
                tg.last_status = msg
        return JSONResponse({"ok": ok, "detail": msg})

    @target_app.post(f"{px}/api/clear")
    def _clear():
        mobile_hub.clear_incidents()
        return JSONResponse({"ok": True})

    @target_app.get(f"{px}/api/events")
    async def _events(request: Request):
        with mobile_hub._lock:
            while len(mobile_hub._subscribers) >= 16:
                mobile_hub._subscribers.pop()
        sub_q = mobile_hub.subscribe()

        async def event_stream():
            idle_ticks = 0
            try:
                snap = mobile_hub.get_snapshot()
                yield f"event: init\ndata: {json.dumps(snap)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = sub_q.get_nowait()
                        idle_ticks = 0
                        yield msg
                    except queue.Empty:
                        idle_ticks += 1
                        if idle_ticks >= 60:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
                        await asyncio.sleep(0.20)
            except (asyncio.CancelledError, GeneratorExit):
                pass
            finally:
                mobile_hub.unsubscribe(sub_q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    if px and len(target_app.router.routes) > before_count:
        added = target_app.router.routes[before_count:]
        del target_app.router.routes[before_count:]
        target_app.router.routes[0:0] = added


attach_mobile_routes(app, prefix="")


_SERVER_LOCK = threading.Lock()


def start_mobile_server(host="0.0.0.0", port=8765):
    """Starts the FastAPI Mobile Companion server once in a background daemon thread."""
    with _SERVER_LOCK:
        if mobile_hub.server_started and mobile_hub.server_url:
            return mobile_hub.server_url

        chosen_port = int(port)
        for cand in range(chosen_port, chosen_port + 10):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind((host, cand))
                s.close()
                chosen_port = cand
                break
            except OSError:
                s.close()

        lan_ip = get_lan_ip()
        mobile_hub.server_url = f"http://{lan_ip}:{chosen_port}"
        mobile_hub.server_started = True

        def _run():
            cfg = uvicorn.Config(app, host=host, port=chosen_port, log_level="warning", access_log=False)
            server = uvicorn.Server(cfg)
            server.run()

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return mobile_hub.server_url


if __name__ == "__main__":
    lan_url = start_mobile_server(port=8765)
    print(f"[*] FireGuard Mobile Companion running at: {lan_url} (and http://127.0.0.1:8765)")
    while True:
        time.sleep(1.0)
