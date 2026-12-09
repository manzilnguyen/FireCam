"""
FireGuard AI Pro v10.0 — Intelligent Alarm & Telegram Bot / Webhook Dispatcher (v2.0)
====================================================================================
Zero extra third-party dependencies (Python stdlib urllib + threading + OpenCV).
Upgraded features:
  1) Multi-chat broadcast (comma-separated Chat IDs for individual + emergency groups)
  2) Smart severity classification (Multi-Fire Emergency / Fire / Smoke) + visual threat bar
  3) Automatic severity-escalation cooldown bypass (e.g., Smoke -> Fire or +2 flame surge)
  4) Automatic ALL-CLEAR recovery summary when hazard stays cleared >= 12s
  5) Interactive Telegram Inline Keyboard buttons (Open Mobile Live, Open Console, Ack Incident)
  6) Automatic retry on HTTP 429 / transient network failures + fallback to sendMessage
  7) Lightweight optional Telegram command & callback poller (/status, /snap, /mute, /unmute, /test, Ack button)
"""

import base64
import html
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime

import cv2


class TelegramAlertManager:
    """Thread-safe, escalation-aware Telegram Bot & Webhook dispatcher with inline buttons & All-Clear."""

    def __init__(self, cooldown_sec=20.0, clear_delay_sec=12.0):
        self._lock = threading.Lock()
        self._last_sent_ts = 0.0
        self._last_sent_fire = 0
        self._last_sent_smoke = 0
        self._muted_until = 0.0

        # Active episode tracking for automatic ALL-CLEAR notifications
        self._alarm_active = False
        self._alarm_start_ts = 0.0
        self._clear_since_ts = None
        self._peak_fire = 0
        self._peak_smoke = 0
        self._peak_acc = 0.0
        self._active_source = "CCTV Feed"

        self.cooldown_sec = float(cooldown_sec)
        self.clear_delay_sec = float(clear_delay_sec)
        self.last_status = "Ready (idle)"
        self.sent_count = 0
        self.mobile_url = ""
        self.console_url = ""
        self._poller_started = False
        self._poller_stop = threading.Event()

    def set_live_urls(self, mobile_url="", console_url=""):
        with self._lock:
            if mobile_url:
                self.mobile_url = str(mobile_url).strip()
            if console_url:
                self.console_url = str(console_url).strip()

    def mute_for(self, minutes=5.0):
        with self._lock:
            self._muted_until = time.time() + max(0.0, float(minutes)) * 60.0
            self.last_status = f"Muted for {minutes:.0f}m"

    def unmute(self):
        with self._lock:
            self._muted_until = 0.0
            self.last_status = "Alerts resumed"

    def is_muted(self):
        with self._lock:
            return time.time() < self._muted_until

    @staticmethod
    def _load_local_cfg():
        cfg_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "telegram_local.json")
        if os.path.exists(cfg_p):
            try:
                with open(cfg_p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    @classmethod
    def resolve_creds(cls, bot_token="", chat_id="", webhook_url=""):
        cfg = cls._load_local_cfg()
        tok = (bot_token or os.environ.get("FIREGUARD_TG_BOT_TOKEN", "") or cfg.get("bot_token", "")).strip()
        cid = (chat_id or os.environ.get("FIREGUARD_TG_CHAT_ID", "") or cfg.get("chat_id", "")).strip()
        wh = (webhook_url or os.environ.get("FIREGUARD_WEBHOOK_URL", "") or cfg.get("webhook_url", "")).strip()
        return tok, cid, wh

    @staticmethod
    def parse_chat_ids(chat_id_str):
        return [c.strip() for c in str(chat_id_str or "").replace(";", ",").split(",") if c.strip()]

    @staticmethod
    def encode_frame_jpeg(frame_bgr, max_w=960, quality=84):
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return None
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            nh = max(1, int(round(h * max_w / w)))
            frame_bgr = cv2.resize(frame_bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    @staticmethod
    def classify_severity(fire_count, smoke_count, is_escalation=False):
        f_cnt, s_cnt = int(fire_count or 0), int(smoke_count or 0)
        if f_cnt >= 2 or (f_cnt >= 1 and s_cnt >= 1):
            hdr = "\U0001f6a8\U0001f525 KHẨN CẤP CAO — CHÁY ĐA LÕI" if not is_escalation else "\U0001f6a8\U0001f525 LEO THANG KHẨN CẤP — CHÁY LAN RỘNG!"
            bar = "\U0001f7e5\U0001f7e5\U0001f7e5\U0001f7e5\U0001f7e5 (CẤP 3/3 — CRITICAL)"
            return hdr, bar, "CRITICAL_MULTI"
        if f_cnt >= 1:
            hdr = "\U0001f525 CẢNH BÁO CHÁY (CRITICAL FIRE)"
            bar = "\U0001f7e5\U0001f7e5\U0001f7e5\U0001f7e5\u2b1c (CẤP 2/3 — FIRE)"
            return hdr, bar, "CRITICAL_FIRE"
        hdr = "\U0001f4a8 CẢNH BÁO KHÓI BẤT THƯỜNG (SMOKE)"
        bar = "\U0001f7e7\U0001f7e7\U0001f7e7\u2b1c\u2b1c (CẤP 1/3 — SMOKE)"
        return hdr, bar, "SMOKE_HAZARD"

    def build_reply_markup(self, inc_id=None):
        """Builds interactive Telegram inline keyboard buttons (only includes valid https:// URLs)."""
        rows = []
        url_row = []
        with self._lock:
            mob = self.mobile_url
            con = self.console_url
        if mob.startswith("https://"):
            url_row.append({"text": "\U0001f4f1 Mở Mobile Live", "url": mob})
        if con.startswith("https://"):
            url_row.append({"text": "\U0001f5a5\ufe0f Console", "url": con})
        if url_row:
            rows.append(url_row)
        ack_cb = f"ack:{inc_id}" if inc_id is not None else "ack:all"
        rows.append([
            {"text": "\u2705 Xác nhận đã tiếp nhận", "callback_data": ack_cb},
            {"text": "\U0001f507 Tạm tắt 5p", "callback_data": "mute:5"},
        ])
        return {"inline_keyboard": rows}

    @staticmethod
    def _build_multipart_photo(chat_id, caption, jpeg_bytes, reply_markup=None):
        boundary = f"----FireGuardBoundary{uuid.uuid4().hex}"
        crlf = b"\r\n"
        fields = [("chat_id", str(chat_id)), ("caption", caption), ("parse_mode", "HTML")]
        if reply_markup:
            fields.append(("reply_markup", json.dumps(reply_markup)))
        parts = []
        for field, val in fields:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n{val}\r\n'.encode("utf-8")
            )
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="photo"; filename="fireguard_alert.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n".encode("utf-8")
        )
        parts.append(jpeg_bytes)
        parts.append(crlf + f"--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts), f"multipart/form-data; boundary={boundary}"

    @staticmethod
    def _build_discord_multipart(payload_json, jpeg_bytes):
        boundary = f"----FireGuardDiscord{uuid.uuid4().hex}"
        crlf = b"\r\n"
        parts = [
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
                f"Content-Type: application/json\r\n\r\n{json.dumps(payload_json)}\r\n"
            ).encode("utf-8"),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="files[0]"; filename="fireguard_alert.jpg"\r\n'
                f"Content-Type: image/jpeg\r\n\r\n"
            ).encode("utf-8"),
            jpeg_bytes,
            crlf + f"--{boundary}--\r\n".encode("utf-8"),
        ]
        return b"".join(parts), f"multipart/form-data; boundary={boundary}"

    @classmethod
    def _tg_post_one(cls, tok, cid, caption, jpeg_bytes=None, reply_markup=None, timeout=10.0, retries=2):
        last_err = "Unknown error"
        for attempt in range(retries + 1):
            try:
                if jpeg_bytes:
                    url = f"https://api.telegram.org/bot{tok}/sendPhoto"
                    body, ctype = cls._build_multipart_photo(cid, caption, jpeg_bytes, reply_markup=reply_markup)
                    req = urllib.request.Request(url, data=body, method="POST")
                    req.add_header("Content-Type", ctype)
                else:
                    url = f"https://api.telegram.org/bot{tok}/sendMessage"
                    payload = {"chat_id": cid, "text": caption, "parse_mode": "HTML"}
                    if reply_markup:
                        payload["reply_markup"] = reply_markup
                    body = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(url, data=body, method="POST")
                    req.add_header("Content-Type", "application/json")

                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    if data.get("ok"):
                        return True, f"Telegram OK ({datetime.now():%H:%M:%S})"
                    last_err = f"Telegram API: {data.get('description', 'Unknown')}"
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                if e.code == 429 and attempt < retries:
                    wait_s = 2.0
                    try:
                        wait_s = min(6.0, float(json.loads(err_body).get("parameters", {}).get("retry_after", 2)))
                    except Exception:
                        pass
                    time.sleep(wait_s)
                    continue
                last_err = f"Telegram HTTP {e.code}: {err_body[:140] or e.reason}"
                break
            except Exception as e:
                last_err = f"Telegram network: {e}"
                if attempt < retries:
                    time.sleep(1.2 * (attempt + 1))
                    continue

        # Fallback: if sendPhoto failed due to image size/upload issue, retry text-only sendMessage
        if jpeg_bytes:
            return cls._tg_post_one(tok, cid, caption, jpeg_bytes=None, reply_markup=reply_markup, timeout=timeout, retries=0)
        return False, last_err

    @classmethod
    def send_now(cls, bot_token, chat_id, caption, frame_bgr=None, reply_markup=None, timeout=10.0):
        """Synchronously broadcasts a Telegram photo/text alert to 1+ comma-separated Chat IDs."""
        tok, cid_raw, _ = cls.resolve_creds(bot_token, chat_id, "")
        if not tok or ":" not in tok:
            return False, "Invalid or empty Telegram Bot Token (format: 123456:ABC...)"
        cids = cls.parse_chat_ids(cid_raw)
        if not cids:
            return False, "Empty Telegram Chat ID (e.g., 123456789 or -100...)"

        jpeg_bytes = cls.encode_frame_jpeg(frame_bgr) if frame_bgr is not None else None
        ok_cnt, msgs = 0, []
        for cid in cids:
            ok, msg = cls._tg_post_one(tok, cid, caption, jpeg_bytes=jpeg_bytes, reply_markup=reply_markup, timeout=timeout)
            if ok:
                ok_cnt += 1
            msgs.append(msg)
        if ok_cnt > 0:
            suffix = f" ({ok_cnt}/{len(cids)} chats)" if len(cids) > 1 else ""
            return True, f"Telegram sent{suffix} at {datetime.now():%H:%M:%S}"
        return False, msgs[0] if msgs else "Telegram send failed"

    @classmethod
    def send_webhook_now(
        cls,
        webhook_url,
        source_name="CCTV Feed",
        fire_count=0,
        smoke_count=0,
        accuracy_pct=None,
        verified=None,
        frame_bgr=None,
        is_test=False,
        event_type=None,
        timeout=10.0,
    ):
        """Posts JSON telemetry (+ optional JPEG snapshot or Discord embed) to any HTTP(S) webhook URL."""
        _, _, wh = cls.resolve_creds("", "", webhook_url)
        if not wh or not (wh.startswith("http://") or wh.startswith("https://")):
            return False, "Invalid or empty Webhook URL (must start with http:// or https://)"

        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        tags = ", ".join(v.get("instance_tag", v.get("label", "Hazard")) for v in (verified or [])[:6]) or (
            "TEST_ALERT" if is_test else ("ALL_CLEAR" if event_type == "ALL_CLEAR" else "Hazard Confirmed")
        )
        acc_val = round(float(accuracy_pct), 1) if accuracy_pct is not None else None
        jpeg_bytes = cls.encode_frame_jpeg(frame_bgr) if frame_bgr is not None else None
        is_discord = "discord.com/api/webhooks" in wh or "discordapp.com/api/webhooks" in wh
        ev_name = event_type or ("FIRE_ALARM_TEST" if is_test else "FIRE_ALARM")

        try:
            if is_discord:
                color = 3066993 if ev_name == "ALL_CLEAR" else 15158332
                title = (
                    "ALL CLEAR — FireGuard AI Sector Safe" if ev_name == "ALL_CLEAR"
                    else ("TEST ALERT — FireGuard AI Webhook Ready" if is_test else "CRITICAL FIRE / SMOKE ALARM")
                )
                discord_payload = {
                    "username": "FireGuard AI Pro v10.0",
                    "content": (
                        f"**{title}**\n"
                        f"Source: `{source_name}` | Flames: **{int(fire_count)}** | Smoke: **{int(smoke_count)}** | "
                        f"Accuracy: **{acc_val if acc_val is not None else 'N/A'}%** | Time: `{ts_str}`"
                    ),
                }
                if jpeg_bytes:
                    discord_payload["embeds"] = [{
                        "title": title,
                        "color": color,
                        "description": f"Targets: {tags}",
                        "image": {"url": "attachment://fireguard_alert.jpg"},
                    }]
                    body, ctype = cls._build_discord_multipart(discord_payload, jpeg_bytes)
                else:
                    body = json.dumps(discord_payload).encode("utf-8")
                    ctype = "application/json"
            else:
                json_payload = {
                    "event": ev_name,
                    "threat": "NORMAL" if ev_name == "ALL_CLEAR" else ("TEST" if is_test else "CRITICAL"),
                    "source": str(source_name),
                    "fire_count": int(fire_count),
                    "smoke_count": int(smoke_count),
                    "accuracy_pct": acc_val,
                    "targets": tags,
                    "timestamp": ts_str,
                    "message": (
                        f"[FireGuard AI] {ev_name} — {source_name} | "
                        f"Flames={int(fire_count)}, Smoke={int(smoke_count)}, Acc={acc_val or 'N/A'}%"
                    ),
                    "image_base64": base64.b64encode(jpeg_bytes).decode("ascii") if jpeg_bytes else None,
                }
                body = json.dumps(json_payload).encode("utf-8")
                ctype = "application/json"

            req = urllib.request.Request(wh, data=body, method="POST")
            req.add_header("Content-Type", ctype)
            req.add_header("User-Agent", "FireGuard-AI-Pro/10.0")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return True, f"Webhook OK (HTTP {resp.status}) at {datetime.now():%H:%M:%S}"
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            return False, f"Webhook HTTP {e.code}: {err_body[:160] or e.reason}"
        except Exception as e:
            return False, f"Webhook network error: {e}"

    def maybe_dispatch_async(
        self,
        enabled,
        bot_token,
        chat_id,
        cooldown_sec,
        source_name,
        fire_count,
        smoke_count,
        accuracy_pct,
        verified,
        frame_bgr,
        webhook_url="",
        inc_id=None,
        wh_url="",
        **_extra,
    ):
        """Dispatches non-blocking Telegram/Webhook alert with smart escalation cooldown bypass."""
        if not enabled:
            return False
        webhook_url = webhook_url or wh_url
        tok, cid, wh = self.resolve_creds(bot_token, chat_id, webhook_url)
        has_tg = bool(tok and cid)
        has_wh = bool(wh and (wh.startswith("http://") or wh.startswith("https://")))
        if not has_tg and not has_wh:
            self.last_status = "Missing Telegram credentials or Webhook URL"
            return False

        now = time.time()
        f_cnt, s_cnt = int(fire_count or 0), int(smoke_count or 0)
        acc_f = float(accuracy_pct) if accuracy_pct is not None else 0.0
        cd = max(2.0, float(cooldown_sec or self.cooldown_sec))

        with self._lock:
            if now < self._muted_until:
                return False
            self._clear_since_ts = None
            if not self._alarm_active:
                self._alarm_active = True
                self._alarm_start_ts = now
                self._peak_fire = f_cnt
                self._peak_smoke = s_cnt
                self._peak_acc = acc_f
                self._active_source = str(source_name)
            else:
                self._peak_fire = max(self._peak_fire, f_cnt)
                self._peak_smoke = max(self._peak_smoke, s_cnt)
                self._peak_acc = max(self._peak_acc, acc_f)

            # Escalation bypass: smoke suddenly ignites into flame OR +2 new flames burst (>= 4s spacing)
            elapsed = now - self._last_sent_ts
            escalated = (
                self._last_sent_ts > 0
                and elapsed >= 4.0
                and (
                    (self._last_sent_fire == 0 and f_cnt >= 1)
                    or (f_cnt >= self._last_sent_fire + 2)
                )
            )
            if elapsed < cd and not escalated:
                return False
            self._last_sent_ts = now
            self._last_sent_fire = f_cnt
            self._last_sent_smoke = s_cnt

        snap = frame_bgr.copy() if frame_bgr is not None else None
        tags = ", ".join(v.get("instance_tag", v.get("label", "Hazard")) for v in (verified or [])[:6]) or "Hazard Confirmed"
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        acc_str = f"{acc_f:.1f}%" if accuracy_pct is not None else "N/A"
        hdr, bar, sev_code = self.classify_severity(f_cnt, s_cnt, is_escalation=escalated)
        caption = (
            f"<b>{hdr}</b>\n"
            f"<code>{bar}</code>\n"
            f"<b>Camera:</b> {html.escape(str(source_name))}\n"
            f"<b>Lửa:</b> {f_cnt} lõi  |  <b>Khói:</b> {s_cnt} đám  |  <b>Chính xác:</b> {acc_str}\n"
            f"<b>Mục tiêu:</b> <code>{html.escape(str(tags))}</code>\n"
            f"<b>Thời gian:</b> {ts_str}"
        )
        markup = self.build_reply_markup(inc_id=inc_id)

        def _worker():
            statuses = []
            if has_tg:
                _, m_tg = self.send_now(tok, cid, caption, frame_bgr=snap, reply_markup=markup)
                statuses.append(m_tg)
            if has_wh:
                _, m_wh = self.send_webhook_now(
                    wh, source_name, f_cnt, s_cnt, accuracy_pct, verified, frame_bgr=snap,
                    event_type=f"FIRE_ALARM_{sev_code}",
                )
                statuses.append(m_wh)
            with self._lock:
                self.sent_count += 1
                self.last_status = " | ".join(statuses)

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def maybe_notify_clear_async(self, enabled, bot_token, chat_id, source_name, webhook_url="", wh_url="", **_extra):
        """Sends an automatic ALL-CLEAR recovery summary once hazard clears for >= clear_delay_sec."""
        if not enabled:
            return False
        webhook_url = webhook_url or wh_url
        now = time.time()
        with self._lock:
            if not self._alarm_active:
                return False
            if self._clear_since_ts is None:
                self._clear_since_ts = now
                return False
            if (now - self._clear_since_ts) < self.clear_delay_sec:
                return False
            dur = max(1.0, now - self._alarm_start_ts)
            pf, ps, pa = self._peak_fire, self._peak_smoke, self._peak_acc
            src = self._active_source or source_name
            self._alarm_active = False
            self._clear_since_ts = None
            self._last_sent_fire = 0
            self._last_sent_smoke = 0

        tok, cid, wh = self.resolve_creds(bot_token, chat_id, webhook_url)
        has_tg = bool(tok and cid)
        has_wh = bool(wh and (wh.startswith("http://") or wh.startswith("https://")))
        if not has_tg and not has_wh:
            return False

        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        caption = (
            "<b>\u2705 FIREGUARD AI — ĐÃ AN TOÀN (ALL CLEAR)</b>\n"
            f"<b>Camera:</b> {html.escape(str(src))}\n"
            f"<b>Thời lượng sự cố:</b> {dur:.0f} giây\n"
            f"<b>Đỉnh ghi nhận:</b> {pf} Lửa · {ps} Khói · {pa:.1f}%\n"
            f"<b>Thời gian phục hồi:</b> {ts_str}"
        )

        def _worker():
            statuses = []
            if has_tg:
                _, m_tg = self.send_now(tok, cid, caption, frame_bgr=None)
                statuses.append(m_tg)
            if has_wh:
                _, m_wh = self.send_webhook_now(wh, src, 0, 0, pa, [], frame_bgr=None, event_type="ALL_CLEAR")
                statuses.append(m_wh)
            with self._lock:
                self.last_status = "All Clear sent | " + " | ".join(statuses)

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def start_bot_poller(self, mobile_hub=None, bot_token="", chat_id=""):
        """Starts a lightweight background Telegram command/callback poller (auto-backs off on 409 Conflict)."""
        tok, cid_raw, _ = self.resolve_creds(bot_token, chat_id, "")
        if not tok or ":" not in tok:
            return False
        with self._lock:
            if self._poller_started:
                return True
            self._poller_started = True
            self._poller_stop.clear()

        allowed_cids = set(self.parse_chat_ids(cid_raw))

        def _api(method, payload=None, timeout=18.0):
            url = f"https://api.telegram.org/bot{tok}/{method}"
            data = json.dumps(payload or {}).encode("utf-8")
            req = urllib.request.Request(url, data=data, method="POST")
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))

        def _loop():
            offset = 0
            conflict_backoff = 10.0
            while not self._poller_stop.is_set():
                try:
                    res = _api("getUpdates", {"offset": offset, "timeout": 12, "allowed_updates": ["message", "callback_query"]}, timeout=18.0)
                    conflict_backoff = 10.0
                    for upd in res.get("result", []):
                        offset = max(offset, int(upd.get("update_id", 0)) + 1)
                        cb = upd.get("callback_query")
                        if cb:
                            cb_id = cb.get("id")
                            cb_data = str(cb.get("data", ""))
                            msg_obj = cb.get("message") or {}
                            c_id = str((msg_obj.get("chat") or {}).get("id", ""))
                            if allowed_cids and c_id not in allowed_cids:
                                continue
                            if cb_data.startswith("ack:"):
                                if mobile_hub is not None:
                                    if cb_data == "ack:all":
                                        mobile_hub.acknowledge_all()
                                    else:
                                        try:
                                            mobile_hub.acknowledge_incident(int(cb_data.split(":", 1)[1]))
                                        except Exception:
                                            mobile_hub.acknowledge_all()
                                try:
                                    _api("answerCallbackQuery", {"callback_query_id": cb_id, "text": "✅ Đã xác nhận & tắt còi trên Mobile!"})
                                except Exception:
                                    pass
                                try:
                                    _api("sendMessage", {"chat_id": c_id, "text": f"✅ <b>Đã xác nhận sự cố</b> lúc {datetime.now():%H:%M:%S} (đã đồng bộ tắt còi Mobile).", "parse_mode": "HTML"})
                                except Exception:
                                    pass
                            elif cb_data.startswith("mute:"):
                                mins = float(cb_data.split(":", 1)[1] or 5)
                                self.mute_for(mins)
                                try:
                                    _api("answerCallbackQuery", {"callback_query_id": cb_id, "text": f"🔇 Đã tạm tắt Telegram {mins:.0f} phút"})
                                except Exception:
                                    pass
                            continue

                        msg = upd.get("message")
                        if not msg:
                            continue
                        c_id = str((msg.get("chat") or {}).get("id", ""))
                        if allowed_cids and c_id not in allowed_cids:
                            continue
                        txt = str(msg.get("text", "")).strip().lower()
                        if txt.startswith("/status"):
                            snap = mobile_hub.get_snapshot() if mobile_hub is not None else {}
                            reply = (
                                "<b>\U0001f4e1 FIREGUARD AI — TRẠNG THÁI TRỰC TIẾP</b>\n"
                                f"<b>Trạng thái:</b> <code>{snap.get('threat', 'IDLE')}</code>\n"
                                f"<b>Nguồn:</b> {html.escape(str(snap.get('source', 'Standby')))}\n"
                                f"<b>Lửa / Khói:</b> {snap.get('fire_count', 0)} / {snap.get('smoke_count', 0)}  |  <b>FPS:</b> {snap.get('fps', 0)}\n"
                                f"<b>Chưa xác nhận:</b> {snap.get('unacked_count', 0)}  |  <b>Mobile online:</b> {snap.get('clients', 0)}\n"
                                f"<b>Telegram Mute:</b> {'ĐANG TẮT' if self.is_muted() else 'ĐANG BẬT'}"
                            )
                            self.send_now(tok, c_id, reply, reply_markup=self.build_reply_markup())
                        elif txt.startswith("/snap") and mobile_hub is not None:
                            b64_img = mobile_hub.get_snapshot().get("latest_frame_b64")
                            if b64_img:
                                raw = base64.b64decode(b64_img)
                                self._tg_post_one(tok, c_id, f"\U0001f4f8 Ảnh chụp trực tiếp lúc {datetime.now():%H:%M:%S}", jpeg_bytes=raw, reply_markup=self.build_reply_markup())
                            else:
                                self.send_now(tok, c_id, "\u2139\ufe0f Hiện chưa có khung hình camera nào (hệ thống đang Standby).")
                        elif txt.startswith("/mute"):
                            parts = txt.split()
                            mins = float(parts[1]) if len(parts) > 1 and parts[1].replace(".", "", 1).isdigit() else 5.0
                            self.mute_for(mins)
                            self.send_now(tok, c_id, f"\U0001f507 Đã tạm tắt thông báo Telegram trong <b>{mins:.0f} phút</b>. Gửi /unmute để bật lại ngay.")
                        elif txt.startswith("/unmute"):
                            self.unmute()
                            self.send_now(tok, c_id, "\U0001f514 Đã bật lại thông báo cháy Telegram ngay lập tức!")
                        elif txt.startswith("/test") and mobile_hub is not None:
                            inc = mobile_hub.push_test_alert()
                            b64_img = inc.get("image_b64") if inc else None
                            raw = base64.b64decode(b64_img) if b64_img else None
                            self._tg_post_one(tok, c_id, "<b>\U0001f6a8 TEST DRILL — FireGuard Mobile + Telegram</b>\nBáo động thử nghiệm thành công!", jpeg_bytes=raw, reply_markup=self.build_reply_markup(inc_id=inc["id"] if inc else None))
                except urllib.error.HTTPError as e:
                    if e.code == 409:
                        time.sleep(conflict_backoff)
                        conflict_backoff = min(60.0, conflict_backoff * 1.5)
                    else:
                        time.sleep(5.0)
                except Exception:
                    time.sleep(4.0)

        threading.Thread(target=_loop, daemon=True).start()
        return True
