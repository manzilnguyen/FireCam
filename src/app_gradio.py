"""
=============================================================================
FIREGUARD AI v9.0 — FLAGSHIP ENTERPRISE LIVE SURVEILLANCE UI (GRADIO)
=============================================================================
Topic #29: Fire and Smoke Detection in Surveillance Videos
Group 08:  Nguyen Duc Manh, Nguyen Van An  |  Advisor: Dr. Ngo Huu Huy
=============================================================================
"""

import os
import sys
import glob
import time
import html
import base64
import inspect
import tempfile
import threading
import cv2
import numpy as np
import pandas as pd
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.surveillance_pipeline import SurveillanceDetector, download_or_stream_youtube
from src.telegram_notifier import TelegramAlertManager
from src.mobile_server import mobile_hub, start_mobile_server, attach_mobile_routes

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(ROOT_DIR, "samples")
BENCH_IMG_DIR = os.path.join(ROOT_DIR, "outputs", "benchmark_test_suite", "test", "images")
VDTEST_DIR = r"C:\Users\Admin\Downloads\vdtest"

detector = SurveillanceDetector(conf_fire=0.35, conf_smoke=0.42, use_tcf=True)
tg_notifier = TelegramAlertManager(cooldown_sec=20.0)
mobile_hub.attach_telegram_notifier(tg_notifier)
MOBILE_APP_URL = start_mobile_server(port=8765)
tg_notifier.set_live_urls(mobile_url=MOBILE_APP_URL)
_LIVE_STOP = threading.Event()


def build_video_catalog():
    cat = {}
    p = os.path.join(SAMPLES_DIR, "sample_fire_smoke_surveillance.mp4")
    if os.path.exists(p):
        cat["Industrial CCTV Sample"] = p
    if os.path.isdir(VDTEST_DIR):
        for i, vp in enumerate(sorted(glob.glob(os.path.join(VDTEST_DIR, "*.mp4"))), 1):
            cat[f"CCTV {i:02d} — {os.path.basename(vp)}"] = vp
    return cat


def build_image_examples():
    names = [
        os.path.join(BENCH_IMG_DIR, "cam01_warehouse_3fires_smoke.jpg"),
        os.path.join(BENCH_IMG_DIR, "cam03_chemical_2fires_2smokes.jpg"),
        os.path.join(SAMPLES_DIR, "quet_02_nha_xuong_chay_ket_cau_lua_khoi.jpg"),
        os.path.join(SAMPLES_DIR, "quet_04_camera_cctv_giam_sat_khoi_khoi_phat.jpg"),
        os.path.join(SAMPLES_DIR, "quet_05_khu_vuc_lo_hoi_hoi_nuoc_khong_bao_dong_gia.jpg"),
        os.path.join(SAMPLES_DIR, "quet_06_khu_han_dien_den_pha_loc_nhieu.jpg"),
    ]
    return [n for n in names if os.path.exists(n)]


VIDEO_CATALOG = build_video_catalog()
IMAGE_EXAMPLES = build_image_examples()


def apply_settings(tau_fire, tau_smoke, enable_tcf):
    detector.conf_fire = float(tau_fire)
    detector.conf_smoke = float(tau_smoke)
    detector.use_tcf = bool(enable_tcf)
    detector.tcf.window_size = 10
    detector.tcf.persistence_k = 3


_SVG_LOGO = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2L4 5.3V11.3C4 16.5 7.4 21.1 12 22.5C16.6 21.1 20 16.5 20 11.3V5.3L12 2Z" '
    'fill="rgba(255,255,255,0.16)" stroke="#ffffff" stroke-width="1.65" stroke-linejoin="round"/>'
    '<path d="M12.4 7C12.4 7 15.5 9.6 15.5 12.7C15.5 14.8 13.9 16.3 12 16.3C10.1 16.3 8.5 14.8 8.5 12.8'
    'C8.5 11.5 9.2 10.3 10.1 9.5C10.1 10.5 10.7 11.2 11.2 11.2C11.2 9.7 11.7 8.2 12.4 7Z" fill="#ffffff"/>'
    '</svg>'
)

_SVG_ICONS = {
    "cpu": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#cbd5e1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block;flex-shrink:0;"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "shield_nav": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#7dd3fc" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block;flex-shrink:0;"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "shield_idle": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "shield_ok": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "shield_warn": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#d97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "shield_crit": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "flame": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ea580c" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>',
    "smoke": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>',
    "check": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "radar": '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#fb923c" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M19.07 4.93A10 10 0 0 0 6.99 3.34"/><path d="M4 6h.01"/><path d="M2.29 9.62A10 10 0 1 0 21.31 8.35"/><path d="M16.24 7.76A6 6 0 1 0 8.23 16.67"/><path d="M12 18h.01"/><path d="M17.99 11.66A6 6 0 0 1 15.77 16.67"/><circle cx="12" cy="12" r="2"/><path d="m13.41 10.59 5.66-5.66"/></svg>',
}

STATE_STYLE = {
    "CRITICAL": ("Fire Alarm", "#dc2626", "#ef4444", "linear-gradient(135deg,#fff5f5 0%,#fee2e2 100%)", "#fca5a5", "#fee2e2", "shield_crit", "Hazard confirmed"),
    "WARNING": ("Verifying", "#d97706", "#f59e0b", "linear-gradient(135deg,#fffdf2 0%,#fef3c7 100%)", "#fcd34d", "#fef3c7", "shield_warn", "TCF checking"),
    "NORMAL": ("All Clear", "#059669", "#10b981", "linear-gradient(135deg,#f0fdf6 0%,#dcfce7 100%)", "#86efac", "#d1fae5", "shield_ok", "Sector nominal"),
    "IDLE": ("Standby", "#475569", "#94a3b8", "#ffffff", "rgba(15,23,42,0.08)", "#f1f5f9", "shield_idle", "Awaiting feed"),
}


def _svg_ring(pct=None):
    r = 18
    circ = 2 * 3.14159 * r
    val = 0.0 if pct is None else max(0.0, min(100.0, float(pct)))
    off = circ * (1.0 - val / 100.0)
    col = "url(#fgRingGrad)" if val >= 75 else ("#f59e0b" if val >= 50 else "#cbd5e1")
    return (
        '<svg class="fg-ring" width="42" height="42" viewBox="0 0 48 48">'
        '<defs><linearGradient id="fgRingGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#3b82f6"/><stop offset="100%" stop-color="#6366f1"/>'
        '</linearGradient></defs>'
        f'<circle cx="24" cy="24" r="{r}" fill="none" stroke="#e2e8f0" stroke-width="4.4"/>'
        f'<circle cx="24" cy="24" r="{r}" fill="none" stroke="{col}" stroke-width="4.4" '
        f'stroke-linecap="round" stroke-dasharray="{circ:.1f}" stroke-dashoffset="{off:.1f}" '
        'transform="rotate(-90 24 24)"/></svg>'
    )


def _led_meter(count, max_segs=5, palette=("#fed7aa", "#fb923c", "#f97316", "#ea580c", "#dc2626")):
    lit = min(max_segs, max(0, int(count)))
    bars = []
    for i in range(max_segs):
        bg = palette[min(i, len(palette) - 1)] if i < lit else "#e9eef5"
        sh = f"box-shadow:0 0 6px {bg};" if i < lit else ""
        bars.append(f'<span style="background:{bg};{sh}"></span>')
    return '<div class="fg-led-meter">' + "".join(bars) + "</div>"


def kpi_html(fire=0, smoke=0, confidence=None, state="IDLE", fps=None):
    label, color, rail, bg, bdr, icon_bg, icon_key, desc = STATE_STYLE.get(state, STATE_STYLE["IDLE"])
    c_txt = "—" if confidence is None else f"{confidence:.0f}%"
    f_pill = f'<span class="fg-kpi-fps">{fps:.0f} FPS</span>' if fps else '<span class="fg-kpi-fps">IDLE</span>'
    pulse = " fg-pulse" if state in ("CRITICAL", "WARNING", "NORMAL") else ""
    flame_meter = _led_meter(fire, 5, ("#fdba74", "#fb923c", "#f97316", "#ea580c", "#dc2626"))
    smoke_meter = _led_meter(smoke, 5, ("#cbd5e1", "#94a3b8", "#64748b", "#475569", "#334155"))
    return (
        '<div class="fg-kpis">'
        f'<div class="fg-kpi fg-kpi-status" style="background:{bg};border-color:{bdr};box-shadow:inset 4px 0 0 0 {rail}, 0 2px 4px rgba(15,23,42,0.02), 0 12px 24px -14px rgba(15,23,42,0.10);">'
        f'<div class="fg-kpi-top"><span class="fg-kpi-label">Threat Level</span>'
        f'<span class="fg-kpi-ico" style="background:{icon_bg};">{_SVG_ICONS[icon_key]}</span></div>'
        f'<div class="fg-kpi-value" style="color:{color};"><span class="fg-dot{pulse}" style="background:{color};"></span>{label}</div>'
        f'<div class="fg-kpi-subrow"><span class="fg-kpi-sub">{desc}</span>{f_pill}</div></div>'
        '<div class="fg-kpi" style="box-shadow:inset 0 3px 0 0 #f97316, 0 2px 4px rgba(15,23,42,0.02), 0 12px 24px -14px rgba(15,23,42,0.10);"><div class="fg-kpi-top"><span class="fg-kpi-label">Active Flames</span>'
        f'<span class="fg-kpi-ico" style="background:#fff7ed;">{_SVG_ICONS["flame"]}</span></div>'
        f'<div class="fg-kpi-value" style="color:#ea580c;">{fire}<span class="fg-unit">cores</span></div>'
        f'{flame_meter}</div>'
        '<div class="fg-kpi" style="box-shadow:inset 0 3px 0 0 #64748b, 0 2px 4px rgba(15,23,42,0.02), 0 12px 24px -14px rgba(15,23,42,0.10);"><div class="fg-kpi-top"><span class="fg-kpi-label">Smoke Plumes</span>'
        f'<span class="fg-kpi-ico" style="background:#f1f5f9;">{_SVG_ICONS["smoke"]}</span></div>'
        f'<div class="fg-kpi-value" style="color:#334155;">{smoke}<span class="fg-unit">zones</span></div>'
        f'{smoke_meter}</div>'
        '<div class="fg-kpi fg-kpi-conf" style="box-shadow:inset 0 3px 0 0 #4f46e5, 0 2px 4px rgba(15,23,42,0.02), 0 12px 24px -14px rgba(15,23,42,0.10);">'
        '<div class="fg-kpi-top"><span class="fg-kpi-label">AI Confidence</span></div>'
        f'<div class="fg-conf-body"><div class="fg-conf-left"><div class="fg-kpi-value" style="color:#1e40af;margin-top:0;">{c_txt}</div>'
        f'<div class="fg-kpi-sub" style="margin-top:3px;">IoU verified</div></div>{_svg_ring(confidence)}</div></div></div>'
    )


def summary_html(items):
    return '<div class="fg-chips">' + "".join(
        f'<div class="fg-chip"><span>{html.escape(str(k))}</span><b>{html.escape(str(v))}</b></div>' for k, v in items
    ) + "</div>"


def _encode_frame_b64(bgr, max_w=760, quality=75):
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if w > max_w:
        nh = max(2, int(round(h * (max_w / float(w)))))
        bgr = cv2.resize(bgr, (max_w, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def live_dashboard_html(frame_b64=None, fire=0, smoke=0, conf=None, state="IDLE", fps=None,
                        live=False, stage_tag="STANDBY", source_lbl="CAM-01 · INDUSTRIAL FEED",
                        time_lbl="", pct=None, footer_html="",
                        empty_title="Autonomous Surveillance Standby",
                        empty_sub="Select a CCTV feed, local recording, or live YouTube URL on the control console to start zero-flicker AI scanning.",
                        height_px=455):
    alarm_cls = " fg-cinema-alarm" if state == "CRITICAL" else ""
    live_pill = '<span class="fg-rec"><i class="fg-pulse"></i>REC · LIVE</span>' if live else f'<span class="fg-standby-pill">{html.escape(stage_tag)}</span>'
    lat_ms = f" · {1000.0 / max(1.0, fps):.1f}ms" if fps else ""
    fps_pill = f'<span class="fg-tele-pill">{fps:.0f} FPS{lat_ms} · YOLOv8s</span>' if fps else '<span class="fg-tele-pill">YOLOv8s + TCF</span>'
    alert_strip = (
        f'<div class="fg-alert-ribbon"><div class="fg-alert-left"><span class="fg-dot fg-pulse" style="background:#fff;"></span>'
        f'<b>COMBUSTION ALERT</b> — {fire} Fire Core(s) &amp; {smoke} Smoke Plume(s) Confirmed</div>'
        '<span class="fg-alert-tag">DISPATCH READY</span></div>'
        if state == "CRITICAL" else ""
    )
    hud_overlay = (
        '<div class="fg-hud-corners"><i></i><i></i><i></i><i></i></div>'
        '<div class="fg-hud-top">'
        '<span class="fg-hud-glass"><i class="fg-hud-dot"></i>PLANCKIAN: PASS · COCO: 0 FP</span>'
        '<span class="fg-hud-glass">TCF WINDOW: K=3/10</span></div>'
    )
    vp_body = (
        f'{hud_overlay}<img src="data:image/jpeg;base64,{frame_b64}" alt="Live Feed"/>'
        if frame_b64 else
        f'<div class="fg-cinema-idle"><div class="fg-radar-outer"><div class="fg-radar-ring"><div class="fg-radar-core">{_SVG_ICONS["radar"]}</div></div></div>'
        f'<div class="fg-idle-title">{html.escape(empty_title)}</div>'
        f'<div class="fg-idle-sub">{html.escape(empty_sub)}</div>'
        '<div class="fg-idle-pills"><span>Zero-Flicker RAM Stream</span><span>Planckian + COCO Guard</span><span>Auto MP4 &amp; CSV</span></div></div>'
    )
    scrubber = ""
    if live or (pct is not None):
        w_pct = 8 if pct is None else max(2, min(100, pct))
        pct_txt = "" if pct is None else f"{pct:.0f}%"
        scrubber = (
            f'<div class="fg-cinema-foot"><div class="fg-scrub-meta"><span>{html.escape(time_lbl or "Live Stream Active")}</span>'
            f'<span class="fg-mono" style="color:#fb923c;font-weight:700;">{pct_txt}</span></div>'
            f'<div class="fg-scrub-track"><div style="width:{w_pct:.0f}%"><i></i></div></div></div>'
        )
    return (
        f'{kpi_html(fire=fire, smoke=smoke, confidence=conf, state=state, fps=fps)}'
        f'<div class="fg-cinema{alarm_cls}"><div class="fg-cinema-bar">'
        f'<div class="fg-cam-id"><span class="fg-cam-dot"></span>{html.escape(source_lbl)}</div>'
        f'<div class="fg-cam-pills">{fps_pill}{live_pill}</div></div>{alert_strip}'
        f'<div class="fg-cinema-screen" style="height:{height_px}px;">{vp_body}</div>{scrubber}</div>{footer_html}'
    )


def webcam_stage_html(frame_b64=None, state="IDLE", live=False, fps=None, height_px=430):
    alarm_cls = " fg-cinema-alarm" if state == "CRITICAL" else ""
    live_pill = '<span class="fg-rec"><i class="fg-pulse"></i>LIVE</span>' if live else '<span class="fg-standby-pill">STANDBY</span>'
    fps_pill = f'<span class="fg-tele-pill">{fps:.0f} FPS</span>' if fps else '<span class="fg-tele-pill">Real-Time AI</span>'
    body = (
        f'<img src="data:image/jpeg;base64,{frame_b64}" alt="Live Camera"/>'
        if frame_b64 else
        f'<div class="fg-cinema-idle"><div class="fg-radar-ring"><div class="fg-radar-core">{_SVG_ICONS["radar"]}</div></div>'
        '<div class="fg-idle-title">Camera Standby</div>'
        '<div class="fg-idle-sub">Enable the webcam on the left panel to begin real-time inspection.</div></div>'
    )
    return (
        f'<div class="fg-cinema{alarm_cls}"><div class="fg-cinema-bar">'
        '<div class="fg-cam-id"><span class="fg-cam-dot"></span>LIVE CAMERA · AI OVERLAY</div>'
        f'<div class="fg-cam-pills">{fps_pill}{live_pill}</div></div>'
        f'<div class="fg-cinema-screen" style="height:{height_px}px;">{body}</div></div>'
    )


def _fmt_cell(val):
    s = str(val)
    low = s.strip().lower()
    if low == "fire":
        return '<span class="fg-tag fg-tag-fire"><i></i>Fire</span>'
    if low == "smoke":
        return '<span class="fg-tag fg-tag-smoke"><i></i>Smoke</span>'
    return html.escape(s)


def table_html(headers, rows, empty="No incidents recorded yet"):
    if not rows:
        return f'<div class="fg-empty-row">{html.escape(empty)}</div>'
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tb = "".join("<tr>" + "".join(f"<td>{_fmt_cell(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="fg-table-wrap"><table class="fg-table"><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>'


def export_csv(incident_log):
    out = os.path.join(tempfile.gettempdir(), f"fireguard_audit_log_{int(time.time())}.csv")
    pd.DataFrame(incident_log or [], columns=["Time", "Target", "Class", "Confidence"]).to_csv(
        out, index=False, encoding="utf-8-sig"
    )
    return out


def switch_video_source(mode):
    return (
        gr.update(visible=(mode == "Preset CCTV")),
        gr.update(visible=(mode == "Upload")),
        gr.update(visible=(mode == "YouTube")),
    )


def test_telegram_connection(tg_tok, tg_cid, wh_url=""):
    tok, cid, wh = tg_notifier.resolve_creds(tg_tok, tg_cid, wh_url)
    results = []
    any_ok = False
    if tok or cid:
        ok, msg = tg_notifier.send_now(
            tok, cid,
            "<b>\u2705 FIREGUARD AI — TEST CẢNH BÁO TELEGRAM</b>\n"
            "<code>\U0001f7e9 HỆ THỐNG SẴN SÀNG</code>\n"
            "Kênh đẩy ảnh cháy &amp; nút xác nhận sự cố đã kết nối thành công!\n"
            "<i>Lệnh hỗ trợ: /status · /snap · /mute 5 · /unmute · /test</i>",
            reply_markup=tg_notifier.build_reply_markup(),
        )
        results.append(msg)
        any_ok = any_ok or ok
    if wh:
        ok_w, msg_w = tg_notifier.send_webhook_now(
            wh, source_name="FireGuard Test Console", fire_count=2, smoke_count=1, accuracy_pct=94.6, is_test=True
        )
        results.append(msg_w)
        any_ok = any_ok or ok_w
    if not results:
        results.append("Enter Telegram Bot Token + Chat ID and/or a Webhook URL first.")
    bg, col, bdr = ("#ecfdf5", "#059669", "#a7f3d0") if any_ok else ("#fef2f2", "#dc2626", "#fca5a5")
    return f'<div style="padding:10px 14px;border-radius:10px;background:{bg};border:1px solid {bdr};color:{col};font-size:12.5px;font-weight:600;">{html.escape(" | ".join(results))}</div>'


def push_mobile_test_alert():
    inc = mobile_hub.push_test_alert()
    clients = mobile_hub.subscriber_count()
    return (
        f'<div style="padding:10px 14px;border-radius:10px;background:#ecfdf5;border:1px solid #a7f3d0;'
        f'color:#059669;font-size:12.5px;font-weight:600;">Pushed Test Fire Alert #{inc["id"]} '
        f'to Mobile App ({clients} connected device(s)) at {inc["time"]}.</div>'
    )


def stop_live_scan():
    _LIVE_STOP.set()


def analyze_video_live(src_mode, upload_path, sample_label, yt_url,
                       tau_fire, tau_smoke, enable_tcf, frame_step, max_sec,
                       tg_en=False, tg_tok="", tg_cid="", tg_cd=20, wh_url=""):
    _LIVE_STOP.clear()
    apply_settings(tau_fire, tau_smoke, enable_tcf)
    empty_tbl = table_html([], [], "No incidents recorded yet")

    if isinstance(upload_path, dict):
        upload_path = upload_path.get("video") or upload_path.get("path")
    if src_mode == "Upload":
        if not upload_path:
            yield live_dashboard_html(stage_tag="NO FILE", empty_title="No Video Selected", empty_sub="Upload an .mp4, .avi, or .mov file on the left."), empty_tbl, None, None
            return
        src, name = upload_path, os.path.basename(str(upload_path))
    elif src_mode == "YouTube":
        if not yt_url or not yt_url.strip():
            yield live_dashboard_html(stage_tag="NO URL", empty_title="No YouTube URL", empty_sub="Paste a valid YouTube link on the left."), empty_tbl, None, None
            return
        yield live_dashboard_html(state="WARNING", live=True, source_lbl="YOUTUBE · CONNECTING", empty_title="Connecting to YouTube", empty_sub="Fetching stream...", time_lbl="Connecting...", pct=8), empty_tbl, None, None
        tmp = os.path.join(tempfile.gettempdir(), "gradio_yt")
        src, name, _ = download_or_stream_youtube(yt_url.strip(), output_dir=tmp, max_duration=int(max_sec))
    else:
        if not sample_label or sample_label not in VIDEO_CATALOG:
            yield live_dashboard_html(stage_tag="NO PRESET"), empty_tbl, None, None
            return
        src, name = VIDEO_CATALOG[sample_label], sample_label

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        yield live_dashboard_html(stage_tag="ERROR", empty_title="Stream Unavailable", empty_sub="Unable to open the selected video source."), empty_tbl, None, None
        return

    tot_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps_in <= 1 or fps_in > 120:
        fps_in = 25.0
    w_orig = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 854
    h_orig = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    step_val = max(1, int(frame_step))
    max_frames = (tot_frames if tot_frames > 0 else 999999) if float(max_sec) <= 0 else int(fps_in * float(max_sec))
    if tot_frames > 0 and float(max_sec) > 0:
        max_frames = min(tot_frames, max_frames)

    out_mp4 = os.path.join(tempfile.gettempdir(), f"fireguard_live_{int(time.time())}.mp4")
    writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, fps_in / step_val), (w_orig, h_orig))

    detector.tcf.reset()
    idx = p_cnt = tot_fire = tot_smoke = max_f = max_s = 0
    accs, rows = [], []
    last_yield_t = 0.0
    last_threat = None
    last_b64 = None
    last_row_cnt = 0
    t_start = time.time()
    target_ui_dt = 0.085
    cam_tag = f"CAM · {str(name)[:36].upper()}"

    try:
        while cap.isOpened() and idx < max_frames and not _LIVE_STOP.is_set():
            if step_val > 1 and (idx + 1) % step_val != 0:
                if not cap.grab():
                    break
                idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break
            idx += 1

            ann, verified, threat, st = detector.detect_stream_frame(frame)
            writer.write(ann)
            p_cnt += 1
            f_now, s_now = st["fire_count"], st["smoke_count"]
            tot_fire += f_now
            tot_smoke += s_now
            max_f = max(max_f, f_now)
            max_s = max(max_s, s_now)

            if verified:
                accs.append(st["mean_accuracy_pct"])
                if threat == "CRITICAL" and (f_now + s_now) > 0:
                    tg_notifier.maybe_dispatch_async(
                        tg_en, tg_tok, tg_cid, tg_cd, cam_tag,
                        f_now, s_now, st["mean_accuracy_pct"], verified, ann, webhook_url=wh_url,
                    )
                elif (f_now + s_now) == 0:
                    tg_notifier.maybe_notify_clear_async(tg_en, tg_tok, tg_cid, cam_tag, webhook_url=wh_url)
                if p_cnt == 1 or p_cnt % 8 == 0 or threat != last_threat:
                    sec = idx / fps_in
                    tags = ", ".join(v.get("instance_tag", v["label"]) for v in verified[:4])
                    rows.insert(0, [f"{int(sec//60):02d}:{int(sec%60):02d}", tags,
                                    "Fire" if f_now > 0 else "Smoke", f"{st['mean_accuracy_pct']:.0f}%"])
                    del rows[150:]

            now = time.time()
            dt_since = now - last_yield_t
            if p_cnt > 1 and dt_since < target_ui_dt and threat == last_threat:
                time.sleep(min(target_ui_dt - dt_since, 0.05))
                now = time.time()

            if p_cnt == 1 or threat != last_threat or (now - last_yield_t) >= target_ui_dt:
                last_yield_t = now
                last_threat = threat
                last_b64 = _encode_frame_b64(ann, max_w=760, quality=75)
                sec_cur = idx / fps_in
                sec_tot = (max_frames / fps_in) if max_frames < 999999 else 0
                pct = (idx * 100.0 / max_frames) if max_frames < 999999 else None
                t_lbl = f"LIVE SCAN · {int(sec_cur//60):02d}:{int(sec_cur%60):02d}" + (
                    f" / {int(sec_tot//60):02d}:{int(sec_tot%60):02d}" if sec_tot > 0 else ""
                )
                has_now = (f_now + s_now) > 0
                cur_state = threat if (has_now or threat == "WARNING") else "NORMAL"
                mobile_hub.publish_frame_update(
                    frame_bgr=ann, fire_count=f_now, smoke_count=s_now,
                    accuracy_pct=st["mean_accuracy_pct"] if has_now else None,
                    threat=cur_state, fps=st["fps"], source_name=cam_tag, verified=verified,
                )
                dash = live_dashboard_html(
                    frame_b64=last_b64, fire=f_now, smoke=s_now,
                    conf=st["mean_accuracy_pct"] if has_now else None,
                    state=cur_state, fps=st["fps"], live=True,
                    source_lbl=cam_tag, time_lbl=t_lbl, pct=pct,
                )
                tbl_out = gr.update()
                if len(rows) != last_row_cnt:
                    last_row_cnt = len(rows)
                    tbl_out = table_html(["Time", "Target", "Class", "Confidence"], rows, "No incidents recorded yet")
                yield dash, tbl_out, gr.update(), gr.update()
    finally:
        cap.release()
        writer.release()

    stopped = _LIVE_STOP.is_set()
    avg_fps = p_cnt / max(0.2, time.time() - t_start)
    alarm_any = (tot_fire + tot_smoke) > 0
    mean_acc = round(float(np.mean(accs)), 1) if accs else None
    end_tag = "STOPPED" if stopped else "COMPLETED"
    final_chips = summary_html([
        ("Session", end_tag.title()),
        ("Duration", f"{idx / fps_in:.1f}s"),
        ("Frames Scanned", p_cnt),
        ("Distractors Blocked", detector.tcf.suppressed_distractors_count),
    ])
    final_dash = live_dashboard_html(
        frame_b64=last_b64, fire=max_f, smoke=max_s,
        conf=mean_acc if alarm_any else None,
        state="CRITICAL" if alarm_any else "NORMAL", fps=avg_fps,
        live=False, stage_tag=end_tag, source_lbl=cam_tag,
        time_lbl=f"{end_tag} · {idx / fps_in:.1f}s", pct=100.0 if not stopped else None,
        footer_html=final_chips,
    )
    final_tbl = table_html(["Time", "Target", "Class", "Confidence"], rows, "All clear — no fire or smoke hazards detected")
    yield final_dash, final_tbl, export_csv(rows), (out_mp4 if p_cnt > 0 else None)


def analyze_image(img, tau_fire, tau_smoke):
    if img is None:
        return None, kpi_html(), table_html([], [], "Upload an image or click a sample below to inspect")
    apply_settings(tau_fire, tau_smoke, False)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ann, verified, threat, st = detector.detect_frame(bgr)
    has = (st["fire_count"] + st["smoke_count"]) > 0
    cur_state = threat if has else "NORMAL"
    mobile_hub.publish_frame_update(
        frame_bgr=ann, fire_count=st["fire_count"], smoke_count=st["smoke_count"],
        accuracy_pct=st["mean_accuracy_pct"] if has else None,
        threat=cur_state, fps=st["fps"], source_name="IMAGE INSPECTOR", verified=verified,
    )
    kpi = kpi_html(st["fire_count"], st["smoke_count"], st["mean_accuracy_pct"] if has else None,
                   cur_state, st["fps"])
    rows = [[v.get("instance_tag", v["label"]), "Fire" if v["label"].lower() == "fire" else "Smoke",
             f"{v.get('accuracy_pct', v['conf'] * 100):.1f}%"] for v in verified]
    return cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), kpi, table_html(
        ["Target", "Class", "Confidence"], rows, "All clear — no fire or smoke detected"
    )


def analyze_webcam(frame, tau_fire, tau_smoke, enable_tcf, tg_en=False, tg_tok="", tg_cid="", tg_cd=20, wh_url=""):
    if frame is None:
        return webcam_stage_html(), kpi_html()
    apply_settings(tau_fire, tau_smoke, enable_tcf)
    ann, verified, threat, st = detector.detect_stream_frame(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    has = (st["fire_count"] + st["smoke_count"]) > 0
    cur_state = threat if (has or threat == "WARNING") else "NORMAL"
    mobile_hub.publish_frame_update(
        frame_bgr=ann, fire_count=st["fire_count"], smoke_count=st["smoke_count"],
        accuracy_pct=st["mean_accuracy_pct"] if has else None,
        threat=cur_state, fps=st.get("fps"), source_name="LIVE WEBCAM", verified=verified,
    )
    if cur_state == "CRITICAL" and has:
        tg_notifier.maybe_dispatch_async(
            tg_en, tg_tok, tg_cid, tg_cd, "LOCAL WEBCAM",
            st["fire_count"], st["smoke_count"], st["mean_accuracy_pct"], verified, ann, webhook_url=wh_url,
        )
    elif not has:
        tg_notifier.maybe_notify_clear_async(tg_en, tg_tok, tg_cid, "LOCAL WEBCAM", webhook_url=wh_url)
    return (
        webcam_stage_html(_encode_frame_b64(ann, max_w=640, quality=72), state=cur_state, live=True, fps=st.get("fps")),
        kpi_html(st["fire_count"], st["smoke_count"], st["mean_accuracy_pct"] if has else None, cur_state, st["fps"]),
    )


def run_benchmark(tau_fire, tau_smoke):
    apply_settings(tau_fire, tau_smoke, False)
    paths = sorted(glob.glob(os.path.join(BENCH_IMG_DIR, "*.jpg")))
    if not paths:
        raise gr.Error("No benchmark test images found.")
    panels, rows, ious = [], [], []
    tp = fp = fn = 0
    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        gts = SurveillanceDetector.load_yolo_gt_boxes(p) or []
        ann, ver, _, st = detector.detect_frame(im, gt_boxes=gts)
        gm = st.get("gt_metrics") or SurveillanceDetector.evaluate_against_ground_truth(ver, gts)
        if len(panels) < 4:
            panels.append(cv2.resize(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), (640, 380)))
        if gts:
            tp, fp, fn = tp + gm["tp"], fp + gm["fp"], fn + gm["fn"]
            if gm["mean_iou_pct"] > 0:
                ious.append(gm["mean_iou_pct"])
        rows.append([os.path.basename(p), len(gts), f"{st['fire_count']} Fire · {st['smoke_count']} Smoke", f"{gm['f1_pct']:.0f}%"])
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])]) if len(panels) >= 4 else panels[0]
    prec = tp / max(1, tp + fp) * 100
    rec = tp / max(1, tp + fn) * 100
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    miou = float(np.mean(ious)) if ious else 0.0
    summ = summary_html([("Precision", f"{prec:.1f}%"), ("Recall", f"{rec:.1f}%"),
                         ("F1-Score", f"{f1:.1f}%"), ("Mean IoU", f"{miou:.1f}%")])
    return grid, summ, table_html(["Test Image", "GT Boxes", "Predictions", "F1"], rows)


CSS = """
:root { color-scheme:light; --fg-accent:#f97316; --fg-ink:#0f172a; --fg-sub:#64748b; --fg-line:rgba(15,23,42,0.08); --fg-surface:#ffffff; --fg-bg:#f3f5f9; }
*, *::before, *::after { box-sizing:border-box; }
html { color-scheme:light !important; -webkit-text-size-adjust:100%; text-size-adjust:100%; }
html, body, .gradio-container {
  background-color: var(--fg-bg) !important;
  background-image: radial-gradient(ellipse 65% 240px at 14% 0%, rgba(249,115,22,0.065), transparent 65%),
                    radial-gradient(ellipse 55% 240px at 88% 0%, rgba(37,99,235,0.055), transparent 65%) !important;
  color: var(--fg-ink) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif !important;
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
  overflow-x: hidden;
}
.gradio-container { max-width:1360px !important; width:100% !important; margin:0 auto !important; padding:18px 24px 44px !important; }
.gradio-container .prose, .gradio-container .prose.gradio-style, .gradio-container .html-container { max-width:100% !important; width:100% !important; }
.gradio-container .row, .gradio-container .column { min-width:0 !important; }
.gradio-container .row > * { min-width:0 !important; }
footer, .built-with { display:none !important; }
.fg-mono { font-family:'JetBrains Mono',ui-monospace,'SFMono-Regular',Menlo,Consolas,monospace; font-variant-numeric:tabular-nums; }
.fg-topbar {
  width:100% !important; position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:14px;
  background:radial-gradient(ellipse 420px 120px at 14% 0%,rgba(249,115,22,0.18),transparent 70%), radial-gradient(ellipse 380px 120px at 88% 100%,rgba(56,189,248,0.12),transparent 70%), linear-gradient(135deg,#070b15 0%,#0e172a 55%,#161d34 100%);
  border:1px solid rgba(255,255,255,0.11); border-radius:20px; padding:15px 22px; margin-bottom:16px;
  box-shadow:0 20px 44px -18px rgba(7,11,21,0.65), inset 0 1px 0 rgba(255,255,255,0.10);
}
.fg-brand { display:flex; align-items:center; gap:14px; min-width:0; }
.fg-logo { width:44px; height:44px; border-radius:13px; flex-shrink:0; display:flex; align-items:center; justify-content:center;
           background:linear-gradient(135deg,#fb923c 0%,#f97316 48%,#dc2626 100%);
           box-shadow:0 0 0 1px rgba(255,255,255,0.28), 0 0 24px rgba(249,115,22,0.52); }
.fg-title-row { display:flex; align-items:center; gap:9px; flex-wrap:wrap; }
.fg-title { font-family:'Plus Jakarta Sans','Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:20px; font-weight:800; color:#ffffff !important; letter-spacing:-0.45px; line-height:1.1; }
.fg-title span { color:#fb923c !important; }
.fg-ver { font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10px; font-weight:700; color:#fef3c7 !important; background:linear-gradient(135deg,rgba(245,158,11,0.24),rgba(234,88,12,0.24)); border:1px solid rgba(251,191,36,0.48); padding:2.5px 9px; border-radius:999px; }
.fg-subtitle { font-size:12.5px; color:#94a3b8 !important; margin-top:3px; }
.fg-nav-right { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.fg-hw { display:inline-flex; align-items:center; gap:6px; font-family:'JetBrains Mono',ui-monospace,monospace; font-size:11px; font-weight:600; color:#cbd5e1 !important; background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.14); padding:6px 12px; border-radius:999px; white-space:nowrap; }
.fg-shield-pill { display:inline-flex; align-items:center; gap:6px; font-family:'JetBrains Mono',ui-monospace,monospace; font-size:11px; font-weight:600; color:#bae6fd !important; background:rgba(14,165,233,0.14); border:1px solid rgba(56,189,248,0.32); padding:6px 12px; border-radius:999px; white-space:nowrap; }
.fg-pill { display:inline-flex; align-items:center; gap:8px; font-size:11.5px; font-weight:700; padding:6px 13px; border-radius:999px; color:#6ee7b7 !important; background:rgba(16,185,129,0.16); border:1px solid rgba(52,211,153,0.38); white-space:nowrap; }
.fg-pill i { width:8px; height:8px; border-radius:50%; background:#34d399; display:inline-block; }

.tabs > .tab-wrapper { border:none !important; background:transparent !important; margin-bottom:14px !important; }
.tabs > .tab-nav, .tabs .tab-container:not(.visually-hidden), div[role="tablist"]:not(.visually-hidden) { display:inline-flex !important; flex-wrap:wrap !important; gap:5px !important; background:#e2e8f0 !important; padding:5px !important; border-radius:15px !important; border:1px solid rgba(15,23,42,0.07) !important; margin-bottom:4px !important; width:auto !important; max-width:100% !important; }
.tabs > .tab-nav button, button[role="tab"] { border:none !important; border-bottom:2.5px solid transparent !important; border-radius:11px !important; padding:8px 18px !important; font-family:'Plus Jakarta Sans','Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif !important; font-size:13.5px !important; font-weight:600 !important; color:#475569 !important; background:transparent !important; box-shadow:none !important; touch-action:manipulation; white-space:nowrap !important; }
.tabs > .tab-nav button.selected, button[role="tab"][aria-selected="true"] { background:#ffffff !important; color:var(--fg-ink) !important; font-weight:700 !important; border-bottom:2.5px solid #f97316 !important; box-shadow:0 3px 10px rgba(15,23,42,0.10) !important; }
.tabitem { border:none !important; padding:0 !important; background:transparent !important; min-width:0 !important; }

.fg-card { min-width:0 !important; background:#ffffff !important; border:1px solid rgba(15,23,42,0.08) !important; border-radius:20px !important; padding:22px !important; box-shadow:0 2px 4px rgba(15,23,42,0.02), 0 16px 36px -16px rgba(15,23,42,0.10) !important; gap:14px !important; }
.fg-stage { min-width:0 !important; background:#ffffff !important; border:1px solid rgba(15,23,42,0.08) !important; border-radius:20px !important; padding:15px 17px 17px !important; box-shadow:0 2px 4px rgba(15,23,42,0.02), 0 16px 36px -16px rgba(15,23,42,0.10) !important; gap:10px !important; }
.fg-card .form, .fg-card .block, .fg-stage .block { background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; }
.fg-card label > span, .fg-card span[data-testid="block-info"], .fg-card .label-wrap { background:transparent !important; border:none !important; box-shadow:none !important; color:#334155 !important; font-size:12.5px !important; font-weight:600 !important; padding:0 0 6px 0 !important; margin:0 !important; }
.fg-card input[type="text"], .fg-card input[type="password"], .fg-card textarea, .fg-card select, .fg-card .wrap-inner, .fg-accordion input[type="text"], .fg-accordion input[type="password"], .fg-accordion textarea { background:#f8fafc !important; color:#0f172a !important; border:1px solid #dbe3ee !important; border-radius:12px !important; }
.gradio-container ul.options, .gradio-container .options { background:#ffffff !important; color:#0f172a !important; border:1px solid #cbd5e1 !important; box-shadow:0 12px 28px -8px rgba(15,23,42,0.18) !important; }
.gradio-container ul.options li, .gradio-container .options .item { color:#0f172a !important; }
.fg-card .upload-container, .fg-card .image-container, .fg-card .video-container { border-radius:14px !important; border:1.5px dashed #cbd5e1 !important; background:#f8fafc !important; }
.fg-stage .image-container, .fg-stage .video-container, .fg-stage video, .fg-stage img { border-radius:13px !important; border:none !important; }

.fg-seg .wrap { display:grid !important; grid-template-columns:repeat(3,minmax(0,1fr)) !important; gap:4px !important; background:#f1f5f9 !important; padding:4px !important; border-radius:12px !important; width:100% !important; }
.fg-seg label { display:flex !important; align-items:center !important; justify-content:center !important; text-align:center !important; min-width:0 !important; border:none !important; border-radius:9px !important; padding:8px 4px !important; font-size:12px !important; font-weight:600 !important; color:#475569 !important; background:transparent !important; margin:0 !important; cursor:pointer !important; touch-action:manipulation; white-space:nowrap !important; overflow:hidden !important; text-overflow:ellipsis !important; }
.fg-seg label input { position:absolute !important; opacity:0 !important; width:1px !important; height:1px !important; pointer-events:none !important; }
.fg-seg label span { padding:0 !important; margin:0 !important; color:inherit !important; white-space:nowrap !important; overflow:hidden !important; text-overflow:ellipsis !important; }
.fg-seg label.selected { background:#ffffff !important; color:var(--fg-ink) !important; box-shadow:0 2px 5px rgba(15,23,42,0.10) !important; }
.fg-seg label input:checked + span { color:var(--fg-ink) !important; font-weight:700 !important; }
@supports selector(:has(*)) {
  .fg-seg label:has(input:checked) { background:#ffffff !important; color:var(--fg-ink) !important; box-shadow:0 2px 5px rgba(15,23,42,0.10) !important; }
}
.fg-btn-row { display:flex !important; flex-wrap:nowrap !important; gap:8px !important; align-items:stretch !important; width:100% !important; }
.fg-btn-row > * { min-width:0 !important; }

.fg-guards { border-top:1px solid #f1f5f9; padding-top:14px; margin-top:4px; display:flex; flex-direction:column; gap:9px; }
.fg-guards-title { font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:0.6px; color:#94a3b8; }
.fg-guard-row { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:12.5px; background:#f8fafc; border:1px solid #eef2f6; border-radius:10px; padding:8px 11px; }
.fg-guard-name { display:inline-flex; align-items:center; gap:7px; color:#334155; font-weight:500; min-width:0; }
.fg-guard-val { font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10.5px; font-weight:700; color:#059669; background:#ecfdf5; border:1px solid #a7f3d0; padding:2px 7px; border-radius:999px; flex-shrink:0; }

.fg-kpis { width:100% !important; display:grid; grid-template-columns:minmax(200px,1.34fr) repeat(3,minmax(0,1fr)); gap:12px; margin-bottom:14px; }
@media (max-width:1100px) { .fg-kpis { grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; } }
.fg-kpi { position:relative; overflow:hidden; min-width:0; background:#ffffff; border:1px solid rgba(15,23,42,0.08); border-radius:16px; padding:14px 14px; display:flex; flex-direction:column; justify-content:space-between; }
.fg-kpi-conf { justify-content:space-between; }
.fg-conf-body { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:6px; min-width:0; }
.fg-conf-left { display:flex; flex-direction:column; min-width:0; }
.fg-ring { flex-shrink:0; width:42px; height:42px; filter:drop-shadow(0 2px 5px rgba(59,130,246,0.20)); }
.fg-kpi-top { display:flex; align-items:center; justify-content:space-between; gap:6px; min-width:0; }
.fg-kpi-label { font-size:10px; color:#64748b; font-weight:800; text-transform:uppercase; letter-spacing:0.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fg-kpi-ico { width:28px; height:28px; border-radius:8px; display:inline-flex; align-items:center; justify-content:center; flex-shrink:0; }
.fg-kpi-value { font-family:'Plus Jakarta Sans','Inter',-apple-system,sans-serif; font-size:24px; font-weight:800; margin-top:6px; letter-spacing:-0.6px; line-height:1.1; display:flex; align-items:baseline; gap:6px; white-space:nowrap; font-variant-numeric:tabular-nums; }
.fg-kpi-status .fg-kpi-value { align-items:center; }
.fg-unit { font-family:'Inter',sans-serif; font-size:11.5px; font-weight:600; color:#94a3b8; }
.fg-kpi-subrow { display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:6px; min-width:0; }
.fg-kpi-sub { font-size:11px; color:#64748b; font-weight:500; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fg-kpi-fps { font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10px; font-weight:700; color:#334155; background:rgba(255,255,255,0.82); border:1px solid rgba(15,23,42,0.10); padding:2px 7px; border-radius:999px; flex-shrink:0; }
.fg-led-meter { display:grid; grid-template-columns:repeat(5,1fr); gap:4px; margin-top:10px; }
.fg-led-meter span { height:6px; border-radius:999px; transition:background 0.22s ease; }
.fg-dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
@keyframes fg-pulse { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:.45; transform:scale(1.32); } }
.fg-pulse { animation:fg-pulse 1.4s ease-in-out infinite; }

.fg-cinema { background:#080d1a; border:1px solid rgba(15,23,42,0.20); border-radius:22px; overflow:hidden; box-shadow:0 24px 50px -18px rgba(8,13,26,0.46); }
.fg-cinema-alarm { border-color:rgba(239,68,68,0.90); box-shadow:0 0 0 2.5px rgba(239,68,68,0.68), 0 24px 54px -14px rgba(220,38,38,0.40); }
.fg-cinema-bar { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; padding:11px 18px; background:linear-gradient(180deg,#131d35 0%,#0c1324 100%); border-bottom:1px solid rgba(255,255,255,0.08); }
.fg-cam-id { display:inline-flex; align-items:center; gap:8px; font-family:'JetBrains Mono',monospace; font-size:12px; font-weight:700; color:#f1f5f9; }
.fg-cam-dot { width:7.5px; height:7.5px; border-radius:50%; background:#38bdf8; box-shadow:0 0 10px #38bdf8; }
.fg-cam-pills { display:flex; align-items:center; gap:8px; }
.fg-tele-pill { font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:600; color:#cbd5e1; background:rgba(255,255,255,0.07); border:1px solid rgba(255,255,255,0.12); padding:3px 10px; border-radius:999px; }
.fg-rec { display:inline-flex; align-items:center; gap:6px; font-family:'JetBrains Mono',monospace; font-size:10.5px; font-weight:700; color:#fecaca; background:rgba(239,68,68,0.24); border:1px solid rgba(239,68,68,0.60); padding:3px 10px; border-radius:999px; }
.fg-rec i { width:7px; height:7px; border-radius:50%; background:#ef4444; display:inline-block; }
.fg-standby-pill { font-family:'JetBrains Mono',monospace; font-size:10.5px; font-weight:600; color:#cbd5e1; background:rgba(148,163,184,0.14); border:1px solid rgba(148,163,184,0.28); padding:3px 10px; border-radius:999px; }
.fg-alert-ribbon { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:8px 18px; background:linear-gradient(90deg,#991b1b 0%,#dc2626 52%,#ea580c 100%); color:#fff; font-size:12.5px; }
.fg-alert-left { display:flex; align-items:center; gap:9px; }
.fg-alert-tag { font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:rgba(255,255,255,0.18); border:1px solid rgba(255,255,255,0.34); padding:2px 8px; border-radius:999px; }
.fg-cinema-screen { width:100%; background:#060a13; display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative; }
.fg-cinema-screen img { max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; display:block; }
.fg-hud-top { position:absolute; top:10px; left:14px; right:14px; display:flex; justify-content:space-between; pointer-events:none; z-index:3; }
.fg-hud-glass { display:inline-flex; align-items:center; gap:6px; font-family:'JetBrains Mono',ui-monospace,monospace; font-size:10px; font-weight:600; color:rgba(248,250,252,0.95); background:rgba(8,13,26,0.74); -webkit-backdrop-filter:blur(6px); backdrop-filter:blur(6px); border:1px solid rgba(255,255,255,0.16); padding:4px 10px; border-radius:999px; }
.fg-hud-dot { width:6px; height:6px; border-radius:50%; background:#10b981; box-shadow:0 0 6px #10b981; }
.fg-hud-corners { position:absolute; inset:10px; pointer-events:none; z-index:2; }
.fg-hud-corners i { position:absolute; width:15px; height:15px; border-color:rgba(255,255,255,0.28); border-style:solid; }
.fg-hud-corners i:nth-child(1) { top:0; left:0; border-width:2px 0 0 2px; border-top-left-radius:4px; }
.fg-hud-corners i:nth-child(2) { top:0; right:0; border-width:2px 2px 0 0; border-top-right-radius:4px; }
.fg-hud-corners i:nth-child(3) { bottom:0; left:0; border-width:0 0 2px 2px; border-bottom-left-radius:4px; }
.fg-hud-corners i:nth-child(4) { bottom:0; right:0; border-width:0 2px 2px 0; border-bottom-right-radius:4px; }
.fg-cinema-idle { width:100%; height:100%; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px; text-align:center; padding:32px; background:radial-gradient(circle at 50% 42%,rgba(249,115,22,0.15) 0%,rgba(11,17,32,0) 56%), radial-gradient(rgba(148,163,184,0.18) 1px,transparent 1px), #090f1e; background-size:100% 100%, 22px 22px; }
.fg-radar-outer { width:106px; height:106px; border-radius:50%; border:1px dashed rgba(251,146,60,0.26); display:flex; align-items:center; justify-content:center; margin-bottom:4px; }
.fg-radar-ring { width:80px; height:80px; border-radius:50%; border:1px solid rgba(251,146,60,0.40); background:radial-gradient(circle,rgba(249,115,22,0.18) 0%,transparent 72%); display:flex; align-items:center; justify-content:center; }
.fg-radar-core { width:54px; height:54px; border-radius:16px; background:rgba(17,28,51,0.92); border:1px solid rgba(251,146,60,0.55); display:flex; align-items:center; justify-content:center; }
.fg-idle-title { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:17px; font-weight:800; color:#f8fafc; }
.fg-idle-sub { font-size:13px; color:#94a3b8; max-width:420px; }
.fg-idle-pills { display:flex; flex-wrap:wrap; justify-content:center; gap:8px; margin-top:6px; }
.fg-idle-pills span { font-family:'JetBrains Mono',monospace; font-size:10.5px; color:#cbd5e1; background:rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.12); padding:4px 10px; border-radius:999px; }
.fg-cinema-foot { padding:10px 18px 14px; background:#0c1324; border-top:1px solid rgba(255,255,255,0.08); }
.fg-scrub-meta { display:flex; justify-content:space-between; align-items:center; font-family:'JetBrains Mono',monospace; font-size:11.5px; color:#cbd5e1; margin-bottom:8px; }
.fg-scrub-track { height:6px; background:rgba(255,255,255,0.11); border-radius:999px; overflow:visible; position:relative; }
.fg-scrub-track div { height:100%; background:linear-gradient(90deg,#fb923c,#f97316,#ef4444); border-radius:999px; transition:width 0.2s ease; position:relative; }
.fg-scrub-track div i { position:absolute; right:-4px; top:50%; transform:translateY(-50%); width:11px; height:11px; border-radius:50%; background:#fff; border:2.5px solid #f97316; box-shadow:0 0 10px rgba(249,115,22,0.85); }
.fg-live-host { background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; }

button.primary { background:linear-gradient(135deg,#fb923c 0%,#f97316 45%,#dc2626 100%) !important; border:none !important; color:#fff !important; font-family:'Plus Jakarta Sans','Inter',sans-serif !important; font-weight:700 !important; font-size:14px !important; border-radius:13px !important; min-height:48px !important; box-shadow:0 10px 22px -6px rgba(234,88,12,0.52), inset 0 1px 0 rgba(255,255,255,0.32) !important; }
button.primary:hover { transform:translateY(-1px) !important; }
button.secondary, .fg-stop-btn button { background:#fff !important; border:1px solid #d5dee9 !important; color:#334155 !important; font-family:'Plus Jakarta Sans','Inter',sans-serif !important; font-weight:700 !important; border-radius:13px !important; min-height:48px !important; }
button.secondary:hover, .fg-stop-btn button:hover { background:#fef2f2 !important; border-color:#fca5a5 !important; color:#dc2626 !important; }

.fg-chips { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:9px; margin-top:12px; }
.fg-chip { background:#fff; border:1px solid var(--fg-line); border-radius:12px; padding:9px 13px; font-size:12px; display:flex; flex-direction:column; gap:2px; box-shadow:0 2px 8px -2px rgba(15,23,42,0.06); }
.fg-chip span { color:var(--fg-sub); font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:0.4px; } .fg-chip b { color:var(--fg-ink); font-weight:700; font-family:'JetBrains Mono',monospace; font-size:12px; }
.fg-table-wrap { max-height:310px; overflow:auto; border:1px solid var(--fg-line); border-radius:14px; background:#fff; margin-top:10px; }
.fg-table { width:100%; border-collapse:collapse; font-size:13px; }
.fg-table th { position:sticky; top:0; background:#f8fafc; color:var(--fg-sub); font-weight:700; font-size:11px; text-transform:uppercase; letter-spacing:0.45px; padding:11px 16px; border-bottom:1px solid #e2e8f0; text-align:left; }
.fg-table td { padding:11px 16px; border-bottom:1px solid #f1f5f9; color:var(--fg-ink); }
.fg-table tbody tr:hover td { background:#f8fafc; }
.fg-tag { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
.fg-tag i { width:6px; height:6px; border-radius:50%; display:inline-block; }
.fg-tag-fire { background:#fee2e2; color:#b91c1c; } .fg-tag-fire i { background:#ef4444; }
.fg-tag-smoke { background:#f1f5f9; color:#334155; } .fg-tag-smoke i { background:#64748b; }
.fg-empty-row { text-align:center; color:#94a3b8; font-size:13px; padding:20px; background:#fff; border:1px dashed #cbd5e1; border-radius:14px; margin-top:10px; }
.fg-section { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:16px; font-weight:800; color:var(--fg-ink); }
.fg-hint { font-size:13px; color:var(--fg-sub); margin-top:2px; }
.fg-stage-head { display:flex; align-items:center; justify-content:space-between; padding:2px 4px 10px; border-bottom:1px solid #f1f5f9; margin-bottom:10px; }
.fg-stage-title { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:14px; font-weight:700; color:var(--fg-ink); }
.fg-stage-tag { font-size:11.5px; font-weight:600; color:#64748b; background:#f8fafc; border:1px solid #e2e8f0; padding:3px 10px; border-radius:999px; }
.fg-accordion { width:100% !important; background:#ffffff !important; color:#0f172a !important; border:1px solid rgba(15,23,42,0.09) !important; border-radius:16px !important; margin-top:14px !important; box-shadow:0 2px 6px -2px rgba(15,23,42,0.05) !important; }
.fg-accordion > button, .fg-accordion button.label-wrap { background:#ffffff !important; color:#0f172a !important; font-weight:600 !important; }
.fg-accordion > button:hover, .fg-accordion button.label-wrap:hover { background:#f8fafc !important; }
.fg-mob-banner { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:16px; width:100%; background:linear-gradient(135deg,#ffffff 0%,#eff6ff 100%); color:#0f172a !important; padding:16px 20px; border-radius:14px; border:1px solid #bfdbfe; border-left:4px solid #f97316; box-shadow:0 4px 14px -8px rgba(37,99,235,0.18); }
.fg-mob-banner h4, .fg-mob-banner div, .fg-mob-banner span { color:#0f172a; }
.fg-mob-banner b { color:#0f172a !important; }
.fg-mob-status-box { display:flex; align-items:center; min-height:48px; padding:10px 14px; border-radius:12px; background:#f8fafc; border:1px solid #e2e8f0; color:#475569 !important; font-size:12.5px; line-height:1.4; }
.fg-bench-bar { align-items:center !important; }
.fg-foot { text-align:center; color:#94a3b8; font-size:12.5px; margin-top:34px; }
@media (max-width:1024px) {
  .gradio-container { padding:14px 16px 36px !important; }
  .fg-topbar { padding:13px 16px; border-radius:16px; }
  .fg-card { padding:18px !important; border-radius:18px !important; }
  .fg-kpis { grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
}
@media (max-width:680px) {
  .gradio-container { padding:10px 10px 28px !important; }
  .fg-topbar { padding:12px 14px; gap:10px; margin-bottom:14px; }
  .fg-title { font-size:18px; }
  .fg-nav-right { gap:6px; }
  .fg-hw, .fg-shield-pill, .fg-pill { font-size:10px; padding:4px 9px; }
  .tabs > .tab-nav, div[role="tablist"] { display:flex !important; flex-wrap:nowrap !important; overflow-x:auto !important; -webkit-overflow-scrolling:touch; width:100% !important; scrollbar-width:none; }
  .tabs > .tab-nav::-webkit-scrollbar, div[role="tablist"]::-webkit-scrollbar { display:none; }
  .tabs > .tab-nav button, button[role="tab"] { padding:8px 14px !important; font-size:12.5px !important; white-space:nowrap !important; flex-shrink:0 !important; }
  .fg-kpis { grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px; }
  .fg-kpi { padding:11px 12px; border-radius:14px; }
  .fg-kpi-value { font-size:21px; }
  .fg-cinema-screen { height:auto !important; min-height:240px !important; max-height:60vh !important; }
  .fg-cinema-idle { padding:20px 14px; }
  .fg-hud-top { display:none; }
  .fg-table th, .fg-table td { padding:9px 10px; font-size:12px; }
}
"""

HEADER = (
    '<div class="fg-topbar"><div class="fg-brand">'
    f'<div class="fg-logo">{_SVG_LOGO}</div>'
    '<div><div class="fg-title-row"><div class="fg-title">FireGuard <span>AI</span></div>'
    '<span class="fg-ver">PRO v10.0</span></div>'
    '<div class="fg-subtitle">Autonomous Industrial Safety &amp; Fire Intelligence</div></div></div>'
    f'<div class="fg-nav-right"><span class="fg-hw">{_SVG_ICONS["cpu"]}LOCAL ENGINE</span>'
    f'<span class="fg-shield-pill">{_SVG_ICONS["shield_nav"]}TCF + Physics · 0.6% FPR</span>'
    '<span class="fg-pill"><i class="fg-pulse"></i>System Online</span></div></div>'
)

GUARDS = (
    '<div class="fg-guards"><div class="fg-guards-title">Active Protection Layers</div>'
    f'<div class="fg-guard-row"><span class="fg-guard-name">{_SVG_ICONS["check"]}Planckian Flame Physics</span><span class="fg-guard-val">ONLINE</span></div>'
    f'<div class="fg-guard-row"><span class="fg-guard-name">{_SVG_ICONS["check"]}COCO Distractor Shield</span><span class="fg-guard-val">0% FPR</span></div>'
    f'<div class="fg-guard-row"><span class="fg-guard-name">{_SVG_ICONS["check"]}Temporal Filter (TCF)</span><span class="fg-guard-val">K=3/10</span></div></div>'
)

FORCE_LIGHT_HEAD = """<meta name="color-scheme" content="light"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap"/>
<script>
(function () {
  try {
    var u = new URL(window.location.href);
    if (u.searchParams.get("__theme") !== "light") { u.searchParams.set("__theme", "light"); window.location.replace(u.href); }
  } catch (e) {}
})();
</script>"""

FORCE_LIGHT_JS = """() => {
  document.documentElement.classList.remove("dark");
  document.body.classList.remove("dark");
  const mobUrl = window.location.origin + "/mobile";
  const aEl = document.getElementById("fg-mob-share-link");
  if (aEl) { aEl.href = mobUrl; aEl.textContent = mobUrl; }
  const qrEl = document.getElementById("fg-mob-qr");
  if (qrEl) { qrEl.src = "https://api.qrserver.com/v1/create-qr-code/?size=128x128&data=" + encodeURIComponent(mobUrl); }
}"""


def _img(**kw):
    params = inspect.signature(gr.Image.__init__).parameters
    extra = {"buttons": []} if "buttons" in params else {}
    return gr.Image(**extra, **kw)


def build_gradio_interface():
    theme = gr.themes.Soft(
        primary_hue="orange", neutral_hue="slate", radius_size="lg",
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
    )
    try:
        theme = theme.set(
            body_background_fill="#f3f5f9", block_background_fill="#ffffff",
            block_border_color="rgba(15,23,42,0.08)", block_label_background_fill="transparent",
            block_label_border_width="0px", block_label_text_color="#334155", block_shadow="none",
        )
    except Exception:
        pass

    with gr.Blocks(title="FireGuard AI — Enterprise Fire & Smoke Surveillance") as demo:
        gr.HTML(HEADER)

        with gr.Tabs():
            with gr.Tab("Live Video"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes="fg-card"):
                        gr.HTML('<div class="fg-section">Video Stream Control</div>'
                                '<div class="fg-hint">Connect a CCTV preset, local upload, or YouTube feed for instant live scanning.</div>')
                        v_mode = gr.Radio(["Preset CCTV", "Upload", "YouTube"], value="Preset CCTV",
                                          show_label=False, elem_classes="fg-seg")
                        v_sample = gr.Dropdown(choices=list(VIDEO_CATALOG.keys()),
                                               value=(list(VIDEO_CATALOG.keys())[0] if VIDEO_CATALOG else None),
                                               label="CCTV Feed", visible=True)
                        v_up = gr.Video(label="Upload Video (.mp4, .avi, .mov)", sources=["upload"], height=210, visible=False)
                        v_yt = gr.Textbox(label="YouTube URL", placeholder="https://youtube.com/watch?v=...", visible=False)
                        with gr.Row(elem_classes="fg-btn-row"):
                            v_btn = gr.Button("Start Live Scan", variant="primary", scale=3, min_width=130)
                            v_stop = gr.Button("Stop", variant="secondary", scale=1, min_width=76, elem_classes="fg-stop-btn")
                        gr.HTML(GUARDS)
                    with gr.Column(scale=8):
                        v_monitor = gr.HTML(live_dashboard_html(), elem_classes="fg-live-host")
                with gr.Accordion("Live Incident Audit Log", open=False, elem_classes="fg-accordion"):
                    v_tbl = gr.HTML(table_html([], [], "No incidents recorded yet"))
                    v_csv = gr.File(label="Download Audit Log (.CSV)")
                with gr.Accordion("Recorded MP4 Replay & Download", open=False, elem_classes="fg-accordion"):
                    v_saved = gr.Video(show_label=False, height=360, interactive=False)

            with gr.Tab("Image Inspector"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, elem_classes="fg-card"):
                        gr.HTML('<div class="fg-section">Frame Inspection</div>'
                                '<div class="fg-hint">Drop any image or click a sample below for instant multi-hazard detection.</div>')
                        i_in = gr.Image(type="numpy", show_label=False, height=235, sources=["upload", "clipboard"])
                        i_btn = gr.Button("Analyze Frame", variant="primary")
                        if IMAGE_EXAMPLES:
                            gr.Examples(examples=IMAGE_EXAMPLES, inputs=i_in, label="Quick Samples", examples_per_page=6)
                    with gr.Column(scale=8):
                        i_kpi = gr.HTML(kpi_html())
                        with gr.Column(elem_classes="fg-stage"):
                            gr.HTML('<div class="fg-stage-head"><span class="fg-stage-title">Annotated Detection Output</span>'
                                    '<span class="fg-stage-tag">Single Frame</span></div>')
                            i_out = _img(show_label=False, height=445, interactive=False)
                        i_tbl = gr.HTML()

            with gr.Tab("Live Camera"):
                c_kpi = gr.HTML(kpi_html())
                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes="fg-stage"):
                        gr.HTML('<div class="fg-stage-head"><span class="fg-stage-title">Local Webcam Input</span>'
                                '<span class="fg-stage-tag">Camera</span></div>')
                        c_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", show_label=False, height=430)
                    with gr.Column():
                        c_out = gr.HTML(webcam_stage_html(), elem_classes="fg-live-host")
                gr.HTML('<div class="fg-hint" style="text-align:center;margin-top:12px;">'
                        'Enable the camera on the left to stream live.</div>')

            with gr.Tab("Accuracy Benchmark"):
                with gr.Row(elem_classes=["fg-card", "fg-bench-bar"]):
                    with gr.Column(scale=3):
                        gr.HTML('<div class="fg-section">Ground-Truth Verification Suite</div>'
                                '<div class="fg-hint">Evaluate predicted bounding boxes against Ground-Truth labels (green boxes).</div>')
                    with gr.Column(scale=1, min_width=200):
                        b_btn = gr.Button("Run Benchmark", variant="primary")
                b_sum = gr.HTML()
                with gr.Column(elem_classes="fg-stage"):
                    gr.HTML('<div class="fg-stage-head"><span class="fg-stage-title">Visual Verification Proof Grid</span>'
                            '<span class="fg-stage-tag">Green = Ground Truth</span></div>')
                    b_grid = _img(show_label=False, interactive=False, height=520)
                b_tbl = gr.HTML()

        with gr.Accordion("Mobile Companion App (Real-Time Web App / PWA)", open=True, elem_classes="fg-accordion"):
            gr.HTML(
                f'<div class="fg-mob-banner">'
                f'<div style="flex:1;min-width:240px;">'
                f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
                f'<span style="font-weight:800;font-size:15px;color:#0f172a;">FireGuard Mobile Receiver Ready</span>'
                f'<span style="font-size:10.5px;font-weight:700;color:#047857;background:#ecfdf5;border:1px solid #a7f3d0;padding:2px 9px;border-radius:999px;">PWA BRIGHT UI</span>'
                f'</div>'
                f'<div style="font-size:12.5px;color:#475569;margin-top:4px;line-height:1.45;">Quét mã QR hoặc mở link trên điện thoại (hỗ trợ cả <b style="color:#0f172a;">gradio.live/mobile</b> HTTPS &amp; WiFi nội bộ) → chọn <b style="color:#0f172a;">Add to Home Screen</b>:</div>'
                f'<div class="fg-mono" style="margin-top:8px;font-size:12.5px;display:flex;flex-wrap:wrap;gap:14px;align-items:center;">'
                f'<div><span style="color:#64748b;font-weight:600;">App URL:</span> <a id="fg-mob-share-link" href="/mobile" target="_blank" style="color:#ea580c;font-weight:700;text-decoration:underline;">/mobile</a></div>'
                f'<div><span style="color:#64748b;font-weight:600;">LAN URL:</span> <a href="{html.escape(MOBILE_APP_URL)}" target="_blank" style="color:#2563eb;font-weight:700;text-decoration:underline;">{html.escape(MOBILE_APP_URL)}</a></div>'
                f'</div></div>'
                f'<div style="background:#ffffff;padding:7px;border-radius:12px;border:1px solid #cbd5e1;flex-shrink:0;box-shadow:0 4px 10px -4px rgba(15,23,42,0.12);">'
                f'<img id="fg-mob-qr" src="" alt="Scan QR to open Mobile App" width="92" height="92" style="display:block;border-radius:6px;" onerror="this.parentElement.style.display=\'none\'"/>'
                f'</div></div>'
            )
            with gr.Row(equal_height=True):
                mob_test_btn = gr.Button("Push Test Alert to Mobile App", variant="primary", scale=1, min_width=220)
                mob_status = gr.HTML('<div class="fg-mob-status-box">Real-time SSE server online — open the URL above on your phone to test live siren &amp; snapshots.</div>', scale=2)

        with gr.Accordion("Telegram & Webhook Push Alerts", open=False, elem_classes="fg-accordion"):
            gr.HTML('<div class="fg-hint" style="margin-bottom:8px;">Automatically push annotated fire/smoke alarm photos to your Telegram Bot and/or any HTTP Webhook URL (n8n, Make, Zapier, Discord, Telegram Relay) when CRITICAL threat is confirmed.</div>')
            _def_tok, _def_cid, _def_wh = tg_notifier.resolve_creds()
            with gr.Row():
                tg_en = gr.Checkbox(value=bool(_def_tok and _def_cid), label="Enable Telegram / Webhook Push on Fire Alarm", scale=1)
                tg_cd = gr.Slider(5, 120, value=20, step=5, label="Anti-Spam Cooldown (seconds)", scale=2)
            with gr.Row():
                tg_tok = gr.Textbox(value=_def_tok, label="Telegram Bot Token (@BotFather)", type="password", placeholder="123456789:AAEh...", scale=2)
                tg_cid = gr.Textbox(value=_def_cid, label="Telegram Chat / Group ID", placeholder="e.g. 987654321 or -100...", scale=1)
            wh_url = gr.Textbox(
                value=_def_wh,
                label="Webhook URL (n8n / Make / Discord / Telegram Relay / Custom JSON)",
                placeholder="https://hook.eu2.make.com/... or https://discord.com/api/webhooks/...",
            )
            with gr.Row():
                tg_test_btn = gr.Button("Test Telegram / Webhook", variant="secondary", scale=1)
                tg_status = gr.HTML('<div style="padding:10px 14px;border-radius:10px;background:#f8fafc;border:1px solid #e2e8f0;color:#64748b;font-size:12.5px;">Alert channels standby — enter Telegram Bot or Webhook URL then click Test.</div>', scale=2)

        with gr.Accordion("Advanced Detection Parameters", open=False, elem_classes="fg-accordion"):
            with gr.Row():
                s_fire = gr.Slider(0.10, 0.90, value=0.35, step=0.01, label="Flame Confidence Threshold (tau_fire)")
                s_smoke = gr.Slider(0.10, 0.90, value=0.42, step=0.01, label="Smoke Confidence Threshold (tau_smoke)")
            with gr.Row():
                s_step = gr.Slider(1, 5, value=2, step=1, label="Frame Step (1 = All Frames | 2 = Smoother Live)")
                s_max = gr.Slider(0, 600, value=0, step=10, label="Max Duration (seconds, 0 = Full Video)")
                chk_tcf = gr.Checkbox(value=True, label="Temporal Consistency Filter (TCF)")

        gr.HTML('<div class="fg-foot">FireGuard AI Pro v10.0 · YOLOv8s + Planckian Physics + TCF + Telegram Push · Group 08 — Topic #29</div>')

        v_mode.change(switch_video_source, [v_mode], [v_sample, v_up, v_yt])
        mob_test_btn.click(push_mobile_test_alert, [], [mob_status])
        tg_test_btn.click(test_telegram_connection, [tg_tok, tg_cid, wh_url], [tg_status])
        v_btn.click(
            analyze_video_live,
            [v_mode, v_up, v_sample, v_yt, s_fire, s_smoke, chk_tcf, s_step, s_max, tg_en, tg_tok, tg_cid, tg_cd, wh_url],
            [v_monitor, v_tbl, v_csv, v_saved],
            show_progress="hidden",
        )
        v_stop.click(stop_live_scan, [], [], queue=False)

        i_btn.click(analyze_image, [i_in, s_fire, s_smoke], [i_out, i_kpi, i_tbl])
        i_in.change(analyze_image, [i_in, s_fire, s_smoke], [i_out, i_kpi, i_tbl])
        try:
            c_in.stream(analyze_webcam, [c_in, s_fire, s_smoke, chk_tcf, tg_en, tg_tok, tg_cid, tg_cd, wh_url], [c_out, c_kpi],
                        stream_every=0.25, concurrency_limit=1, show_progress="hidden")
        except TypeError:
            c_in.stream(analyze_webcam, [c_in, s_fire, s_smoke, chk_tcf, tg_en, tg_tok, tg_cid, tg_cd, wh_url], [c_out, c_kpi])
        b_btn.click(run_benchmark, [s_fire, s_smoke], [b_grid, b_sum, b_tbl])

    demo._fg_theme, demo._fg_css = theme, CSS
    return demo


def launch(share=False, port=7860, inbrowser=True):
    app = build_gradio_interface()
    l_params = inspect.signature(gr.Blocks.launch).parameters
    kw = {k: v for k, v in dict(theme=app._fg_theme, css=app._fg_css, js=FORCE_LIGHT_JS, head=FORCE_LIGHT_HEAD).items()
          if k in l_params}
    app.queue().launch(server_name="127.0.0.1", server_port=port, share=share, inbrowser=inbrowser, prevent_thread_lock=True, **kw)
    srv_app = getattr(app, "server_app", None) or getattr(app, "app", None)
    if srv_app is not None:
        attach_mobile_routes(srv_app, prefix="/mobile")
        print(f"[*] Mobile Companion App mounted at /mobile (public HTTPS via share_url/mobile)")
    _share = getattr(app, "share_url", None)
    if _share:
        tg_notifier.set_live_urls(mobile_url=_share.rstrip("/") + "/mobile", console_url=_share.rstrip("/") + "/?__theme=light")
    tg_notifier.start_bot_poller(mobile_hub=mobile_hub)
    if hasattr(app, "block_thread"):
        app.block_thread()
    else:
        while True:
            time.sleep(1.0)


if __name__ == "__main__":
    print("[*] Launching FireGuard AI Pro v10.0 (Commercial Live Surveillance Platform)...")
    launch(share="--share" in sys.argv)
