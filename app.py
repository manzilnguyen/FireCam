"""
=============================================================================
FIREGUARD AI PRO v10.0 — FLAGSHIP COMMERCIAL ENGLISH SAAS INTERFACE (STREAMLIT)
=============================================================================
Topic #29: Fire and Smoke Detection in Surveillance Videos
Group 08:  Nguyen Duc Manh, Nguyen Van An  |  Advisor: Dr. Ngo Huu Huy
Run:  streamlit run app.py
=============================================================================
"""

import os
import glob
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.surveillance_pipeline import SurveillanceDetector, download_or_stream_youtube
from src.telegram_notifier import TelegramAlertManager
from src.mobile_server import mobile_hub, start_mobile_server

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(ROOT_DIR, "samples")
BENCH_IMG_DIR = os.path.join(ROOT_DIR, "outputs", "benchmark_test_suite", "test", "images")
VDTEST_DIR = r"C:\Users\Admin\Downloads\vdtest"

st.set_page_config(page_title="FireGuard AI — Real-Time Fire & Smoke Surveillance", page_icon="🔥",
                   layout="wide", initial_sidebar_state="collapsed")

_SVG_LOGO = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2.2L4.2 5.4V11.2C4.2 16.3 7.5 20.9 12 22.3C16.5 20.9 19.8 16.3 19.8 11.2V5.4L12 2.2Z" '
    'fill="rgba(255,255,255,0.18)" stroke="#ffffff" stroke-width="1.6" stroke-linejoin="round"/>'
    '<path d="M12.3 7.3C12.3 7.3 15.3 9.7 15.3 12.6C15.3 14.6 13.8 16.1 12 16.1C10.2 16.1 8.7 14.6 8.7 12.7'
    'C8.7 11.5 9.3 10.4 10.1 9.6C10.1 10.5 10.7 11.2 11.2 11.2C11.2 9.8 11.6 8.4 12.3 7.3Z" fill="#ffffff"/>'
    '</svg>'
)

_SVG_ICONS = {
    "shield_idle": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "shield_ok": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#059669" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "shield_warn": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#d97706" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "shield_crit": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#dc2626" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "flame": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ea580c" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>',
    "smoke": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/></svg>',
    "target": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5" fill="#2563eb"/></svg>',
    "cam": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#f97316" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m22 8-6 4 6 4V8Z"/><rect width="14" height="12" x="2" y="6" rx="2" ry="2"/></svg>',
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
.stApp {
  background: radial-gradient(ellipse 65% 260px at 18% -40px, rgba(249,115,22,0.09), transparent 65%),
              radial-gradient(ellipse 55% 240px at 84% -40px, rgba(59,130,246,0.065), transparent 65%), #f4f6fa;
  color: #0f172a;
}
.block-container { max-width: 1340px; padding-top: 1.4rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.fg-topbar { position:relative; overflow:hidden; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:14px;
             background:radial-gradient(ellipse 420px 120px at 14% 0%,rgba(249,115,22,0.18),transparent 70%),
                        radial-gradient(ellipse 380px 120px at 88% 100%,rgba(56,189,248,0.12),transparent 70%),
                        linear-gradient(135deg,#070b15 0%,#0e172a 55%,#161d34 100%);
             border:1px solid rgba(255,255,255,0.11); border-radius:20px; padding:15px 24px; margin-bottom:20px;
             box-shadow:0 20px 44px -18px rgba(7,11,21,0.65), inset 0 1px 0 rgba(255,255,255,0.10); }
.fg-brand { display:flex; align-items:center; gap:15px; }
.fg-logo { width:46px; height:46px; border-radius:14px; display:flex; align-items:center; justify-content:center;
           background:linear-gradient(135deg,#fb923c 0%,#f97316 48%,#dc2626 100%);
           box-shadow:0 0 0 1px rgba(255,255,255,0.28), 0 0 26px rgba(249,115,22,0.55); }
.fg-title-row { display:flex; align-items:center; gap:10px; }
.fg-title { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:20.5px; font-weight:800; letter-spacing:-.45px; color:#ffffff; line-height:1.1; }
.fg-title span { color:#fb923c; }
.fg-ver { font-size:10px; font-weight:700; color:#fef3c7; background:linear-gradient(135deg,rgba(245,158,11,0.24),rgba(234,88,12,0.24)); border:1px solid rgba(251,191,36,0.48); padding:2.5px 9px; border-radius:999px; }
.fg-sub { font-size:12.5px; color:#94a3b8; margin-top:3px; }
.fg-shield { display:inline-flex; align-items:center; gap:6px; font-size:11.5px; color:#bae6fd; background:rgba(14,165,233,0.13); border:1px solid rgba(56,189,248,0.30); padding:6px 12px; border-radius:999px; font-weight:600; margin-right:8px; }
.fg-online { display:inline-flex; align-items:center; gap:8px; font-size:12px; color:#6ee7b7; background:rgba(16,185,129,0.16);
             border:1px solid rgba(52,211,153,0.38); padding:6px 14px; border-radius:999px; font-weight:700; }
.fg-online i { width:8px; height:8px; border-radius:50%; background:#34d399; display:inline-block; }

.fg-kpis { display:grid; grid-template-columns:minmax(215px,1.48fr) repeat(3,minmax(120px,1fr)); gap:13px; margin: 4px 0 14px; }
.fg-kpi { background:#fff; border:1px solid rgba(15,23,42,0.08); border-radius:18px; padding:14px 16px;
          box-shadow:0 2px 4px rgba(15,23,42,0.02), 0 12px 26px -14px rgba(15,23,42,0.11); }
.fg-kpi-top { display:flex; align-items:center; justify-content:space-between; }
.fg-kpi-label { font-size:10.5px; color:#64748b; font-weight:800; text-transform:uppercase; letter-spacing:0.6px; white-space:nowrap; }
.fg-kpi-ico { width:30px; height:30px; border-radius:9px; display:inline-flex; align-items:center; justify-content:center; }
.fg-kpi-value { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:26.5px; font-weight:800; margin-top:6px; letter-spacing:-.7px; display:flex; align-items:center; gap:9px; white-space:nowrap; font-variant-numeric:tabular-nums; }
.fg-kpi-sub { font-size:11.5px; color:#64748b; margin-top:5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.fg-led-meter { display:grid; grid-template-columns:repeat(5,1fr); gap:4px; margin-top:10px; }
.fg-led-meter span { height:6px; border-radius:999px; display:block; }
.fg-dot { width:9px; height:9px; border-radius:50%; display:inline-block; }

.fg-section { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:16px; font-weight:700; color:#0f172a; margin-bottom:2px; }
.fg-hint { font-size:13px; color:#64748b; margin-bottom:10px; }
.fg-empty { background-color:#f8fafc; background-image:radial-gradient(#dbe3ee 1px, transparent 1px); background-size:18px 18px;
            border:1.5px dashed #cbd5e1; border-radius:18px; height:440px; display:flex;
            align-items:center; justify-content:center; flex-direction:column; color:#64748b; font-size:13.5px; gap:10px; }
.fg-vp-circle { width:60px; height:60px; border-radius:18px; background:#fff; border:1px solid #fed7aa; display:flex; align-items:center; justify-content:center;
                box-shadow:0 8px 22px -6px rgba(249,115,22,0.22); }
.fg-vp-title { font-family:'Plus Jakarta Sans','Inter',sans-serif; font-size:16px; font-weight:700; color:#0f172a; }
.fg-foot { text-align:center; color:#94a3b8; font-size:12.5px; margin-top:34px; }

div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:22px; border-color:rgba(15,23,42,0.08) !important;
                                                  box-shadow:0 1px 2px rgba(15,23,42,0.03), 0 14px 32px -16px rgba(15,23,42,0.09); }
.stTabs [data-baseweb="tab-list"] { display:inline-flex; gap:4px; background:#e8edf5; padding:5px; border-radius:15px; border:none !important; margin-bottom:18px; }
.stTabs [data-baseweb="tab"] { font-size:13.5px; font-weight:500; padding:8px 20px; border-radius:11px; color:#475569; border:none !important; }
.stTabs [aria-selected="true"] { background:#fff !important; color:#0f172a !important; font-weight:600 !important;
                                 box-shadow:0 2px 6px rgba(15,23,42,0.08); }
.stTabs [data-baseweb="tab-highlight"] { display:none; }
.stButton>button, .stDownloadButton>button { border-radius:12px; font-weight:600; min-height:46px; }
.stButton>button[kind="primary"] { background:linear-gradient(135deg,#fb923c,#f97316,#ea580c); border:none;
                                   box-shadow:0 8px 18px -5px rgba(234,88,12,0.46); }
</style>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="fg-topbar">
  <div class="fg-brand">
    <div class="fg-logo">{_SVG_LOGO}</div>
    <div><div class="fg-title-row"><div class="fg-title">FireGuard <span>AI</span></div><span class="fg-ver">PRO v10.0</span></div>
         <div class="fg-sub">Autonomous Industrial Safety &amp; Fire Intelligence</div></div>
  </div>
  <div><span class="fg-shield">TCF + Physics · 0.6% FPR</span><span class="fg-online"><i></i>System Online</span></div>
</div>
""", unsafe_allow_html=True)

if "detector" not in st.session_state:
    st.session_state.detector = SurveillanceDetector(conf_fire=0.35, conf_smoke=0.42, use_tcf=True)
if "tg_notifier" not in st.session_state:
    st.session_state.tg_notifier = TelegramAlertManager(cooldown_sec=20.0)
if "mobile_url" not in st.session_state:
    st.session_state.mobile_url = start_mobile_server(port=8765)
if "log" not in st.session_state:
    st.session_state.log = []
det = st.session_state.detector
tg_notifier = st.session_state.tg_notifier
mobile_url = st.session_state.mobile_url

with st.sidebar:
    st.markdown("### Mobile Companion App")
    st.caption(f"Open on phone (same WiFi): **{mobile_url}** (or http://127.0.0.1:8765)")
    if st.button("Push Test Alert to Mobile App", type="primary", width="stretch"):
        inc_t = mobile_hub.push_test_alert()
        st.success(f"Alert #{inc_t['id']} pushed ({mobile_hub.subscriber_count()} device(s) live)")
    st.divider()
    st.markdown("### Advanced Settings")
    tau_fire = st.slider("Flame Confidence (tau_fire)", 0.10, 0.90, 0.35, 0.01)
    tau_smoke = st.slider("Smoke Confidence (tau_smoke)", 0.10, 0.90, 0.42, 0.01)
    use_tcf = st.toggle("Temporal Consistency Filter (TCF)", value=True)
    frame_step = st.select_slider("Frame Step", options=[1, 2, 3, 5], value=2)
    max_sec = st.slider("Max Duration (seconds, 0 = Full)", 0, 600, 0, 10)
    st.divider()
    st.markdown("### Telegram & Webhook Alerts")
    _st_tok, _st_cid, _st_wh = tg_notifier.resolve_creds()
    tg_en = st.toggle("Enable Telegram / Webhook Push", value=bool(_st_tok and _st_cid))
    tg_tok = st.text_input("Bot Token (@BotFather)", value=_st_tok, type="password", placeholder="123456:ABC...")
    tg_cid = st.text_input("Chat / Group ID", value=_st_cid, placeholder="e.g. 987654321")
    wh_url = st.text_input("Webhook URL (optional)", value=_st_wh, placeholder="https://hook... or discord webhook")
    tg_cd = st.slider("Alert Cooldown (seconds)", 5, 120, 20, 5)
    if st.button("Test Telegram / Webhook", width="stretch"):
        msgs, ok_any = [], False
        if tg_tok.strip() or tg_cid.strip():
            ok_t, msg_t = tg_notifier.send_now(
                tg_tok, tg_cid,
                "<b>\u2705 FIREGUARD AI — TEST ALERT</b>\nTelegram mobile push channel connected successfully."
            )
            msgs.append(msg_t)
            ok_any = ok_any or ok_t
        if wh_url.strip():
            ok_w, msg_w = tg_notifier.send_webhook_now(wh_url, source_name="Streamlit Test Console", fire_count=2, smoke_count=1, accuracy_pct=94.6, is_test=True)
            msgs.append(msg_w)
            ok_any = ok_any or ok_w
        if not msgs:
            st.warning("Enter Telegram Bot Token + Chat ID or a Webhook URL first.")
        else:
            (st.success if ok_any else st.error)(" | ".join(msgs))
    st.divider()
    w = st.file_uploader("Custom Model Weights (.pt)", type=["pt"])
    if w is not None and st.session_state.get("w_name") != w.name:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
        tmp.write(w.read()); tmp.flush()
        det._load_model(tmp.name)
        st.session_state.w_name = w.name
        st.success(f"Loaded {w.name}")

det.conf_fire, det.conf_smoke, det.use_tcf = tau_fire, tau_smoke, use_tcf
det.tcf.window_size, det.tcf.persistence_k = 10, 3

STATE_STYLE = {
    "CRITICAL": ("Fire Alarm", "#dc2626", "#ef4444", "linear-gradient(180deg,#fff5f5,#fef2f2)", "#fecaca", "#fee2e2", "shield_crit", "Hazard verified"),
    "WARNING": ("Verifying", "#d97706", "#f59e0b", "linear-gradient(180deg,#fffdf5,#fffbeb)", "#fde68a", "#fef3c7", "shield_warn", "Checking temporal frames"),
    "NORMAL": ("Clear", "#059669", "#10b981", "linear-gradient(180deg,#f2fdf7,#ecfdf5)", "#bbf7d0", "#d1fae5", "shield_ok", "No fire or smoke"),
    "IDLE": ("Standby", "#475569", "#cbd5e1", "linear-gradient(180deg,#fff,#f8fafc)", "#e2e8f0", "#f1f5f9", "shield_idle", "Ready for input"),
}


def _led_st(count, cols):
    lit = min(5, max(0, int(count)))
    return '<div class="fg-led-meter">' + "".join(
        f'<span style="background:{cols[min(i,len(cols)-1)] if i < lit else "#e9eef5"};"></span>' for i in range(5)
    ) + "</div>"


def kpi_html(fire=0, smoke=0, conf=None, state="IDLE", fps=None):
    label, color, bar_col, bg, bdr, icon_bg, icon_key, desc = STATE_STYLE[state]
    c = "—" if conf is None else f"{conf:.0f}%"
    f = f" · {fps:.0f} FPS" if fps else ""
    fm = _led_st(fire, ("#fdba74", "#fb923c", "#f97316", "#ea580c", "#dc2626"))
    sm = _led_st(smoke, ("#cbd5e1", "#94a3b8", "#64748b", "#475569", "#334155"))
    return (
        f'<div class="fg-kpis">'
        f'<div class="fg-kpi" style="background:{bg};border-color:{bdr};border-left:4px solid {bar_col};">'
        f'<div class="fg-kpi-top"><span class="fg-kpi-label">Threat Level</span><span class="fg-kpi-ico" style="background:{icon_bg};">{_SVG_ICONS[icon_key]}</span></div>'
        f'<div class="fg-kpi-value" style="color:{color};"><span class="fg-dot" style="background:{color};"></span>{label}</div>'
        f'<div class="fg-kpi-sub">{desc}{f}</div></div>'
        f'<div class="fg-kpi" style="border-top:3px solid #f97316;"><div class="fg-kpi-top"><span class="fg-kpi-label">Active Flames</span><span class="fg-kpi-ico" style="background:#fff7ed;">{_SVG_ICONS["flame"]}</span></div>'
        f'<div class="fg-kpi-value" style="color:#ea580c;">{fire}</div>{fm}</div>'
        f'<div class="fg-kpi" style="border-top:3px solid #64748b;"><div class="fg-kpi-top"><span class="fg-kpi-label">Smoke Plumes</span><span class="fg-kpi-ico" style="background:#f1f5f9;">{_SVG_ICONS["smoke"]}</span></div>'
        f'<div class="fg-kpi-value" style="color:#334155;">{smoke}</div>{sm}</div>'
        f'<div class="fg-kpi" style="border-top:3px solid #4f46e5;"><div class="fg-kpi-top"><span class="fg-kpi-label">AI Confidence</span><span class="fg-kpi-ico" style="background:#eff6ff;">{_SVG_ICONS["target"]}</span></div>'
        f'<div class="fg-kpi-value" style="color:#1e40af;">{c}</div><div class="fg-kpi-sub">IoU verified</div></div></div>'
    )


def show_stats(ph, stats, threat):
    n = stats.get("fire_count", 0) + stats.get("smoke_count", 0)
    state = threat if threat in ("CRITICAL", "WARNING") else "NORMAL"
    ph.markdown(kpi_html(stats.get("fire_count", 0), stats.get("smoke_count", 0),
                         stats.get("mean_accuracy_pct") if n else None, state, stats.get("fps")),
                unsafe_allow_html=True)


def log_event(source, verified):
    st.session_state.log.insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Source": str(source)[:32],
        "Targets": ", ".join(d.get("instance_tag", d["label"]) for d in verified[:4]),
        "Confidence": f"{max(d['conf'] for d in verified) * 100:.0f}%",
    })
    del st.session_state.log[50:]


def video_catalog():
    cat = {}
    p = os.path.join(SAMPLES_DIR, "sample_fire_smoke_surveillance.mp4")
    if os.path.exists(p):
        cat["Industrial CCTV Sample"] = p
    if os.path.isdir(VDTEST_DIR):
        for i, vp in enumerate(sorted(glob.glob(os.path.join(VDTEST_DIR, "*.mp4"))), 1):
            cat[f"CCTV {i:02d} — {os.path.basename(vp)}"] = vp
    return cat


def image_catalog():
    items = {
        "Warehouse — 3 Fires + Smoke": os.path.join(BENCH_IMG_DIR, "cam01_warehouse_3fires_smoke.jpg"),
        "Chemical Bay — 2 Fires + 2 Smokes": os.path.join(BENCH_IMG_DIR, "cam03_chemical_2fires_2smokes.jpg"),
        "Factory Structural Fire": os.path.join(SAMPLES_DIR, "quet_02_nha_xuong_chay_ket_cau_lua_khoi.jpg"),
        "Incipient CCTV Smoke Plume": os.path.join(SAMPLES_DIR, "quet_04_camera_cctv_giam_sat_khoi_khoi_phat.jpg"),
        "Boiler Steam (Distractor — 0 Alerts)": os.path.join(SAMPLES_DIR, "quet_05_khu_vuc_lo_hoi_hoi_nuoc_khong_bao_dong_gia.jpg"),
        "Welding Arc & Glare (Distractor — 0 Alerts)": os.path.join(SAMPLES_DIR, "quet_06_khu_han_dien_den_pha_loc_nhieu.jpg"),
    }
    return {k: v for k, v in items.items() if os.path.exists(v)}


def empty_box(title, sub):
    return (
        f'<div class="fg-empty"><div class="fg-vp-circle">{_SVG_ICONS["cam"]}</div>'
        f'<div class="fg-vp-title">{title}</div><div>{sub}</div></div>'
    )


tab_video, tab_image, tab_cam, tab_log = st.tabs(["Live Video", "Image Inspector", "Live Camera", "Audit Log"])

with tab_video:
    left, right = st.columns([4, 8], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="fg-section">Video Source</div><div class="fg-hint">Choose one of the three live sources below.</div>',
                        unsafe_allow_html=True)
            mode = st.segmented_control("Source", ["Preset CCTV", "Upload", "YouTube"], default="Preset CCTV",
                                        label_visibility="collapsed")
            src, name = None, None
            if mode == "Upload":
                up = st.file_uploader("Video (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])
                if up is not None:
                    t = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
                    t.write(up.read()); t.flush()
                    src, name = t.name, up.name
            elif mode == "YouTube":
                yt = st.text_input("YouTube Stream URL", placeholder="https://youtube.com/watch?v=...")
                if yt.strip():
                    src, name = ("YT", yt.strip()), "YouTube"
            else:
                cat = video_catalog()
                if cat:
                    lbl = st.selectbox("Select CCTV Stream", list(cat.keys()))
                    src, name = cat[lbl], lbl
                else:
                    st.info("No preset videos found.")
            run_v = st.button("Start Live Scan", type="primary", width="stretch", disabled=src is None)
            st.button("Stop", width="stretch")
    with right:
        kpi_v = st.empty()
        kpi_v.markdown(kpi_html(), unsafe_allow_html=True)
        feed_v = st.empty()
        feed_v.markdown(empty_box("Ready to Monitor", "Select a source on the left and click Start Live Scan."), unsafe_allow_html=True)
        prog_v = st.empty()

    if run_v and src is not None:
        if isinstance(src, tuple):
            with st.spinner("Connecting to YouTube stream..."):
                try:
                    path, title, _ = download_or_stream_youtube(src[1], os.path.join(tempfile.gettempdir(), "st_yt"),
                                                                max_duration=max_sec)
                    src, name = path, title
                except Exception as e:
                    st.error(f"Failed to load YouTube stream: {e}")
                    src = None
        if src is not None:
            cap = cv2.VideoCapture(src)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1000
            fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
            limit = total if max_sec <= 0 else int(min(total, fps_in * max_sec))
            det.tcf.reset()
            i, fire_frames = 0, 0
            while cap.isOpened() and i < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                i += 1
                if i % frame_step:
                    continue
                ann, ver, threat, stats = det.detect_stream_frame(frame)
                feed_v.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
                show_stats(kpi_v, stats, threat)
                has_v = (stats["fire_count"] + stats["smoke_count"]) > 0
                mobile_hub.publish_frame_update(
                    ann, stats["fire_count"], stats["smoke_count"],
                    stats["mean_accuracy_pct"] if has_v else None,
                    threat if (has_v or threat == "WARNING") else "NORMAL",
                    stats["fps"], name, ver,
                )
                prog_v.progress(min(1.0, i / max(1, limit)), text=f"{name} · Frame {i}/{limit}")
                if ver:
                    fire_frames += 1
                    if threat == "CRITICAL" and (stats["fire_count"] + stats["smoke_count"]) > 0:
                        tg_notifier.maybe_dispatch_async(
                            tg_en, tg_tok, tg_cid, tg_cd, name,
                            stats["fire_count"], stats["smoke_count"], stats["mean_accuracy_pct"], ver, ann, webhook_url=wh_url
                        )
                    if fire_frames == 1 or i % 25 == 0:
                        log_event(name, ver)
            cap.release()
            prog_v.empty()
            st.toast(f"Completed live scan ({i} frames)", icon="✅")

with tab_image:
    left, right = st.columns([4, 8], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="fg-section">Input Image</div><div class="fg-hint">Upload an image or select a sample scene.</div>',
                        unsafe_allow_html=True)
            img_up = st.file_uploader("Image (.jpg, .png)", type=["jpg", "jpeg", "png"])
            imgs = image_catalog()
            pick = st.selectbox("Quick Sample", ["—"] + list(imgs.keys()))
            run_i = st.button("Analyze Image", type="primary", width="stretch")
    with right:
        kpi_i = st.empty()
        kpi_i.markdown(kpi_html(), unsafe_allow_html=True)
        feed_i = st.empty()
        feed_i.markdown(empty_box("Single-Frame Inspector", "Annotated detection results will appear here."), unsafe_allow_html=True)
        tbl_i = st.empty()

    if run_i:
        path = None
        if img_up is not None:
            t = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
            t.write(img_up.read()); t.flush()
            path = t.name
        elif pick != "—":
            path = imgs[pick]
        img = cv2.imread(path) if path else None
        if img is None:
            st.warning("Please select an image first.")
        else:
            prev = det.use_tcf
            det.use_tcf = False
            ann, ver, threat, stats = det.detect_frame(img)
            det.use_tcf = prev
            feed_i.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            show_stats(kpi_i, stats, threat)
            has_i = (stats["fire_count"] + stats["smoke_count"]) > 0
            mobile_hub.publish_frame_update(
                ann, stats["fire_count"], stats["smoke_count"],
                stats["mean_accuracy_pct"] if has_i else None,
                threat if has_i else "NORMAL",
                stats["fps"], os.path.basename(path), ver,
            )
            if ver:
                log_event(os.path.basename(path), ver)
                tbl_i.dataframe(pd.DataFrame([{
                    "Target": v.get("instance_tag", v["label"]),
                    "Class": "Fire" if v["label"].lower() == "fire" else "Smoke",
                    "Confidence": f"{v.get('accuracy_pct', v['conf'] * 100):.1f}%"} for v in ver]),
                    hide_index=True, width="stretch")

with tab_cam:
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="fg-section">IP Camera / RTSP Stream</div>'
                        '<div class="fg-hint">Enter an RTSP URL or 0 for default webcam.</div>',
                        unsafe_allow_html=True)
            rtsp = st.text_input("Address", value="0", label_visibility="collapsed")
            c1, c2 = st.columns(2)
            run_c = c1.button("Connect", type="primary", width="stretch")
            c2.button("Disconnect", width="stretch")
        with st.container(border=True):
            st.markdown('<div class="fg-section">Quick Snapshot</div>', unsafe_allow_html=True)
            snap = st.camera_input("Capture", label_visibility="collapsed")
    with right:
        kpi_c = st.empty()
        kpi_c.markdown(kpi_html(), unsafe_allow_html=True)
        feed_c = st.empty()
        feed_c.markdown(empty_box("Camera Standby", "Connect an RTSP stream or capture a snapshot."), unsafe_allow_html=True)

    if snap is not None:
        img = cv2.imdecode(np.frombuffer(snap.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        ann, ver, threat, stats = det.detect_frame(img)
        feed_c.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
        show_stats(kpi_c, stats, threat)
    if run_c:
        cap = cv2.VideoCapture(int(rtsp) if rtsp.strip().isdigit() else rtsp.strip())
        if not cap.isOpened():
            st.error("Unable to connect to camera.")
        det.tcf.reset()
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            ann, ver, threat, stats = det.detect_stream_frame(frame)
            feed_c.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            show_stats(kpi_c, stats, threat)
            has_c = (stats["fire_count"] + stats["smoke_count"]) > 0
            mobile_hub.publish_frame_update(
                ann, stats["fire_count"], stats["smoke_count"],
                stats["mean_accuracy_pct"] if has_c else None,
                threat if (has_c or threat == "WARNING") else "NORMAL",
                stats["fps"], f"Camera {rtsp}", ver,
            )
            if ver and threat == "CRITICAL":
                tg_notifier.maybe_dispatch_async(
                    tg_en, tg_tok, tg_cid, tg_cd, f"Camera {rtsp}",
                    stats["fire_count"], stats["smoke_count"], stats["mean_accuracy_pct"], ver, ann, webhook_url=wh_url
                )
                log_event(f"Camera {rtsp}", ver)
        cap.release()

with tab_log:
    df = pd.DataFrame(st.session_state.log, columns=["Time", "Source", "Targets", "Confidence"])
    if df.empty:
        st.markdown(empty_box("No Incidents Recorded", "Verified fire and smoke alerts will appear here."), unsafe_allow_html=True)
    else:
        st.dataframe(df, hide_index=True, width="stretch", height=420)
        c1, c2, _ = st.columns([1, 1, 4])
        c1.download_button("Export CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           f"fireguard_audit_log_{datetime.now():%Y%m%d_%H%M%S}.csv", "text/csv", width="stretch")
        if c2.button("Clear Log", width="stretch"):
            st.session_state.log = []
            st.rerun()

st.markdown('<div class="fg-foot">FireGuard AI · YOLOv8 + Planckian Physics + TCF · Group 08 — Topic #29</div>',
            unsafe_allow_html=True)
