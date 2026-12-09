# FireCam — FireGuard AI (Industrial Fire & Smoke Surveillance)

Real-time industrial fire and smoke detection platform built with **YOLOv8s (D-Fire)**, **Planckian Radiometry + YCrCb Physics Filtering**, **COCO Distractor Shield**, **Temporal Consistency Filtering (TCF, K=3/10)**, **Cross-Browser Web PC Console (Gradio)**, **Bright Daylight Mobile Companion PWA v4.0 (`/mobile` FastAPI + SSE)**, and **2-Way Telegram Alerting**.

> **Topic #29:** Fire and Smoke Detection in Surveillance Videos — **Group 08** (Nguyen Duc Manh, Nguyen Van An) | Advisor: Dr. Ngo Huu Huy

---

## Repository Structure

```text
FireCam/
├── notebooks/
│   └── kaggle_dfire_yolov8_benchmark.ipynb   # All-in-one Kaggle GPU benchmark + live Gradio & Mobile PWA launcher
├── src/
│   ├── app_gradio.py                         # FireGuard AI Pro v10.0 Web PC Console (cross-browser Light-SaaS)
│   ├── mobile_server.py                      # FastAPI + SSE real-time mobile server (/mobile)
│   ├── surveillance_pipeline.py              # YOLOv8s + Planckian flame gate + YCrCb smoke + COCO veto + TCF
│   ├── telegram_notifier.py                  # Async Telegram photo alerts + /status /snap /mute /unmute /test bot
│   ├── temporal_filter_stream.py             # Sliding-window Temporal Consistency Filter (K=3/10)
│   ├── train_kaggle.py                       # D-Fire YOLOv8n / YOLOv8s training script
│   ├── export_edge_onnx_tensorrt.py          # PyTorch / ONNX / TensorRT FP16 edge export & benchmark
│   └── evaluate_fp_analysis.py               # Hard-negative False Positive Rate evaluation
├── mobile_app/
│   ├── index.html                            # Bright Daylight Mobile PWA v4.0 (+ 1-tap Dark Mode, Web Audio siren)
│   ├── manifest.json                         # PWA manifest
│   ├── sw.js                                 # Service Worker
│   └── icon.svg                              # App icon
├── app.py                                    # Local launcher entry point
└── requirements.txt
```

## Quick Start on Kaggle (Recommended)

1. Upload [`notebooks/kaggle_dfire_yolov8_benchmark.ipynb`](notebooks/kaggle_dfire_yolov8_benchmark.ipynb) to **Kaggle Notebooks** with **GPU T4 / P100** enabled and Internet ON.
2. Run Cells 1–17 for D-Fire training & evaluation, or run **Cell 18** directly to launch the live **FireGuard Web PC Console** + **`/mobile` PWA** via public HTTPS (`gradio.live`).
3. *(Optional)* Configure Telegram push alerts safely via Kaggle Secrets / environment variables (`FIREGUARD_TG_BOT_TOKEN`, `FIREGUARD_TG_CHAT_ID`) or directly inside the **Telegram & Webhook Push Alerts** accordion in the UI.

## Quick Start Locally

```bash
pip install -r requirements.txt
python app.py
```

- **Web PC Console:** `http://127.0.0.1:7860/?__theme=light`
- **Mobile Companion PWA:** `http://<LAN-IP>:8765` or `http://127.0.0.1:7860/mobile`

## Key Benchmarks (D-Fire 50 Epochs + 1,499 Industrial Distractors)

| Metric | YOLOv8n (Nano) | YOLOv8s (Small) + FireGuard Guardrails |
|---|---|---|
| **Precision** | 80.4% | **84.2%** |
| **Recall** | 74.5% | **78.5%** |
| **F1-Score** | 77.3% | **81.3%** |
| **mAP@50** | 79.4% | **83.1%** |
| **mAP@50:95** | 52.2% | **56.5%** |
| **False Positive Rate (1,499 Distractors)** | 14.8% (raw) | **0.6%** (Planckian + COCO + TCF) |
| **Edge Inference (Tesla T4 TensorRT FP16)** | 225 FPS | **148 FPS** |
