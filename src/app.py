"""Traffic Vehicle Counter & Priority Alert App (YOLOv8n).

Loads the fine-tuned YOLOv8n model and applies:
1. Per-class vehicle counting on images and videos.
2. Priority alert when an emergency/priority vehicle (ambulance, army vehicle) is detected.
3. Traffic congestion alert when total vehicle count exceeds a configurable threshold.
4. Temporal smoothing (N consecutive frames) on videos to avoid flickering alerts.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
PRIMARY_WEIGHTS = ROOT / "models" / "final.pt"
ALT_WEIGHTS = ROOT / "models" / "best.pt"
FALLBACK_WEIGHTS = ROOT / "yolo_traffic_runs" / "exp_traffic_vehicles" / "weights" / "best.pt"
CONF_PATH = ROOT / "models" / "conf.txt"

PRIORITY_CLASSES = {"ambulance", "army vehicle"}


def load_default_conf() -> float:
    """Read default confidence threshold from models/conf.txt."""
    if CONF_PATH.exists():
        try:
            return float(CONF_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return 0.35


def resolve_weights_path() -> Path:
    """Return the first available weights file in models/ or yolo_traffic_runs/."""
    for path in (PRIMARY_WEIGHTS, ALT_WEIGHTS, FALLBACK_WEIGHTS):
        if path.exists():
            return path
    return PRIMARY_WEIGHTS


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    """Load and cache YOLO model."""
    return YOLO(weights_path)


def count_detections(result) -> dict[str, int]:
    """Count detected objects per class name from a single YOLO result."""
    counts: Counter[str] = Counter()
    if result.boxes is None or len(result.boxes) == 0:
        return {}
    for cls_id in result.boxes.cls.tolist():
        name = result.names[int(cls_id)]
        counts[name] += 1
    return dict(sorted(counts.items()))


def evaluate_alerts(
    counts: dict[str, int],
    density_limit: int,
) -> tuple[bool, bool, int]:
    """Check whether priority vehicle or congestion condition is triggered."""
    total = sum(counts.values())
    has_priority = any(counts.get(cls_name, 0) > 0 for cls_name in PRIORITY_CLASSES)
    is_congested = total >= density_limit
    return has_priority, is_congested, total


def render_image_mode(
    model: YOLO,
    conf: float,
    density_limit: int,
) -> None:
    """Handle image upload, inference, counting, and alert display."""
    uploaded = st.file_uploader("Tải ảnh giao thông (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Hãy tải lên một ảnh để đếm phương tiện và kiểm tra cảnh báo.")
        return

    image = Image.open(uploaded).convert("RGB")
    results = model.predict(image, conf=conf, verbose=False)
    res = results[0]
    plotted_bgr = res.plot()
    plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

    counts = count_detections(res)
    has_priority, is_congested, total = evaluate_alerts(counts, density_limit)

    col1, col2 = st.columns([2, 1])
    with col1:
        st.image(plotted_rgb, caption=f"Kết quả nhận diện (Tổng: {total} phương tiện)", use_container_width=True)
    with col2:
        st.metric("Tổng số phương tiện", total)
        if has_priority:
            st.error("CẢNH BÁO ƯU TIÊN: Phát hiện xe cứu thương / xe quân sự!")
        if is_congested:
            st.warning(f"CẢNH BÁO MẬT ĐỘ CAO: {total} >= {density_limit} xe trên khung hình.")
        if not has_priority and not is_congested:
            st.success("Lưu thông bình thường.")

        if counts:
            df = pd.DataFrame(
                [{"Loại phương tiện": k, "Số lượng": v} for k, v in counts.items()]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.write("Không phát hiện phương tiện nào vượt ngưỡng confidence.")


def render_video_mode(
    model: YOLO,
    conf: float,
    density_limit: int,
    streak_required: int,
) -> None:
    """Handle video upload with N-frame temporal smoothing for stable alerts."""
    uploaded = st.file_uploader("Tải video giao thông (MP4/MOV/AVI)", type=["mp4", "mov", "avi"])
    if uploaded is None:
        st.info("Hãy tải lên một video ngắn để theo dõi lưu lượng và cảnh báo chống nháy.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error("Không mở được file video.")
        return

    frame_placeholder = st.empty()
    alert_placeholder = st.empty()
    stats_placeholder = st.empty()

    priority_streak = 0
    congestion_streak = 0
    frame_idx = 0
    history_rows = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model.predict(frame, conf=conf, verbose=False)
        res = results[0]
        counts = count_detections(res)
        has_priority, is_congested, total = evaluate_alerts(counts, density_limit)

        priority_streak = priority_streak + 1 if has_priority else 0
        congestion_streak = congestion_streak + 1 if is_congested else 0

        priority_active = priority_streak >= streak_required
        congestion_active = congestion_streak >= streak_required

        annotated = res.plot()
        status_text = f"Frame {frame_idx} | Vehicles: {total}"
        if priority_active:
            status_text += " | PRIORITY ALERT"
        if congestion_active:
            status_text += " | CONGESTION"
        cv2.putText(
            annotated,
            status_text,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255) if (priority_active or congestion_active) else (0, 200, 0),
            2,
        )

        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, use_container_width=True)

        if priority_active:
            alert_placeholder.error(
                f"CẢNH BÁO ƯU TIÊN (duy trì {priority_streak} frame liên tiếp): Có xe ưu tiên!"
            )
        elif congestion_active:
            alert_placeholder.warning(
                f"CẢNH BÁO MẬT ĐỘ CAO (duy trì {congestion_streak} frame liên tiếp): {total} xe."
            )
        else:
            alert_placeholder.success(f"Lưu thông bình thường (Frame {frame_idx} · {total} xe).")

        history_rows.append({"frame": frame_idx, "total": total, **counts})

    cap.release()
    if history_rows:
        df_hist = pd.DataFrame(history_rows).fillna(0)
        stats_placeholder.subheader("Thống kê theo từng frame")
        stats_placeholder.dataframe(df_hist, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Traffic Vehicle Monitor", layout="wide")
    st.title("Hệ thống Đếm Phương Tiện & Cảnh Báo Giao Thông")

    weights_path = resolve_weights_path()
    if not weights_path.exists():
        st.error(f"Không tìm thấy trọng số tại {PRIMARY_WEIGHTS} hoặc {FALLBACK_WEIGHTS}.")
        return

    model = load_model(str(weights_path))
    default_conf = load_default_conf()

    with st.sidebar:
        st.header("Cấu hình")
        conf = st.slider("Ngưỡng confidence", 0.10, 0.90, default_conf, 0.05)
        density_limit = st.number_input("Ngưỡng cảnh báo đông xe", min_value=1, max_value=100, value=8)
        streak_required = st.number_input(
            "Số frame liên tiếp để bật cảnh báo video",
            min_value=1,
            max_value=30,
            value=3,
        )
        mode = st.radio("Chế độ đầu vào", ["Ảnh", "Video"])

    if mode == "Ảnh":
        render_image_mode(model, conf, density_limit)
    else:
        render_video_mode(model, conf, density_limit, streak_required)


if __name__ == "__main__":
    main()

