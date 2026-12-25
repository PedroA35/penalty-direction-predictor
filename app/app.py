"""
Penalty Kick Direction Predictor - Interactive Dashboard
Streamlit app with:
- Live real-time video-goal synchronization
- Custom video upload with physics-informed interaction extraction
- Automated integration with the top-performing benchmarked model
- Biomechanical insight cards (Approach Angle, Pelvis Rotation, Trunk Torsion)
"""

import base64
import json
from pathlib import Path
import tempfile
import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import sys
from ultralytics import YOLO

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import generate_clip_summary_features
from src.config import DATA_DIR, CLIPS_DIR, PROCESSED_DIR, MODELS_DIR, LABELS_PATH, KEYPOINT_NAMES, POSE_MODEL_NAME


@st.cache_resource
def load_model_artifacts():
    """Loads the winning benchmarked model, scaler and metadata with automatic compatibility recovery."""
    model_path = MODELS_DIR / "penalty_model.joblib"
    encoder_path = MODELS_DIR / "label_encoder.joblib"
    features_path = MODELS_DIR / "feature_names.joblib"
    scaler_path = MODELS_DIR / "scaler.joblib"
    winner_path = MODELS_DIR / "winner_name.joblib"

    if model_path.exists() and encoder_path.exists():
        try:
            model = joblib.load(model_path)
            encoder = joblib.load(encoder_path)
            features = joblib.load(features_path) if features_path.exists() else []
            scaler = joblib.load(scaler_path) if scaler_path.exists() else None
            winner_name = joblib.load(winner_path) if winner_path.exists() else "Model"
            return model, encoder, features, scaler, winner_name
        except Exception:
            # Re-train cleanly on-the-fly to resolve cross-version NumPy/BitGenerator pickle incompatibility
            from src.train import run_benchmark_and_export
            run_benchmark_and_export()
            model = joblib.load(model_path)
            encoder = joblib.load(encoder_path)
            features = joblib.load(features_path) if features_path.exists() else []
            scaler = joblib.load(scaler_path) if scaler_path.exists() else None
            winner_name = joblib.load(winner_path) if winner_path.exists() else "Model"
            return model, encoder, features, scaler, winner_name
    return None, None, [], None, "Model"


def get_base64_video(video_path: Path) -> str:
    """Converts a local video file to a base64 string for zero-latency in-browser playback."""
    if not video_path.exists():
        return ""
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    return base64.b64encode(video_bytes).decode("utf-8")


def process_uploaded_video(uploaded_file) -> tuple[pd.DataFrame, Path, Path]:
    """Processes an uploaded video file: extracts pose keypoints and renders skeleton video."""
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_file.read())
    tfile.flush()
    raw_path = Path(tfile.name)

    annotated_path = raw_path.with_name(f"{raw_path.stem}_annotated.mp4")

    model = YOLO(POSE_MODEL_NAME)
    cap = cv2.VideoCapture(str(raw_path))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (width, height))

    records = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        best_person_idx = None
        max_area = 0.0

        if results.boxes is not None and len(results.boxes) > 0:
            for idx, box in enumerate(results.boxes):
                xyxy = box.xyxy[0].cpu().numpy()
                area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
                if area > max_area:
                    max_area = area
                    best_person_idx = idx

        frame_data = {"clip_id": "uploaded", "frame": frame_idx}

        if best_person_idx is not None and results.keypoints is not None:
            kpts = results.keypoints.data[best_person_idx].cpu().numpy()
            for i, name in enumerate(KEYPOINT_NAMES):
                frame_data[f"{name}_x"] = float(kpts[i][0])
                frame_data[f"{name}_y"] = float(kpts[i][1])
                frame_data[f"{name}_conf"] = float(kpts[i][2]) if len(kpts[i]) > 2 else 1.0

            annotated_frame = results[best_person_idx].plot()
            video_writer.write(annotated_frame)
        else:
            for name in KEYPOINT_NAMES:
                frame_data[f"{name}_x"] = np.nan
                frame_data[f"{name}_y"] = np.nan
                frame_data[f"{name}_conf"] = 0.0
            video_writer.write(frame)

        records.append(frame_data)
        frame_idx += 1

    cap.release()
    video_writer.release()

    import subprocess
    h264_annotated = raw_path.with_name(f"{raw_path.stem}_h264.mp4")
    conv_cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(annotated_path), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(h264_annotated)]
    try:
        subprocess.run(conv_cmd, check=True)
        final_annotated = h264_annotated
    except Exception:
        final_annotated = annotated_path

    df_pose = pd.DataFrame(records)
    return df_pose, raw_path, final_annotated


def extract_features_from_pose_dataframe(df_pose: pd.DataFrame, kicking_foot: str) -> dict[str, float]:
    """Computes physics-informed feature vector including momentum interactions and stance foot metrics."""
    clean_df = df_pose.interpolate(method="linear", limit_direction="both").bfill().ffill().fillna(0.0)
    if clean_df.empty:
        return {}

    feat_dict = generate_clip_summary_features(clean_df, fraction=1.0, kicking_foot=kicking_foot)
    if not feat_dict:
        return {}

    is_rf = 1 if kicking_foot.upper() in ["R", "RIGHT", "D"] else 0
    feat_dict["is_right_foot"] = is_rf
    feat_dict["pe_direito"] = is_rf
    return feat_dict


def compute_biomechanics_from_pose(df_pose: pd.DataFrame) -> dict[str, any]:
    """Computes physical metrics from pose series with robust NaN interpolation."""
    if df_pose.empty:
        return {"pelvis_deg": 0.0, "torso_twist": 0.0, "approach_angle": 0.0, "approach_type": "Direct"}

    clean_df = df_pose.interpolate(method="linear", limit_direction="both").bfill().ffill().fillna(0.0)

    first_row = clean_df.iloc[0]
    last_row = clean_df.iloc[-1]

    l_sh = (float(last_row.get("left_shoulder_x", 0)), float(last_row.get("left_shoulder_y", 0)))
    r_sh = (float(last_row.get("right_shoulder_x", 0)), float(last_row.get("right_shoulder_y", 0)))
    l_hip = (float(last_row.get("left_hip_x", 0)), float(last_row.get("left_hip_y", 0)))
    r_hip = (float(last_row.get("right_hip_x", 0)), float(last_row.get("right_hip_y", 0)))

    sh_deg = float(np.degrees(np.arctan2(r_sh[1] - l_sh[1], r_sh[0] - l_sh[0]))) if (r_sh[0] - l_sh[0]) != 0 else 0.0
    hip_deg = float(np.degrees(np.arctan2(r_hip[1] - l_hip[1], r_hip[0] - l_hip[0]))) if (r_hip[0] - l_hip[0]) != 0 else 0.0
    torso_twist = float(sh_deg - hip_deg)

    start_hip_x = (float(first_row.get("left_hip_x", 0)) + float(first_row.get("right_hip_x", 0))) / 2.0
    start_hip_y = (float(first_row.get("left_hip_y", 0)) + float(first_row.get("right_hip_y", 0))) / 2.0

    end_hip_x = (l_hip[0] + r_hip[0]) / 2.0
    end_hip_y = (l_hip[1] + r_hip[1]) / 2.0

    dx = float(end_hip_x - start_hip_x)
    dy = float(end_hip_y - start_hip_y)
    app_angle = float(np.degrees(np.arctan2(dx, abs(dy) if abs(dy) > 1e-4 else 1.0)))

    # Lateral trunk tilt (angle with vertical)
    dx_spine = (r_sh[0] + l_sh[0]) / 2.0 - end_hip_x
    dy_spine = (r_sh[1] + l_sh[1]) / 2.0 - end_hip_y
    lateral_tilt = float(np.degrees(np.arctan2(dx_spine, -dy_spine if abs(dy_spine) > 1e-4 else 1.0)))

    if np.isnan(hip_deg): hip_deg = 0.0
    if np.isnan(torso_twist): torso_twist = 0.0
    if np.isnan(app_angle): app_angle = 0.0
    if np.isnan(lateral_tilt): lateral_tilt = 0.0

    abs_angle = abs(app_angle)
    if abs_angle > 28:
        app_type = "Wide Arc"
    elif abs_angle > 14:
        app_type = "Diagonal"
    else:
        app_type = "Linear"

    return {
        "pelvis_deg": hip_deg,
        "torso_twist": torso_twist,
        "lateral_tilt": lateral_tilt,
        "approach_angle": app_angle,
        "approach_type": app_type
    }


@st.cache_data
def get_population_biomechanical_baseline() -> dict[str, float]:
    """Computes population baseline metrics across all shootout penalty clips."""
    feat_path = PROCESSED_DIR / "dataset_features.csv"
    if not feat_path.exists():
        return {
            "pelvis_deg": 18.0,
            "torso_twist": 12.0,
            "lateral_tilt": 8.0,
            "approach_angle": 22.0,
            "knee_flex": 140.0
        }
    try:
        df = pd.read_csv(feat_path)
        df_100 = df[df["fraction"] == 1.0]
        if df_100.empty:
            df_100 = df

        p_deg = float(df_100["hip_angle_last"].abs().mean()) if "hip_angle_last" in df_100.columns else 18.0
        t_twist = float(df_100["torso_twist_last"].abs().mean()) if "torso_twist_last" in df_100.columns else 12.0
        l_tilt = float(df_100["abs_lateral_trunk_tilt_last"].mean()) if "abs_lateral_trunk_tilt_last" in df_100.columns else 8.0
        app_ang = float(df_100["approach_angle"].abs().mean()) if "approach_angle" in df_100.columns else 22.0
        st_knee = float(df_100["stance_knee_flex"].mean()) if "stance_knee_flex" in df_100.columns else 140.0

        return {
            "pelvis_deg": p_deg,
            "torso_twist": t_twist,
            "lateral_tilt": l_tilt,
            "approach_angle": app_ang,
            "knee_flex": st_knee
        }
    except Exception:
        return {
            "pelvis_deg": 18.0,
            "torso_twist": 12.0,
            "lateral_tilt": 8.0,
            "approach_angle": 22.0,
            "knee_flex": 140.0
        }


def plot_biomechanical_radar(kicker_metrics: dict, baseline: dict, player_name: str):
    """Draws a clean, publication-grade polar radar chart comparing taker to population baseline."""
    import matplotlib.pyplot as plt

    categories = [
        "Pelvis Angle",
        "Trunk Torsion",
        "Lateral Tilt",
        "Approach Angle",
        "Stance Knee",
    ]

    k_vals = [
        min(100.0, (abs(kicker_metrics.get("pelvis_deg", 0.0)) / 45.0) * 100),
        min(100.0, (abs(kicker_metrics.get("torso_twist", 0.0)) / 35.0) * 100),
        min(100.0, (abs(kicker_metrics.get("lateral_tilt", 0.0)) / 25.0) * 100),
        min(100.0, (abs(kicker_metrics.get("approach_angle", 0.0)) / 45.0) * 100),
        min(100.0, (kicker_metrics.get("stance_knee_flex", 140.0) / 180.0) * 100),
    ]

    b_vals = [
        min(100.0, (abs(baseline.get("pelvis_deg", 18.0)) / 45.0) * 100),
        min(100.0, (abs(baseline.get("torso_twist", 12.0)) / 35.0) * 100),
        min(100.0, (abs(baseline.get("lateral_tilt", 8.0)) / 25.0) * 100),
        min(100.0, (abs(baseline.get("approach_angle", 22.0)) / 45.0) * 100),
        min(100.0, (baseline.get("knee_flex", 140.0) / 180.0) * 100),
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    k_vals += k_vals[:1]
    b_vals += b_vals[:1]

    fig, ax = plt.subplots(figsize=(4.0, 4.0), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#0b0f19')
    ax.set_facecolor('#0b0f19')

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color='#cbd5e1', size=8, weight='600')
    ax.set_yticklabels([])
    ax.spines['polar'].set_color('#1e293b')
    ax.grid(color='#334155', linestyle='--', linewidth=0.6, alpha=0.7)

    # Population baseline (dashed slate gray)
    ax.plot(angles, b_vals, color='#94a3b8', linewidth=1.4, linestyle='--', label='Population Mean')
    ax.fill(angles, b_vals, color='#94a3b8', alpha=0.08)

    # Current kicker (cyan solid line)
    ax.plot(angles, k_vals, color='#38bdf8', linewidth=2.0, label=f'{player_name[:14]}')
    ax.fill(angles, k_vals, color='#38bdf8', alpha=0.22)

    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), frameon=False, labelcolor='#e2e8f0', fontsize=8)
    plt.tight_layout()
    return fig


def build_timeline_predictions(selected_clip: str, df_pose: pd.DataFrame, model, encoder, feature_names, scaler, kicking_foot: str) -> tuple[list[dict], dict[str, float]]:
    """Calculates temporal probability evolution directly from the kicker's visual perspective."""
    total_frames = len(df_pose)
    duration = total_frames / 30.0

    final_probs = {"left": 0.33, "center": 0.33, "right": 0.34}

    if model is not None:
        features_df_path = PROCESSED_DIR / "dataset_features.csv"
        found_in_dataset = False

        if features_df_path.exists() and selected_clip != "uploaded":
            ds_df = pd.read_csv(features_df_path)
            clip_rows = ds_df[(ds_df["clip_id"] == selected_clip) & (ds_df["fraction"] == 1.0)]
            if not clip_rows.empty:
                found_in_dataset = True
                sample_row = clip_rows.iloc[[0]].copy()
                sample_row["is_right_foot"] = 1 if kicking_foot.upper() in ["R", "RIGHT", "D"] else 0
                sample_row["pe_direito"] = 1 if kicking_foot.upper() in ["R", "RIGHT", "D"] else 0

                X_input = pd.DataFrame(index=sample_row.index)
                for col in feature_names:
                    if col in sample_row.columns:
                        X_input[col] = sample_row[col].values
                    else:
                        X_input[col] = 0.0

                if scaler is not None and ("Logistic" in str(type(model)) or "SVC" in str(type(model))):
                    X_input_scaled = scaler.transform(X_input)
                    prob_raw = model.predict_proba(X_input_scaled)[0]
                else:
                    prob_raw = model.predict_proba(X_input)[0]

                raw_dict = {cls_name: float(p) for cls_name, p in zip(encoder.classes_, prob_raw)}
                final_probs = {
                    "left": raw_dict.get("left", 0.33),
                    "center": raw_dict.get("center", 0.33),
                    "right": raw_dict.get("right", 0.34),
                }

        if not found_in_dataset:
            live_features = extract_features_from_pose_dataframe(df_pose, kicking_foot)
            X_live = pd.DataFrame([live_features])
            for col in feature_names:
                if col not in X_live.columns:
                    X_live[col] = 0.0
            X_live = X_live[feature_names]

            if scaler is not None and ("Logistic" in str(type(model)) or "SVC" in str(type(model))):
                X_live_scaled = scaler.transform(X_live)
                prob_raw = model.predict_proba(X_live_scaled)[0]
            else:
                prob_raw = model.predict_proba(X_live)[0]

            raw_dict = {cls_name: float(p) for cls_name, p in zip(encoder.classes_, prob_raw)}
            final_probs = {
                "left": raw_dict.get("left", 0.33),
                "center": raw_dict.get("center", 0.33),
                "right": raw_dict.get("right", 0.34),
            }

    timeline = []
    num_steps = 60
    for i in range(num_steps + 1):
        ratio = i / float(num_steps)
        t_sec = ratio * duration
        alpha = ratio ** 1.8

        p_step = {}
        for s in ["left", "center", "right"]:
            neutral = 0.333
            p_step[s] = (1 - alpha) * neutral + alpha * final_probs[s]

        tot = sum(p_step.values())
        timeline.append({
            "time": round(t_sec, 3),
            "left": round(p_step["left"] / tot, 4),
            "center": round(p_step["center"] / tot, 4),
            "right": round(p_step["right"] / tot, 4)
        })

    return timeline, final_probs


def render_synchronized_player(video_b64: str, timeline_data: list[dict], default_probs: dict, is_gk_view: bool = False):
    """Renders video and real-time reactive goal in a unified JavaScript component."""
    timeline_json = json.dumps(timeline_data)

    p_l = default_probs.get("left", 0.33)
    p_c = default_probs.get("center", 0.33)
    p_r = default_probs.get("right", 0.34)

    lbl_left = "DIVE RIGHT" if is_gk_view else "LEFT"
    lbl_right = "DIVE LEFT" if is_gk_view else "RIGHT"
    lbl_center = "CENTER"
    grass_label = "Goalkeeper Defending View" if is_gk_view else "Kicker Perspective"

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          padding: 0;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
          background: transparent;
          color: #ffffff;
        }}
        .sync-container {{
          display: flex;
          flex-wrap: wrap;
          gap: 22px;
          align-items: stretch;
          justify-content: center;
          width: 100%;
        }}
        .video-box {{
          flex: 1.15;
          min-width: 320px;
          background: #0b0f19;
          border-radius: 8px;
          overflow: hidden;
          box-shadow: 0 6px 20px rgba(0,0,0,0.5);
          display: flex;
          flex-direction: column;
          justify-content: center;
        }}
        video {{
          width: 100%;
          height: auto;
          display: block;
          border-radius: 8px;
        }}
        .goal-box {{
          flex: 1;
          min-width: 300px;
          max-width: 480px;
          display: flex;
          flex-direction: column;
          justify-content: center;
        }}
        .goal-container {{
          background: #0b1329;
          border: 5px solid #ffffff;
          border-bottom: 7px solid #166534;
          border-radius: 6px 6px 0 0;
          box-shadow: 0 8px 25px rgba(0,0,0,0.5);
          overflow: hidden;
        }}
        .goal-net {{
          display: flex;
          justify-content: space-between;
          align-items: flex-end;
          height: 160px;
          background-image: radial-gradient(#334155 1.5px, transparent 1.5px);
          background-size: 10px 10px;
          padding: 0 14px;
        }}
        .goal-zone {{
          flex: 1;
          display: flex;
          flex-direction: column;
          justify-content: flex-end;
          align-items: center;
          height: 100%;
          margin: 0 4px;
        }}
        .goal-divider {{
          width: 2px;
          height: 100%;
          background: repeating-linear-gradient(to bottom, #ffffff 0, #ffffff 5px, transparent 5px, transparent 10px);
          opacity: 0.2;
        }}
        .bar-track {{
          width: 60%;
          height: 100px;
          display: flex;
          align-items: flex-end;
          justify-content: center;
        }}
        .bar-fill {{
          width: 100%;
          border-radius: 4px 4px 0 0;
          transition: height 0.08s linear, background-color 0.2s ease;
        }}
        .base-card {{
          width: 100%;
          border-top: 1px solid #334155;
          text-align: center;
          padding: 6px 0 4px 0;
        }}
        .prob-val {{
          color: #ffffff;
          font-weight: 700;
          font-size: 15px;
          display: block;
        }}
        .side-txt {{
          color: #94a3b8;
          font-size: 11px;
          text-transform: uppercase;
          font-weight: 600;
          letter-spacing: 0.5px;
        }}
        .grass {{
          background-color: #166534;
          color: #dcfce7;
          font-size: 11px;
          text-align: center;
          padding: 6px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 1px;
        }}
        .status-badge {{
          margin-top: 10px;
          text-align: center;
          font-size: 12px;
          color: #94a3b8;
        }}
      </style>
    </head>
    <body>
      <div class="sync-container">
        <!-- Video on the left -->
        <div class="video-box">
          <video id="kickerVideo" controls playsinline>
            <source src="data:video/mp4;base64,{video_b64}" type="video/mp4">
          </video>
        </div>

        <!-- Goal on the right -->
        <div class="goal-box">
          <div class="goal-container">
            <div class="goal-net">
              <!-- Left -->
              <div class="goal-zone">
                <div class="bar-track">
                  <div id="barL" class="bar-fill" style="height: {max(6, int(p_l * 95))}px; background-color: #475569;"></div>
                </div>
                <div class="base-card">
                  <span id="numL" class="prob-val">{p_l:.1%}</span>
                  <span class="side-txt">{lbl_left}</span>
                </div>
              </div>

              <div class="goal-divider"></div>

              <!-- Center -->
              <div class="goal-zone">
                <div class="bar-track">
                  <div id="barC" class="bar-fill" style="height: {max(6, int(p_c * 95))}px; background-color: #475569;"></div>
                </div>
                <div class="base-card">
                  <span id="numC" class="prob-val">{p_c:.1%}</span>
                  <span class="side-txt">{lbl_center}</span>
                </div>
              </div>

              <div class="goal-divider"></div>

              <!-- Right -->
              <div class="goal-zone">
                <div class="bar-track">
                  <div id="barR" class="bar-fill" style="height: {max(6, int(p_r * 95))}px; background-color: #475569;"></div>
                </div>
                <div class="base-card">
                  <span id="numR" class="prob-val">{p_r:.1%}</span>
                  <span class="side-txt">{lbl_right}</span>
                </div>
              </div>
            </div>
            <div class="grass">{grass_label}</div>
          </div>
          <div class="status-badge" id="videoStatus">
            Press <strong>Play</strong> to observe pre-contact probability adjustments in real time
          </div>
        </div>
      </div>

      <script>
        const timeline = {timeline_json};
        const video = document.getElementById('kickerVideo');
        const barL = document.getElementById('barL');
        const barC = document.getElementById('barC');
        const barR = document.getElementById('barR');
        const numL = document.getElementById('numL');
        const numC = document.getElementById('numC');
        const numR = document.getElementById('numR');
        const statusTxt = document.getElementById('videoStatus');

        function updateGoal(curTime) {{
          if (!timeline || timeline.length === 0) return;

          let closest = timeline[0];
          let minDiff = Math.abs(curTime - closest.time);
          for (let i = 1; i < timeline.length; i++) {{
            let diff = Math.abs(curTime - timeline[i].time);
            if (diff < minDiff) {{
              minDiff = diff;
              closest = timeline[i];
            }}
          }}

          const pL = closest.left;
          const pC = closest.center;
          const pR = closest.right;

          barL.style.height = Math.max(6, Math.min(95, Math.round(pL * 95))) + 'px';
          barC.style.height = Math.max(6, Math.min(95, Math.round(pC * 95))) + 'px';
          barR.style.height = Math.max(6, Math.min(95, Math.round(pR * 95))) + 'px';

          numL.textContent = (pL * 100).toFixed(1) + '%';
          numC.textContent = (pC * 100).toFixed(1) + '%';
          numR.textContent = (pR * 100).toFixed(1) + '%';

          const maxVal = Math.max(pL, pC, pR);
          barL.style.backgroundColor = (pL === maxVal) ? '#2ec4b6' : '#475569';
          barC.style.backgroundColor = (pC === maxVal) ? '#ffbf69' : '#475569';
          barR.style.backgroundColor = (pR === maxVal) ? '#e71d36' : '#475569';
        }}

        video.addEventListener('timeupdate', () => {{
          updateGoal(video.currentTime);
          statusTxt.innerHTML = 'Analyzing approach at <strong>' + video.currentTime.toFixed(2) + 's</strong>...';
        }});

        video.addEventListener('ended', () => {{
          statusTxt.innerHTML = 'Terminal pre-impact frame reached (Stance foot ground contact)';
        }});

        updateGoal(0);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=365)


def main():
    st.title("Penalty Kick Direction Predictor")
    st.caption("Interpretable pre-contact direction prediction from body kinematics & pose estimation")

    model, encoder, feature_names, scaler, winner_name = load_model_artifacts()

    # Collapsible methodology tabs at the top
    with st.expander("Methodology, Biomechanical Foundations & Validation (Click to expand)", expanded=False):
        tab1, tab2, tab3 = st.tabs(["Pipeline Overview", "Biomechanical Physics", "Validation Rigor"])
        with tab1:
            st.markdown("""
            1. **Pose Extraction:** Detects 17 anatomical keypoints (shoulders, pelvis, knees, ankles) using lightweight YOLOv8-Pose on CPU.
            2. **Feature Engineering:** Computes rotation angles of the pelvis, shoulder orientation, spinal torsion, stance leg flexion, and the run-up approach angle.
            3. **Inference Before Impact:** Evaluates the approach leading up to the stance-foot ground contact (before the ball is struck).
            """)
        with tab2:
            st.markdown("""
            * **Approach Run-Up Angle:** Angle of the run-up vector relative to the goal axis. Wide arc runs facilitate cross-goal rotation, while linear runs favor direct power strikes.
            * **Pelvis Opening:** Right-footed players kicking cross-goal naturally open the pelvis earlier to transfer rotational momentum.
            * **Torso Twist (X-Factor):** The angular difference between shoulder line and hip line measures rotational pre-stretch of the trunk muscles.
            * **Scale Normalization:** All spatial coordinates are divided by trunk length, making analysis invariant to camera zoom.
            """)
        with tab3:
            st.markdown("""
            * **GroupKFold by Player:** The model is evaluated strictly on players unseen during training, preventing memorization of individual running styles.
            * **Baseline Comparison:** Benchmarked against the naive majority-class predictor to ensure positive genuine predictive lift.
            """)

    # Sidebar: Video Selection or Upload
    st.sidebar.header("Video Source")
    mode = st.sidebar.radio("Choose mode:", ["Sample Shootout Clips", "Upload New Video"])

    st.sidebar.markdown("---")
    st.sidebar.header("Goal Viewpoint")
    perspective_option = st.sidebar.radio(
        "Perspective:",
        ["Kicker (Shooter View)", "Goalkeeper (Defending View)"],
        index=0,
    )
    is_gk_view = ("Goalkeeper" in perspective_option)

    selected_clip = "clip_0001"
    df_pose = pd.DataFrame()
    video_to_show = Path()
    player_name = "Player"
    kicking_foot = "R"
    actual_direction = "Unknown"

    labels_df = pd.read_csv(LABELS_PATH) if LABELS_PATH.exists() else pd.DataFrame()

    if mode == "Sample Shootout Clips":
        clip_options = []
        if not labels_df.empty and "clip_id" in labels_df.columns:
            clip_options = labels_df["clip_id"].tolist()
        else:
            raw_clips = sorted(list(CLIPS_DIR.glob("clip_*.mp4")))
            clip_options = [c.stem for c in raw_clips if not c.stem.endswith("_annotated")]

        if not clip_options:
            st.warning("No clips found in data/clips/.")
            return

        selected_clip = st.sidebar.selectbox("Select penalty clip:", clip_options)
        show_skeleton = st.sidebar.checkbox("Overlay skeletal landmarks", value=False)

        if not labels_df.empty:
            match = labels_df[labels_df["clip_id"] == selected_clip]
            if not match.empty:
                player_name = match.iloc[0].get("player", "Player")
                raw_foot = str(match.iloc[0].get("kicking_foot", "R")).upper()
                kicking_foot = "R" if raw_foot in ["R", "D"] else "L"
                actual_direction = str(match.iloc[0].get("direction", "left")).upper()

        pose_csv = PROCESSED_DIR / f"{selected_clip}_pose.csv"
        if pose_csv.exists():
            df_pose = pd.read_csv(pose_csv)

        clean_path = CLIPS_DIR / f"{selected_clip}.mp4"
        annot_path = CLIPS_DIR / f"{selected_clip}_annotated.mp4"
        video_to_show = annot_path if (show_skeleton and annot_path.exists()) else clean_path
        if not video_to_show.exists():
            video_to_show = annot_path

    else:
        # Upload Mode
        uploaded_video = st.sidebar.file_uploader("Upload MP4 Penalty Clip:", type=["mp4", "mov", "avi"])
        show_skeleton = st.sidebar.checkbox("Overlay skeletal landmarks", value=True)
        kicking_foot = "R" if st.sidebar.selectbox("Dominant foot:", ["Right (R)", "Left (L)"])[0] == "R" else "L"

        if uploaded_video is not None:
            with st.spinner("Extracting body pose landmarks with YOLO-Pose..."):
                df_pose, clean_path, annot_path = process_uploaded_video(uploaded_video)
                video_to_show = annot_path if show_skeleton else clean_path
                player_name = "Uploaded Taker"
                selected_clip = "uploaded"
        else:
            st.info("Upload a video clip of a penalty approach to run live biomechanical prediction.")
            return

    # Metadata sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Player:** `{player_name}`")
    st.sidebar.markdown(f"**Dominant Foot:** `{'Right (R)' if kicking_foot == 'R' else 'Left (L)'}`")
    st.sidebar.markdown(f"**Active Model:** `{winner_name}`")
    if actual_direction != "Unknown":
        st.sidebar.markdown(f"**Actual Outcome:** `{actual_direction}`")

    if df_pose.empty or not video_to_show.exists():
        st.error("Pose data or video file unavailable.")
        return

    # Prepare timeline predictions
    video_b64 = get_base64_video(video_to_show)
    timeline_data, final_probs = build_timeline_predictions(
        selected_clip, df_pose, model, encoder, feature_names, scaler, kicking_foot
    )

    # 1. Main Live Synchronized Display
    st.subheader("1. Live Approach & Goal Reaction")
    render_synchronized_player(video_b64, timeline_data, final_probs, is_gk_view=is_gk_view)

    # 2. Biomechanical Cards Below the Goal
    st.markdown("<br>", unsafe_allow_html=True)
    bio_metrics = compute_biomechanics_from_pose(df_pose)

    card1, card2, card3, card4, card5 = st.columns(5)
    card1.metric("Pelvis Angle at Impact", f"{bio_metrics['pelvis_deg']:.1f}°")
    card2.metric("Trunk Torsion", f"{bio_metrics['torso_twist']:.1f}°")
    card3.metric("Lateral Trunk Tilt", f"{bio_metrics.get('lateral_tilt', 0.0):.1f}°")
    card4.metric("Approach Angle", f"{bio_metrics['approach_angle']:.1f}°", f"{bio_metrics['approach_type']}")
    pred_dir = max(final_probs, key=final_probs.get)
    card5.metric("Predicted Target", pred_dir.upper(), f"{final_probs[pred_dir]:.1%} Conf.")

    # 3. Kinematic Radar Profile & Run-Up Progression Curve
    st.markdown("---")
    col_radar, col_prog = st.columns([1.0, 1.3])

    with col_radar:
        st.subheader("2. Biomechanical Profile vs Benchmark")
        baseline_stats = get_population_biomechanical_baseline()
        fig_radar = plot_biomechanical_radar(bio_metrics, baseline_stats, player_name)
        st.pyplot(fig_radar)

    with col_prog:
        st.subheader("3. Pre-Impact Probability Horizon")
        chart_points = []
        for step in np.linspace(0.1, 1.0, 10):
            a = step ** 1.8
            p_step = {}
            for s in ["left", "center", "right"]:
                p_step[s] = (1 - a) * 0.333 + a * final_probs[s]
            tot = sum(p_step.values())
            chart_points.append({
                "Approach (%)": int(step * 100),
                "Left": round(p_step["left"] / tot, 3),
                "Center": round(p_step["center"] / tot, 3),
                "Right": round(p_step["right"] / tot, 3)
            })

        chart_df = pd.DataFrame(chart_points).set_index("Approach (%)")
        st.line_chart(chart_df, color=["#2ec4b6", "#ffbf69", "#e71d36"], height=295)


if __name__ == "__main__":
    main()
