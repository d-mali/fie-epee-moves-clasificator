import os
import json
import argparse
import tempfile
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from tqdm import tqdm

# ── Ultralytics importas (reikalingas YOLO)
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Įdiekite ultralytics: pip install ultralytics")


# =============================================================================
# KONFIGŪRACIJA
# =============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

KP_LEFT_WRIST  = 9
KP_RIGHT_WRIST = 10

HOLDER_DIST_THRESHOLD = 80   # pikseliai

STP_HISTORY_LEN = 10
STP_CHANNELS    = [32, 64]
STP_KERNEL_SIZE = 3


COLORS = {
    "left":  (0, 200, 50),    # žalia
    "right": (50, 100, 255),  # mėlyna
    "wire":  (0, 0, 200),     # raudona
}


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https")


def ensure_parent_dir(file_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def download_video_to_temp(url: str) -> str:
    suffix = os.path.splitext(urlparse(url).path)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    urllib.request.urlretrieve(url, tmp.name)
    return tmp.name


def info_log(enabled: bool, message: str) -> None:
    if enabled:
        print(message)


# =============================================================================
# 2. SEGMENTAVIMO MODELIS
# =============================================================================

CLASS_EPEE = 0
CLASS_WIRE = 1


class SwordSegmentor:

    def __init__(self, weights: str, conf: float = 0.40):
        if not Path(weights).exists():
            raise FileNotFoundError(
                f"Segmentavimo svoriai nerasti: {weights}\n"
                "Apmokyti modelį naudojant fencing_sword_tip_detection notebook Cell 3."
            )
        self.model = YOLO(weights)
        self.conf  = conf

    def predict(self, frame: np.ndarray) -> list:
        results = self.model.predict(
            source=frame, conf=self.conf, verbose=False
        )[0]

        masks = []
        if results.masks is not None:
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            for cls_id, m in zip(class_ids, results.masks.data):
                if cls_id != CLASS_EPEE:
                    continue
                mask_np = cv2.resize(
                    m.cpu().numpy().astype(np.float32),
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                masks.append(mask_np > 0.5)
        return masks


# =============================================================================
# 3. POZOS ĮVERTINIMAS
# =============================================================================

class PoseEstimator:

    def __init__(self, weights: str = "yolov8m-pose.pt", conf: float = 0.25):
        self.model = YOLO(weights)  
        self.conf  = conf

    def predict(self, frame: np.ndarray) -> list:
        results = self.model.predict(
            source=frame, conf=self.conf, verbose=False
        )[0]

        players = []
        if results.keypoints is None:
            return players

        boxes   = results.boxes.xyxy.cpu().numpy()
        kps_all = results.keypoints.data.cpu().numpy() 

        for box, kps in zip(boxes, kps_all):
            cx   = (box[0] + box[2]) / 2
            side = "left" if cx < frame.shape[1] / 2 else "right"
            players.append({"bbox": tuple(box.astype(int)), "kps": kps, "side": side})

        selected  = []
        left_seen = right_seen = False
        for p in players:
            if p["side"] == "left"  and not left_seen:
                selected.append(p); left_seen  = True
            if p["side"] == "right" and not right_seen:
                selected.append(p); right_seen = True
        return selected

    def get_wrist(self, player: dict):
        kps = player["kps"]
        lw  = kps[KP_LEFT_WRIST]
        rw  = kps[KP_RIGHT_WRIST]

        candidates = []
        if lw[2] > 0.3: candidates.append(lw)
        if rw[2] > 0.3: candidates.append(rw)
        if not candidates:
            return None

        if player["side"] == "left":
            best = max(candidates, key=lambda k: k[0])
        else:
            best = min(candidates, key=lambda k: k[0])
        return (float(best[0]), float(best[1]))


# =============================================================================
# 4. LAIKYTOJO IDENTIFIKAVIMAS IR GALIUKO APTIKIMAS
# =============================================================================

def identify_holder(masks, players, pose_estimator, dist_threshold=HOLDER_DIST_THRESHOLD):
    holder_map = {}
    for m_idx, mask in enumerate(masks):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        mask_pixels = np.column_stack([xs, ys]).astype(np.float32)

        best_player, best_dist = None, np.inf
        for p_idx, player in enumerate(players):
            wrist = pose_estimator.get_wrist(player)
            if wrist is None:
                continue
            wrist_arr = np.array([[wrist[0], wrist[1]]], dtype=np.float32)
            min_d     = cdist(wrist_arr, mask_pixels).min()
            if min_d < best_dist and min_d < dist_threshold:
                best_dist, best_player = min_d, p_idx

        if best_player is not None:
            holder_map[m_idx] = best_player
    return holder_map


def identify_sword_tip(mask: np.ndarray, wrist: tuple):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    pixels    = np.column_stack([xs, ys]).astype(np.float32)
    wrist_arr = np.array([[wrist[0], wrist[1]]], dtype=np.float32)
    far_idx   = np.argmax(cdist(wrist_arr, pixels).squeeze(0))
    return (int(pixels[far_idx, 0]), int(pixels[far_idx, 1]))


# =============================================================================
# 5. TCN PROGNOZAVIMO MODELIS
# =============================================================================

class SwordTipPreprocessor:

    def __init__(self, history_len: int = STP_HISTORY_LEN):
        self.history_len = history_len
        self._scale      = None
        self._buffer     = deque(maxlen=history_len)

    def set_reference(self, tip: tuple, wrist: tuple):
        sword_len   = np.linalg.norm(np.array(tip) - np.array(wrist))
        self._scale = sword_len if sword_len > 1e-3 else 1.0

    def update(self, tip, wrist):
        if self._scale is None:
            raise RuntimeError("Pirma iškvieskite set_reference().")

        if tip is not None and wrist is not None:
            corrected = (
                np.array(tip, np.float32) - np.array(wrist, np.float32)
            ) / self._scale
            self._buffer.append(corrected)
        else:
            self._buffer.append(np.array([np.nan, np.nan], np.float32))

        if len(self._buffer) < self.history_len:
            return None

        seq = np.stack(list(self._buffer), axis=1)
        for t in range(seq.shape[1]):
            if np.any(np.isnan(seq[:, t])):
                seq[:, t] = seq[:, t - 1] if t > 0 else 0.0
        return seq

    def decode(self, norm_pred: np.ndarray, wrist: tuple):
        tip_px = norm_pred * self._scale + np.array(wrist, np.float32)
        return (float(tip_px[0]), float(tip_px[1]))


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, dropout=0.1):
        super().__init__()
        self.pad        = (kernel_size - 1) * dilation
        self.conv1      = nn.Conv1d(in_channels,  out_channels, kernel_size, dilation=dilation)
        self.conv2      = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1        = nn.BatchNorm1d(out_channels)
        self.bn2        = nn.BatchNorm1d(out_channels)
        self.relu       = nn.ReLU()
        self.dropout    = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else None
        )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(nn.functional.pad(x,   (self.pad, 0)))))
        out = self.dropout(out)
        out = self.relu(self.bn2(self.conv2(nn.functional.pad(out, (self.pad, 0)))))
        out = self.dropout(out)
        res = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + res)


class SwordTipPredictor(nn.Module):

    def __init__(self, in_channels=2, channels=None, kernel_size=STP_KERNEL_SIZE,
                 history_len=STP_HISTORY_LEN):
        super().__init__()
        if channels is None:
            channels = STP_CHANNELS
        layers, prev_ch = [], in_channels
        for i, ch in enumerate(channels):
            layers.append(TemporalBlock(prev_ch, ch, kernel_size, dilation=2 ** i))
            prev_ch = ch
        self.tcn         = nn.Sequential(*layers)
        self.output_proj = nn.Conv1d(prev_ch, 2, kernel_size=1)

    def forward(self, x):
        h = self.tcn(x)
        return self.output_proj(h[:, :, -1:])


def load_stp_model(stp_weights: str) -> SwordTipPredictor:
    if not Path(stp_weights).exists():
        raise FileNotFoundError(
            f"TCN svoriai nerasti: {stp_weights}\n"
            "Apmokyti modelį naudojant notebook Cell 9 ir išsaugoti Cell 15."
        )
    ckpt  = torch.load(stp_weights, map_location=DEVICE)
    model = SwordTipPredictor(**ckpt["config"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# =============================================================================
# 6. STABILUMO FILTRAS
# =============================================================================

class StabilityFilter:

    def __init__(self,
                 max_jump_px: float = 80.0,
                 ema_alpha:   float = 0.4,
                 min_mask_px: int   = 200):
        self.max_jump = max_jump_px
        self.alpha    = ema_alpha
        self.min_mask = min_mask_px
        self._last_raw: tuple | None = None
        self._smoothed: tuple | None = None

    def update(self, tip, mask) -> tuple:

        # 1. Kaukės dydžio patikrinimas
        if tip is not None and mask is not None:
            if mask.sum() < self.min_mask:
                return self._smoothed, "rejected_mask"

        # 2. Šuolio patikrinimas
        if tip is not None and self._last_raw is not None:
            dist = np.linalg.norm(np.array(tip) - np.array(self._last_raw))
            if dist > self.max_jump:
                return self._smoothed, f"rejected_jump({dist:.0f}px)"

        # 3. EMA išlyginimas
        if tip is not None:
            self._last_raw = tip
            if self._smoothed is None:
                self._smoothed = tip
            else:
                sx = self.alpha * tip[0] + (1 - self.alpha) * self._smoothed[0]
                sy = self.alpha * tip[1] + (1 - self.alpha) * self._smoothed[1]
                self._smoothed = (sx, sy)
            return self._smoothed, "ok"

        return self._smoothed, "missing"

    def reset(self):
        self._last_raw = None
        self._smoothed = None


# =============================================================================
# 7. PAGRINDINIS SEKIMO VYKDYTOJAS
# =============================================================================

class SwordTipTracker:

    def __init__(self,
                 segmentor:     SwordSegmentor,
                 pose_estimator: PoseEstimator,
                 stp_model:     SwordTipPredictor,
                 dist_threshold: float = HOLDER_DIST_THRESHOLD,
                 max_jump_px:   float = 80.0,
                 ema_alpha:     float = 0.4,
                 min_mask_px:   int   = 200):
        self.seg       = segmentor
        self.pose      = pose_estimator
        self.stp       = stp_model.eval()
        self.dist_th   = dist_threshold

        self.preprocessors = {
            "left":  SwordTipPreprocessor(),
            "right": SwordTipPreprocessor(),
        }
        self._ref_set    = {"left": False, "right": False}
        self.tip_history = {"left": [],    "right": []}
        self.stability   = {
            "left":  StabilityFilter(max_jump_px, ema_alpha, min_mask_px),
            "right": StabilityFilter(max_jump_px, ema_alpha, min_mask_px),
        }
        self.filter_log = {"left": [], "right": []}

    def process_frame(self, frame: np.ndarray) -> dict:
        results = {
            "left":  {"tip": None, "wrist": None, "predicted": False,
                      "mask": None, "filter_status": "missing"},
            "right": {"tip": None, "wrist": None, "predicted": False,
                      "mask": None, "filter_status": "missing"},
        }

        masks   = self.seg.predict(frame)
        players = self.pose.predict(frame)

        if not players:
            for side in ("left", "right"):
                self.filter_log[side].append("no_player")
            return results

        holder_map = identify_holder(masks, players, self.pose, self.dist_th)

        for p_idx, player in enumerate(players):
            side  = player["side"]
            wrist = self.pose.get_wrist(player)
            results[side]["wrist"] = wrist
            prep  = self.preprocessors[side]
            filt  = self.stability[side]

            owned   = [masks[m] for m, p in holder_map.items() if p == p_idx]
            raw_tip = None
            mask    = None

            if owned and wrist is not None:
                mask    = np.any(owned, axis=0)
                raw_tip = identify_sword_tip(mask, wrist)

            # Stabilumo filtras
            stable_tip, status = filt.update(raw_tip, mask)
            self.filter_log[side].append(status)
            results[side]["filter_status"] = status
            results[side]["mask"]          = mask

            tip = stable_tip

            # TCN nuoroda
            if raw_tip is not None and wrist is not None and not self._ref_set[side]:
                prep.set_reference(raw_tip, wrist)
                self._ref_set[side] = True

            # TCN prognozė jei galiukas neaptiktas arba atmestas
            if self._ref_set[side] and wrist is not None:
                tcn_input = raw_tip if "rejected" not in status else None
                seq       = prep.update(tcn_input, wrist)
                if tip is None and seq is not None:
                    x_t  = torch.tensor(seq[None], dtype=torch.float32).to(DEVICE)
                    with torch.no_grad():
                        pred = self.stp(x_t).squeeze().cpu().numpy()
                    tip = prep.decode(pred, wrist)
                    results[side]["predicted"] = True

            results[side]["tip"] = tip
            if tip is not None:
                self.tip_history[side].append(tip)

        return results


# =============================================================================
# 8. VIZUALIZACIJA
# =============================================================================

def draw_tip_results(frame: np.ndarray, results: dict,
                     tip_history: dict, trail_len: int = 20) -> np.ndarray:
    vis = frame.copy()

    for side, res in results.items():
        color = COLORS[side]

        # Kaukė
        if res["mask"] is not None:
            overlay              = vis.copy()
            overlay[res["mask"]] = (
                np.array(overlay[res["mask"]], np.float32) * 0.6
                + np.array(color, np.float32) * 0.4
            ).astype(np.uint8)
            vis = cv2.addWeighted(overlay, 0.5, vis, 0.5, 0)

        # Riešas
        if res["wrist"] is not None:
            wx, wy = int(res["wrist"][0]), int(res["wrist"][1])
            cv2.circle(vis, (wx, wy), 6, color, -1)
            cv2.putText(vis, "W", (wx + 8, wy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Galiukas
        if res["tip"] is not None:
            tx, ty    = int(res["tip"][0]), int(res["tip"][1])
            thickness = 2 if res["predicted"] else -1
            cv2.circle(vis, (tx, ty), 8, color, thickness)
            if res["predicted"]:
                cv2.putText(vis, "PRED", (tx + 10, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Trajektorija
        trail = tip_history[side][-trail_len:]
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            c = tuple(int(v * alpha) for v in color)
            cv2.line(vis,
                     (int(trail[i - 1][0]), int(trail[i - 1][1])),
                     (int(trail[i][0]),     int(trail[i][1])), c, 2)


    h = frame.shape[0]
    cv2.putText(vis, "LEFT",  (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["left"],  2)
    cv2.putText(vis, "RIGHT", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["right"], 2)
    return vis


# =============================================================================
# 9. PAGRINDINIS EKSPORTAVIMO ĮRANKIS
# =============================================================================

def extract_tips(
    video_source:      str,
    seg_weights:       str,
    stp_weights:       str,
    output_json_path:  str,
    pose_weights:      str   = "yolov8m-pose.pt",
    generate_video:    bool  = False,
    output_video_path: Optional[str] = None,
    seg_conf:          float = 0.40,
    pose_conf:         float = 0.25,
    dist_threshold:    float = HOLDER_DIST_THRESHOLD,
    max_jump_px:       float = 80.0,
    ema_alpha:         float = 0.4,
    min_mask_px:       int   = 200,
    max_frames:        Optional[int] = None,
    enable_info_log:   bool  = True,
) -> dict:

    info_log(enable_info_log, f"[1/3] Kraunamas segmentavimo modelis: {seg_weights}")
    segmentor = SwordSegmentor(seg_weights, conf=seg_conf)

    info_log(enable_info_log, f"[2/3] Kraunamas pozos modelis: {pose_weights}")
    pose_est = PoseEstimator(pose_weights, conf=pose_conf)

    info_log(enable_info_log, f"[3/3] Kraunamas TCN modelis: {stp_weights}")
    stp_model = load_stp_model(stp_weights)

    tracker = SwordTipTracker(
        segmentor=segmentor,
        pose_estimator=pose_est,
        stp_model=stp_model,
        dist_threshold=dist_threshold,
        max_jump_px=max_jump_px,
        ema_alpha=ema_alpha,
        min_mask_px=min_mask_px,
    )

    temp_download_path = None
    local_video_path   = video_source

    if is_url(video_source):
        info_log(enable_info_log, f"Atsisiunčiamas video iš: {video_source}")
        temp_download_path = download_video_to_temp(video_source)
        local_video_path   = temp_download_path

    if not os.path.exists(local_video_path):
        raise FileNotFoundError(f"Video failas nerastas: {local_video_path}")

    cap = cv2.VideoCapture(local_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nepavyko atidaryti vaizdo įrašo: {local_video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit  = min(total, max_frames) if max_frames else total

    info_log(enable_info_log,
             f"Vaizdo parametrai: {width}x{height} @ {fps:.1f}fps, {total} kadrų | "
             f"Įrenginys: {DEVICE}")

    ensure_parent_dir(output_json_path)

    writer = None
    if generate_video:
        if not output_video_path:
            raise ValueError("Nurodykite output_video_path kai generate_video=True")
        ensure_parent_dir(output_video_path)
        writer = cv2.VideoWriter(
            output_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width, height),
        )

    json_records  = []
    n             = 0
    detected_tips = {"left": 0, "right": 0}
    predicted     = {"left": 0, "right": 0}

    with tqdm(total=limit, desc="Apdorojama", disable=not enable_info_log) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret or (max_frames and n >= max_frames):
                break

            res = tracker.process_frame(frame)

            record = {"frame": n, "sword_tips": {}}
            for side in ("left", "right"):
                tip   = res[side]["tip"]
                wrist = res[side]["wrist"]

                if tip is not None:
                    detected_tips[side] += 1
                if res[side]["predicted"]:
                    predicted[side] += 1

                record["sword_tips"][side] = {
                    "tip_x":       float(tip[0])           if tip   is not None else None,
                    "tip_y":       float(tip[1])           if tip   is not None else None,
                    "tip_x_norm":  float(tip[0] / width)   if tip   is not None else None,
                    "tip_y_norm":  float(tip[1] / height)  if tip   is not None else None,
                    "wrist_x_norm": float(wrist[0] / width)  if wrist is not None else None,
                    "wrist_y_norm": float(wrist[1] / height) if wrist is not None else None,
                    "predicted":   res[side]["predicted"],
                    "detected":    tip is not None,
                    "filter_status": res[side]["filter_status"],
                }
            json_records.append(record)

            if generate_video and writer is not None:
                vis = draw_tip_results(frame, res, tracker.tip_history)
                writer.write(vis)

            n += 1
            pbar.update(1)

    cap.release()
    if writer is not None:
        writer.release()

    # ── Išsaugojimas ──────────────────────────────────────────────────────────
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=2)

    if temp_download_path and os.path.exists(temp_download_path):
        os.remove(temp_download_path)

    # ── Filtro statistika ─────────────────────────────────────────────────────
    from collections import Counter
    filter_stats = {}
    for side in ("left", "right"):
        counts = Counter(tracker.filter_log[side])
        filter_stats[side] = {k: v for k, v in counts.items()}

    result_summary = {
        "input_video":         video_source,
        "output_json_path":    output_json_path,
        "output_video_path":   output_video_path if generate_video else None,
        "frame_width":         width,
        "frame_height":        height,
        "fps":                 fps,
        "total_frames":        n,
        "detected_tips":       detected_tips,
        "predicted_tips":      predicted,
        "filter_stats":        filter_stats,
        "device":              DEVICE,
    }

    info_log(enable_info_log, "\n✅ Baigta!")
    info_log(enable_info_log, f"   JSON: {output_json_path}")
    if generate_video:
        info_log(enable_info_log, f"   Video: {output_video_path}")
    for side in ("left", "right"):
        det_rate = 100 * detected_tips[side] / n if n > 0 else 0
        info_log(enable_info_log,
                 f"   [{side.upper()}] aptikta: {detected_tips[side]}/{n} ({det_rate:.1f}%)")

    return result_summary


# =============================================================================
# 10. KOMANDINĖS EILUTĖS SĄSAJA
# =============================================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description="Fechtavimo špagos galiuko aptikimas vaizdo įrašuose"
    )
    parser.add_argument("--input",        required=True,  help="Vaizdo įrašo kelias arba URL")
    parser.add_argument("--seg-weights",  required=True,  help="YOLOv8-seg svoriai (best.pt)")
    parser.add_argument("--stp-weights",  required=True,  help="TCN svoriai (stp_weights.pt)")
    parser.add_argument("--output-json",  required=True,  help="Išvesties JSON kelias")
    parser.add_argument("--pose-weights", default="yolov8m-pose.pt",
                        help="YOLOv8-pose svoriai (numatyta: automatinis parsisiuntimas)")
    parser.add_argument("--generate-video",   action="store_true")
    parser.add_argument("--output-video",     help="Anotuoto vaizdo kelias")
    parser.add_argument("--seg-conf",         type=float, default=0.40)
    parser.add_argument("--pose-conf",        type=float, default=0.25)
    parser.add_argument("--dist-threshold",   type=float, default=80.0)
    parser.add_argument("--max-jump-px",      type=float, default=80.0)
    parser.add_argument("--ema-alpha",        type=float, default=0.4)
    parser.add_argument("--min-mask-px",      type=int,   default=200)
    parser.add_argument("--max-frames",       type=int,   default=None)
    parser.add_argument("--disable-info-log", action="store_true")
    return parser


def main():
    parser = build_parser()
    args   = parser.parse_args()

    extract_tips(
        video_source      = args.input,
        seg_weights       = args.seg_weights,
        stp_weights       = args.stp_weights,
        output_json_path  = args.output_json,
        pose_weights      = args.pose_weights,
        generate_video    = args.generate_video,
        output_video_path = args.output_video,
        seg_conf          = args.seg_conf,
        pose_conf         = args.pose_conf,
        dist_threshold    = args.dist_threshold,
        max_jump_px       = args.max_jump_px,
        ema_alpha         = args.ema_alpha,
        min_mask_px       = args.min_mask_px,
        max_frames        = args.max_frames,
        enable_info_log   = not args.disable_info_log,
    )


if __name__ == "__main__":
    main()
