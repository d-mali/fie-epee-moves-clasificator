import os
import json
import cv2
import mediapipe as mp
import numpy as np
import argparse
import tempfile
import urllib.request
from urllib.parse import urlparse
from typing import Optional
from mediapipe.tasks.python import vision

BODY_COLOR = (0, 220, 80)
LEFT_COLOR = (255, 0, 0)       # blue
RIGHT_COLOR = (0, 0, 255)      # red
CENTER_COLOR = (0, 255, 255)   # yellow
LABEL_COLORS = [
    (0, 255, 0),
    (255, 255, 0)
]

LEFT_LANDMARKS = {
    1, 2, 3, 7,
    9,
    11, 13, 15, 17, 19, 21,
    23, 25, 27, 29, 31
}

RIGHT_LANDMARKS = {
    4, 5, 6, 8,
    10,
    12, 14, 16, 18, 20, 22,
    24, 26, 28, 30, 32
}
MERGED_CONNECTIONS = [
    (0, 1), (0, 2),
    (1, 2),
    (1, 3), (3, 5), (5, 7),
    (2, 4), (4, 6), (6, 8),
    (1, 9), (2, 10),
    (9, 10),
    (9, 11), (11, 13),
    (10, 12), (12, 14),
]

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


def draw_connections(img, landmarks, connections, color, width, height, thickness=2):
    for start_idx, end_idx in connections:
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        start_lm = landmarks[start_idx]
        end_lm   = landmarks[end_idx]

        if start_lm.get('visibility', 1.0) < 0.2 or end_lm.get('visibility', 1.0) < 0.2:
            continue

        x1 = int(start_lm['x'] * width)
        y1 = int(start_lm['y'] * height)
        x2 = int(end_lm['x']   * width)
        y2 = int(end_lm['y']   * height)

        cv2.line(img, (x1, y1), (x2, y2), color, thickness)

def draw_pose(img, landmarks, width, height, draw_motion_dots=True):
    draw_connections(img, landmarks, MERGED_CONNECTIONS, BODY_COLOR, width, height)
    if draw_motion_dots:
        for lm in landmarks:
            if lm['visibility'] > 0.2:
                x = int(lm['x'] * width)
                y = int(lm['y'] * height)
                cv2.circle(img, (x, y), 4, BODY_COLOR, -1)

def get_pose_label_position(landmarks, width, height):
    xs = [int(lm['x'] * width) for lm in landmarks]
    ys = [int(lm['y'] * height) for lm in landmarks]
    min_x = max(0, min(xs))
    min_y = max(25, min(ys))
    return min_x, min_y


MP_MERGE_MAP = [
    [0, 2, 5],    #  0 head
    [11],         #  1 left_shoulder
    [12],         #  2 right_shoulder
    [13],         #  3 left_elbow
    [14],         #  4 right_elbow
    [15],         #  5 left_wrist
    [16],         #  6 right_wrist
    [17, 19, 21], #  7 left_hand
    [18, 20, 22], #  8 right_hand
    [23],         #  9 left_hip
    [24],         # 10 right_hip
    [25],         # 11 left_knee
    [26],         # 12 right_knee
    [27, 29, 31], # 13 left_foot
    [28, 30, 32], # 14 right_foot
]

KEYPOINT_NAMES = [
    'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
    'left_hand', 'right_hand',
    'left_hip', 'right_hip',
    'left_knee', 'right_knee',
    'left_foot', 'right_foot',
]

def serialize_landmarks(landmarks):
    result = []
    for mp_indices in MP_MERGE_MAP:
        xs, ys, vs = [], [], []
        for mi in mp_indices:
            if mi >= len(landmarks):
                continue
            lm = landmarks[mi]
            vis = float(getattr(lm, 'visibility', 0.0))
            if vis < 0.1:
                continue
            xs.append(float(lm.x))
            ys.append(float(lm.y))
            vs.append(vis)
        if xs:
            result.append({
                'x': float(np.mean(xs)),
                'y': float(np.mean(ys)),
                'visibility': float(np.mean(vs)),
            })
        else:
            result.append({'x': 0.0, 'y': 0.0, 'visibility': 0.0})
    return result

def info_log(enabled: bool, message: str) -> None:
    if enabled:
        print(message)

def extract_pose(
    video_source: str,
    model_path: str,
    output_json_path: str,
    generate_video: bool = False,
    output_video_path: Optional[str] = None,
    draw_motion_dots: bool = True,
    num_poses: int = 2,
    min_pose_detection_confidence: float = 0.5,
    min_pose_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    progress_every_n_frames: int = 30,
    enable_info_log: bool = True
) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modelis nerastas: {model_path}")

    ensure_parent_dir(output_json_path)

    temp_download_path = None
    local_video_path = video_source

    if is_url(video_source):
        temp_download_path = download_video_to_temp(video_source)
        local_video_path = temp_download_path

    if not os.path.exists(local_video_path):
        raise FileNotFoundError(f"Video failas nerastas: {local_video_path}")

    cap = cv2.VideoCapture(local_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nepavyko atidaryti vaizdo įrašo: {local_video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0

    info_log(
        enable_info_log,
        f"Vaizdo parametrai: "
        f"(Plotis: {frame_width}px, Aukštis: {frame_height}px, FPS: {fps:.2f}, Viso kadrų: {total_frames})"
    )
    info_log(enable_info_log, "Pradedama apdoroti vaizdo įrašą...")
    info_log(enable_info_log, f"JSON bus išsaugotas: {output_json_path}")
    if generate_video:
        info_log(enable_info_log, f"Video bus išsaugotas: {output_video_path}")

    out = None
    if generate_video:
        if not output_video_path:
            raise ValueError("Jei generate_video=True, privalai nurodyti output_video_path")

        ensure_parent_dir(output_video_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarkerOptions = vision.PoseLandmarkerOptions
    PoseLandmarker = vision.PoseLandmarker
    RunningMode = vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=min_pose_detection_confidence,
        min_pose_presence_confidence=min_pose_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_segmentation_masks=False
    )

    pose_data = []
    frame_count = 0
    detected_frames = 0
    total_detected_poses = 0
    last_reported_progress = -1.0

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int((frame_count / fps) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                frame_poses = []
                annotated_frame = frame.copy() if generate_video else None

                if result.pose_landmarks and len(result.pose_landmarks) > 0:
                    detected_frames += 1
                    total_detected_poses += len(result.pose_landmarks)

                    for pose_idx, landmarks in enumerate(result.pose_landmarks):
                        serialized = serialize_landmarks(landmarks)  

                        if generate_video:
                            draw_pose(
                                annotated_frame,
                                serialized,            
                                frame_width,
                                frame_height,
                                draw_motion_dots=draw_motion_dots
                            )

                            label_x, label_y = get_pose_label_position(
                                serialized,             
                                frame_width,
                                frame_height
                            )
                            label_color = LABEL_COLORS[pose_idx % len(LABEL_COLORS)]

                            cv2.putText(
                                annotated_frame,
                                f"Fencer {pose_idx + 1}",
                                (label_x, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.7,
                                label_color,
                                2
                            )

                        frame_poses.append({
                            "pose_index": pose_idx,
                            "landmarks": serialized
                        })

                    pose_data.append({
                        "frame": frame_count,
                        "timestamp_ms": timestamp_ms,
                        "poses": frame_poses
                    })

                    if generate_video:
                        cv2.putText(
                            annotated_frame,
                            f"Kadras: {frame_count}/{total_frames}",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )
                        cv2.putText(
                            annotated_frame,
                            f"Pozos siame kadre: {len(result.pose_landmarks)}",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )
                else:
                    if generate_video:
                        cv2.putText(
                            annotated_frame,
                            f"Kadras: {frame_count}/{total_frames} - POZA NEAPTIKTA",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                if generate_video and out is not None:
                    out.write(annotated_frame)

                frame_count += 1

                if total_frames > 0:
                    should_report = (
                        frame_count % progress_every_n_frames == 0
                        or frame_count == total_frames
                    )
                    if should_report:
                        progress = (frame_count / total_frames) * 100
                        if progress != last_reported_progress:
                            if enable_info_log:
                                print(
                                    f"\rProgresas: {progress:.1f}% ({frame_count}/{total_frames})",
                                    end="",
                                    flush=True
                                )
                            last_reported_progress = progress

        if enable_info_log:
            print()

    finally:
        cap.release()
        if out is not None:
            out.release()

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(pose_data, f, indent=2)

    detection_rate = (detected_frames / frame_count) * 100 if frame_count > 0 else 0
    avg_poses_per_detected_frame = (
        total_detected_poses / detected_frames if detected_frames > 0 else 0
    )

    result_summary = {
        "input_video": video_source,
        "resolved_video_path": local_video_path,
        "output_json_path": output_json_path,
        "output_video_path": output_video_path if generate_video else None,
        "generate_video": generate_video,
        "draw_motion_dots": draw_motion_dots,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "fps": fps,
        "total_frames": frame_count,
        "detected_frames": detected_frames,
        "total_detected_poses": total_detected_poses,
        "detection_rate": detection_rate,
        "avg_poses_per_detected_frame": avg_poses_per_detected_frame
    }

    if pose_data:
        all_visibilities = [
            lm["visibility"]
            for frame_item in pose_data
            for pose_item in frame_item["poses"]
            for lm in pose_item["landmarks"]
        ]
        avg_visibility = float(np.mean(all_visibilities))
        result_summary["avg_visibility"] = avg_visibility

    if temp_download_path and os.path.exists(temp_download_path):
        os.remove(temp_download_path)

    info_log(enable_info_log, "✅ Done")
    return result_summary


def build_parser():
    parser = argparse.ArgumentParser(
        description="Extract pose landmarks from video using MediaPipe Pose Landmarker"
    )
    parser.add_argument("--disable-info-log", action="store_true", help="Disable console info printing")
    
    parser.add_argument("--input", required=True, help="Local video path or HTTP/HTTPS URL")
    parser.add_argument("--model", required=True, help="Path to pose_landmarker .task model")
    parser.add_argument("--output-json", required=True, help="Path to output JSON file")
    parser.add_argument("--generate-video", action="store_true", help="Generate annotated output video")
    parser.add_argument("--output-video", help="Path to output annotated video")
    parser.add_argument("--no-motion-dots", action="store_true", help="Disable landmark dots in generated video")
    parser.add_argument("--num-poses", type=int, default=2, help="Maximum number of poses to detect")
    parser.add_argument("--min-detection", type=float, default=0.5, help="Min pose detection confidence")
    parser.add_argument("--min-presence", type=float, default=0.5, help="Min pose presence confidence")
    parser.add_argument("--min-tracking", type=float, default=0.5, help="Min tracking confidence")
    parser.add_argument("--progress-every", type=int, default=30, help="Report progress every N frames")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    extract_pose(
        video_source=args.input,
        model_path=args.model,
        output_json_path=args.output_json,
        generate_video=args.generate_video,
        output_video_path=args.output_video,
        draw_motion_dots=not args.no_motion_dots,
        num_poses=args.num_poses,
        min_pose_detection_confidence=args.min_detection,
        min_pose_presence_confidence=args.min_presence,
        min_tracking_confidence=args.min_tracking,
        progress_every_n_frames=args.progress_everyparser.add_argument("--disable-info-log", action="store_true", help="Disable console info printing")
    )


if __name__ == "__main__":
    main()