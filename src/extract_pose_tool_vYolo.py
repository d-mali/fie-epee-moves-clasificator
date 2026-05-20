"""
COCO 17 → 15:
  0  head          = avg(nose=0, l_eye=1, r_eye=2)
  1  left_shoulder  = 5
  2  right_shoulder = 6
  3  left_elbow     = 7
  4  right_elbow    = 8
  5  left_wrist     = 9
  6  right_wrist    = 10
  7  left_hand      = 9  
  8  right_hand     = 10 
  9  left_hip       = 11
 10  right_hip      = 12
 11  left_knee      = 13
 12  right_knee     = 14
 13  left_foot      = 15 (čiurna)
 14  right_foot     = 16 (čiurna)
"""

import os
import json
import cv2
import numpy as np
import argparse
import tempfile
import urllib.request
from urllib.parse import urlparse
from pathlib import Path
from typing import Optional

BODY_COLOR   = (0, 220, 80)
LABEL_COLORS = [(0, 255, 0), (255, 255, 0)]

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

KEYPOINT_NAMES = [
    'head', 'left_shoulder', 'right_shoulder',
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
    'left_hand', 'right_hand',
    'left_hip', 'right_hip',
    'left_knee', 'right_knee',
    'left_foot', 'right_foot',
]

YOLO_MERGE_MAP = [
    [0, 1, 2],   #  0 head          = avg(nose, l_eye, r_eye)
    [5],          #  1 left_shoulder
    [6],          #  2 right_shoulder
    [7],          #  3 left_elbow
    [8],          #  4 right_elbow
    [9],          #  5 left_wrist
    [10],         #  6 right_wrist
    [9],          #  7 left_hand     = left_wrist (pakaitinis)
    [10],         #  8 right_hand    = right_wrist (pakaitinis)
    [11],         #  9 left_hip
    [12],         # 10 right_hip
    [13],         # 11 left_knee
    [14],         # 12 right_knee
    [15],         # 13 left_foot     = left_ankle
    [16],         # 14 right_foot    = right_ankle
]

N_COCO_KPS = 17  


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


def serialize_yolo_keypoints(kps_xy, kps_conf):
    result = []
    for coco_indices in YOLO_MERGE_MAP:
        xs, ys, vs = [], [], []
        for ci in coco_indices:
            if ci >= N_COCO_KPS:
                continue
            conf = float(kps_conf[ci])
            if conf < 0.1:
                continue
            xs.append(float(kps_xy[ci, 0]))
            ys.append(float(kps_xy[ci, 1]))
            vs.append(conf)
        if xs:
            result.append({
                'x':          float(np.mean(xs)),
                'y':          float(np.mean(ys)),
                'visibility': float(np.mean(vs)),
            })
        else:
            result.append({'x': 0.0, 'y': 0.0, 'visibility': 0.0})
    return result


def draw_pose(img, landmarks, width, height, draw_motion_dots=True):
    for i, j in MERGED_CONNECTIONS:
        if i >= len(landmarks) or j >= len(landmarks):
            continue
        a, b = landmarks[i], landmarks[j]
        if a.get('visibility', 0) < 0.2 or b.get('visibility', 0) < 0.2:
            continue
        cv2.line(img,
                 (int(a['x'] * width), int(a['y'] * height)),
                 (int(b['x'] * width), int(b['y'] * height)),
                 BODY_COLOR, 2)
    if draw_motion_dots:
        for lm in landmarks:
            if lm.get('visibility', 0) > 0.2:
                cv2.circle(img,
                           (int(lm['x'] * width), int(lm['y'] * height)),
                           4, BODY_COLOR, -1)


def get_pose_label_position(landmarks, width, height):
    xs = [int(lm['x'] * width)  for lm in landmarks if lm.get('visibility', 0) > 0.2]
    ys = [int(lm['y'] * height) for lm in landmarks if lm.get('visibility', 0) > 0.2]
    if not xs:
        return 10, 25
    return max(0, min(xs)), max(25, min(ys))


def extract_pose_yolo(
    video_source:           str,
    model_path:             str,  
    output_json_path:       str,
    generate_video:         bool = False,
    output_video_path:      Optional[str] = None,
    draw_motion_dots:       bool = True,
    num_poses:              int  = 2,
    pose_conf:              float = 0.25,
    pose_iou:               float = 0.45,
    progress_every_n_frames: int = 30,
    enable_info_log:        bool = True,
) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("Įdiekite ultralytics: pip install ultralytics")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"YOLO modelis nerastas: {model_path}")
    model = YOLO(model_path)

    ensure_parent_dir(output_json_path)

    temp_download_path = None
    local_video_path   = video_source
    if is_url(video_source):
        temp_download_path = download_video_to_temp(video_source)
        local_video_path   = temp_download_path

    if not os.path.exists(local_video_path):
        raise FileNotFoundError(f"Vaizdo įrašas nerastas: {local_video_path}")

    cap = cv2.VideoCapture(local_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nepavyko atidaryti: {local_video_path}")

    frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    info_log(enable_info_log,
             f"Vaizdo parametrai: {frame_width}×{frame_height} @ {fps:.1f}fps, "
             f"{total_frames} kadrų")
    info_log(enable_info_log, "Pradedamas YOLOv8-pose apdorojimas...")
    info_log(enable_info_log, f"JSON: {output_json_path}")

    out = None
    if generate_video:
        if not output_video_path:
            raise ValueError("generate_video=True reikia output_video_path")
        ensure_parent_dir(output_video_path)
        out = cv2.VideoWriter(
            output_video_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            fps, (frame_width, frame_height)
        )

    pose_data          = []
    frame_count        = 0
    detected_frames    = 0
    total_det_poses    = 0
    last_progress      = -1.0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            timestamp_ms   = int((frame_count / fps) * 1000)
            annotated      = frame.copy() if generate_video else None

            results = model(
                frame,
                conf=pose_conf,
                iou=pose_iou,
                max_det=num_poses,
                verbose=False,
            )

            frame_poses = []
            result      = results[0]

            if result.keypoints is not None and len(result.keypoints) > 0:
                kps_data = result.keypoints

                confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
                order = np.argsort(-confs)[:num_poses] if len(confs) else range(len(kps_data))

                for pose_idx, det_idx in enumerate(order):
                    kps_xy   = kps_data.xyn[det_idx].cpu().numpy() 
                    kps_conf = kps_data.conf[det_idx].cpu().numpy() 

                    serialized = serialize_yolo_keypoints(kps_xy, kps_conf)

                    if generate_video:
                        draw_pose(annotated, serialized,
                                  frame_width, frame_height, draw_motion_dots)
                        lx, ly = get_pose_label_position(
                            serialized, frame_width, frame_height)
                        cv2.putText(annotated, f"Fencer {pose_idx+1}",
                                    (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    LABEL_COLORS[pose_idx % len(LABEL_COLORS)], 2)

                    frame_poses.append({
                        'pose_index': pose_idx,
                        'landmarks':  serialized,
                    })

                detected_frames += 1
                total_det_poses += len(frame_poses)

                pose_data.append({
                    'frame':        frame_count,
                    'timestamp_ms': timestamp_ms,
                    'poses':        frame_poses,
                })

                if generate_video:
                    cv2.putText(annotated,
                                f"Kadras: {frame_count}/{total_frames}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
                    cv2.putText(annotated,
                                f"Pozos: {len(frame_poses)}",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 255, 0), 2)
            else:
                if generate_video:
                    cv2.putText(annotated,
                                f"Kadras: {frame_count}/{total_frames} - POZA NEAPTIKTA",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)

            if generate_video and out is not None:
                out.write(annotated)

            frame_count += 1

            if total_frames > 0:
                if (frame_count % progress_every_n_frames == 0
                        or frame_count == total_frames):
                    progress = frame_count / total_frames * 100
                    if progress != last_progress:
                        if enable_info_log:
                            print(f"\rProgresas: {progress:.1f}%"
                                  f" ({frame_count}/{total_frames})",
                                  end="", flush=True)
                        last_progress = progress

        if enable_info_log:
            print()

    finally:
        cap.release()
        if out is not None:
            out.release()

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(pose_data, f, indent=2)

    detection_rate = detected_frames / frame_count * 100 if frame_count else 0
    avg_poses      = total_det_poses / detected_frames if detected_frames else 0

    summary = {
        'input_video':                  video_source,
        'resolved_video_path':          local_video_path,
        'output_json_path':             output_json_path,
        'output_video_path':            output_video_path if generate_video else None,
        'model':                        'YOLOv8-pose',
        'frame_width':                  frame_width,
        'frame_height':                 frame_height,
        'fps':                          fps,
        'total_frames':                 frame_count,
        'detected_frames':              detected_frames,
        'total_detected_poses':         total_det_poses,
        'detection_rate':               detection_rate,
        'avg_poses_per_detected_frame': avg_poses,
    }

    if pose_data:
        all_vis = [
            lm['visibility']
            for rec in pose_data
            for pose in rec['poses']
            for lm in pose['landmarks']
        ]
        summary['avg_visibility'] = float(np.mean(all_vis))

    if temp_download_path and os.path.exists(temp_download_path):
        os.remove(temp_download_path)

    info_log(enable_info_log, "✅ Done")
    return summary


def build_parser():
    p = argparse.ArgumentParser(
        description="Extract pose landmarks using YOLOv8-pose"
    )
    p.add_argument('--input',          required=True)
    p.add_argument('--model',          required=True,
                   help='YOLOv8-pose .pt modelio kelias')
    p.add_argument('--output-json',    required=True)
    p.add_argument('--generate-video', action='store_true')
    p.add_argument('--output-video')
    p.add_argument('--no-motion-dots', action='store_true')
    p.add_argument('--num-poses',      type=int,   default=2)
    p.add_argument('--pose-conf',      type=float, default=0.25)
    p.add_argument('--pose-iou',       type=float, default=0.45)
    p.add_argument('--progress-every', type=int,   default=30)
    p.add_argument('--disable-info-log', action='store_true')
    return p


def main():
    args = build_parser().parse_args()
    extract_pose_yolo(
        video_source            = args.input,
        model_path              = args.model,
        output_json_path        = args.output_json,
        generate_video          = args.generate_video,
        output_video_path       = args.output_video,
        draw_motion_dots        = not args.no_motion_dots,
        num_poses               = args.num_poses,
        pose_conf               = args.pose_conf,
        pose_iou                = args.pose_iou,
        progress_every_n_frames = args.progress_every,
        enable_info_log         = not args.disable_info_log,
    )


if __name__ == '__main__':
    main()
