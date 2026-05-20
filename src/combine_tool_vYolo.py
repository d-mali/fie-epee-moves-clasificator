
import json
import numpy as np
from pathlib import Path
from typing import Optional

from src.extract_pose_tool_vYolo import KEYPOINT_NAMES, YOLO_MERGE_MAP

N_BODY_PTS = len(KEYPOINT_NAMES)   
N_FIELDS   = 3                      
FLAT_SIZE  = N_BODY_PTS * N_FIELDS  

CLASSIFICATION_DIR = 'classification_vYolo'


def combine_pose_and_tips_yolo(
    pose_json:       str,
    tips_json:       str,
    output_json:     str,
    enable_info_log: bool = True,
) -> list:
    if not Path(pose_json).exists():
        raise FileNotFoundError(f"Pozos JSON nerastas: {pose_json}")
    if not Path(tips_json).exists():
        raise FileNotFoundError(f"Galiuko JSON nerastas: {tips_json}")

    with open(pose_json, encoding='utf-8') as f:
        raw_pose = json.load(f)
    with open(tips_json, encoding='utf-8') as f:
        raw_tips = json.load(f)

    if enable_info_log:
        print(f"[YOLO] Pozos kadrų   : {len(raw_pose)}")
        print(f"[YOLO] Galiuko kadrų : {len(raw_tips)}")
        print(f"[YOLO] Taškų/kadrą   : {N_BODY_PTS} + 1 galiukas")

    pose_by_frame = {r['frame']: r for r in raw_pose}
    tips_by_frame = {r['frame']: r for r in raw_tips}
    all_frames    = sorted(set(pose_by_frame) | set(tips_by_frame))

    empty_tips = {'left': {'detected': False}, 'right': {'detected': False}}
    combined   = []

    for frame_id in all_frames:
        pose_entry = pose_by_frame.get(frame_id)
        tips_entry = tips_by_frame.get(frame_id)

        record = {
            'frame':        frame_id,
            'timestamp_ms': pose_entry.get('timestamp_ms') if pose_entry else None,
            'poses':        pose_entry.get('poses', []) if pose_entry else [],
            'sword_tips':   tips_entry.get('sword_tips', empty_tips) if tips_entry else empty_tips,
        }

        feature = {}

        for pose_idx in range(2):
            key = f'pose_{pose_idx}'
            if pose_entry and pose_idx < len(pose_entry.get('poses', [])):
                lms  = pose_entry['poses'][pose_idx]['landmarks']
                flat = []
                for lm in lms:
                    flat.extend([
                        float(lm.get('x',          0.0)),
                        float(lm.get('y',          0.0)),
                        float(lm.get('visibility', 0.0)),
                    ])
                flat.extend([0.0] * (FLAT_SIZE - len(flat)))
                feature[key] = {
                    'landmarks_flat': flat,
                    'landmarks_named': {
                        KEYPOINT_NAMES[i]: {
                            'x':          float(lms[i]['x']),
                            'y':          float(lms[i]['y']),
                            'visibility': float(lms[i].get('visibility', 0.0)),
                        }
                        for i in range(min(len(lms), N_BODY_PTS))
                    },
                }
            else:
                feature[key] = {
                    'landmarks_flat':  [0.0] * FLAT_SIZE,
                    'landmarks_named': {},
                }

        for side in ('left', 'right'):
            td = record['sword_tips'].get(side, {})
            feature[f'tip_{side}'] = {
                'x_norm':    td.get('tip_x_norm'),
                'y_norm':    td.get('tip_y_norm'),
                'detected':  bool(td.get('detected',  False)),
                'predicted': bool(td.get('predicted', False)),
            }

        record['feature_vector'] = feature
        combined.append(record)

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    if enable_info_log:
        pose_det  = sum(1 for r in combined if r['poses'])
        tip_det_l = sum(1 for r in combined if r['sword_tips'].get('left',  {}).get('detected'))
        tip_det_r = sum(1 for r in combined if r['sword_tips'].get('right', {}).get('detected'))
        print(f"\n✅ [YOLO] Kombinuotas failas: {output_json}")
        print(f"   Viso kadrų     : {len(combined)}")
        print(f"   Su poza        : {pose_det}")
        print(f"   Su galiuku (K) : {tip_det_l}")
        print(f"   Su galiuku (D) : {tip_det_r}")

    return combined


def assign_sides_yolo(combined: list) -> list:
    def hip_x(pose):
        lms = pose['landmarks']
        return (lms[9]['x'] + lms[10]['x']) / 2.0

    for rec in combined:
        poses = rec.get('poses', [])
        if not poses:
            rec['left_pose']  = None
            rec['right_pose'] = None
        elif len(poses) == 1:
            hx = hip_x(poses[0])
            rec['left_pose']  = poses[0] if hx < 0.5 else None
            rec['right_pose'] = None     if hx < 0.5 else poses[0]
        else:
            sp = sorted(poses, key=hip_x)
            rec['left_pose']  = sp[0]
            rec['right_pose'] = sp[-1]
    return combined


def pose_to_row_yolo(pose, tips_dict: dict, side: str) -> np.ndarray:
    pts = np.zeros((16, 2), dtype=np.float32)
    if pose is not None:
        for i, lm in enumerate(pose['landmarks'][:15]):
            pts[i, 0] = float(lm.get('x', 0.0))
            pts[i, 1] = float(lm.get('y', 0.0))
    td = tips_dict.get(side, {})
    xn, yn = td.get('tip_x_norm'), td.get('tip_y_norm')
    if xn is not None and yn is not None:
        pts[15, 0] = float(xn)
        pts[15, 1] = float(yn)
    return pts


def combined_to_npy_both_yolo(
    combined:          list,
    output_path_left:  str,
    output_path_right: str,
) -> tuple:
    left_frames  = []
    right_frames = []

    for rec in combined:
        tips = rec.get('sword_tips', {})
        left_frames.append( pose_to_row_yolo(rec.get('left_pose'),  tips, 'left'))
        right_frames.append(pose_to_row_yolo(rec.get('right_pose'), tips, 'right'))

    arr_l = np.stack(left_frames,  axis=0)
    arr_r = np.stack(right_frames, axis=0)

    arr_r_inv = arr_r.copy()
    arr_r_inv[:, :, 0] = 1.0 - arr_r[:, :, 0]
    zm = (arr_r[:, :, 0] == 0) & (arr_r[:, :, 1] == 0)
    arr_r_inv[zm] = 0.0

    np.save(str(output_path_left),  arr_l)
    np.save(str(output_path_right), arr_r_inv)

    return arr_l, arr_r_inv


def standardize_clip(arr: np.ndarray, T: int = 30) -> np.ndarray:
    n = len(arr)
    if n == T:
        return arr
    if n < T:
        pad = np.repeat(arr[-1:], T - n, axis=0)
        return np.concatenate([arr, pad], axis=0)
    idx = np.linspace(0, n - 1, T, dtype=int)
    return arr[idx]


def normalize_clip_yolo(arr: np.ndarray) -> np.ndarray:
    arr  = arr.copy().astype(np.float32)
    T    = len(arr)

    centers = []
    scales  = []

    for t in range(T):
        pts      = arr[t]
        l_hip    = pts[9]
        r_hip    = pts[10]
        l_sho    = pts[1]
        r_sho    = pts[2]

        if (l_hip[0] == 0 and l_hip[1] == 0) or (r_hip[0] == 0 and r_hip[1] == 0):
            continue
        if (l_sho[0] == 0 and l_sho[1] == 0) or (r_sho[0] == 0 and r_sho[1] == 0):
            continue

        center = (l_hip + r_hip) / 2.0
        scale  = float(np.linalg.norm(r_sho - l_sho))
        if scale > 0.01:
            centers.append(center)
            scales.append(scale)

    if not centers:
        return arr

    global_center = np.mean(centers, axis=0)
    global_scale  = float(np.mean(scales))

    out = arr.copy()
    for t in range(T):
        pts       = arr[t].copy()
        zero_mask = (pts[:, 0] == 0) & (pts[:, 1] == 0)
        pts       = (pts - global_center) / global_scale
        pts[zero_mask] = 0.0
        out[t]    = pts

    return out
