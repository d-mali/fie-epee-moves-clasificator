
import json
from pathlib import Path


from src.extract_pose_tool import KEYPOINT_NAMES 

N_BODY_PTS  = len(KEYPOINT_NAMES)  
N_FIELDS    = 3                     
FLAT_SIZE   = N_BODY_PTS * N_FIELDS 


def combine_pose_and_tips(
    pose_json:       str,
    tips_json:       str,
    output_json:     str,
    enable_info_log: bool = True,
) -> list:
    if not Path(pose_json).exists():
        raise FileNotFoundError(f"Pozos JSON nerastas: {pose_json}")
    if not Path(tips_json).exists():
        raise FileNotFoundError(f"Galiuko JSON nerastas: {tips_json}")

    with open(pose_json, encoding="utf-8") as f:
        raw_pose = json.load(f)
    with open(tips_json, encoding="utf-8") as f:
        raw_tips = json.load(f)

    if enable_info_log:
        print(f"Pozos kadrų   : {len(raw_pose)}")
        print(f"Galiuko kadrų : {len(raw_tips)}")
        print(f"Taškų/kadrą   : {N_BODY_PTS} + 1 galiukas = {N_BODY_PTS + 1}")

    pose_by_frame = {r["frame"]: r for r in raw_pose}
    tips_by_frame = {r["frame"]: r for r in raw_tips}
    all_frames    = sorted(set(pose_by_frame) | set(tips_by_frame))

    empty_tips = {"left": {"detected": False}, "right": {"detected": False}}
    combined   = []

    for frame_id in all_frames:
        pose_entry = pose_by_frame.get(frame_id)
        tips_entry = tips_by_frame.get(frame_id)

        record = {
            "frame":        frame_id,
            "timestamp_ms": pose_entry.get("timestamp_ms") if pose_entry else None,
            "poses":        pose_entry.get("poses", []) if pose_entry else [],
            "sword_tips":   tips_entry.get("sword_tips", empty_tips) if tips_entry else empty_tips,
        }

        feature = {}

        for pose_idx in range(2):
            key = f"pose_{pose_idx}"
            if pose_entry and pose_idx < len(pose_entry.get("poses", [])):
                lms  = pose_entry["poses"][pose_idx]["landmarks"] 
                flat = []
                for lm in lms:
                    flat.extend([
                        float(lm.get("x",          0.0)),
                        float(lm.get("y",          0.0)),
                        float(lm.get("visibility", 0.0)),
                    ])
                flat.extend([0.0] * (FLAT_SIZE - len(flat)))
                feature[key] = {
                    "landmarks_flat": flat, 
                    "landmarks_named": {
                        KEYPOINT_NAMES[i]: {
                            "x":          float(lms[i]["x"]),
                            "y":          float(lms[i]["y"]),
                            "visibility": float(lms[i].get("visibility", 0.0)),
                        }
                        for i in range(min(len(lms), N_BODY_PTS))
                    },
                }
            else:
                feature[key] = {
                    "landmarks_flat":  [0.0] * FLAT_SIZE,
                    "landmarks_named": {},
                }

        for side in ("left", "right"):
            td = record["sword_tips"].get(side, {})
            feature[f"tip_{side}"] = {
                "x_norm":    td.get("tip_x_norm"),
                "y_norm":    td.get("tip_y_norm"),
                "detected":  bool(td.get("detected",  False)),
                "predicted": bool(td.get("predicted", False)),
            }

        record["feature_vector"] = feature
        combined.append(record)

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False)

    if enable_info_log:
        pose_det  = sum(1 for r in combined if r["poses"])
        tip_det_l = sum(1 for r in combined if r["sword_tips"].get("left",  {}).get("detected"))
        tip_det_r = sum(1 for r in combined if r["sword_tips"].get("right", {}).get("detected"))
        print(f"\n✅ Kombinuotas failas: {output_json}")
        print(f"   Viso kadrų          : {len(combined)}")
        print(f"   Su poza             : {pose_det}")
        print(f"   Su galiuku (kairė)  : {tip_det_l}")
        print(f"   Su galiuku (dešinė) : {tip_det_r}")
        print(f"   Feature vector dydis: {FLAT_SIZE * 2} (pozos) + 6 (galiukai) = {FLAT_SIZE * 2 + 6}")

    return combined

import numpy as np

def combined_to_npy_both(
    combined:         list,
    output_path_left: str,
    output_path_right:str,
    W:                int,
    H:                int,
) -> tuple:
    import numpy as np

    left_frames  = []
    right_frames = []

    for record in combined:
        poses = record.get("poses", [])
        tips  = record.get("sword_tips", {})

        def hip_x(pose):
            lms = pose["landmarks"]
            return (lms[9]["x"] + lms[10]["x"]) / 2.0

        sorted_poses = sorted(poses, key=hip_x) if poses else []

        left_pose  = sorted_poses[0]  if len(sorted_poses) > 0 else None
        right_pose = sorted_poses[-1] if len(sorted_poses) > 1 else None

        left_frames.append(_pose_to_kpts(left_pose,  tips, W, H, fencer_side='left'))
        right_frames.append(_pose_to_kpts(right_pose, tips, W, H, fencer_side='right'))

    left_arr  = np.stack(left_frames,  axis=0)
    right_arr = np.stack(right_frames, axis=0) 

    np.save(output_path_left,  left_arr)
    np.save(output_path_right, right_arr)

    return left_arr, right_arr


def _pose_to_kpts(pose, tips_dict, W, H, fencer_side='left'):
    import numpy as np

    pts = np.zeros((15, 2), dtype=np.float32)

    if pose is not None:
        lms = pose["landmarks"]
        for i, lm in enumerate(lms[:15]):
            pts[i, 0] = float(lm.get("x", 0.0)) * W
            pts[i, 1] = float(lm.get("y", 0.0)) * H

    center         = (pts[9] + pts[10]) / 2.0
    shoulder_width = float(np.linalg.norm(pts[2] - pts[1]))

    if shoulder_width < 20.0 or pose is None:
        return np.zeros((16, 2), dtype=np.float32)

    pts_norm = (pts - center) / shoulder_width

    td = tips_dict.get(fencer_side, {})
    xn = td.get("tip_x_norm")
    yn = td.get("tip_y_norm")

    if xn is not None and yn is not None:
        tip_px   = np.array([xn * W, yn * H], dtype=np.float32)
        tip_norm = (tip_px - center) / shoulder_width
    else:
        tip_norm = np.zeros(2, dtype=np.float32)

    return np.vstack([pts_norm, tip_norm[np.newaxis]]) 

def combined_to_npy(
    combined:    list,
    output_path: str,
    W:           int,
    H:           int,
    T:           int = 30,
) -> "np.ndarray":
    import numpy as np
    frames_raw = []  

    for record in combined:
        poses = record.get("poses", [])
        tips  = record.get("sword_tips", {})

        if not poses:
            frames_raw.append(None)
            continue

        lms = poses[0]["landmarks"] 

        pts = np.zeros((15, 2), dtype=np.float32)
        for i, lm in enumerate(lms[:15]):
            pts[i, 0] = float(lm.get("x", 0.0)) * W
            pts[i, 1] = float(lm.get("y", 0.0)) * H

        l_shoulder = pts[1]
        r_shoulder = pts[2]
        l_hip      = pts[9]
        r_hip      = pts[10]

        center         = (l_hip + r_hip) / 2.0
        shoulder_width = float(np.linalg.norm(r_shoulder - l_shoulder))
        if shoulder_width < 1.0:
            shoulder_width = 1.0

        pts_norm = (pts - center) / shoulder_width  

        tip_pt = _pick_tip(tips, pts, W, H)      
        if tip_pt is not None:
            tip_norm = (tip_pt - center) / shoulder_width
        else:
            tip_norm = np.zeros(2, dtype=np.float32)

        frame_kpts = np.vstack([pts_norm, tip_norm[np.newaxis]])
        frames_raw.append(frame_kpts)

    valid = [f for f in frames_raw if f is not None]
    if not valid:
        clip = np.zeros((T, 16, 2), dtype=np.float32)
    else:
        arr = np.stack(valid, axis=0)  
        clip = _standardize(arr, T)   

    np.save(output_path, clip)
    return clip


def _pick_tip(tips_dict: dict, body_pts_px: "np.ndarray", W: int, H: int) -> "np.ndarray | None":
    import numpy as np

    best_pt   = None
    best_dist = float("inf")

    wrist_pts = [body_pts_px[5], body_pts_px[6]]  

    for td in tips_dict.values():
        xn = td.get("tip_x_norm")
        yn = td.get("tip_y_norm")
        if xn is None or yn is None:
            continue
        tip_px = np.array([xn * W, yn * H], dtype=np.float32)
        for w in wrist_pts:
            if w[0] == 0 and w[1] == 0:
                continue
            d = float(np.linalg.norm(tip_px - w))
            if d < best_dist:
                best_dist = d
                best_pt   = tip_px

    return best_pt


def _standardize(arr: "np.ndarray", T: int) -> "np.ndarray":
    import numpy as np

    n = len(arr)
    if n == T:
        return arr
    if n < T:
        pad  = np.repeat(arr[-1:], T - n, axis=0)
        return np.concatenate([arr, pad], axis=0)
    indices = np.linspace(0, n - 1, T, dtype=int)
    return arr[indices]


def load_combined(json_path: str) -> list:
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def combined_to_numpy(combined: list, include_tips: bool = True):
    import numpy as np

    rows = []
    meta = []

    for record in combined:
        fv = record.get("feature_vector", {})

        pose_feats = []
        for pose_idx in range(2):
            flat = fv.get(f"pose_{pose_idx}", {}).get("landmarks_flat", [0.0] * FLAT_SIZE)
            pose_feats.extend(flat)

        if include_tips:
            tip_feats = []
            for side in ("left", "right"):
                td = fv.get(f"tip_{side}", {})
                tip_feats.extend([
                    float(td.get("x_norm")  or 0.0),
                    float(td.get("y_norm")  or 0.0),
                    float(td.get("detected", False)),
                ])
            row = pose_feats + tip_feats 
        else:
            row = pose_feats            

        rows.append(row)
        meta.append({
            "frame":        record["frame"],
            "timestamp_ms": record.get("timestamp_ms"),
        })

    return np.array(rows, dtype=np.float32), meta