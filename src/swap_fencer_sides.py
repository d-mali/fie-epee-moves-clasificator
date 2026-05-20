import numpy as np
import shutil
from pathlib import Path

SWAP_PAIRS = [
    (1, 2),    # left_shoulder  ↔ right_shoulder
    (3, 4),    # left_elbow     ↔ right_elbow
    (5, 6),    # left_wrist     ↔ right_wrist
    (7, 8),    # left_hand      ↔ right_hand
    (9, 10),   # left_hip       ↔ right_hip
    (11, 12),  # left_knee      ↔ right_knee
    (13, 14),  # left_foot      ↔ right_foot
]


def swap_sides(arr):
    out = arr.copy()
    for i, j in SWAP_PAIRS:
        out[:, i, :] = arr[:, j, :]
        out[:, j, :] = arr[:, i, :]
    return out


def swap_file(npy_path, overwrite=True):
    npy_path = Path(npy_path)
    arr = np.load(str(npy_path))

    assert arr.ndim == 3 and arr.shape[1] == 16 and arr.shape[2] == 2, \
        f"Netinkama forma: {arr.shape} — laukiama (T, 16, 2)"

    swapped = swap_sides(arr)

    if overwrite:
        shutil.copy2(npy_path, npy_path.with_stem(npy_path.stem + '_backup'))

    np.save(str(npy_path), swapped)
    print(f'✓ {npy_path.name}')
    return npy_path


# ══════════════════════════════════════════════════════════════════════════════
# KONFIGŪRACIJA
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    CLASS_ROOT = Path('dataset/classification')

    LEFT_HANDED_CLIPS = [
    ]

    FILES = [
    ]

    all_paths = []

    for name in LEFT_HANDED_CLIPS:
        found = list(CLASS_ROOT.rglob(f'{name}.npy'))
        if found:
            all_paths.extend(found)
        else:
            print(f'⚠ Nerastas: {name}')

    for f in FILES:
        p = Path(f)
        if p.exists():
            all_paths.append(p)
        else:
            print(f'⚠ Nerastas: {f}')

    print(f'Failų: {len(all_paths)}\n')
    for p in all_paths:
        swap_file(p, overwrite=True)
