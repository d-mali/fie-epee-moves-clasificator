import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path

NPY_PATH   = r"C:\Users\dauma\source\repos\fie-epee-moves-clasificator\dataset\processed\01_new_cut_left.npy"  
OUTPUT     = "preview.mp4"    
FPS        = 10
TITLE      = Path(NPY_PATH).stem

NAMES = [
    'head', 'l_shoulder', 'r_shoulder',
    'l_elbow', 'r_elbow',
    'l_wrist', 'r_wrist',
    'l_hand', 'r_hand',
    'l_hip', 'r_hip',
    'l_knee', 'r_knee',
    'l_foot', 'r_foot',
    'galiukas',
]

CONNS = [
    (0, 1), (0, 2), (1, 2),
    (1, 3), (3, 5), (5, 7),
    (2, 4), (4, 6), (6, 8),
    (1, 9), (2, 10), (9, 10),
    (9, 11), (11, 13),
    (10, 12), (12, 14),
    (6, 15), 
]

clip = np.load(NPY_PATH)   # (T, 16, 2)
T    = len(clip)
print(f"Forma: {clip.shape}  |  Kadrų: {T}")

pad   = 0.5
x_all = clip[:, :, 0]
y_all = clip[:, :, 1]
xlim  = (x_all.min() - pad, x_all.max() + pad)
ylim  = (y_all.max() + pad, y_all.min() - pad)

fig, ax = plt.subplots(figsize=(5, 7))
ax.set_facecolor("#1a1a2e")
fig.patch.set_facecolor("#1a1a2e")
ax.set_xlim(*xlim)
ax.set_ylim(*ylim)
ax.set_aspect('equal')
ax.axis('off')

lines      = [ax.plot([], [], color='#00d4ff', lw=1.8)[0] for _ in CONNS]
body_dots  = ax.scatter([], [], c='#00ff88', s=40, zorder=4)
tip_dot    = ax.scatter([], [], c='#ffff00', s=100, zorder=5,
                        marker='*', label='galiukas')
frame_txt  = ax.text(0.02, 0.97, '', transform=ax.transAxes,
                     color='white', fontsize=9, va='top')
title_txt  = ax.text(0.5, 1.02, TITLE, transform=ax.transAxes,
                     color='white', fontsize=10, ha='center')


def update(fi):
    pts = clip[fi]  

    for line, (i, j) in zip(lines, CONNS):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (xi == 0 and yi == 0) or (xj == 0 and yj == 0):
            line.set_data([], [])
        else:
            line.set_data([xi, xj], [yi, yj])

    # Kūno taškai (0–14)
    body = pts[:15]
    mask = ~((body[:, 0] == 0) & (body[:, 1] == 0))
    body_dots.set_offsets(body[mask])

    # Galiukas (15)
    gx, gy = pts[15]
    if gx == 0 and gy == 0:
        tip_dot.set_offsets(np.empty((0, 2)))
    else:
        tip_dot.set_offsets([[gx, gy]])

    frame_txt.set_text(f'Kadras {fi+1}/{T}')
    return lines + [body_dots, tip_dot, frame_txt]


ani = animation.FuncAnimation(
    fig, update, frames=T, interval=1000 // FPS, blit=True
)

out = Path(OUTPUT)

if out.suffix == '.gif':
    ani.save(str(out), writer='pillow', fps=FPS)
elif out.suffix == '.mp4':
    ani.save(str(out), writer='ffmpeg', fps=FPS,
             extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])

plt.close()
print(f"Išsaugota: {out.resolve()}")
