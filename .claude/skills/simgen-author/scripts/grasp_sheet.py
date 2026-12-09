"""Eye-check sheet: real vs sim wrist frames at the same instant of the grasp.

Usage: python grasp_sheet.py <real dataset root> <sim dataset root> <out.jpg> [n=5]
Both roots are clean-stage LeRobot datasets on disk (CLEAN, and a `simgen generate` output).
Per episode (n spread over each dataset): the frame 0.5 s after the distal joint
(observation.state[:, 1]) reaches 90 % of its maximum, i.e. the object is held.
Top row real, bottom row sim. Compare where the object sits in the hand.
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

FPS = 30
VID = "videos/observation.images.cam0"
COL = "videos/observation.images.cam0/"


def row(root: Path, n: int, tag: str) -> np.ndarray:
    eps = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))
    data = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    tiles = []
    for k in np.linspace(0, len(eps) - 1, n).astype(int):
        e = eps.iloc[k]
        ei = int(e["episode_index"])
        distal = np.stack(data[data.episode_index == ei]["observation.state"].to_numpy())[:, 1]
        f = min(int(np.argmax(distal >= 0.9 * distal.max())) + FPS // 2, len(distal) - 1)
        video = root / VID / f"chunk-{int(e[COL + 'chunk_index']):03d}" / f"file-{int(e[COL + 'file_index']):03d}.mp4"
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, (float(e[COL + "from_timestamp"]) + f / FPS) * 1000)
        ok, img = cap.read()
        cap.release()
        img = cv2.resize(img if ok else np.zeros((240, 320, 3), np.uint8), (320, 240))
        cv2.putText(img, f"{tag} ep{ei} f{f} distal {distal[f]:.2f}", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(img)
    return np.hstack(tiles)


if __name__ == "__main__":
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    sheet = np.vstack([row(Path(sys.argv[1]), n, "REAL"), row(Path(sys.argv[2]), n, "SIM")])
    cv2.imwrite(sys.argv[3], sheet)
    print("wrote", sys.argv[3])
