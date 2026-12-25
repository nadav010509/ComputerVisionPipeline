import numpy as np
from mot_io import Detection

def count_in_roi(dets: dict[int, list[Detection]], roi_mask: np.ndarray, n_frames: int) -> np.ndarray:
    h, w = roi_mask.shape
    counts = np.zeros(n_frames, dtype=int)
    
    for frame_idx, frame_dets in dets.items():
        if not (1 <= frame_idx <= n_frames):
            continue

        c = 0
        for det in frame_dets:
            fx, fy = det.foot
            ix, iy = int(fx), int(fy)

            if 0 <= ix < w and 0 <= iy < h and roi_mask[iy, ix] > 0:
                c += 1

        counts[frame_idx - 1] = c

    return counts


def gt_count_in_roi(points: list[np.ndarray], roi_mask: np.ndarray) -> np.ndarray:
    h, w = roi_mask.shape
    counts = np.zeros(len(points), dtype=int)

    for frame_idx, frame_pts in enumerate(points):
        if frame_pts.size == 0:
            continue

        c = 0
        for pt in frame_pts:
            ix, iy = int(pt[0]), int(pt[1])
            if 0 <= ix < w and 0 <= iy < h and roi_mask[iy, ix] > 0:
                c += 1
        counts[frame_idx] = c
    return counts