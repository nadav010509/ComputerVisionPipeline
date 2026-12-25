import os
import matplotlib.pyplot as plt
import numpy as np


def plot_counts(pred: np.ndarray, gt: np.ndarray, out_path: str) -> None:
    if len(pred) != len(gt):
        raise ValueError(f"Arrays must have the same length: {len(pred)} != {len(gt)}")

    frames = np.arange(1, len(pred) + 1)
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12.8, 9.6), sharey=True)

    ax[0].plot(frames, pred, color="tab:blue")
    ax[0].set_title("YOLO")
    ax[0].set_xlabel("Frame")
    ax[0].set_ylabel("People count")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(frames, gt, color="tab:orange")
    ax[1].set_title("Ground Truth")
    ax[1].set_xlabel("Frame")
    ax[1].grid(True, alpha=0.3)

    fig.suptitle("Occupancy Count: YOLO vs Ground Truth")
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    parent_dir = os.path.dirname(out_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    fig.savefig(out_path, dpi=100)
    plt.close(fig)
