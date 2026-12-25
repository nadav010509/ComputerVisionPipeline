import numpy as np

def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    if len(pred) != len(gt):
        raise ValueError(f"Arrays must have the same length: {len(pred)} != {len(gt)}")
    
    return float(np.abs(pred - gt).mean())


