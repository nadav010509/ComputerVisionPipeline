"""Save and load detections / tracks in the MOTChallenge text format.

Each line: frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z
- frame is 1-based (first frame = 1)
- id is -1 for detections (no track yet); a track id after tracking
- x, y, z are unused in 2D and written as -1
"""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Detection:
    frame: int        # 1-based
    x: float          # left
    y: float          # top
    w: float
    h: float
    conf: float
    track_id: int = -1

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-center of the box: the point that touches the ground."""
        return self.x + self.w / 2, self.y + self.h

    @classmethod
    def from_xyxy(cls, frame: int, x1: float, y1: float, x2: float, y2: float,
                  conf: float, track_id: int = -1) -> "Detection":
        """Build from YOLO's (x1, y1, x2, y2) box format."""
        return cls(frame, x1, y1, x2 - x1, y2 - y1, conf, track_id)


def save_mot(path: str | Path, dets: list[Detection]) -> None:
    """Write detections to a MOT text file, sorted by frame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in sorted(dets, key=lambda d: (d.frame, d.track_id)):
            f.write(f"{d.frame},{d.track_id},{d.x:.2f},{d.y:.2f},{d.w:.2f},{d.h:.2f},"
                    f"{d.conf:.4f},-1,-1,-1\n")


def load_mot(path: str | Path, min_conf: float = 0.0) -> dict[int, list[Detection]]:
    """Read a MOT text file. Returns {frame: [detections]}.

    Also reads MOT17 det.txt / gt.txt files (extra columns are ignored).
    """
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            if len(p) < 7:
                raise ValueError(f"{path}:{line_no}: expected at least 7 columns, got {len(p)}")
            d = Detection(frame=int(float(p[0])), track_id=int(float(p[1])),
                          x=float(p[2]), y=float(p[3]), w=float(p[4]), h=float(p[5]),
                          conf=float(p[6]))
            if d.conf >= min_conf:
                by_frame[d.frame].append(d)
    return dict(by_frame)
