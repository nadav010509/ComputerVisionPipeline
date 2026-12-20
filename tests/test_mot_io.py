from mot_io import Detection, save_mot, load_mot

def test_roundtrip(tmp_path):
    dets = [Detection.from_xyxy(1, 10, 20, 30, 60, 0.9),
            Detection.from_xyxy(1, 50, 50, 60, 80, 0.4),
            Detection.from_xyxy(3, 0, 0, 5, 10, 0.7)]
    p = tmp_path / "det.txt"
    save_mot(p, dets)
    back = load_mot(p)
    assert sorted(back) == [1, 3]
    assert len(back[1]) == 2
    d = back[1][0]
    assert (d.x, d.y, d.w, d.h) == (10, 20, 20, 40)
    assert d.foot == (20, 60)

def test_min_conf(tmp_path):
    p = tmp_path / "det.txt"
    save_mot(p, [Detection(1, 0, 0, 1, 1, 0.9), Detection(1, 0, 0, 1, 1, 0.1)])
    assert len(load_mot(p, min_conf=0.5)[1]) == 1

def test_reads_mot17_gt_lines(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,1,912,484,97,109,0,7,1\n2,1,912,484,97,109,1,1,1\n")
    back = load_mot(p)
    assert back[2][0].track_id == 1
