import pytest
from lunar_hazard.training.metrics import BinarySegmentationMetrics

def test_known_counts_and_metrics():
    m=BinarySegmentationMetrics(.5); m.update([[.9,.8,.2,.1]],[[1,0,1,0]]); r=m.compute()
    assert (r["tp"],r["fp"],r["tn"],r["fn"])==(1,1,1,1)
    assert r["iou"]==pytest.approx(1/3); assert r["precision"]==.5; assert r["recall"]==.5; assert r["f1"]==.5

def test_ignore_and_undefined():
    m=BinarySegmentationMetrics(); m.update([[.9,.1]],[[255,0]]); r=m.compute()
    assert r["tn"]==1 and r["precision"] is None and r["recall"] is None and r["iou"] is None and r["f1"] is None
