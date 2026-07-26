from vecdb.cache import AdaptiveGate


def test_should_hit_uses_threshold():
    g = AdaptiveGate(threshold=0.9)
    assert g.should_hit(0.95) and not g.should_hit(0.8)


def test_tightens_when_false_hits():
    g = AdaptiveGate(threshold=0.85, target_precision=0.95, warmup=5, step=0.02)
    start = g.threshold
    for _ in range(40):
        g.record(correct=False)  # persistent false hits
    assert g.threshold > start
    assert g.threshold <= g.max_threshold


def test_loosens_when_precision_high():
    g = AdaptiveGate(threshold=0.95, target_precision=0.9, warmup=5, step=0.02)
    start = g.threshold
    for _ in range(40):
        g.record(correct=True)  # everything correct -> can relax
    assert g.threshold < start
    assert g.threshold >= g.min_threshold


def test_warmup_delays_adaptation():
    g = AdaptiveGate(threshold=0.9, warmup=10, step=0.05)
    for _ in range(9):
        g.record(correct=False)
    assert g.threshold == 0.9  # no change during warmup
    g.record(correct=False)
    g.record(correct=False)
    assert g.threshold > 0.9


def test_threshold_stays_in_bounds():
    g = AdaptiveGate(threshold=0.99, max_threshold=0.995, warmup=1, step=0.1)
    for _ in range(50):
        g.record(correct=False)
    assert g.threshold <= 0.995
