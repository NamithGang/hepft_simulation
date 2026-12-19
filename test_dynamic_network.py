# test_dynamic_network.py
"""
proc_availability and everything built on it must agree with pred_net_func,
which holds the last snapshot forever (review issue 6).

Run with:  pytest test_dynamic_network.py -q
"""
from __future__ import annotations

import random

from make_network    import NetworkGraph, Processor
from dynamic_network import DynamicNetwork

INF = float('inf')


def _net(procs) -> NetworkGraph:
    n = NetworkGraph()
    n.processors = {p: Processor(p) for p in procs}
    n.bandwidth = {(i, j): 1.0 for i in procs for j in procs if i != j}
    return n


def _random_dynamic(seed: int, procs=range(4)) -> tuple[DynamicNetwork, float]:
    """Random trace, including repeated timestamps and processors that are
    missing from the starting network."""
    R = random.Random(seed)
    procs = list(procs)
    dyn = DynamicNetwork(_net([p for p in procs if R.random() < 0.8]))
    t = 0.0
    for _ in range(R.randint(0, 8)):
        t += R.choice([R.uniform(0.5, 5), 0.0])
        dyn.add_snapshot(t, _net([p for p in procs if R.random() < 0.6]))
    return dyn, t


def _query_times(dyn, last, R):
    """Random times before, inside and after the trace, plus every timestamp."""
    return [R.uniform(-1, last + 10) for _ in range(40)] + list(dyn.timestamps)


def test_proc_up_at_time_agrees_with_pred_net_func():
    for seed in range(1000):
        dyn, last = _random_dynamic(seed)
        R = random.Random(seed)
        for p in range(4):
            for t in _query_times(dyn, last, R):
                assert dyn.proc_up_at_time(p, t) == dyn.pred_net_func(t).has_processor(p), \
                    f"seed {seed}, processor {p}, t={t}"


def test_next_online_time_agrees_with_pred_net_func():
    """next_online_time = first snapshot time after t at which the processor
    goes from down to up, found by stepping through pred_net_func."""
    for seed in range(1000):
        dyn, last = _random_dynamic(seed)
        R = random.Random(seed)
        for p in range(4):
            for t in _query_times(dyn, last, R):
                expected, y = INF, t
                was_up = dyn.pred_net_func(t).has_processor(p)
                while (y := dyn.next_snapshot_time(y)) != INF:
                    up = dyn.pred_net_func(y).has_processor(p)
                    if up and not was_up:
                        expected = y
                        break
                    was_up = up
                assert dyn.next_online_time(p, t) == expected, \
                    f"seed {seed}, processor {p}, t={t}"


def test_still_up_at_the_end_stays_up():
    dyn = DynamicNetwork(_net([0, 1]))
    dyn.add_snapshot(10, _net([1]))
    dyn.add_snapshot(20, _net([0, 1]))
    assert dyn.proc_availability(0) == {0.0: 10, 20: INF}
    assert dyn.proc_availability(1) == {0.0: INF}
    assert dyn.proc_up_at_time(0, 1000)


def test_volatility():
    # a network that never changes is perfectly stable, not volatile
    still = DynamicNetwork(_net([0, 1]))
    assert still.proc_volatility(0) == INF
    assert still.proc_volatility(0, horizon=30) == 30

    dyn = DynamicNetwork(_net([0, 1]))
    dyn.add_snapshot(10, _net([1]))
    dyn.add_snapshot(20, _net([0, 1]))
    # P0: up 0-10, then back at 20; the return exactly at the end of the
    # data is not counted as a zero-length period
    assert dyn.proc_volatility(0) == 10
    # with a window to t=30 the second period counts (20-30)
    assert dyn.proc_volatility(0, horizon=30) == 10
    assert dyn.proc_volatility(1, horizon=30) == 30
    # a processor that never appears
    assert dyn.proc_volatility(7) == 0.0
