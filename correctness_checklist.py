# correctness_checklist.py
"""
Deterministic correctness checklist for the testbench.

Every check is a small case whose answer was worked out BY HAND (the working
is in each check's docstring), so a check proves the code encodes the rule,
not just that it runs. Each check is marked PASS, FAIL or ERROR, and every
schedule a check produces is also run through the independent validator
(validator.py), which must report no violations.

Areas
  REPLAY  run_demo.simulate_on_dynamic and completion_time
  COMM    dynamic_network.comm_cost_integrated
  PLAN    HEPFT processor selection (hepft / hepft_helpers)
  RANK    task ranking (make_dag.compute_ranks, rank_tasks)
  AVAIL   dynamic_network availability helpers (review issue 6)
  INV     invariants that must hold on bigger cases (compete_test cases)
  VAL     the validator itself: it must accept valid schedules and catch
          each kind of broken one

Run
  python correctness_checklist.py                 run everything
  python correctness_checklist.py --list          list the checks
  python correctness_checklist.py --only R1,P2    run some checks
  python correctness_checklist.py --area REPLAY   run one area
  python correctness_checklist.py --out results   where to write the reports
  pytest correctness_checklist.py -q              one pytest test per check

Results are printed and written to
  correctness_checklist.md    checklist: [x] = PASS, [ ] = FAIL / ERROR
  correctness_results.json    machine-readable results
The exit code is 0 only if every selected check passed.

Adding a check
  @check("R10", "REPLAY", "One-line description")
  def _(ctx):
      '''Hand calculation: ... (shown in the report)'''
      ...build a tiny case, run the code...
      ctx.expect("what is compared", actual, expected)
      ctx.valid(dag, schedule, dynamic_net=dyn)      # validator must pass
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import textwrap
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from make_dag        import TaskDAG, Task
from make_network    import NetworkGraph, Processor
from dynamic_network import DynamicNetwork
from hepft           import calc_hepft
from hepft_helpers   import fit_in_gap, choose_processor, output_can_leave, rank_tasks
from run_demo        import simulate_on_dynamic, completion_time
from validator       import validate_schedule, transfer_time_dynamic, _timeline

INF = float('inf')
TOL = 1e-6


# ═════════════════════════════════════════════════════════════════════════════
# Framework
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Assertion:
    label:    str
    ok:       bool
    expected: str = ""
    actual:   str = ""


@dataclass
class Result:
    id:         str
    area:       str
    title:      str
    status:     str                       # PASS / FAIL / ERROR
    assertions: list[Assertion] = field(default_factory=list)
    error:      str = ""
    hand_calc:  str = ""

    def failures(self) -> list[str]:
        out = [f"{a.label}: expected {a.expected}, got {a.actual}"
               for a in self.assertions if not a.ok]
        if self.error:
            out.append(self.error.strip().splitlines()[-1])
        return out


@dataclass
class Check:
    id:    str
    area:  str
    title: str
    func:  object


CHECKS: list[Check] = []


def check(check_id: str, area: str, title: str):
    """Register a check."""
    def wrap(func):
        if any(c.id == check_id for c in CHECKS):
            raise ValueError(f"duplicate check id {check_id}")
        CHECKS.append(Check(check_id, area, title, func))
        return func
    return wrap


def _fmt(x):
    if isinstance(x, float):
        return "inf" if x == INF else f"{x:g}"
    return repr(x)


def _close(a, b, tol=TOL) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    return a == b


class Context:
    """Passed to each check; collects its assertions."""

    def __init__(self):
        self.assertions: list[Assertion] = []

    def expect(self, label, actual, expected, tol=TOL):
        """actual must equal expected (numbers within a relative tolerance)."""
        self.assertions.append(Assertion(label, _close(actual, expected, tol),
                                         _fmt(expected), _fmt(actual)))

    def expect_true(self, label, condition, detail=""):
        self.assertions.append(Assertion(label, bool(condition), "True",
                                         f"False {detail}".strip()))

    def valid(self, dag, schedule, label="validator: no violations", **kwargs):
        """The independent validator must report no violations."""
        violations = validate_schedule(dag, schedule, **kwargs)
        self.assertions.append(Assertion(
            label, not violations, "no violations",
            "; ".join(str(v) for v in violations[:3]) +
            (f" (+{len(violations) - 3} more)" if len(violations) > 3 else "")))

    def violations(self, label, dag, schedule, expected_rules: set[str], **kwargs):
        """The validator must report exactly these kinds of violation."""
        got = {v.rule for v in validate_schedule(dag, schedule, **kwargs)}
        self.assertions.append(Assertion(label, got == expected_rules,
                                         str(sorted(expected_rules)), str(sorted(got))))


def run_check(c: Check) -> Result:
    ctx = Context()
    doc = textwrap.dedent(c.func.__doc__ or "").strip()
    try:
        c.func(ctx)
    except Exception:
        return Result(c.id, c.area, c.title, "ERROR", ctx.assertions,
                      traceback.format_exc(), doc)
    if not ctx.assertions:
        return Result(c.id, c.area, c.title, "ERROR", [], "check made no assertions", doc)
    status = "PASS" if all(a.ok for a in ctx.assertions) else "FAIL"
    return Result(c.id, c.area, c.title, status, ctx.assertions, "", doc)


# ═════════════════════════════════════════════════════════════════════════════
# Builders
# ═════════════════════════════════════════════════════════════════════════════

def net(procs, bw=5.0) -> NetworkGraph:
    """Network on `procs`. bw = one bandwidth for every link, or a
    {(src, dst): bw} dict ({} = processors up but no links)."""
    n = NetworkGraph()
    n.processors = {p: Processor(p) for p in procs}
    if isinstance(bw, dict):
        n.bandwidth = dict(bw)
    else:
        n.bandwidth = {(i, j): bw for i in procs for j in procs if i != j}
    return n


def dyn(base, *changes) -> DynamicNetwork:
    """DynamicNetwork starting from `base`, then (time, network) changes."""
    d = DynamicNetwork(base)
    for t, n in changes:
        d.add_snapshot(t, n)
    return d


def dag_of(costs: dict, edges: dict | None = None) -> TaskDAG:
    d = TaskDAG()
    for t, c in costs.items():
        d.nodes[t] = Task(t, dict(c))
    for (a, b), size in (edges or {}).items():
        d.add_edge(a, b, size)
    return d


def replay(dag, d, plan):
    reasons, stats = {}, {}
    actual = simulate_on_dynamic(dag, d, plan, reasons, stats)
    return actual, reasons, stats


# ═════════════════════════════════════════════════════════════════════════════
# REPLAY — simulate_on_dynamic and completion_time
# ═════════════════════════════════════════════════════════════════════════════

@check("R1", "REPLAY", "A task never starts before its planned start")
def _(ctx):
    """Task A (run time 2 on P0) is planned to start at 5. Nothing else is
    happening, so it starts at 5 and finishes at 7. Completion = 7."""
    g = dag_of({"A": {0: 2}})
    d = dyn(net([0, 1]))
    actual, _, st = replay(g, d, {"A": (0, 5, 7)})
    ctx.expect("A actual", actual["A"], (0, 5, 7))
    ctx.expect("completion", completion_time(actual, 0), 7)
    ctx.expect("late tasks", st["late_tasks"], 0)
    ctx.valid(g, actual, dynamic_net=d)


@check("R2", "REPLAY", "A processor runs its tasks in planned order, waiting while busy")
def _(ctx):
    """A and B (run time 3 each) are planned on P0 at 0-3 and 3-6. P0 is down
    until t=2 (a second snapshot at t=0 replaces the base network, so this
    also checks that the last snapshot at a timestamp counts).
    A waits for P0: 2-5. B waits for A: 5-8. Both finish late. Completion = 8."""
    g = dag_of({"A": {0: 3}, "B": {0: 3}})
    d = dyn(net([0, 1]), (0, net([1])), (2, net([0, 1])))
    actual, _, st = replay(g, d, {"A": (0, 0, 3), "B": (0, 3, 6)})
    ctx.expect("A actual", actual["A"], (0, 2, 5))
    ctx.expect("B actual", actual["B"], (0, 5, 8))
    ctx.expect("late tasks", st["late_tasks"], 2)
    ctx.expect("completion", completion_time(actual, 0), 8)
    ctx.valid(g, actual, dynamic_net=d)


@check("R3", "REPLAY", "A task waits for a processor that is down at its start")
def _(ctx):
    """A (run time 2) is planned on P0 at 1-3. P0 is down from 0 until 4.
    A starts when P0 returns: 4-6."""
    g = dag_of({"A": {0: 2}})
    d = dyn(net([0, 1]), (0, net([1])), (4, net([0, 1])))
    actual, _, _ = replay(g, d, {"A": (0, 1, 3)})
    ctx.expect("A actual", actual["A"], (0, 4, 6))
    ctx.valid(g, actual, dynamic_net=d)


@check("R4", "REPLAY", "A processor drop mid-task loses the work and restarts it")
def _(ctx):
    """A (run time 5) is planned on P0 at 0-5. P0 drops at 2 and returns at 6.
    A runs 0-2, the 2 units are lost, it restarts at 6: 6-11.
    Lost work = 2, late tasks = 1, completion = 11."""
    g = dag_of({"A": {0: 5}})
    d = dyn(net([0, 1]), (2, net([1])), (6, net([0, 1])))
    actual, _, st = replay(g, d, {"A": (0, 0, 5)})
    ctx.expect("A actual", actual["A"], (0, 6, 11))
    ctx.expect("lost work", st["lost_work"], 2)
    ctx.expect("late tasks", st["late_tasks"], 1)
    ctx.expect("completion", completion_time(actual, 0), 11)
    ctx.valid(g, actual, dynamic_net=d)


@check("R5", "REPLAY", "A transfer pauses while the link is missing, then resumes")
def _(ctx):
    """A (P0, 0-1) sends 10 units to B (P1, run time 1); bandwidth 5.
    The link is missing from t=2 to t=4. Sending starts at 1:
    5 units by t=2, paused 2-4, last 5 units 4-5. Data arrives at 5.
    B was planned at 3 (no pause) but starts at 5: 5-6. Completion = 6."""
    g = dag_of({"A": {0: 1}, "B": {1: 1}}, {("A", "B"): 10})
    d = dyn(net([0, 1], 5), (2, net([0, 1], {})), (4, net([0, 1], 5)))
    actual, _, _ = replay(g, d, {"A": (0, 0, 1), "B": (1, 3, 4)})
    ctx.expect("B actual", actual["B"], (1, 5, 6))
    ctx.expect("completion", completion_time(actual, 0), 6)
    ctx.valid(g, actual, dynamic_net=d)


@check("R6", "REPLAY", "Data that can never arrive fails the task and its descendants")
def _(ctx):
    """A (P0, 0-1) -> B (P1) -> C (P1). The P0->P1 link disappears at t=0.5
    and never returns, so A's data can never reach B: B fails, and C fails
    because its parent failed. Completion = inf."""
    g = dag_of({"A": {0: 1}, "B": {1: 1}, "C": {1: 1}},
               {("A", "B"): 5, ("B", "C"): 5})
    d = dyn(net([0, 1], 5), (0.5, net([0, 1], {})))
    actual, reasons, _ = replay(g, d, {"A": (0, 0, 1), "B": (1, 2, 3), "C": (1, 3, 4)})
    ctx.expect("A actual", actual["A"], (0, 0, 1))
    ctx.expect("B failed", actual["B"][1], INF)
    ctx.expect("C failed", actual["C"][1], INF)
    ctx.expect("failed tasks with a reason", sorted(reasons), ["B", "C"])
    ctx.expect_true("C's reason is its failed parent",
                    reasons.get("C", "").startswith("parent"), reasons.get("C"))
    ctx.expect("completion", completion_time(actual, 0), INF)
    ctx.valid(g, actual, dynamic_net=d, allow_failed=True)


@check("R7", "REPLAY", "Data between tasks on the same processor takes no time")
def _(ctx):
    """A (0-2) and B (run time 3) are both on P0 with 100 units between them
    and bandwidth 1. No transfer is needed, so B runs 2-5."""
    g = dag_of({"A": {0: 2}, "B": {0: 3}}, {("A", "B"): 100})
    d = dyn(net([0, 1], 1))
    actual, _, _ = replay(g, d, {"A": (0, 0, 2), "B": (0, 2, 5)})
    ctx.expect("B actual", actual["B"], (0, 2, 5))
    ctx.valid(g, actual, dynamic_net=d)


@check("R8", "REPLAY", "Completion time is measured from the frame start, idle time included")
def _(ctx):
    """A single task runs 3-5. From frame start 0 that is 5 (not 2: the 3
    units of waiting count, review issue 3). From frame start 1 it is 4.
    An empty or failed schedule has completion inf."""
    ctx.expect("from frame start 0", completion_time({"A": (0, 3, 5)}, 0), 5)
    ctx.expect("from frame start 1", completion_time({"A": (0, 3, 5)}, 1), 4)
    ctx.expect("empty schedule", completion_time({}, 0), INF)
    ctx.expect("failed task", completion_time({"A": (0, INF, INF)}, 0), INF)


# ═════════════════════════════════════════════════════════════════════════════
# COMM — comm_cost_integrated
# ═════════════════════════════════════════════════════════════════════════════

@check("C1", "COMM", "A transfer follows a bandwidth change partway through")
def _(ctx):
    """Bandwidth 5 until t=2, then 1. Send 10 units at t=1: 5 units by t=2,
    the other 5 at bandwidth 1 take 5 more. Arrives at 7, duration 6."""
    d = dyn(net([0, 1], 5), (2, net([0, 1], 1)))
    ctx.expect("duration", d.comm_cost_integrated(0, 1, 10, 1), 6)


@check("C2", "COMM", "A transfer pauses while the link is missing")
def _(ctx):
    """Bandwidth 5, link missing 2-4. Send 10 at t=1: 1-2 sends 5, pause,
    4-5 sends 5. Duration 4."""
    d = dyn(net([0, 1], 5), (2, net([0, 1], {})), (4, net([0, 1], 5)))
    ctx.expect("duration", d.comm_cost_integrated(0, 1, 10, 1), 4)


@check("C3", "COMM", "A link that never returns gives inf; same processor gives 0")
def _(ctx):
    """Link disappears at t=0.5 for good: any later transfer is inf.
    Source and destination the same: 0, whatever the data size."""
    d = dyn(net([0, 1], 5), (0.5, net([0, 1], {})))
    ctx.expect("link gone forever", d.comm_cost_integrated(0, 1, 5, 1), INF)
    ctx.expect("same processor", d.comm_cost_integrated(0, 0, 1000, 1), 0)


@check("C4", "COMM", "A transfer that ends exactly at a change uses the old bandwidth")
def _(ctx):
    """Bandwidth 5 until t=2, then 1. Send 5 units at t=1: done exactly at
    t=2 at bandwidth 5. Duration 1."""
    d = dyn(net([0, 1], 5), (2, net([0, 1], 1)))
    ctx.expect("duration", d.comm_cost_integrated(0, 1, 5, 1), 1)


@check("C5", "COMM", "comm_cost_integrated agrees with the validator's own calculation")
def _(ctx):
    """Differential check: 3000 random transfers on 300 random networks
    (fixed seeds, so it is deterministic). The validator works out transfer
    times independently; the two must agree."""
    worst, cases = 0.0, 0
    for seed in range(300):
        R = random.Random(seed)
        P = [0, 1, 2]
        d = dyn(net(P, R.choice([1, 2, 5])))
        t = 0.0
        for _ in range(R.randint(0, 6)):
            t += R.choice([R.uniform(0.2, 4), 0.0])
            bw = {(i, j): R.choice([0.5, 1, 3]) for i in P for j in P
                  if i != j and R.random() < 0.7}
            d.add_snapshot(t, net(P, bw))
        tl = _timeline(d)
        for _ in range(10):
            s, k = R.choice(P), R.choice(P)
            size, send = R.uniform(0, 20), R.uniform(-1, t + 5)
            a = d.comm_cost_integrated(s, k, size, send)
            b = transfer_time_dynamic(tl, s, k, size, send)
            cases += 1
            if not _close(a, b, 1e-9):
                ctx.expect(f"seed {seed}: {s}->{k} size {size:.3g} at {send:.3g}", a, b, 1e-9)
                return
    ctx.expect_true(f"all {cases} transfers agree", True)


# ═════════════════════════════════════════════════════════════════════════════
# PLAN — HEPFT processor selection
# ═════════════════════════════════════════════════════════════════════════════

@check("P1", "PLAN", "A task waits for a busy fast processor when that finishes sooner")
def _(ctx):
    """Static HEPFT. X: 4 on P0, 10 on P1. Y: 2 on P0, 10 on P1. No edges.
    Ranks: X = (4+10)/2 = 7, Y = 6, so X goes first: P0 0-4 (beats P1 0-10).
    Y: P0 after X = 4-6, P1 = 0-10. Earliest finish is P0: Y = 4-6."""
    g = dag_of({"X": {0: 4, 1: 10}, "Y": {0: 2, 1: 10}})
    base = net([0, 1])
    s = calc_hepft(g, base, is_dynamic=False)
    ctx.expect("X", s["X"], (0, 0, 4))
    ctx.expect("Y", s["Y"], (0, 4, 6))
    ctx.valid(g, s, network=base, comm="static", check_availability=False)


@check("P2", "PLAN", "A task waits for a fast processor that comes back soon (issue 4)")
def _(ctx):
    """Dynamic HEPFT. Z: 2 on P0, 10 on P1. P0 is down until t=3.
    P0: wait until 3, run 3-5. P1: run 0-10. Earliest finish is P0: Z = 3-5."""
    g = dag_of({"Z": {0: 2, 1: 10}})
    base = net([0, 1])
    d = dyn(base, (0, net([1])), (3, net([0, 1])))
    s = calc_hepft(g, base, d, is_dynamic=True)
    ctx.expect("Z", s["Z"], (0, 3, 5))
    ctx.valid(g, s, dynamic_net=d)


@check("P3", "PLAN", "A processor that would drop mid-task is not used during the drop")
def _(ctx):
    """Dynamic HEPFT. W: 4 on P0, 7 on P1. P0 drops at 2, returns at 10.
    P0 can't run 0-4 (drops at 2); next chance is 10-14. P1 runs 0-7.
    Earliest finish is P1: W = 0-7."""
    g = dag_of({"W": {0: 4, 1: 7}})
    base = net([0, 1])
    d = dyn(base, (2, net([1])), (10, net([0, 1])))
    s = calc_hepft(g, base, d, is_dynamic=True)
    ctx.expect("W", s["W"], (1, 0, 7))
    ctx.valid(g, s, dynamic_net=d)


@check("P4", "PLAN", "Insertion: a task fills the earliest idle gap that fits")
def _(ctx):
    """Processor busy at [0,2) and [5,8).
    ready 1, length 3 -> fits the gap 2-5, start 2
    ready 1, length 4 -> no gap fits, start after the last task, 8
    ready 9, length 1 -> after everything, start 9
    ready 0, length 0 on an idle processor -> start 0"""
    busy = [(0, 2), (5, 8)]
    ctx.expect("fits the gap", fit_in_gap(busy, 1, 3), 2)
    ctx.expect("too long for the gap", fit_in_gap(busy, 1, 4), 8)
    ctx.expect("after everything", fit_in_gap(busy, 9, 1), 9)
    ctx.expect("idle processor", fit_in_gap([], 0, 0), 0)


@check("P5", "PLAN", "Finish time = max(data ready, processor free) + run time")
def _(ctx):
    """choose_processor with P0: data ready 5, run 2; P1: data ready 1, run 7.
    Idle processors: P0 finishes 7, P1 finishes 8 -> P0, 5-7.
    P0 busy at [4,9): P0 can start at 9, finishes 11; P1 finishes 8 -> P1, 1-8."""
    options = {0: (5, 2), 1: (1, 7)}
    ctx.expect("idle processors", choose_processor(options, {0: [], 1: []},
                                                   is_dynamic=False), (0, 5, 7))
    ctx.expect("P0 busy", choose_processor(options, {0: [(4, 9)], 1: []},
                                           is_dynamic=False), (1, 1, 8))


@check("P6", "PLAN", "A child's inputs must all reach one common processor (issue 5)")
def _(ctx):
    """Processors 0-3. Links: 2->0 and 3->1 only. A and B both feed C.
    A is placed on 2, so A's data can only reach 0.
    B on 3: its data can only reach 1 -> no processor gets both -> False.
    B on 2: both inputs can reach 0 -> True."""
    P = [0, 1, 2, 3]
    base = net(P, {(2, 0): 10, (3, 1): 10})
    d = dyn(base)
    g = dag_of({t: {p: 1 for p in P} for t in "ABC"}, {("A", "C"): 10, ("B", "C"): 10})
    placed = {"A": (2, 0, 1)}
    ctx.expect("B on 3", output_can_leave(g, "B", 3, 1, set(P), d, True, schedule=placed), False)
    ctx.expect("B on 2", output_can_leave(g, "B", 2, 1, set(P), d, True, schedule=placed), True)


@check("P7", "PLAN", "A task with two parents waits for the LATEST input, not the sum")
def _(ctx):
    """Static HEPFT, bandwidth 3, 6 units on each edge (transfer 2).
    A: 2 on P0 (100 on P1). B: 3 on P1 (100 on P0). C needs A and B: 1 on P0
    (100 on P1). Ranks: B = 51.5+2+50.5 = 104 > A = 51+2+50.5 = 103.5, so B
    first: P1 0-3. A: P0 0-2.
    C on P0: A's data is already there at 2, B's arrives 3 + 2 = 5 -> ready 5,
    runs 5-6. (Adding the arrival times instead would give 7.)
    C on P1: ready max(2 + 2, 3) = 4, runs 4-104. Earliest finish: P0, 5-6."""
    g = dag_of({"A": {0: 2, 1: 100}, "B": {0: 100, 1: 3}, "C": {0: 1, 1: 100}},
               {("A", "C"): 6, ("B", "C"): 6})
    base = net([0, 1], 3)
    s = calc_hepft(g, base, is_dynamic=False)
    ctx.expect("B", s["B"], (1, 0, 3))
    ctx.expect("A", s["A"], (0, 0, 2))
    ctx.expect("C", s["C"], (0, 5, 6))
    ctx.valid(g, s, network=base, comm="static", check_availability=False)


# ═════════════════════════════════════════════════════════════════════════════
# RANK — task ranking
# ═════════════════════════════════════════════════════════════════════════════

@check("K1", "RANK", "Static upward ranks match the hand calculation")
def _(ctx):
    """Chain A -> B -> C, run times 2 and 4 (average 3), 10 units per edge,
    bandwidth 5 (transfer 2).
    rank C = 3;  rank B = 3 + 2 + 3 = 8;  rank A = 3 + 2 + 8 = 13."""
    g = dag_of({t: {0: 2, 1: 4} for t in "ABC"}, {("A", "B"): 10, ("B", "C"): 10})
    r = g.compute_ranks(net([0, 1], 5))
    ctx.expect("ranks", r, {"A": 13, "B": 8, "C": 3})


@check("K2", "RANK", "Dynamic ranks read the network at each task's estimated finish")
def _(ctx):
    """Chain A -> B -> C, run time 2 everywhere, 10 units per edge.
    Bandwidth 5 until t=3, then 1.
    Estimated finish: A = 2;  B = 2 + 10/5 + 2 = 6;  C = 6 + 2 + 2 = 10.
    rank C = 2
    rank B: network at t=6 has bandwidth 1 -> 2 + 10/1 + 2 = 14
    rank A: network at t=2 has bandwidth 5 -> 2 + 10/5 + 14 = 18"""
    g = dag_of({t: {0: 2, 1: 2} for t in "ABC"}, {("A", "B"): 10, ("B", "C"): 10})
    base = net([0, 1], 5)
    d = dyn(base, (3, net([0, 1], 1)))
    ctx.expect("ranks", g.compute_ranks(base, d), {"A": 18, "B": 14, "C": 2})
    ctx.expect("order", rank_tasks(g, base, d, True), ["A", "B", "C"])


@check("K3", "RANK", "Every rank order puts parents before children")
def _(ctx):
    """On every compete_test case, static and dynamic ranking must list each
    parent before each of its children (otherwise HEPFT would look up a
    parent that hasn't been placed yet)."""
    import compete_test
    for tc in compete_test.get_test_cases():
        g, base, d = tc['dag'], tc['network'], tc['dynamic_network']
        for mode in (False, True):
            order = rank_tasks(g, base, d, mode)
            pos = {t: i for i, t in enumerate(order)}
            bad = [(a, b) for (a, b) in g.edges if pos[a] > pos[b]]
            ctx.expect(f"{tc['name'].split(':')[0]} {'dynamic' if mode else 'static'}"
                       f" parent-after-child pairs", bad, [])


# ═════════════════════════════════════════════════════════════════════════════
# AVAIL — availability helpers (issue 6)
# ═════════════════════════════════════════════════════════════════════════════

@check("A1", "AVAIL", "A processor still up in the last snapshot stays up")
def _(ctx):
    """P0 up, down at 10, back at 20 (last snapshot). P1 never down.
    Availability: P0 = {0: 10, 20: inf}, P1 = {0: inf}; P0 is up at t=1000,
    as pred_net_func says."""
    d = dyn(net([0, 1]), (10, net([1])), (20, net([0, 1])))
    ctx.expect("P0 intervals", d.proc_availability(0), {0.0: 10, 20: INF})
    ctx.expect("P1 intervals", d.proc_availability(1), {0.0: INF})
    ctx.expect("P0 up at 1000", d.proc_up_at_time(0, 1000), True)
    ctx.expect("agrees with pred_net_func", d.pred_net_func(1000).has_processor(0), True)


@check("A2", "AVAIL", "Volatility: a network that never changes is stable")
def _(ctx):
    """No changes: volatility inf (perfectly stable), or 30 over a window to t=30.
    P0 up 0-10 and back at 20 (end of data): 10 (the return at the end isn't a
    zero-length period); over a window to 30: periods 10 and 10 -> 10.
    A processor that never appears: 0."""
    still = dyn(net([0, 1]))
    ctx.expect("never changes", still.proc_volatility(0), INF)
    ctx.expect("never changes, window 30", still.proc_volatility(0, 30), 30)
    d = dyn(net([0, 1]), (10, net([1])), (20, net([0, 1])))
    ctx.expect("P0", d.proc_volatility(0), 10)
    ctx.expect("P0, window 30", d.proc_volatility(0, 30), 10)
    ctx.expect("never appears", d.proc_volatility(7), 0.0)


@check("A3", "AVAIL", "The last snapshot at a timestamp counts, including the first")
def _(ctx):
    """Base network {0,1} at t=0, replaced at t=0 by {1}, then {0,1} at t=5.
    At t=0 P0 is down (pred_net_func and proc_up_at_time agree), and its only
    up-period starts at 5."""
    d = dyn(net([0, 1]), (0, net([1])), (5, net([0, 1])))
    ctx.expect("pred_net_func at 0", d.pred_net_func(0).has_processor(0), False)
    ctx.expect("proc_up_at_time at 0", d.proc_up_at_time(0, 0), False)
    ctx.expect("P0 intervals", d.proc_availability(0), {5: INF})
    ctx.expect("next_online_time from 0", d.next_online_time(0, 0), 5)


# ═════════════════════════════════════════════════════════════════════════════
# INV — invariants on the compete_test cases (12 tasks, 10 processors)
# ═════════════════════════════════════════════════════════════════════════════

def _compete_cases():
    import compete_test
    return compete_test.get_test_cases()


@check("I1", "INV", "No network changes: dynamic HEPFT = static HEPFT, replay = plan")
def _(ctx):
    """With only the starting snapshot, every dynamic part has nothing to
    react to, so dynamic HEPFT must produce the static schedule, and its
    replay must match the plan exactly."""
    for tc in _compete_cases()[:4]:
        g, base = tc['dag'], tc['network']
        d = dyn(base)
        s_dyn = calc_hepft(g, base, d, is_dynamic=True)
        s_sta = calc_hepft(g, base, is_dynamic=False)
        name = tc['name'].split(':')[0]
        ctx.expect(f"{name} dynamic = static", s_dyn, s_sta)
        actual, _, _ = replay(g, d, s_dyn)
        ctx.expect(f"{name} replay = plan", actual, s_dyn)
        ctx.valid(g, actual, label=f"{name} validator", dynamic_net=d)


@check("I2", "INV", "Perfect prediction: fully dynamic HEPFT runs exactly as planned")
def _(ctx):
    """The planner sees the true network, so the replay must reproduce the
    plan: actual = planned for every task, on every compete_test case."""
    for tc in _compete_cases():
        g, base, d = tc['dag'], tc['network'], tc['dynamic_network']
        plan = calc_hepft(g, base, d, is_dynamic=True)
        actual, _, st = replay(g, d, plan)
        name = tc['name'].split(':')[0]
        ctx.expect(f"{name} actual = planned", actual, plan)
        ctx.valid(g, plan, label=f"{name} plan validator", dynamic_net=d)


@check("I3", "INV", "Replaying a replay changes nothing")
def _(ctx):
    """A replayed schedule is already feasible on the real network, so using
    it as a plan must give it back unchanged (static HEPFT plans, which do
    get delayed, on every compete_test case)."""
    for tc in _compete_cases():
        g, base, d = tc['dag'], tc['network'], tc['dynamic_network']
        first, _, _ = replay(g, d, calc_hepft(g, base, is_dynamic=False))
        second, _, _ = replay(g, d, first)
        name = tc['name'].split(':')[0]
        ctx.expect(f"{name} replay of replay", second, first)
        ctx.valid(g, first, label=f"{name} validator", dynamic_net=d, allow_failed=True)


@check("I4", "INV", "Doubling every time and data size doubles the completion time")
def _(ctx):
    """Scale run times, data sizes and snapshot times by 2 (bandwidth
    unchanged). Every comparison HEPFT and the replay make scales the same
    way, so completion times must exactly double."""
    for tc in _compete_cases()[4:]:
        g, base, d = tc['dag'], tc['network'], tc['dynamic_network']
        g2 = dag_of({t: {p: 2 * c for p, c in n.comp_costs.items()} for t, n in g.nodes.items()},
                    {e: 2 * s for e, s in g.edges.items()})
        d2 = DynamicNetwork(base)
        for ts, n in d.snapshots[1:]:
            d2.add_snapshot(2 * ts, n)
        name = tc['name'].split(':')[0]
        for mode in (True, False):
            p1 = calc_hepft(g, base, d, is_dynamic=mode)
            p2 = calc_hepft(g2, base, d2, is_dynamic=mode)
            a1, _, _ = replay(g, d, p1)
            a2, _, _ = replay(g2, d2, p2)
            label = "dynamic" if mode else "static"
            ctx.expect(f"{name} {label} completion x2",
                       completion_time(a2, 0), 2 * completion_time(a1, 0), 1e-9)


# ═════════════════════════════════════════════════════════════════════════════
# VAL — the validator catches each kind of broken schedule
# ═════════════════════════════════════════════════════════════════════════════

def _r5():
    g = dag_of({"A": {0: 1}, "B": {1: 1}}, {("A", "B"): 10})
    d = dyn(net([0, 1], 5), (2, net([0, 1], {})), (4, net([0, 1], 5)))
    return g, d


@check("V1", "VAL", "Accepts a valid schedule")
def _(ctx):
    """The R5 replay (A 0-1 on P0, B 5-6 on P1) obeys every rule."""
    g, d = _r5()
    ctx.violations("valid schedule", g, {"A": (0, 0, 1), "B": (1, 5, 6)}, set(), dynamic_net=d)


@check("V2", "VAL", "Catches a task that starts before its data arrives")
def _(ctx):
    """B at 3 is fine if the link never paused (static model: 1 + 10/5 = 3),
    but on the real network the data arrives at 5."""
    g, d = _r5()
    s = {"A": (0, 0, 1), "B": (1, 3, 4)}
    ctx.violations("dynamic model", g, s, {"DATA_NOT_READY"}, dynamic_net=d)
    ctx.violations("static model", g, s, set(), network=net([0, 1], 5),
                   comm="static", check_availability=False)


@check("V3", "VAL", "Catches overlapping tasks, a wrong run time, and a wrong processor")
def _(ctx):
    """A and B (run time 3) on P0 at 0-3 and 1-4 overlap. A at 0-2 has the
    wrong run time. C on P1 has no run time there."""
    g = dag_of({"A": {0: 3}, "B": {0: 3}, "C": {0: 1}})
    d = dyn(net([0, 1]))
    ctx.violations("overlap", g, {"A": (0, 0, 3), "B": (0, 1, 4), "C": (0, 4, 5)},
                   {"OVERLAP"}, dynamic_net=d)
    ctx.violations("run time", g, {"A": (0, 0, 2), "B": (0, 3, 6), "C": (0, 6, 7)},
                   {"DURATION"}, dynamic_net=d)
    ctx.violations("processor", g, {"A": (0, 0, 3), "B": (0, 3, 6), "C": (1, 0, 1)},
                   {"NO_RUNTIME"}, dynamic_net=d)


@check("V4", "VAL", "Catches missing tasks, extra tasks and a start before the frame")
def _(ctx):
    """A schedule without B, with an unknown task Z, and a task starting at -1."""
    g = dag_of({"A": {0: 1}, "B": {0: 1}})
    d = dyn(net([0, 1]))
    ctx.violations("missing and extra", g, {"A": (0, 0, 1), "Z": (0, 1, 2)},
                   {"MISSING", "EXTRA"}, dynamic_net=d)
    ctx.violations("before frame", g, {"A": (0, -1, 0), "B": (0, 0, 1)},
                   {"BEFORE_FRAME"}, dynamic_net=d)


@check("V5", "VAL", "Catches a task on a processor that drops during it")
def _(ctx):
    """R4's plan: A on P0 at 0-5 while P0 drops at 2."""
    g = dag_of({"A": {0: 5}})
    d = dyn(net([0, 1]), (2, net([1])), (6, net([0, 1])))
    ctx.violations("processor down", g, {"A": (0, 0, 5)}, {"PROC_DOWN"}, dynamic_net=d)
    ctx.violations("after it returns", g, {"A": (0, 6, 11)}, set(), dynamic_net=d)


@check("V6", "VAL", "Reports failed tasks unless failures are allowed")
def _(ctx):
    """R6's replay has B and C failed (start inf)."""
    g = dag_of({"A": {0: 1}, "B": {1: 1}, "C": {1: 1}}, {("A", "B"): 5, ("B", "C"): 5})
    d = dyn(net([0, 1], 5), (0.5, net([0, 1], {})))
    s = {"A": (0, 0, 1), "B": (1, INF, INF), "C": (1, INF, INF)}
    ctx.violations("failures not allowed", g, s, {"FAILED"}, dynamic_net=d)
    ctx.violations("failures allowed", g, s, set(), dynamic_net=d, allow_failed=True)


# ═════════════════════════════════════════════════════════════════════════════
# Running and reporting
# ═════════════════════════════════════════════════════════════════════════════

def select(only: str | None = None, area: str | None = None) -> list[Check]:
    chosen = CHECKS
    if only:
        ids = {x.strip().upper() for x in only.split(",")}
        unknown = ids - {c.id for c in CHECKS}
        if unknown:
            raise SystemExit(f"unknown check id(s): {', '.join(sorted(unknown))}")
        chosen = [c for c in chosen if c.id in ids]
    if area:
        chosen = [c for c in chosen if c.area == area.upper()]
    return chosen


def write_reports(results: list[Result], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(r.status == "PASS" for r in results)

    lines = ["# Correctness checklist", "",
             f"**{passed} / {len(results)} passed**", "",
             "`[x]` = PASS, `[ ]` = FAIL or ERROR. Each check's hand calculation "
             "is under it; every schedule a check produced was also run through "
             "the validator.", ""]
    for area in dict.fromkeys(r.area for r in results):
        lines += [f"## {area}", ""]
        for r in (r for r in results if r.area == area):
            box = "x" if r.status == "PASS" else " "
            lines.append(f"- [{box}] **{r.id}** {r.title} — {r.status}")
            for f in r.failures():
                lines.append(f"    - ✗ {f}")
            if r.hand_calc:
                calc = " ".join(r.hand_calc.split())
                lines.append(f"    - *{calc}*")
        lines.append("")
    (out_dir / "correctness_checklist.md").write_text("\n".join(lines))

    data = [{"id": r.id, "area": r.area, "title": r.title, "status": r.status,
             "failures": r.failures(),
             "assertions": [a.__dict__ for a in r.assertions]} for r in results]
    (out_dir / "correctness_results.json").write_text(json.dumps(data, indent=2))


def print_results(results: list[Result]):
    width = max(len(r.title) for r in results)
    print(f"\n  {'ID':<4} {'Area':<7} {'Check':<{width}}  Result")
    print(f"  {'-' * (width + 22)}")
    for r in results:
        mark = {"PASS": "✓ PASS", "FAIL": "✗ FAIL", "ERROR": "! ERROR"}[r.status]
        print(f"  {r.id:<4} {r.area:<7} {r.title:<{width}}  {mark}")
        for f in r.failures():
            print(f"         {f}")
    passed = sum(r.status == "PASS" for r in results)
    print(f"\n  {passed} / {len(results)} passed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deterministic correctness checklist")
    ap.add_argument("--only", help="comma-separated check ids, e.g. R1,P2")
    ap.add_argument("--area", help="one area, e.g. REPLAY")
    ap.add_argument("--list", action="store_true", help="list checks and exit")
    ap.add_argument("--out", default=".", help="folder for the reports")
    args = ap.parse_args(argv)

    chosen = select(args.only, args.area)
    if args.list:
        for c in chosen:
            print(f"  {c.id:<4} {c.area:<7} {c.title}")
        return 0

    results = [run_check(c) for c in chosen]
    print_results(results)
    write_reports(results, Path(args.out))
    print(f"  Reports: {Path(args.out) / 'correctness_checklist.md'}, "
          f"{Path(args.out) / 'correctness_results.json'}")
    return 0 if all(r.status == "PASS" for r in results) else 1


# ── pytest: one test per check ──────────────────────────────────────────────
try:
    import pytest

    @pytest.mark.parametrize("check_id", [c.id for c in CHECKS])
    def test_checklist(check_id):
        r = run_check(next(c for c in CHECKS if c.id == check_id))
        assert r.status == "PASS", f"{check_id} {r.title}: " + " | ".join(r.failures())
except ImportError:                                   # pytest is optional
    pass


if __name__ == "__main__":
    sys.exit(main())
