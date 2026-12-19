# validator.py
"""
Independent schedule validator.

Checks that a schedule obeys every rule of the model, WITHOUT calling the
code it is checking: it reads the network snapshots and the DAG directly
and works out transfer times and processor availability itself. A bug in
hepft_helpers, comm_cost_integrated or proc_availability therefore can't
hide by being checked against itself.

Rules checked (Violation.rule):
  MISSING         a task in the DAG has no entry in the schedule
  EXTRA           the schedule has a task that isn't in the DAG
  NO_RUNTIME      the task is on a processor it has no run time for
  DURATION        finish - start != run time on that processor
  BEFORE_FRAME    the task starts before the start of the frame
  DATA_NOT_READY  the task starts before all of its input data has arrived
  OVERLAP         two tasks overlap on the same processor
  PROC_DOWN       the processor is down at some point during the task
  FAILED          the task failed (start = inf); reported only when
                  allow_failed=False

Model (the same one the schedulers and the replay use):
  * the network is a list of snapshots; each holds from its timestamp until
    the next one, and the LAST snapshot holds forever
  * if several snapshots share a timestamp, the last one added counts
  * a time before the first snapshot uses the first snapshot
  * a transfer starts when the parent finishes, moves at the bandwidth of
    the current snapshot, pauses while the link is missing, and takes no
    time when parent and child share a processor
  * static model: transfer time = data / bandwidth of the starting network

Usage
    from validator import validate_schedule, validate_plan, log_violations

    # a replayed schedule (actual times on the real network)
    v = validate_schedule(dag, actual, dynamic_net=dyn, allow_failed=True)

    # a planned schedule: picks the model the planner was told to use
    v = validate_plan(dag, planned, network, dyn,
                      dynamic_comm=True, dynamic_avail=True)

    if v:
        log_violations(log, case, "HEPFT Dynamic (plan)", v)

See TESTING.md for wiring it into run_demo.py, run_demo_toggle.py and
compete_test.py.
"""
from __future__ import annotations

from dataclasses import dataclass

INF = float('inf')
EPS = 1e-6


@dataclass(frozen=True)
class Violation:
    rule:   str
    task:   object
    detail: str

    def __str__(self):
        return f"[{self.rule}] task {self.task}: {self.detail}"


# ═════════════════════════════════════════════════════════════════════════════
# Network model, worked out directly from the snapshots
# ═════════════════════════════════════════════════════════════════════════════

def _timeline(dynamic_net) -> list[tuple[float, object]]:
    """Snapshots sorted by time, keeping only the last one added at each
    timestamp."""
    last = {}
    for ts, net in sorted(dynamic_net.snapshots, key=lambda x: x[0]):  # stable sort
        last[ts] = net
    return sorted(last.items(), key=lambda x: x[0])


def _state_at(timeline, t: float):
    """The snapshot in force at time t."""
    state = timeline[0][1]
    for ts, net in timeline:
        if ts <= t:
            state = net
        else:
            break
    return state


def _next_change(timeline, t: float) -> float:
    for ts, _ in timeline:
        if ts > t:
            return ts
    return INF


def _bandwidth(net, src, dst) -> float:
    bw = net.bandwidth
    if isinstance(bw, (int, float)):
        return float(bw)
    return bw.get((src, dst), 0.0)


def transfer_time_dynamic(timeline, src, dst, size: float, send: float) -> float:
    """Time to move `size` from src to dst starting at `send`, following the
    snapshots. inf if the data can never arrive."""
    if src == dst or size <= 0:
        return 0.0
    t, remaining = send, size
    while True:
        bw  = _bandwidth(_state_at(timeline, t), src, dst)
        nxt = _next_change(timeline, t)
        if bw > 0:
            if nxt == INF or t + remaining / bw <= nxt:
                return t + remaining / bw - send
            remaining -= bw * (nxt - t)
        elif nxt == INF:
            return INF                      # link missing forever
        t = nxt


def transfer_time_static(network, src, dst, size: float) -> float:
    """Transfer time on the starting network (no changes over time)."""
    if src == dst or size <= 0:
        return 0.0
    bw = _bandwidth(network, src, dst)
    return size / bw if bw > 0 else INF


def proc_up_during(timeline, proc, start: float, finish: float) -> bool:
    """True if proc is present at `start` and at every network change before
    `finish` (dropping out exactly at the finish is fine)."""
    if proc not in _state_at(timeline, start).processors:
        return False
    for ts, net in timeline:
        if start < ts < finish and proc not in net.processors:
            return False
    return True


# ═════════════════════════════════════════════════════════════════════════════
# Validation
# ═════════════════════════════════════════════════════════════════════════════

def validate_schedule(
    dag,
    schedule:     dict,
    *,
    network=None,
    dynamic_net=None,
    comm:         str   = "dynamic",
    check_availability: bool = True,
    frame_start:  float = 0.0,
    allow_failed: bool  = False,
) -> list[Violation]:
    """
    Return every rule the schedule breaks (empty list = valid).

    schedule      {task: (proc, start, finish)}
    comm          "dynamic": transfers follow dynamic_net's snapshots
                  "static" : transfers use `network`'s bandwidth
    check_availability
                  check that the processor is up for the whole task (needs
                  dynamic_net); turn off for plans made with static
                  availability
    allow_failed  replays may contain failed tasks (start = inf); with True
                  they and their descendants are skipped instead of reported
    """
    if comm == "dynamic" or check_availability:
        if dynamic_net is None:
            raise ValueError("validate_schedule: dynamic checks need dynamic_net")
    if comm == "static" and network is None:
        raise ValueError("validate_schedule: comm='static' needs network")
    timeline = _timeline(dynamic_net) if dynamic_net is not None else None

    v: list[Violation] = []
    schedule = schedule or {}

    for t in dag.nodes:
        if t not in schedule:
            v.append(Violation("MISSING", t, "not in the schedule"))
    for t in schedule:
        if t not in dag.nodes:
            v.append(Violation("EXTRA", t, "not a task in the DAG"))

    failed = {t for t, (_, s, f) in schedule.items() if s == INF or f == INF}
    for t in sorted(failed, key=str):
        if not allow_failed:
            v.append(Violation("FAILED", t, "task failed (start = inf)"))

    by_proc: dict = {}
    for task, (proc, start, finish) in schedule.items():
        if task not in dag.nodes or task in failed:
            continue
        node = dag.nodes[task]

        if proc not in node.comp_costs:
            v.append(Violation("NO_RUNTIME", task, f"no run time on processor {proc}"))
            continue
        run = node.comp_costs[proc]
        if abs((finish - start) - run) > EPS:
            v.append(Violation("DURATION", task,
                               f"runs {finish - start:g}, run time on {proc} is {run:g}"))
        if start < frame_start - EPS:
            v.append(Violation("BEFORE_FRAME", task,
                               f"starts at {start:g}, frame starts at {frame_start:g}"))

        for parent in node.parents:
            if parent not in schedule or parent in failed:
                continue
            p_proc, _, p_fin = schedule[parent]
            size = dag.edges[(parent, task)]
            if comm == "dynamic":
                tr = transfer_time_dynamic(timeline, p_proc, proc, size, p_fin)
            else:
                tr = transfer_time_static(network, p_proc, proc, size)
            arrive = p_fin + tr
            if start < arrive - EPS:
                v.append(Violation("DATA_NOT_READY", task,
                                   f"starts at {start:g}, data from {parent} "
                                   f"arrives at {arrive:g}"))

        if check_availability and not proc_up_during(timeline, proc, start, finish):
            v.append(Violation("PROC_DOWN", task,
                               f"processor {proc} is down during [{start:g}, {finish:g})"))

        by_proc.setdefault(proc, []).append((start, finish, task))

    for proc, runs in by_proc.items():
        runs.sort(key=lambda r: (r[0], r[1]))
        for (s1, f1, a), (s2, f2, b) in zip(runs, runs[1:]):
            if f1 > s2 + EPS:
                v.append(Violation("OVERLAP", b,
                                   f"overlaps {a} on processor {proc} "
                                   f"([{s1:g}, {f1:g}) and [{s2:g}, {f2:g}))"))
    return v


def validate_plan(dag, planned: dict, network, dynamic_net=None, *,
                  dynamic_comm: bool, dynamic_avail: bool,
                  frame_start: float = 0.0) -> list[Violation]:
    """
    Validate a PLANNED schedule against the model its planner was told to
    use: dynamic or static transfers, with or without the availability check.
    (A plan made with static availability is allowed to use a processor while
    it's down; the replay will show the cost.)
    """
    return validate_schedule(
        dag, planned,
        network=network, dynamic_net=dynamic_net,
        comm="dynamic" if dynamic_comm else "static",
        check_availability=dynamic_avail,
        frame_start=frame_start)


def log_violations(log, case: str, algorithm: str, violations: list[Violation]):
    """Write violations to run_demo's IssueLog, one line each."""
    for x in violations:
        log.add(case, algorithm, f"T{x.task}", f"VALIDATOR {x.rule}: {x.detail}")
    if violations:
        print(f"  ! {algorithm}: {len(violations)} validator violation(s)  "
              f"(details in {log.path})")
