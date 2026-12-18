# compete_test.py
"""
Tests HEPFT on test cases built to FORCE tasks to compete for the same
processors, switching each of its three dynamic parts on and off (the same
eight configurations as run_demo_toggle.py).

Every test case has 12 tasks and 10 processors. Two of the processors are
"hot": several times faster than the other eight. Each case has more tasks
ready at once than there are hot processors, so tasks must queue for a hot
processor or settle for a slow one. That is where the task order (ranking)
can change the result.

  C1  fork-join       1 task fans out to 10 parallel tasks, then joins
  C2  three chains    chains of 6, 4 and 2 tasks that all want a hot processor
  C3  hot outage      fork-join where the hot processors drop out in turn
  C4  heavy data      fan-out with large transfers and a bandwidth collapse
  C5-C10  layered     random layered DAGs, from a stable to a very volatile
                      network

Each configuration's schedule is replayed on the real dynamic network the
way it was planned (simulate_execution: a task never starts before its
planned start), and its COMPLETION TIME is measured from the start of the
frame (t = 0, when the workflow is released) until the last task finishes.
Problems are logged to compete_issues.txt and the run continues.

Columns per case
  Planned  completion time of the plan: how long it should have taken
  Actual   completion time when the plan runs on the real network
  Delay    actual - planned (and as % of planned)
  Late     tasks that finished later than planned
  Lost     run time thrown away when a processor dropped mid-task
  Queued   tasks that waited because another task was running on their
           processor: shows competition really happened
"""
from __future__ import annotations

import random
import traceback

from make_dag        import TaskDAG, Task
from make_network    import NetworkGraph, Processor
from dynamic_network import DynamicNetwork
from hepft           import calc_hepft
from run_demo import (
    INF,
    IssueLog,
    _plan,
    _log_replay_failures,
    _fmt,
    _mean_uptime,
    _improvement,
)
from run_demo_toggle import CONFIGS, _flags

ISSUE_LOG = "compete_issues.txt"

N_TASKS = 12
N_PROCS = 10
HOT     = (0, 1)               # the fast processors
PROCS   = list(range(N_PROCS))


# ═════════════════════════════════════════════════════════════════════════════
# Builders
# ═════════════════════════════════════════════════════════════════════════════

def make_net(procs, bw) -> NetworkGraph:
    """Fully connected network on `procs`. bw = one bandwidth for every link,
    or a function (src, dst) -> bandwidth."""
    net = NetworkGraph()
    net.processors = {p: Processor(p) for p in procs}
    net.bandwidth = {(i, j): (bw(i, j) if callable(bw) else bw)
                     for i in procs for j in procs if i != j}
    return net


def costs_for(R: random.Random, fast=(1, 3), slow=(6, 12)) -> dict[int, float]:
    """Run time on each processor: hot processors fast, the rest slow."""
    return {p: (R.uniform(*fast) if p in HOT else R.uniform(*slow)) for p in PROCS}


def make_dag(costs: dict, edges: dict) -> TaskDAG:
    """costs = {task: {proc: run time}}, edges = {(parent, child): data size}"""
    dag = TaskDAG()
    for t, c in costs.items():
        dag.nodes[t] = Task(t, dict(c))
    for (a, b), size in edges.items():
        dag.add_edge(a, b, size)
    assert len(dag.nodes) == N_TASKS
    return dag


def restore_all(dyn: DynamicNetwork, t: float, bw):
    """Final snapshot: every processor back up, so no task is lost forever."""
    dyn.add_snapshot(t, make_net(PROCS, bw))


def case(name: str, dag: TaskDAG, network: NetworkGraph, dyn: DynamicNetwork) -> dict:
    return {'name': name, 'dag': dag, 'network': network, 'dynamic_network': dyn}


# ═════════════════════════════════════════════════════════════════════════════
# Test cases
# ═════════════════════════════════════════════════════════════════════════════

def c1_fork_join(seed=1):
    """Task 0 fans out to 10 parallel tasks of different lengths, which join
    at task 11. Only 2 hot processors for 10 ready tasks."""
    R = random.Random(seed)
    mid = list(range(1, 11))
    costs = {t: costs_for(R) for t in range(N_TASKS)}
    edges = {(0, t): R.randint(1, 4) for t in mid}
    edges.update({(t, 11): R.randint(1, 4) for t in mid})
    base = make_net(PROCS, 4)
    dyn = DynamicNetwork(base)
    dyn.add_snapshot(6.0, make_net(PROCS, 2))          # mild slowdown
    restore_all(dyn, 14.0, 4)
    return case("C1: fork-join, 10 parallel tasks", make_dag(costs, edges), base, dyn)


def c2_three_chains(seed=2):
    """Independent chains of 6, 4 and 2 tasks start together; every task
    prefers a hot processor, and there are only two."""
    R = random.Random(seed)
    chains = [list(range(0, 6)), list(range(6, 10)), list(range(10, 12))]
    # slow processors are very slow here, so waiting for a hot one pays off
    costs = {t: costs_for(R, fast=(1, 2), slow=(12, 20)) for t in range(N_TASKS)}
    edges = {(a, b): R.randint(2, 5) for ch in chains for a, b in zip(ch, ch[1:])}
    base = make_net(PROCS, 3)
    dyn = DynamicNetwork(base)
    dyn.add_snapshot(5.0, make_net(PROCS, 0.75))       # links slow down
    restore_all(dyn, 12.0, 3)
    return case("C2: three chains (6, 4, 2 tasks)", make_dag(costs, edges), base, dyn)


def c3_hot_outage(seed=3):
    """Fork-join where hot processor 0 drops out first, then hot processor 1,
    so tasks must wait for them or crowd onto the slow processors."""
    _, dag, _, _ = c1_fork_join(seed).values()
    base = make_net(PROCS, 4)
    dyn = DynamicNetwork(base)
    dyn.add_snapshot(4.0,  make_net([p for p in PROCS if p != 0], 4))
    dyn.add_snapshot(9.0,  make_net([p for p in PROCS if p != 1], 4))
    restore_all(dyn, 15.0, 4)
    return case("C3: hot processors drop out in turn", dag, base, dyn)


def c4_heavy_data(seed=4):
    """Task 0 fans out to 10 tasks with large transfers, then joins. Moving
    work off a hot processor is expensive, and bandwidth collapses for a
    while, so tasks queue on the hot processors instead."""
    R = random.Random(seed)
    mid = list(range(1, 11))
    costs = {t: costs_for(R) for t in range(N_TASKS)}
    edges = {(0, t): R.randint(8, 16) for t in mid}
    edges.update({(t, 11): R.randint(8, 16) for t in mid})
    base = make_net(PROCS, 4)
    dyn = DynamicNetwork(base)
    dyn.add_snapshot(3.0, make_net(PROCS, 0.5))
    restore_all(dyn, 10.0, 4)
    return case("C4: heavy data, bandwidth collapse", make_dag(costs, edges), base, dyn)


def layered(name: str, seed: int, change_every: float, drop_prob: float):
    """Random layered DAG of 12 tasks (layers 2-5 wide), every child with at
    least one parent in the layer above, plus some skip edges.

    change_every : average time between network changes (lower = more volatile)
    drop_prob    : chance each processor is missing from a snapshot; a hot
                   processor drops with the same chance
    """
    R = random.Random(seed)
    layers, t = [], 0
    while t < N_TASKS:
        w = min(R.randint(2, 5), N_TASKS - t)
        layers.append(list(range(t, t + w)))
        t += w
    costs = {task: costs_for(R) for task in range(N_TASKS)}
    edges = {}
    for i, (upper, lower) in enumerate(zip(layers, layers[1:])):
        for child in lower:
            for parent in R.sample(upper, R.randint(1, min(2, len(upper)))):
                edges[(parent, child)] = R.randint(1, 8)
            if i > 0 and R.random() < 0.25:                    # skip edge
                edges[(R.choice(layers[i - 1]), child)] = R.randint(1, 8)

    def bw_random(_i, _j):
        return R.choice([1, 2, 4, 8])

    base = make_net(PROCS, bw_random)
    dyn = DynamicNetwork(base)
    t = 0.0
    horizon = 40.0
    while True:
        t += R.expovariate(1 / change_every)
        if t >= horizon:
            break
        alive = [p for p in PROCS if R.random() > drop_prob] or [R.choice(PROCS)]
        dyn.add_snapshot(t, make_net(alive, bw_random))
    restore_all(dyn, horizon, bw_random)
    return case(name, make_dag(costs, edges), base, dyn)


def get_test_cases() -> list[dict]:
    return [
        c1_fork_join(),
        c2_three_chains(),
        c3_hot_outage(),
        c4_heavy_data(),
        layered("C5: layered, stable network",        5,  change_every=15, drop_prob=0.05),
        layered("C6: layered, mildly volatile",       6,  change_every=8,  drop_prob=0.10),
        layered("C7: layered, volatile",              7,  change_every=5,  drop_prob=0.15),
        layered("C8: layered, volatile",              8,  change_every=4,  drop_prob=0.20),
        layered("C9: layered, very volatile",         9,  change_every=2.5, drop_prob=0.25),
        layered("C10: layered, very volatile",        10, change_every=1.5, drop_prob=0.30),
    ]


# ═════════════════════════════════════════════════════════════════════════════
# Execution replay and completion time
# ═════════════════════════════════════════════════════════════════════════════
#
# simulate_execution runs a planned schedule on the real dynamic network the
# way it was planned:
#   * every task stays on its planned processor, and each processor runs its
#     tasks in planned order
#   * a task never starts before its PLANNED start time; it starts later if
#     its input data hasn't arrived (comm_cost_integrated, from the parent's
#     actual finish) or its processor is still busy or down
#   * if the processor drops partway through, the work is lost and the task
#     restarts from scratch when the processor is back
#   * a task that can never run fails, and so do its descendants; failed
#     tasks are (proc, inf, inf)
#
# Completion time = finish of the last task - start of the frame. The frame
# starts at the dynamic network's first timestamp (t = 0 here), which is when
# the workflow is released. Idle time at the start counts, because the
# workflow is waiting.

def _proc_up(dyn, proc, t):
    return dyn.pred_net_func(t).has_processor(proc)


def _next_up(dyn, proc, t):
    """Earliest time >= t at which proc is present (inf if never)."""
    while not _proc_up(dyn, proc, t):
        t = dyn.next_snapshot_time(t)
        if t == INF:
            return INF
    return t


def _first_drop(dyn, proc, start, finish):
    """First time in (start, finish) at which proc disappears, else None."""
    t = start
    while True:
        t = dyn.next_snapshot_time(t)
        if t == INF or t >= finish:
            return None
        if not _proc_up(dyn, proc, t):
            return t


def simulate_execution(dag: TaskDAG, dyn: DynamicNetwork, schedule: dict,
                       reasons: dict | None = None):
    """
    Replay a planned schedule on the real network.

    schedule : {task: (proc, planned_start, planned_finish)}
    returns  : (actual, lost_work)
               actual    = {task: (proc, actual_start, actual_finish)}
               lost_work = total run time thrown away by processor drops
    reasons  : optional dict, filled with {task: why it failed}
    """
    if reasons is None:
        reasons = {}
    if not schedule:
        return {}, 0.0

    actual, proc_free, lost = {}, {}, 0.0
    for task, (proc, planned_start, _) in sorted(schedule.items(),
                                                 key=lambda kv: kv[1][1]):
        ready = max(planned_start, proc_free.get(proc, 0.0))
        for parent in dag.nodes[task].parents:
            p_proc, _, p_fin = actual[parent]
            if p_fin == INF:
                reasons[task] = f"parent T{parent} failed"
                ready = INF
                break
            comm = dyn.comm_cost_integrated(p_proc, proc,
                                            dag.edges[(parent, task)], p_fin)
            if comm == INF:
                reasons[task] = (f"data from T{parent} can never reach "
                                 f"P{proc + 1}")
                ready = INF
                break
            ready = max(ready, p_fin + comm)

        duration = dag.nodes[task].comp_costs[proc]
        start = ready
        while start != INF:
            start = _next_up(dyn, proc, start)              # wait if down
            if start == INF:
                break
            drop = _first_drop(dyn, proc, start, start + duration)
            if drop is None:
                break                                        # ran to completion
            lost += drop - start                             # work thrown away
            start = drop

        if start == INF:
            reasons.setdefault(task, f"P{proc + 1} is never up long enough "
                                     f"to run it (needs {duration:.2f})")
            actual[task] = (proc, INF, INF)
            continue
        actual[task] = (proc, start, start + duration)
        proc_free[proc] = start + duration

    return actual, lost


def completion_time(schedule: dict, frame_start: float = 0.0) -> float:
    """Time from the start of the frame until the last task finishes."""
    if not schedule:
        return INF
    return max(f for _, _, f in schedule.values()) - frame_start


def _late_tasks(planned: dict, actual: dict) -> int:
    """Tasks that finished later than planned (or failed)."""
    return sum(1 for t in planned if actual[t][2] > planned[t][2] + 1e-9)


def _queued(dag: TaskDAG, dyn: DynamicNetwork, sim: dict) -> int:
    """Tasks that waited in the replay because another task was running on
    their processor after their input data had arrived."""
    count = 0
    for task, (proc, start, _) in sim.items():
        if start == INF:
            continue
        ready = 0.0
        for parent in dag.nodes[task].parents:
            p_proc, _, p_fin = sim[parent]
            ready = max(ready, p_fin + dyn.comm_cost_integrated(
                p_proc, proc, dag.edges[(parent, task)], p_fin))
        if start > ready + 1e-9 and any(
                other != task and p == proc and s < start and f > ready
                for other, (p, s, f) in sim.items()):
            count += 1
    return count


# ── one test case ───────────────────────────────────────────────────────────

def _run_case(tc: dict, log: IssueLog, summary_rows: list[dict]):
    """Run every HEPFT configuration on one test case and print its report."""
    print(f"\n{'='*84}")
    print(f"  {tc['name']}")
    print(f"{'='*84}")

    dag, network, dyn = tc['dag'], tc['network'], tc['dynamic_network']
    case_id = tc['name'].split(':')[0]
    frame_start = dyn.timestamps[0]

    print(f"\n  Completion time = last finish - frame start (t={frame_start:g})")
    print(f"\n  {'Configuration':<18} {'R C A':<6} {'Planned':>9} {'Actual':>9} "
          f"{'Delay':>8} {'Delay %':>8} {'Late':>5} {'Lost':>7} {'Queued':>7}")
    print(f"  {'-'*82}")

    planned_ct, actual_ct = {}, {}
    for label, rank, comm, avail in CONFIGS:
        sched = _plan(log, case_id, label, calc_hepft, dag, network,
                      dynamic_net=dyn, is_dynamic=True,
                      dynamic_ranking=rank, dynamic_comm=comm, dynamic_avail=avail)

        reasons = {}
        sim, lost = simulate_execution(dag, dyn, sched, reasons)
        _log_replay_failures(log, case_id, label, reasons)

        plan_t = completion_time(sched, frame_start)
        real_t = completion_time(sim, frame_start)
        if real_t == INF or plan_t == INF:
            delay, pct = "FAILED", ""
        else:
            delay = f"{real_t - plan_t:8.2f}"
            pct   = f"{(real_t - plan_t) / plan_t * 100:+7.1f}%" if plan_t > 0 else "nan"
        late   = _late_tasks(sched, sim) if sched else 0
        queued = _queued(dag, dyn, sim) if sim else 0
        print(f"  {label:<18} {_flags(rank, comm, avail):<6} "
              f"{_fmt(plan_t, 9)} {_fmt(real_t, 9)} {delay:>8} {pct:>8} "
              f"{late:>5} {lost:>7.2f} {queued:>7}")
        planned_ct[label], actual_ct[label] = plan_t, real_t

    best = min(actual_ct.values())
    if best == INF:
        print("\n  Fastest actual completion: none (every configuration failed)")
    else:
        winners = [n for n, v in actual_ct.items() if abs(v - best) < 1e-6]
        print(f"\n  Fastest actual completion: {' = '.join(winners)}  ({best:.2f})")

    static_t = actual_ct["Static HEPFT"]
    print(f"\n  Actual completion time vs static HEPFT:")
    for label, *_ in CONFIGS[1:]:
        print(f"    {label:<18} {_improvement(static_t, actual_ct[label]):+7.2f}%")

    summary_rows.append({'name': case_id, 'uptime': _mean_uptime(dyn, network),
                         'planned': planned_ct, 'actual': actual_ct})


# ── main ────────────────────────────────────────────────────────────────────

def _table(summary_rows, key, title, labels, codes):
    print(f"\n{'='*(16 + 10 * len(labels))}")
    print(f"  {title}  (* = fastest per row)")
    print("  Columns are R C A: ranking, communication, availability (D = dynamic, S = static)")
    print(f"{'='*(16 + 10 * len(labels))}")
    print(f"  {'Case':<6} {'Uptime':>7} " + "".join(f"{c:>10}" for c in codes))
    print(f"  {'-'*(14 + 10 * len(labels))}")
    for r in summary_rows:
        vals = r[key]
        best = min(vals[l] for l in labels)
        cells = ""
        for l in labels:
            v = vals[l]
            if v == INF:
                cells += f"{'FAIL':>9} "
            else:
                cells += f"{v:9.1f}{'*' if abs(v - best) < 0.05 else ' '}"
        print(f"  {r['name']:<6} {r['uptime']:7.1f} {cells}")


def _avg(values):
    values = [v for v in values if v == v]          # drop nan (failed runs)
    return sum(values) / len(values) if values else float('nan')


def main():
    test_cases   = get_test_cases()
    summary_rows: list[dict] = []
    log = IssueLog(ISSUE_LOG)

    for tc in test_cases:
        try:
            _run_case(tc, log, summary_rows)
        except Exception as e:
            # Anything unexpected: log it and move on to the next test case
            case_id = tc['name'].split(':')[0]
            log.add(case_id, "-", "-", f"{type(e).__name__}: {e}")
            with open(log.path, 'a') as f:
                f.write(traceback.format_exc() + "\n")
            print(f"\n  ! {case_id} stopped early: {e}  (details in {log.path})")

    print(f"\n  {log.count} issue(s) logged to {log.path}")
    if not summary_rows:
        return

    labels = [c[0] for c in CONFIGS]
    codes  = [_flags(*c[1:]) for c in CONFIGS]
    _table(summary_rows, 'actual',  "Actual completion time (replayed on the real network)",
           labels, codes)
    _table(summary_rows, 'planned', "Planned completion time (how long it should have taken)",
           labels, codes)

    # ── planned vs actual, and comparison with static HEPFT ────────────────
    print(f"\n{'─'*84}")
    print("  Planned vs actual completion time, averaged over cases")
    print(f"{'─'*84}")
    print(f"  {'Configuration':<18} {'R C A':<6} {'Planned':>9} {'Actual':>9} "
          f"{'Avg delay':>10} {'vs static':>10} {'Fastest in':>11}")
    for label, code in zip(labels, codes):
        ok = [r for r in summary_rows
              if r['actual'][label] != INF and r['planned'][label] != INF]
        plan = _avg([r['planned'][label] for r in ok])
        real = _avg([r['actual'][label] for r in ok])
        delay = _avg([(r['actual'][label] - r['planned'][label]) / r['planned'][label] * 100
                      for r in ok if r['planned'][label] > 0])
        vs = _avg([_improvement(r['actual']["Static HEPFT"], r['actual'][label])
                   for r in summary_rows])
        wins = sum(1 for r in summary_rows if r['actual'][label] != INF and
                   abs(r['actual'][label] - min(r['actual'][l] for l in labels)) < 1e-6)
        print(f"  {label:<18} {code:<6} {plan:9.2f} {real:9.2f} {delay:+9.1f}% "
              f"{vs:+9.2f}% {wins:>8}/{len(summary_rows)}")
    print("\n  Avg delay = how much later than planned the schedule actually finished")
    print("  vs static = how much sooner it actually finished than static HEPFT")

    # ── effect of dynamic ranking alone ────────────────────────────────────
    print(f"\n{'─'*84}")
    print("  Effect of dynamic ranking alone on actual completion time")
    print("  (same communication and availability settings)")
    print(f"{'─'*84}")
    print(f"  {'Without ranking':<18} -> {'With ranking':<18} "
          f"{'Avg improvement':>16} {'Better':>7} {'Worse':>6} {'Same':>5}")
    by_flags = {tuple(c[1:]): c[0] for c in CONFIGS}
    for (rank, comm, avail), off_label in by_flags.items():
        if rank:
            continue
        on_label = by_flags[(True, comm, avail)]
        imps = [_improvement(r['actual'][off_label], r['actual'][on_label])
                for r in summary_rows]
        imps = [p for p in imps if p == p]
        better = sum(p > 1e-6 for p in imps)
        worse  = sum(p < -1e-6 for p in imps)
        print(f"  {off_label:<18} -> {on_label:<18} {_avg(imps):+15.2f}% "
              f"{better:>7} {worse:>6} {len(imps) - better - worse:>5}")


if __name__ == "__main__":
    main()