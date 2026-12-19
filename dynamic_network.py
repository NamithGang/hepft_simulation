# dynamic_network.py
from __future__ import annotations

import bisect
from typing import Optional
from make_network import NetworkGraph

class DynamicNetwork:
    def __init__(self, base_network: NetworkGraph):
        self.base_network = base_network
        self.snapshots = []
        self.timestamps = []
        self.add_snapshot(0.0, base_network)

    def add_snapshot(self, timestamp: float, network: NetworkGraph):
        self.snapshots.append((timestamp, network))
        self.snapshots.sort(key=lambda x: x[0])
        self.timestamps = [s[0] for s in self.snapshots]

    def pred_net_func(self, t: float) -> NetworkGraph:
        if not self.snapshots:
            return self.base_network
        if t <= self.timestamps[0]:
            # before or at the first timestamp: if several snapshots share it,
            # the last one counts, as at every other timestamp
            return self.snapshots[bisect.bisect_right(self.timestamps, self.timestamps[0]) - 1][1]
        if t >= self.timestamps[-1]:
            return self.snapshots[-1][1]
        idx = bisect.bisect_right(self.timestamps, t) - 1
        return self.snapshots[idx][1]

    def proc_volatility(self, proc_id: int, horizon: float | None = None) -> float:
        """
        Volatility score = total time the processor is up / number of up periods,
        measured over the window [first timestamp, horizon].

        A processor that stays up for one long continuous stretch scores high
        (stable). A processor that flickers up and down many times scores low
        (volatile) because the same total uptime is divided across many periods.

        Lower score = more volatile.

        horizon : end of the window. Use the same kind of window for every
                  case you compare, e.g. the time the workflow finished.
                  If None, the window ends at the last snapshot; a processor
                  that is never down inside it then scores inf (perfectly
                  stable), so a network that never changes is not mistaken
                  for a volatile one.

        Up periods are clipped to the window; periods of zero length inside
        it (e.g. a processor that comes back exactly at the horizon) are
        ignored. Returns 0.0 if the processor is never up inside the window.
        """
        intervals = self.proc_availability(proc_id)
        start = self.timestamps[0] if self.timestamps else 0.0

        if horizon is None:
            # never down at any point in the data: perfectly stable
            if list(intervals.items()) == [(start, float('inf'))]:
                return float('inf')
            horizon = self.timestamps[-1]

        # clip each up period to [start, horizon]; drop zero-length ones
        periods = [min(down, horizon) - max(up, start)
                   for up, down in intervals.items()]
        periods = [p for p in periods if p > 0]
        if not periods:
            return 0.0   # never up inside the window — maximally volatile
        return sum(periods) / len(periods)

    def next_snapshot_time(self, t: float) -> float:
        idx = bisect.bisect_right(self.timestamps, t)
        if idx >= len(self.snapshots):
            return float('inf')
        return self.snapshots[idx][0]

    def proc_availability(self, proc_id: int) -> dict[float, float]:
        """
        Returns a dict of {up_time: down_time} representing every interval
        during which proc_id is online.

        key   = timestamp when the processor came back up (or first appeared)
        value = timestamp when the processor next went down, or inf if it is
                still up in the last snapshot

        The last snapshot holds forever, exactly as in pred_net_func: a
        processor that is up in the last snapshot stays up from then on. If
        several snapshots share a timestamp, only the last one counts.

        Example:
            {0.0: 28.3, 41.7: inf}
            means the processor was up from t=0    to t=28.3
            then  up again      from t=41.7 onwards

        An empty dict means the processor never appeared in any snapshot.
        """
        if not self.snapshots:
            return {}

        # If several snapshots share a timestamp, only the last one counts,
        # exactly as in pred_net_func.
        last_at: dict[float, NetworkGraph] = {}
        for ts, net in self.snapshots:
            last_at[ts] = net

        intervals: dict[float, float] = {}
        up_since: float | None = None

        for ts, net in last_at.items():
            is_up = net.has_processor(proc_id)

            if is_up and up_since is None:
                # processor just came online — open a new interval
                up_since = ts

            elif not is_up and up_since is not None:
                # processor just went offline — close the interval
                intervals[up_since] = ts
                up_since = None

        # still up in the last snapshot: the last state holds, so it stays up
        if up_since is not None:
            intervals[up_since] = float('inf')

        return intervals

    def proc_up_at_time(self, proc_id: int, t: float) -> bool:
        """
        Query whether proc_id is up at time t using the availability intervals.
        Agrees with pred_net_func(t).has_processor(proc_id) at every t; as in
        pred_net_func, a time before the first snapshot uses the first snapshot.
        Returns False if the processor never appeared or t is outside all intervals.
        """
        if self.timestamps:
            t = max(t, self.timestamps[0])
        intervals = self.proc_availability(proc_id)
        return any(up <= t < down for up, down in intervals.items())

    def next_online_time(self, proc_id: int, t: float) -> float:
        """
        When does proc_id next come back up after time t?
        Returns float('inf') if it never comes back up after t. As in
        pred_net_func, a time before the first snapshot uses the first snapshot.
        """
        if self.timestamps:
            t = max(t, self.timestamps[0])
        intervals = self.proc_availability(proc_id)
        future = [up for up in intervals if up > t]
        if not future:
            return float('inf')
        return min(future)

    def comm_cost_integrated(self, src_proc, dst_proc, data_size, t_start) -> float:
        """
        Compute actual transfer time accounting for bandwidth changes.

        If the link is missing (one end is offline) the transfer PAUSES until
        the link comes back, then continues. Returns inf only if the link
        never comes back.
        """
        if src_proc == dst_proc:
            return 0.0

        remaining = data_size
        t = t_start

        while remaining > 1e-9:
            bw          = self.pred_net_func(t).bandwidth.get((src_proc, dst_proc), 0)
            next_change = self.next_snapshot_time(t)

            if bw <= 0:                                   # link down: wait for it
                if next_change == float('inf'):
                    return float('inf')
                t = next_change
                continue

            time_to_finish = remaining / bw
            if next_change == float('inf') or next_change >= t + time_to_finish:
                t        += time_to_finish
                remaining = 0.0
            else:
                remaining -= bw * (next_change - t)
                t          = next_change

        return t - t_start