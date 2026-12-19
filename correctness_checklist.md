# Correctness checklist

**36 / 36 passed**

`[x]` = PASS, `[ ]` = FAIL or ERROR. Each check's hand calculation is under it; every schedule a check produced was also run through the validator.

## REPLAY

- [x] **R1** A task never starts before its planned start — PASS
    - *Task A (run time 2 on P0) is planned to start at 5. Nothing else is happening, so it starts at 5 and finishes at 7. Completion = 7.*
- [x] **R2** A processor runs its tasks in planned order, waiting while busy — PASS
    - *A and B (run time 3 each) are planned on P0 at 0-3 and 3-6. P0 is down until t=2 (a second snapshot at t=0 replaces the base network, so this also checks that the last snapshot at a timestamp counts). A waits for P0: 2-5. B waits for A: 5-8. Both finish late. Completion = 8.*
- [x] **R3** A task waits for a processor that is down at its start — PASS
    - *A (run time 2) is planned on P0 at 1-3. P0 is down from 0 until 4. A starts when P0 returns: 4-6.*
- [x] **R4** A processor drop mid-task loses the work and restarts it — PASS
    - *A (run time 5) is planned on P0 at 0-5. P0 drops at 2 and returns at 6. A runs 0-2, the 2 units are lost, it restarts at 6: 6-11. Lost work = 2, late tasks = 1, completion = 11.*
- [x] **R5** A transfer pauses while the link is missing, then resumes — PASS
    - *A (P0, 0-1) sends 10 units to B (P1, run time 1); bandwidth 5. The link is missing from t=2 to t=4. Sending starts at 1: 5 units by t=2, paused 2-4, last 5 units 4-5. Data arrives at 5. B was planned at 3 (no pause) but starts at 5: 5-6. Completion = 6.*
- [x] **R6** Data that can never arrive fails the task and its descendants — PASS
    - *A (P0, 0-1) -> B (P1) -> C (P1). The P0->P1 link disappears at t=0.5 and never returns, so A's data can never reach B: B fails, and C fails because its parent failed. Completion = inf.*
- [x] **R7** Data between tasks on the same processor takes no time — PASS
    - *A (0-2) and B (run time 3) are both on P0 with 100 units between them and bandwidth 1. No transfer is needed, so B runs 2-5.*
- [x] **R8** Completion time is measured from the frame start, idle time included — PASS
    - *A single task runs 3-5. From frame start 0 that is 5 (not 2: the 3 units of waiting count, review issue 3). From frame start 1 it is 4. An empty or failed schedule has completion inf.*

## COMM

- [x] **C1** A transfer follows a bandwidth change partway through — PASS
    - *Bandwidth 5 until t=2, then 1. Send 10 units at t=1: 5 units by t=2, the other 5 at bandwidth 1 take 5 more. Arrives at 7, duration 6.*
- [x] **C2** A transfer pauses while the link is missing — PASS
    - *Bandwidth 5, link missing 2-4. Send 10 at t=1: 1-2 sends 5, pause, 4-5 sends 5. Duration 4.*
- [x] **C3** A link that never returns gives inf; same processor gives 0 — PASS
    - *Link disappears at t=0.5 for good: any later transfer is inf. Source and destination the same: 0, whatever the data size.*
- [x] **C4** A transfer that ends exactly at a change uses the old bandwidth — PASS
    - *Bandwidth 5 until t=2, then 1. Send 5 units at t=1: done exactly at t=2 at bandwidth 5. Duration 1.*
- [x] **C5** comm_cost_integrated agrees with the validator's own calculation — PASS
    - *Differential check: 3000 random transfers on 300 random networks (fixed seeds, so it is deterministic). The validator works out transfer times independently; the two must agree.*

## PLAN

- [x] **P1** A task waits for a busy fast processor when that finishes sooner — PASS
    - *Static HEPFT. X: 4 on P0, 10 on P1. Y: 2 on P0, 10 on P1. No edges. Ranks: X = (4+10)/2 = 7, Y = 6, so X goes first: P0 0-4 (beats P1 0-10). Y: P0 after X = 4-6, P1 = 0-10. Earliest finish is P0: Y = 4-6.*
- [x] **P2** A task waits for a fast processor that comes back soon (issue 4) — PASS
    - *Dynamic HEPFT. Z: 2 on P0, 10 on P1. P0 is down until t=3. P0: wait until 3, run 3-5. P1: run 0-10. Earliest finish is P0: Z = 3-5.*
- [x] **P3** A processor that would drop mid-task is not used during the drop — PASS
    - *Dynamic HEPFT. W: 4 on P0, 7 on P1. P0 drops at 2, returns at 10. P0 can't run 0-4 (drops at 2); next chance is 10-14. P1 runs 0-7. Earliest finish is P1: W = 0-7.*
- [x] **P4** Insertion: a task fills the earliest idle gap that fits — PASS
    - *Processor busy at [0,2) and [5,8). ready 1, length 3 -> fits the gap 2-5, start 2 ready 1, length 4 -> no gap fits, start after the last task, 8 ready 9, length 1 -> after everything, start 9 ready 0, length 0 on an idle processor -> start 0*
- [x] **P5** Finish time = max(data ready, processor free) + run time — PASS
    - *choose_processor with P0: data ready 5, run 2; P1: data ready 1, run 7. Idle processors: P0 finishes 7, P1 finishes 8 -> P0, 5-7. P0 busy at [4,9): P0 can start at 9, finishes 11; P1 finishes 8 -> P1, 1-8.*
- [x] **P6** A child's inputs must all reach one common processor (issue 5) — PASS
    - *Processors 0-3. Links: 2->0 and 3->1 only. A and B both feed C. A is placed on 2, so A's data can only reach 0. B on 3: its data can only reach 1 -> no processor gets both -> False. B on 2: both inputs can reach 0 -> True.*
- [x] **P7** A task with two parents waits for the LATEST input, not the sum — PASS
    - *Static HEPFT, bandwidth 3, 6 units on each edge (transfer 2). A: 2 on P0 (100 on P1). B: 3 on P1 (100 on P0). C needs A and B: 1 on P0 (100 on P1). Ranks: B = 51.5+2+50.5 = 104 > A = 51+2+50.5 = 103.5, so B first: P1 0-3. A: P0 0-2. C on P0: A's data is already there at 2, B's arrives 3 + 2 = 5 -> ready 5, runs 5-6. (Adding the arrival times instead would give 7.) C on P1: ready max(2 + 2, 3) = 4, runs 4-104. Earliest finish: P0, 5-6.*

## RANK

- [x] **K1** Static upward ranks match the hand calculation — PASS
    - *Chain A -> B -> C, run times 2 and 4 (average 3), 10 units per edge, bandwidth 5 (transfer 2). rank C = 3; rank B = 3 + 2 + 3 = 8; rank A = 3 + 2 + 8 = 13.*
- [x] **K2** Dynamic ranks read the network at each task's estimated finish — PASS
    - *Chain A -> B -> C, run time 2 everywhere, 10 units per edge. Bandwidth 5 until t=3, then 1. Estimated finish: A = 2; B = 2 + 10/5 + 2 = 6; C = 6 + 2 + 2 = 10. rank C = 2 rank B: network at t=6 has bandwidth 1 -> 2 + 10/1 + 2 = 14 rank A: network at t=2 has bandwidth 5 -> 2 + 10/5 + 14 = 18*
- [x] **K3** Every rank order puts parents before children — PASS
    - *On every compete_test case, static and dynamic ranking must list each parent before each of its children (otherwise HEPFT would look up a parent that hasn't been placed yet).*

## AVAIL

- [x] **A1** A processor still up in the last snapshot stays up — PASS
    - *P0 up, down at 10, back at 20 (last snapshot). P1 never down. Availability: P0 = {0: 10, 20: inf}, P1 = {0: inf}; P0 is up at t=1000, as pred_net_func says.*
- [x] **A2** Volatility: a network that never changes is stable — PASS
    - *No changes: volatility inf (perfectly stable), or 30 over a window to t=30. P0 up 0-10 and back at 20 (end of data): 10 (the return at the end isn't a zero-length period); over a window to 30: periods 10 and 10 -> 10. A processor that never appears: 0.*
- [x] **A3** The last snapshot at a timestamp counts, including the first — PASS
    - *Base network {0,1} at t=0, replaced at t=0 by {1}, then {0,1} at t=5. At t=0 P0 is down (pred_net_func and proc_up_at_time agree), and its only up-period starts at 5.*

## INV

- [x] **I1** No network changes: dynamic HEPFT = static HEPFT, replay = plan — PASS
    - *With only the starting snapshot, every dynamic part has nothing to react to, so dynamic HEPFT must produce the static schedule, and its replay must match the plan exactly.*
- [x] **I2** Perfect prediction: fully dynamic HEPFT runs exactly as planned — PASS
    - *The planner sees the true network, so the replay must reproduce the plan: actual = planned for every task, on every compete_test case.*
- [x] **I3** Replaying a replay changes nothing — PASS
    - *A replayed schedule is already feasible on the real network, so using it as a plan must give it back unchanged (static HEPFT plans, which do get delayed, on every compete_test case).*
- [x] **I4** Doubling every time and data size doubles the completion time — PASS
    - *Scale run times, data sizes and snapshot times by 2 (bandwidth unchanged). Every comparison HEPFT and the replay make scales the same way, so completion times must exactly double.*

## VAL

- [x] **V1** Accepts a valid schedule — PASS
    - *The R5 replay (A 0-1 on P0, B 5-6 on P1) obeys every rule.*
- [x] **V2** Catches a task that starts before its data arrives — PASS
    - *B at 3 is fine if the link never paused (static model: 1 + 10/5 = 3), but on the real network the data arrives at 5.*
- [x] **V3** Catches overlapping tasks, a wrong run time, and a wrong processor — PASS
    - *A and B (run time 3) on P0 at 0-3 and 1-4 overlap. A at 0-2 has the wrong run time. C on P1 has no run time there.*
- [x] **V4** Catches missing tasks, extra tasks and a start before the frame — PASS
    - *A schedule without B, with an unknown task Z, and a task starting at -1.*
- [x] **V5** Catches a task on a processor that drops during it — PASS
    - *R4's plan: A on P0 at 0-5 while P0 drops at 2.*
- [x] **V6** Reports failed tasks unless failures are allowed — PASS
    - *R6's replay has B and C failed (start inf).*
