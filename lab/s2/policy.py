"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog and active demand, accounting for starting workers and cold-start cooldown."""
    cap = max(1e-6, obs.capacity)
    current = obs.ready + obs.starting

    # Workers needed for current throughput + draining queued tasks within one decision interval
    active_needed = math.ceil(obs.running / cap)
    backlog_needed = math.ceil(obs.waiting / (cap * DECIDE_EVERY)) if obs.waiting > 0 else 0
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, active_needed + backlog_needed))

    # Avoid scaling up for tiny transient blips when workers are already starting or queue is < 1 worker-interval
    if obs.waiting > 0 and obs.waiting <= cap and obs.starting > 0:
        raw_desired = max(raw_desired, current)

    # Scale-down hysteresis: hold peak recommendation over a cooldown window proportional to cold_s
    cooldown = max(15.0, min(35.0, float(obs.cold_s) if obs.cold_s > 0 else 20.0))
    hist = mem.setdefault("q_recs", [])
    hist.append((obs.t, raw_desired))
    mem["q_recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= cooldown]

    if raw_desired < current:
        desired = max(d for _, d in hist)
    else:
        desired = raw_desired
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
