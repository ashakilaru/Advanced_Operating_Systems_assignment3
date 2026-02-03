#!/usr/bin/env python3
"""
Deliverable 2 - Process Scheduling Simulator
Algorithms:
  1) Round-Robin (configurable quantum)
  2) Priority-Based (preemptive, FCFS tie-break for equal priority)

Simulates CPU bursts using time.sleep() in small ticks.
Computes metrics: waiting time, turnaround time, response time.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from collections import deque
import heapq
import time
from typing import Deque, Dict, List, Optional, Tuple


# -----------------------------
# Data Model
# -----------------------------

@dataclass
class Process:
    pid: str
    burst_time: float                 # total CPU time required
    priority: int = 10                # lower number == higher priority (0 is highest)
    arrival_time: float = 0.0         # simulated time when added
    remaining_time: float = field(init=False)

    # Metrics tracking
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    first_response_time: Optional[float] = None

    # Internal bookkeeping
    last_enqueued_time: float = 0.0   # for waiting-time accumulation
    total_waiting_time: float = 0.0   # accumulate across multiple waits

    def __post_init__(self) -> None:
        self.remaining_time = float(self.burst_time)


# -----------------------------
# Metrics Helpers
# -----------------------------

def finalize_metrics(procs: List[Process]) -> Dict[str, Dict[str, float]]:
    """
    Returns metrics per PID:
      waiting_time, turnaround_time, response_time
    """
    result: Dict[str, Dict[str, float]] = {}
    for p in procs:
        if p.completion_time is None or p.first_response_time is None:
            raise ValueError(f"Process {p.pid} missing completion/response time. Did it finish?")

        turnaround = p.completion_time - p.arrival_time
        response = p.first_response_time - p.arrival_time
        waiting = p.total_waiting_time  # accumulated over time in ready queue

        result[p.pid] = {
            "waiting_time": round(waiting, 4),
            "turnaround_time": round(turnaround, 4),
            "response_time": round(response, 4),
        }
    return result


def print_metrics_table(metrics: Dict[str, Dict[str, float]]) -> None:
    pids = sorted(metrics.keys())
    print("\n--- Performance Metrics ---")
    print(f"{'PID':<8} {'Waiting':>10} {'Turnaround':>12} {'Response':>10}")
    print("-" * 44)

    w_sum = t_sum = r_sum = 0.0
    for pid in pids:
        w = metrics[pid]["waiting_time"]
        t = metrics[pid]["turnaround_time"]
        r = metrics[pid]["response_time"]
        w_sum += w
        t_sum += t
        r_sum += r
        print(f"{pid:<8} {w:>10.4f} {t:>12.4f} {r:>10.4f}")

    n = max(1, len(pids))
    print("-" * 44)
    print(f"{'AVG':<8} {w_sum/n:>10.4f} {t_sum/n:>12.4f} {r_sum/n:>10.4f}")
    print()


# -----------------------------
# Simulation Clock
# -----------------------------

class SimClock:
    """
    A simple simulated clock.
    We still call time.sleep() to "visualize" execution, but we also maintain
    a deterministic simulated time that increments by tick durations.
    """
    def __init__(self) -> None:
        self.now: float = 0.0

    def sleep_tick(self, dt: float, real_sleep: bool = True) -> None:
        if real_sleep:
            time.sleep(dt)
        self.now += dt


# -----------------------------
# Round-Robin Scheduler
# -----------------------------

class RoundRobinScheduler:
    def __init__(self, quantum: float, tick: float = 0.1, real_sleep: bool = True) -> None:
        if quantum <= 0:
            raise ValueError("Quantum must be > 0")
        if tick <= 0:
            raise ValueError("Tick must be > 0")

        self.quantum = quantum
        self.tick = tick
        self.real_sleep = real_sleep
        self.clock = SimClock()
        self.ready: Deque[Process] = deque()
        self.completed: List[Process] = []

    def add_process(self, p: Process) -> None:
        p.arrival_time = self.clock.now
        p.last_enqueued_time = self.clock.now
        self.ready.append(p)
        print(f"[t={self.clock.now:.2f}] ADD -> {p.pid} (burst={p.burst_time}, priority={p.priority})")

    def run(self) -> None:
        print(f"\n=== Round Robin Start (quantum={self.quantum}) ===")
        while self.ready:
            p = self.ready.popleft()

            # Accumulate waiting time since last enqueued
            p.total_waiting_time += (self.clock.now - p.last_enqueued_time)

            if p.start_time is None:
                p.start_time = self.clock.now
            if p.first_response_time is None:
                p.first_response_time = self.clock.now

            slice_time = min(self.quantum, p.remaining_time)
            print(f"[t={self.clock.now:.2f}] RUN -> {p.pid} for up to {slice_time:.2f} (rem={p.remaining_time:.2f})")

            # Execute in ticks for nicer logs and consistent timing
            ran = 0.0
            while ran < slice_time and p.remaining_time > 0:
                dt = min(self.tick, slice_time - ran, p.remaining_time)
                self.clock.sleep_tick(dt, real_sleep=self.real_sleep)
                ran += dt
                p.remaining_time -= dt

            if p.remaining_time <= 0:
                p.completion_time = self.clock.now
                self.completed.append(p)
                print(f"[t={self.clock.now:.2f}] DONE -> {p.pid}")
            else:
                # Re-queue at end
                p.last_enqueued_time = self.clock.now
                self.ready.append(p)
                print(f"[t={self.clock.now:.2f}] SWAP -> {p.pid} back to queue (rem={p.remaining_time:.2f})")

        print("=== Round Robin Complete ===")


# -----------------------------
# Priority (Preemptive) Scheduler
# -----------------------------

class PriorityPreemptiveScheduler:
    """
    Lower 'priority' number => higher priority.
    Preemption: if a new process arrives with higher priority than the currently running process,
    preempt immediately at the next tick boundary.

    FCFS tie-break: uses a monotonically increasing sequence number.
    """
    def __init__(self, tick: float = 0.1, real_sleep: bool = True) -> None:
        if tick <= 0:
            raise ValueError("Tick must be > 0")

        self.tick = tick
        self.real_sleep = real_sleep
        self.clock = SimClock()

        self.heap: List[Tuple[int, int, Process]] = []
        self.seq: int = 0
        self.current: Optional[Process] = None

        self.completed: List[Process] = []

    def add_process(self, p: Process) -> None:
        p.arrival_time = self.clock.now
        p.last_enqueued_time = self.clock.now
        heapq.heappush(self.heap, (p.priority, self.seq, p))
        self.seq += 1
        print(f"[t={self.clock.now:.2f}] ADD -> {p.pid} (burst={p.burst_time}, priority={p.priority})")

    def _pick_next(self) -> Optional[Process]:
        if not self.heap:
            return None
        _, _, p = heapq.heappop(self.heap)
        # Accumulate waiting time since last enqueued
        p.total_waiting_time += (self.clock.now - p.last_enqueued_time)
        return p

    def run(self, dynamic_arrivals: Optional[List[Tuple[float, Process]]] = None) -> None:
        """
        dynamic_arrivals: list of (time_to_add, process) to simulate higher-priority arrivals mid-run.
        Example: [(0.4, Process("P4", 0.6, priority=0))]
        """
        dynamic_arrivals = sorted(dynamic_arrivals or [], key=lambda x: x[0])
        idx = 0

        print("\n=== Priority Preemptive Start ===")

        while self.current is not None or self.heap or idx < len(dynamic_arrivals):
            # Add any processes scheduled to arrive at current time
            while idx < len(dynamic_arrivals) and dynamic_arrivals[idx][0] <= self.clock.now + 1e-9:
                self.add_process(dynamic_arrivals[idx][1])
                idx += 1

            # If nothing running, pick next
            if self.current is None:
                self.current = self._pick_next()
                if self.current is None:
                    # No ready process; jump time forward to next arrival (still simulate)
                    next_time = dynamic_arrivals[idx][0]
                    gap = max(0.0, next_time - self.clock.now)
                    if gap > 0:
                        print(f"[t={self.clock.now:.2f}] IDLE for {gap:.2f}")
                        # simulate idle in ticks
                        while self.clock.now < next_time - 1e-9:
                            dt = min(self.tick, next_time - self.clock.now)
                            self.clock.sleep_tick(dt, real_sleep=self.real_sleep)
                    continue

                if self.current.start_time is None:
                    self.current.start_time = self.clock.now
                if self.current.first_response_time is None:
                    self.current.first_response_time = self.clock.now
                print(f"[t={self.clock.now:.2f}] DISPATCH -> {self.current.pid} (prio={self.current.priority}, rem={self.current.remaining_time:.2f})")

            # Before running a tick, check if there is a higher-priority ready process that should preempt
            if self.heap:
                top_prio, _, _ = self.heap[0]
                if top_prio < self.current.priority:
                    # Preempt
                    print(f"[t={self.clock.now:.2f}] PREEMPT -> {self.current.pid} by higher priority={top_prio}")
                    self.current.last_enqueued_time = self.clock.now
                    heapq.heappush(self.heap, (self.current.priority, self.seq, self.current))
                    self.seq += 1
                    self.current = None
                    continue

            # Run one tick of current process
            dt = min(self.tick, self.current.remaining_time)
            print(f"[t={self.clock.now:.2f}] RUN -> {self.current.pid} for {dt:.2f} (rem={self.current.remaining_time:.2f})")
            self.clock.sleep_tick(dt, real_sleep=self.real_sleep)
            self.current.remaining_time -= dt

            # Finish?
            if self.current.remaining_time <= 1e-9:
                self.current.completion_time = self.clock.now
                print(f"[t={self.clock.now:.2f}] DONE -> {self.current.pid}")
                self.completed.append(self.current)
                self.current = None

        print("=== Priority Preemptive Complete ===")


# -----------------------------
# Demo / "Shell-like" main
# -----------------------------

def demo_round_robin() -> None:
    rr = RoundRobinScheduler(quantum=0.5, tick=0.1, real_sleep=True)

    # Add processes (PID, burst, priority)
    rr.add_process(Process("P1", burst_time=1.2, priority=2))
    rr.add_process(Process("P2", burst_time=0.7, priority=1))
    rr.add_process(Process("P3", burst_time=1.0, priority=3))

    rr.run()
    metrics = finalize_metrics(rr.completed)
    print_metrics_table(metrics)


def demo_priority_preemptive() -> None:
    pr = PriorityPreemptiveScheduler(tick=0.1, real_sleep=True)

    pr.add_process(Process("P1", burst_time=1.2, priority=3))
    pr.add_process(Process("P2", burst_time=1.0, priority=2))
    pr.add_process(Process("P3", burst_time=0.8, priority=2))  # same prio as P2 -> FCFS tie-break

    # Add a very high-priority process during execution to show preemption
    dynamic = [
        (0.4, Process("P4", burst_time=0.6, priority=0)),  # arrives at t=0.4, preempts whoever is running
    ]

    pr.run(dynamic_arrivals=dynamic)
    metrics = finalize_metrics(pr.completed)
    print_metrics_table(metrics)


if __name__ == "__main__":
    # Run both demos so you can screenshot both outputs easily.
    demo_round_robin()
    demo_priority_preemptive()
