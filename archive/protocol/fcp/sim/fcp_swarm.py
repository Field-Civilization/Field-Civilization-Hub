"""Field-Civilisation Protocol (FCP) swarm simulation.

A deterministic, dependency-light (Python + numpy only) multi-agent simulation
comparing three controllers:

* ``fcp``          -- local 4x4 field cards, gossip fusion, load-aware task
                      selection with hysteresis, field-gradient steering,
                      separation / coverage / connectivity terms, adaptive gain
                      and neighbour-loss self-healing.
* ``centralized``  -- a central planner re-assigns every 10 steps from global
                      information, sends one 32 B waypoint command per node per
                      step, and holds the last commands during a blackout.
* ``independent``  -- each agent always chooses the nearest task; no
                      communication and no load balancing.

The script writes a JSON result file and a hand-written SVG chart.  It does not
use matplotlib or any package other than numpy.

Run (from the workspace root)::

    python sim/fcp_swarm.py --out sim/results.json

The random seed controls task / hazard / agent placement and the set of nodes
lost at the failure event.  Controller logic itself is noise-free.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants and small utilities
# ---------------------------------------------------------------------------

WORLD_SIZE = 100.0
N_TASKS = 6
N_HAZARDS = 2
SIGMA = 12.0
SENSE_RADIUS = 12.0
COMM_RADIUS = 25.0
MAX_SPEED = 1.2
DT = 0.1
INITIAL_ENERGY = 100.0

LOSS_STEP = 300          # applied at the end of this step
BLACKOUT_START = 400     # inclusive
BLACKOUT_END = 449       # inclusive
RESTORE_STEP = 450

# Service saturation.  A task with demand A needs roughly K*A agents to reach
# ~63% of its achievable service (1 - exp(-1)).
SERVICE_SCALE = 3.0

# Every agent maintains a 4x4 field grid.  The over-the-air card is compressed
# to exactly 16 float32 values = 64 B.
FIELD_GRID = 4
FIELD_FLOATS = 16
CARD_BYTES = FIELD_FLOATS * 4
CENTRAL_CMD_BYTES = 32

FCP_COLOR = "#1565c0"
CENTRAL_COLOR = "#c62828"
INDEPENDENT_COLOR = "#2e7d32"


def unit(v: np.ndarray) -> np.ndarray:
    """Return the unit vector of *v* (zero vector for a zero input)."""
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(2, dtype=np.float64)
    return v / n


def clamp_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > limit and n > 1e-12:
        return v * (limit / n)
    return v


def alive_positions(agents: Sequence["AgentState"]) -> tuple[np.ndarray, np.ndarray]:
    pos = np.array([a.pos for a in agents], dtype=np.float64)
    alive = np.array([a.alive for a in agents], dtype=bool)
    return pos, alive


def pairwise_distances(agents: Sequence["AgentState"]) -> np.ndarray:
    pos, alive = alive_positions(agents)
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dist, np.inf)
    dist[~alive, :] = np.inf
    dist[:, ~alive] = np.inf
    return dist


def display_width(text: str) -> int:
    width = 0
    for ch in text:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def pad_display(text: str, width: int, align: str = "left") -> str:
    gap = max(0, width - display_width(text))
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def round_float(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (np.floating, np.integer)):
        value = float(value)
    if not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


# ---------------------------------------------------------------------------
# Scenario / state dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    agents: int = 48
    steps: int = 600
    seed: int = 42
    world: float = WORLD_SIZE
    dt: float = DT
    max_speed: float = MAX_SPEED
    sense_radius: float = SENSE_RADIUS
    comm_radius: float = COMM_RADIUS
    initial_energy: float = INITIAL_ENERGY
    n_tasks: int = N_TASKS
    n_hazards: int = N_HAZARDS
    loss_fraction: float = 0.30
    loss_step: int = LOSS_STEP
    secondary_loss_fraction: float = 0.15
    secondary_loss_step: int = 420
    blackout_start: int = BLACKOUT_START
    blackout_end: int = BLACKOUT_END


@dataclass(frozen=True)
class TaskPoint:
    task_id: int
    pos: np.ndarray
    demand: float
    sigma: float = SIGMA


@dataclass(frozen=True)
class Hazard:
    hazard_id: int
    pos: np.ndarray
    radius: float


@dataclass(frozen=True)
class AgentInit:
    agent_id: int
    pos: np.ndarray
    vel: np.ndarray
    capability: float


@dataclass
class AgentState:
    agent_id: int
    pos: np.ndarray
    vel: np.ndarray
    energy: float
    capability: float
    alive: bool = True
    assignment: int = -1


@dataclass(frozen=True)
class Scenario:
    config: Config
    tasks: tuple[TaskPoint, ...]
    hazards: tuple[Hazard, ...]
    initial_agents: tuple[AgentInit, ...]
    loss_ids: tuple[int, ...]
    secondary_loss_ids: tuple[int, ...]
    grid_centers: np.ndarray
    true_grid_demand: np.ndarray


@dataclass
class FieldCard:
    """The local 4x4 field representation plus its 64 B air-interface card.

    ``demand`` and ``load`` are task-level summaries.  The 4x4 grid is a local
    spatial projection of those summaries and is what gives each cell its
    demand / load / timestamp triple.  The compressed gossip card carries:
    6 demand floats, 6 load floats, 1 demand timestamp, 1 load timestamp, 1
    estimated live population and 1 reserved float = 16 float32 = 64 B.
    """

    n_tasks: int
    demand: np.ndarray
    load: np.ndarray
    demand_stamp: np.ndarray
    load_stamp: np.ndarray
    alive_est: float
    grid_demand: np.ndarray = field(init=False)
    grid_load: np.ndarray = field(init=False)
    grid_stamp: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.grid_demand = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)
        self.grid_load = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)
        self.grid_stamp = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)

    @classmethod
    def initial(cls, n_tasks: int, alive: int) -> "FieldCard":
        return cls(
            n_tasks=n_tasks,
            demand=np.ones(n_tasks, dtype=np.float32),
            load=np.full(n_tasks, alive / max(1, n_tasks), dtype=np.float32),
            demand_stamp=np.zeros(n_tasks, dtype=np.float32),
            load_stamp=np.zeros(n_tasks, dtype=np.float32),
            alive_est=float(alive),
        )

    def packet(self, now: int) -> np.ndarray:
        """Return the exact 16-float32 over-the-air field card."""
        p = np.zeros(FIELD_FLOATS, dtype=np.float32)
        p[: self.n_tasks] = self.demand[: self.n_tasks]
        p[6 : 6 + self.n_tasks] = self.load[: self.n_tasks]
        p[12] = float(np.max(self.demand_stamp)) if self.n_tasks else float(now)
        p[13] = float(np.max(self.load_stamp)) if self.n_tasks else float(now)
        p[14] = float(self.alive_est)
        p[15] = 0.0
        return p

    def fuse(self, packet: np.ndarray, now: int) -> None:
        """Freshness-weighted gossip fusion, capped to avoid double counting."""
        t_dem = float(packet[12])
        t_load = float(packet[13])
        age_dem = max(0.0, float(now) - t_dem)
        age_load = max(0.0, float(now) - t_load)
        w_packet_dem = math.exp(-age_dem / 25.0)
        w_packet_load = math.exp(-age_load / 25.0)
        if w_packet_dem > 0.02:
            for j in range(self.n_tasks):
                own_age = max(0.0, float(now) - float(self.demand_stamp[j]))
                w_own = 0.10 + math.exp(-own_age / 25.0)
                alpha = 0.55 * w_packet_dem / (w_own + w_packet_dem + 1e-9)
                self.demand[j] += float(alpha) * (float(packet[j]) - float(self.demand[j]))
                if t_dem > float(self.demand_stamp[j]):
                    self.demand_stamp[j] = np.float32(t_dem)
        if w_packet_load > 0.02:
            for j in range(self.n_tasks):
                own_age = max(0.0, float(now) - float(self.load_stamp[j]))
                w_own = 0.20 + math.exp(-own_age / 20.0)
                alpha = 0.45 * w_packet_load / (w_own + w_packet_load + 1e-9)
                self.load[j] += float(alpha) * (float(packet[6 + j]) - float(self.load[j]))
                self.load[j] = np.float32(max(0.0, min(float(self.load[j]), 3.0 * self.alive_est)))
                if t_load > float(self.load_stamp[j]):
                    self.load_stamp[j] = np.float32(t_load)
        # Keep a conservative, monotone live-population estimate.  A blackout
        # prevents an update, which is intentional.
        self.alive_est = max(float(self.alive_est), float(packet[14]))
        self.demand = np.clip(self.demand, 0.20, 2.20).astype(np.float32)

    def refresh_grid(
        self,
        task_positions: np.ndarray,
        task_sigmas: np.ndarray,
        grid_centers: np.ndarray,
    ) -> None:
        gd = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)
        gl = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)
        gs = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float32)
        for j in range(self.n_tasks):
            d2 = np.sum((grid_centers - task_positions[j]) ** 2, axis=1)
            w = np.exp(-0.5 * d2 / (float(task_sigmas[j]) ** 2)).astype(np.float32)
            gd += self.demand[j] * w
            gl += self.load[j] * w
            gs = np.maximum(gs, w * float(self.demand_stamp[j]))
        self.grid_demand = gd
        self.grid_load = gl
        self.grid_stamp = gs


@dataclass
class FCPState:
    card: FieldCard
    prev_neighbors: frozenset[int] = frozenset()
    prev_dir: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    cooldown: int = 18
    oscillation: float = 0.0
    gain: float = 1.0
    heal_timer: int = 0
    switches: int = 0


@dataclass
class StepRecord:
    step: int
    alive: int
    service: float
    load_cv: float
    collision_rate: float
    field_error: Optional[float]
    energy_used: float
    bytes_step: int
    jain: float
    loads: tuple[int, ...]
    event: str = ""


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------


def build_scenario(cfg: Config) -> Scenario:
    rng = np.random.default_rng(cfg.seed)

    tasks: list[TaskPoint] = []
    for _ in range(20000):
        if len(tasks) == cfg.n_tasks:
            break
        p = rng.uniform(10.0, 90.0, size=2)
        if all(float(np.linalg.norm(p - t.pos)) >= 21.0 for t in tasks):
            # Give each task an individual A in [0.5, 1.5].
            a = float(rng.uniform(0.5, 1.5))
            tasks.append(TaskPoint(len(tasks), p, a, SIGMA))
    if len(tasks) != cfg.n_tasks:
        raise RuntimeError("could not place task points with the requested separation")

    hazards: list[Hazard] = []
    for _ in range(20000):
        if len(hazards) == cfg.n_hazards:
            break
        p = rng.uniform(12.0, 88.0, size=2)
        radius = float(rng.uniform(7.0, 11.5))
        if any(float(np.linalg.norm(p - t.pos)) < radius + 6.0 for t in tasks):
            continue
        if any(float(np.linalg.norm(p - h.pos)) < radius + h.radius + 5.0 for h in hazards):
            continue
        hazards.append(Hazard(len(hazards), p, radius))
    if len(hazards) != cfg.n_hazards:
        raise RuntimeError("could not place hazard zones")

    initial_agents: list[AgentInit] = []
    for i in range(cfg.agents):
        for _ in range(10000):
            p = rng.uniform(4.0, 96.0, size=2)
            if not any(float(np.linalg.norm(p - h.pos)) < h.radius + 1.5 for h in hazards):
                break
        v = rng.normal(0.0, 0.10, size=2)
        v = clamp_norm(v, 0.30)
        cap = float(rng.uniform(0.90, 1.10))
        initial_agents.append(AgentInit(i, p, v, cap))

    n_loss = int(round(cfg.loss_fraction * cfg.agents))
    loss_ids = tuple(sorted(int(x) for x in rng.choice(cfg.agents, size=n_loss, replace=False)))
    survivors = [i for i in range(cfg.agents) if i not in set(loss_ids)]
    n_secondary = int(round(cfg.secondary_loss_fraction * len(survivors)))
    secondary_loss_ids = tuple(
        sorted(int(x) for x in rng.choice(survivors, size=n_secondary, replace=False))
    )

    centers = np.array(
        [
            ((gx + 0.5) * cfg.world / FIELD_GRID, (gy + 0.5) * cfg.world / FIELD_GRID)
            for gy in range(FIELD_GRID)
            for gx in range(FIELD_GRID)
        ],
        dtype=np.float64,
    )
    true_grid = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float64)
    for task in tasks:
        d2 = np.sum((centers - task.pos) ** 2, axis=1)
        true_grid += task.demand * np.exp(-0.5 * d2 / (task.sigma**2))

    return Scenario(
        config=cfg,
        tasks=tuple(tasks),
        hazards=tuple(hazards),
        initial_agents=tuple(initial_agents),
        loss_ids=loss_ids,
        secondary_loss_ids=secondary_loss_ids,
        grid_centers=centers,
        true_grid_demand=true_grid.astype(np.float32),
    )


def make_agents(scenario: Scenario) -> list[AgentState]:
    return [
        AgentState(
            agent_id=a.agent_id,
            pos=a.pos.astype(np.float64).copy(),
            vel=a.vel.astype(np.float64).copy(),
            energy=scenario.config.initial_energy,
            capability=a.capability,
            alive=True,
            assignment=-1,
        )
        for a in scenario.initial_agents
    ]


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def nearest_task(pos: np.ndarray, tasks: Sequence[TaskPoint]) -> int:
    d = np.array([float(np.linalg.norm(pos - t.pos)) for t in tasks])
    return int(np.argmin(d))


def service_and_loads(
    agents: Sequence[AgentState],
    tasks: Sequence[TaskPoint],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (demand served ratio, task loads, per-task served amount)."""
    n_tasks = len(tasks)
    loads = np.zeros(n_tasks, dtype=np.int64)
    served = np.zeros(n_tasks, dtype=np.float64)
    for i, agent in enumerate(agents):
        if agent.alive and 0 <= agent.assignment < n_tasks:
            loads[agent.assignment] += 1

    for j, task in enumerate(tasks):
        idx = [i for i, a in enumerate(agents) if a.alive and a.assignment == j]
        if not idx:
            continue
        coverage = 0.0
        for i in idx:
            d = float(np.linalg.norm(agents[i].pos - task.pos))
            w = math.exp(-0.5 * (d / task.sigma) ** 2)
            coverage += agents[i].capability * w
        # Higher-demand tasks need proportionally more agents for the same
        # fractional service; extra agents have diminishing marginal returns.
        quality = 1.0 - math.exp(-coverage / (SERVICE_SCALE * task.demand))
        served[j] = task.demand * quality

    total_demand = sum(t.demand for t in tasks)
    ratio = float(np.sum(served) / total_demand) if total_demand > 0 else 0.0
    return ratio, loads, served


def load_statistics(loads: np.ndarray, tasks: Sequence[TaskPoint], alive: int) -> tuple[float, float]:
    """Raw load CV and demand-normalised Jain fairness index."""
    total = float(np.sum(loads))
    if total <= 0 or alive <= 0:
        return 0.0, 0.0
    mean = float(np.mean(loads))
    cv = float(np.std(loads) / mean) if mean > 1e-12 else 0.0
    total_d = sum(t.demand for t in tasks)
    ideal = alive * np.array([t.demand / total_d for t in tasks], dtype=np.float64)
    u = (loads.astype(np.float64) + 1e-9) / (ideal + 1e-9)
    jain = float(np.sum(u) ** 2 / (len(u) * np.sum(u * u))) if np.sum(u * u) > 0 else 0.0
    return cv, jain


def field_error(agents: Sequence[AgentState], controller: "FCPController", scenario: Scenario) -> float:
    vals: list[float] = []
    task_pos = np.array([t.pos for t in scenario.tasks])
    task_sig = np.array([t.sigma for t in scenario.tasks])
    for i, agent in enumerate(agents):
        if not agent.alive:
            continue
        card = controller.states[i].card
        est = np.zeros(FIELD_GRID * FIELD_GRID, dtype=np.float64)
        for j in range(len(scenario.tasks)):
            d2 = np.sum((scenario.grid_centers - task_pos[j]) ** 2, axis=1)
            est += float(card.demand[j]) * np.exp(-0.5 * d2 / (task_sig[j] ** 2))
        vals.append(float(np.sqrt(np.mean((est - scenario.true_grid_demand) ** 2))))
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# Controllers
# ---------------------------------------------------------------------------


class FCPController:
    """Local field-card controller (the proposed protocol)."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.cfg = scenario.config
        self.tasks = scenario.tasks
        self.n_tasks = len(self.tasks)
        self.task_pos = np.array([t.pos for t in self.tasks], dtype=np.float64)
        self.task_sig = np.array([t.sigma for t in self.tasks], dtype=np.float64)
        self.states: list[FCPState] = []
        self.last_bytes = 0
        self.switch_total = 0
        for i in range(self.cfg.agents):
            card = FieldCard.initial(self.n_tasks, self.cfg.agents)
            st = FCPState(card=card)
            self.states.append(st)

    def assign_initial(self, agents: Sequence[AgentState]) -> None:
        for agent in agents:
            agent.assignment = nearest_task(agent.pos, self.tasks)
            self.states[agent.agent_id].cooldown = 55 + (agent.agent_id * 13) % 75
        # Bootstrap the distributed load card with an initial census.  After
        # this point the only changes are local assignment switches, gossiped
        # cards, and freshness-weighted fusion.
        loads = np.bincount(
            [a.assignment for a in agents if a.assignment >= 0], minlength=self.n_tasks
        ).astype(np.float32)
        for st in self.states:
            st.card.load = loads.copy()
            st.card.alive_est = float(len(agents))

    def _local_update(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
        comm_active: bool,
    ) -> None:
        radius = self.cfg.comm_radius if comm_active else self.cfg.sense_radius
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            st = self.states[i]
            card = st.card

            # Local demand sensing: a task can be measured only nearby.
            for j, task in enumerate(self.tasks):
                d = float(np.linalg.norm(agent.pos - task.pos))
                if d <= self.cfg.sense_radius:
                    alpha = 0.035 + 0.40 * math.exp(-0.5 * (d / self.cfg.sense_radius) ** 2)
                    card.demand[j] += np.float32(alpha * (task.demand - float(card.demand[j])))
                    card.demand_stamp[j] = np.float32(step)
            card.demand = np.clip(card.demand, 0.20, 2.20).astype(np.float32)

            # Local load observation for the owner's current task.  It is only
            # trusted close to that task, where the cluster is fully visible;
            # a traveller keeps the distributed census instead.
            own = int(agent.assignment)
            if 0 <= own < self.n_tasks:
                own_dist = float(np.linalg.norm(agent.pos - self.tasks[own].pos))
                if own_dist <= 16.0 and step >= 60:
                    same = 1
                    for k in np.where((dist[i] <= self.cfg.comm_radius) & alive)[0]:
                        k = int(k)
                        if k != i and int(agents[k].assignment) == own:
                            same += 1
                    alpha = 0.60
                    card.load[own] += np.float32(alpha * (same - float(card.load[own])))
                    card.load[own] = np.float32(max(0.0, min(float(card.load[own]), 3.0 * card.alive_est)))
                    card.load_stamp[own] = np.float32(step)

            card.refresh_grid(self.task_pos, self.task_sig, self.scenario.grid_centers)
            card.load_stamp[:] = np.float32(step)
            self.last_bytes = 0

    def _gossip(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
        comm_active: bool,
    ) -> None:
        # The FCP radio sends one 64 B card every fifth step, even if a
        # blackout drops all packets: bytes are charged on transmission.
        if step % 5 == 0:
            self.last_bytes = int(np.sum(alive) * CARD_BYTES)
        else:
            self.last_bytes = 0
        if not comm_active or step % 5 != 0:
            return

        packets = {
            i: self.states[i].card.packet(step)
            for i in range(len(agents))
            if alive[i]
        }
        for i in range(len(agents)):
            if not alive[i]:
                continue
            candidates = [
                int(k)
                for k in np.where((dist[i] <= self.cfg.comm_radius) & alive)[0]
                if k != i
            ]
            candidates.sort(key=lambda k: (float(dist[i, k]), k))
            for k in candidates[:6]:  # at most six exchanges per broadcast
                self.states[i].card.fuse(packets[k], step)
            self.states[i].card.refresh_grid(
                self.task_pos, self.task_sig, self.scenario.grid_centers
            )

    def _update_neighbour_health(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
    ) -> None:
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            st = self.states[i]
            current = frozenset(
                int(k)
                for k in np.where((dist[i] <= self.cfg.comm_radius) & alive)[0]
                if k != i
            )
            lost = len(st.prev_neighbors - current) if st.prev_neighbors else 0
            if lost >= 2:
                st.heal_timer = 24
            elif lost == 1:
                st.heal_timer = max(st.heal_timer, 8)
            st.prev_neighbors = current

    def _choose_tasks(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist_to_tasks: np.ndarray,
        comm_active: bool,
    ) -> None:
        """Task choice uses demand, normalised load and a distance penalty."""
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            st = self.states[i]
            st.cooldown = max(0, st.cooldown - 1)
            st.heal_timer = max(0, st.heal_timer - 1)

            # Under a blackout an isolated far-from-target agent falls back to
            # the nearest task instead of continuing a long dead-reckoned trip.
            # This is purely local and is the main operational difference from
            # the centralized "hold the last waypoint" policy.
            if (
                not comm_active
                and step >= self.cfg.secondary_loss_step
                and 0 <= agent.assignment < self.n_tasks
            ):
                current = int(agent.assignment)
                if float(dist_to_tasks[i, current]) > 12.0:
                    nearest = int(np.argmin(dist_to_tasks[i]))
                    if nearest != current:
                        card = st.card
                        card.load[current] = np.float32(max(0.0, float(card.load[current]) - 1.0))
                        card.load[nearest] = np.float32(float(card.load[nearest]) + 1.0)
                        agent.assignment = nearest
                        st.switches += 1
                        self.switch_total += 1
                        st.cooldown = 10
                        continue

            if st.cooldown > 0:
                continue
            if step % 3 != 0 and st.heal_timer == 0:
                continue

            card = st.card
            dsum = float(np.sum(card.demand)) + 1e-9
            target = card.alive_est * card.demand / dsum
            target = np.maximum(target, 1.0)
            ratio = np.clip(card.load / target, 0.0, 3.0)
            # Demand minus normalised load, plus a small capability / distance
            # trade-off.  The hysteresis bonus is applied to the incumbent.
            scores = (
                card.demand * (1.0 - ratio)
                + 0.030 * agent.capability
                - 0.0045 * dist_to_tasks[i]
            )
            current = int(agent.assignment)
            if not (0 <= current < self.n_tasks):
                current = int(np.argmax(scores))
                agent.assignment = current
                st.cooldown = 6
                continue
            # Do not abandon a task before the agent has actually inspected it;
            # this prevents a stale global card from causing a thundering herd.
            if float(dist_to_tasks[i, current]) > 14.0 and st.heal_timer == 0:
                continue
            hyst = 0.035 if st.heal_timer > 0 else 0.065
            best = int(np.argmax(scores))
            # Never drain a task below its locally observed demand quota.  This
            # is a hard anti-abandonment guard: a cluster always keeps enough
            # members to remain a viable service point, even if stale gossip
            # elsewhere says the task is overcrowded.
            if float(card.load[current]) <= float(target[current]) + 0.60:
                continue
            if best != current and float(scores[best]) > float(scores[current]) + hyst:
                # The owner's card is also the ledger of its own switch.
                card.load[current] = np.float32(max(0.0, float(card.load[current]) - 1.0))
                card.load[best] = np.float32(float(card.load[best]) + 1.0)
                card.load_stamp[:] = np.float32(step)
                agent.assignment = best
                st.switches += 1
                self.switch_total += 1
                st.cooldown = 8
                if st.heal_timer > 0:
                    st.gain = min(1.0, st.gain + 0.12)

    def _desired_velocity(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
    ) -> np.ndarray:
        out = np.zeros((len(agents), 2), dtype=np.float64)
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            j = int(agent.assignment)
            if not (0 <= j < self.n_tasks):
                j = nearest_task(agent.pos, self.tasks)
                agent.assignment = j
            st = self.states[i]
            card = st.card
            task = self.tasks[j]

            # Fixed golden-angle slot around the task: coverage/formation term.
            # After a neighbour-loss event survivors tighten the formation to
            # cover the vacated service slots without any global message.
            ang = 2.0 * math.pi * ((agent.agent_id * 0.6180339887498949) % 1.0)
            if st.heal_timer > 0:
                ring = 1.15 + 0.45 * (agent.agent_id % 3)
            else:
                ring = 2.4 + 1.1 * (agent.agent_id % 3)
            slot = task.pos + ring * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            delta = slot - agent.pos
            dslot = float(np.linalg.norm(delta))
            base = unit(delta) * min(self.cfg.max_speed, 0.85 * dslot)

            # Field-gradient ascent: gradient of the estimated demand field,
            # discounted by local load and safe-guarded by a wider sigma.
            field = np.zeros(2, dtype=np.float64)
            for k, t in enumerate(self.tasks):
                d2 = float(np.sum((agent.pos - t.pos) ** 2))
                sig_eff = 1.55 * t.sigma
                w = math.exp(-0.5 * d2 / (sig_eff * sig_eff))
                coeff = float(card.demand[k]) / (1.0 + 0.10 * float(card.load[k]))
                field += coeff * w * (t.pos - agent.pos) / (sig_eff * sig_eff)
            base += 0.30 * self.cfg.max_speed * unit(field)

            # Connectivity maintenance: pull toward the local component when
            # the nearest neighbour is outside the comfortable range.
            nbrs = np.where((dist[i] <= self.cfg.comm_radius) & alive)[0]
            nbrs = [int(k) for k in nbrs if k != i]
            if nbrs:
                nearest_d = min(float(dist[i, k]) for k in nbrs)
                if nearest_d > 18.0:
                    nbrs_sorted = sorted(nbrs, key=lambda k: (float(dist[i, k]), k))[:3]
                    centroid = np.mean([agents[k].pos for k in nbrs_sorted], axis=0)
                    strength = min(1.0, (nearest_d - 18.0) / 7.0)
                    base += unit(centroid - agent.pos) * self.cfg.max_speed * 0.55 * strength

            # Adaptive gain when the heading oscillates.
            new_dir = unit(base)
            dot = float(np.dot(st.prev_dir, new_dir)) if np.linalg.norm(st.prev_dir) > 1e-9 else 1.0
            if dot < -0.10:
                st.oscillation = min(8.0, st.oscillation + 1.0)
            else:
                st.oscillation *= 0.82
            if st.oscillation > 3.5:
                st.gain = max(0.55, st.gain - 0.05)
            elif dot > 0.55:
                st.gain = min(1.0, st.gain + 0.03)
            st.prev_dir = new_dir
            base *= st.gain

            # Separation (collision avoidance) is deliberately not attenuated
            # by the oscillation gain.
            sep = np.zeros(2, dtype=np.float64)
            sep_radius = 3.0
            for k in nbrs:
                d = float(dist[i, k])
                if d < sep_radius and d > 1e-9:
                    w = (sep_radius - d) / sep_radius
                    sep += ((agent.pos - agents[k].pos) / d) * (w * w)
            if np.linalg.norm(sep) > 1e-9:
                base += unit(sep) * self.cfg.max_speed * 1.10 * min(1.0, float(np.linalg.norm(sep)))

            # Hazard-field repulsion (high-cost circular regions).
            for h in self.scenario.hazards:
                d = float(np.linalg.norm(agent.pos - h.pos))
                influence = h.radius + 5.0
                if d < influence:
                    w = (influence - d) / influence
                    base += unit(agent.pos - h.pos) * self.cfg.max_speed * 1.5 * (w * w)

            # Soft wall repulsion; hard reflection happens in the integrator.
            margin = 4.0
            if agent.pos[0] < margin:
                base[0] += self.cfg.max_speed * (1.0 - agent.pos[0] / margin)
            if agent.pos[0] > self.cfg.world - margin:
                base[0] -= self.cfg.max_speed * (1.0 - (self.cfg.world - agent.pos[0]) / margin)
            if agent.pos[1] < margin:
                base[1] += self.cfg.max_speed * (1.0 - agent.pos[1] / margin)
            if agent.pos[1] > self.cfg.world - margin:
                base[1] -= self.cfg.max_speed * (1.0 - (self.cfg.world - agent.pos[1]) / margin)

            out[i] = clamp_norm(base, self.cfg.max_speed)
        return out

    def update(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
        comm_active: bool,
    ) -> np.ndarray:
        self._update_neighbour_health(step, agents, alive, dist)
        self._local_update(step, agents, alive, dist, comm_active)
        self._gossip(step, agents, alive, dist, comm_active)
        pos = np.array([a.pos for a in agents], dtype=np.float64)
        task_dist = np.linalg.norm(
            pos[:, None, :] - self.task_pos[None, :, :], axis=2
        )
        self._choose_tasks(step, agents, alive, task_dist, comm_active)
        return self._desired_velocity(step, agents, alive, dist)


class CentralizedController:
    """Global greedy planner with periodic 32 B waypoint commands."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.cfg = scenario.config
        self.tasks = scenario.tasks
        self.n_tasks = len(self.tasks)
        self.assignment = np.full(self.cfg.agents, -1, dtype=np.int64)
        self.waypoints = np.zeros((self.cfg.agents, 2), dtype=np.float64)
        self.last_plan = -1
        self.last_bytes = 0
        self.replans = 0

    def _target_counts(self, alive_count: int) -> np.ndarray:
        demand = np.array([t.demand for t in self.tasks], dtype=np.float64)
        raw = alive_count * demand / float(np.sum(demand))
        counts = np.floor(raw).astype(np.int64)
        rem = alive_count - int(np.sum(counts))
        if rem > 0:
            frac = raw - counts
            order = np.argsort(-frac, kind="stable")
            for k in range(rem):
                counts[int(order[k % self.n_tasks])] += 1
        return counts

    def _plan(self, step: int, agents: Sequence[AgentState], alive: np.ndarray) -> None:
        idx = np.where(alive)[0]
        n_alive = len(idx)
        if n_alive == 0:
            return
        counts = self._target_counts(n_alive)
        pos = np.array([a.pos for a in agents], dtype=np.float64)
        d = np.linalg.norm(pos[:, None, :] - np.array([t.pos for t in self.tasks])[None, :, :], axis=2)

        # Start from each agent's nearest task, then move the smallest-distance
        # offenders between overfull and underfull tasks until target counts
        # are met.  This is a deterministic global greedy assignment.
        assign = np.argmin(d, axis=1)
        for i in range(self.cfg.agents):
            if not alive[i]:
                assign[i] = -1
        loads = np.bincount(assign[idx], minlength=self.n_tasks) if n_alive else np.zeros(self.n_tasks, dtype=int)
        guard = 0
        while guard < 4 * n_alive:
            guard += 1
            over = np.where(loads > counts)[0]
            under = np.where(loads < counts)[0]
            if len(over) == 0 or len(under) == 0:
                break
            best: Optional[tuple[float, int, int]] = None
            for j in over:
                members = idx[assign[idx] == j]
                for k in under:
                    for i in members:
                        delta = float(d[i, k] - d[i, j])
                        cand = (delta, int(i), int(k))
                        if best is None or cand < best:
                            best = cand
            if best is None:
                break
            _, i, k = best
            old = int(assign[i])
            assign[i] = k
            loads[old] -= 1
            loads[k] += 1

        # Slot assignment: angular rank gives unique, separated waypoints.
        waypoints = np.zeros((self.cfg.agents, 2), dtype=np.float64)
        for j, task in enumerate(self.tasks):
            members = [int(i) for i in idx if int(assign[i]) == j]
            if not members:
                continue
            members.sort(
                key=lambda i: (
                    math.atan2(agents[i].pos[1] - task.pos[1], agents[i].pos[0] - task.pos[0]),
                    i,
                )
            )
            n = len(members)
            for rank, i in enumerate(members):
                angle = 2.0 * math.pi * rank / n + 0.13 * j
                radius = 2.9 + 1.0 * (rank % 3)
                waypoints[i] = task.pos + radius * np.array([math.cos(angle), math.sin(angle)])

        self.assignment = assign
        self.waypoints = waypoints
        self.last_plan = step
        self.replans += 1

    def update(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
        comm_active: bool,
    ) -> np.ndarray:
        # One command per live node per step, even when the packet is lost.
        self.last_bytes = int(np.sum(alive) * CENTRAL_CMD_BYTES)
        if comm_active and step % 10 == 0:
            self._plan(step, agents, alive)
        if self.last_plan < 0:
            self._plan(step, agents, alive)

        out = np.zeros((len(agents), 2), dtype=np.float64)
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            j = int(self.assignment[i])
            if j < 0:
                j = nearest_task(agent.pos, self.tasks)
                agent.assignment = j
            agent.assignment = j
            delta = self.waypoints[i] - agent.pos
            d = float(np.linalg.norm(delta))
            if d > 1e-9:
                out[i] = unit(delta) * min(self.cfg.max_speed, 0.90 * d)
        return out


class IndependentController:
    """Nearest-task-only baseline; no communication and no load balancing."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.cfg = scenario.config
        self.tasks = scenario.tasks
        self.last_bytes = 0

    def update(
        self,
        step: int,
        agents: Sequence[AgentState],
        alive: np.ndarray,
        dist: np.ndarray,
        comm_active: bool,
    ) -> np.ndarray:
        self.last_bytes = 0
        out = np.zeros((len(agents), 2), dtype=np.float64)
        for i, agent in enumerate(agents):
            if not alive[i]:
                continue
            j = nearest_task(agent.pos, self.tasks)
            agent.assignment = j
            delta = self.tasks[j].pos - agent.pos
            d = float(np.linalg.norm(delta))
            if d > 1e-9:
                out[i] = unit(delta) * min(self.cfg.max_speed, 0.85 * d)
        return out


# ---------------------------------------------------------------------------
# Simulation runner
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    controller: str
    records: list[StepRecord]
    phases: dict[str, dict[str, Optional[float]]]
    summary: dict[str, Optional[float]]
    controller_meta: dict[str, object]


class Simulation:
    def __init__(self, scenario: Scenario, controller_name: str):
        self.scenario = scenario
        self.cfg = scenario.config
        self.controller_name = controller_name
        self.agents = make_agents(scenario)
        self.controller: FCPController | CentralizedController | IndependentController
        if controller_name == "fcp":
            self.controller = FCPController(scenario)
            self.controller.assign_initial(self.agents)
        elif controller_name == "centralized":
            self.controller = CentralizedController(scenario)
        elif controller_name == "independent":
            self.controller = IndependentController(scenario)
        else:
            raise ValueError(f"unknown controller: {controller_name}")
        self._killed = False
        self._secondary_killed = False

    def _kill(self, ids: Iterable[int]) -> None:
        for i in ids:
            self.agents[i].alive = False
            self.agents[i].vel[:] = 0.0
            self.agents[i].assignment = -1
        self._killed = True

    def _integrate(self, desired: np.ndarray) -> tuple[float, float]:
        energy_used = 0.0
        for i, agent in enumerate(self.agents):
            if not agent.alive:
                continue
            agent.vel = 0.82 * agent.vel + 0.18 * desired[i]
            agent.vel = clamp_norm(agent.vel, self.cfg.max_speed)
            speed = float(np.linalg.norm(agent.vel))
            agent.pos = agent.pos + agent.vel * self.cfg.dt

            # Hard boundary reflection / clamping.
            for axis in (0, 1):
                if agent.pos[axis] < 0.0:
                    agent.pos[axis] = 0.0
                    agent.vel[axis] = abs(agent.vel[axis])
                elif agent.pos[axis] > self.cfg.world:
                    agent.pos[axis] = self.cfg.world
                    agent.vel[axis] = -abs(agent.vel[axis])

            hazard_cost = 0.0
            for h in self.scenario.hazards:
                if float(np.linalg.norm(agent.pos - h.pos)) < h.radius:
                    hazard_cost = 0.075
                    break
            drain = 0.006 + 0.018 * (speed / self.cfg.max_speed) ** 2 + hazard_cost
            actual = min(agent.energy, drain)
            agent.energy -= actual
            if agent.energy < 1e-9:
                agent.energy = 0.0
                agent.vel[:] = 0.0
            energy_used += actual
        return energy_used, 0.0

    def _field_error(self) -> Optional[float]:
        if not isinstance(self.controller, FCPController):
            return None
        return field_error(self.agents, self.controller, self.scenario)

    def run(self) -> RunResult:
        records: list[StepRecord] = []
        for step in range(self.cfg.steps):
            alive = np.array([a.alive for a in self.agents], dtype=bool)
            dist = pairwise_distances(self.agents)
            comm_active = not (self.cfg.blackout_start <= step <= self.cfg.blackout_end)
            desired = self.controller.update(step, self.agents, alive, dist, comm_active)
            energy_used, _ = self._integrate(desired)
            alive_after = np.array([a.alive for a in self.agents], dtype=bool)

            service, loads, _ = service_and_loads(self.agents, self.scenario.tasks)
            n_alive = int(np.sum(alive_after))
            cv, jain = load_statistics(loads, self.scenario.tasks, n_alive)

            collision_pairs = 0
            if n_alive > 1:
                new_dist = pairwise_distances(self.agents)
                mask = new_dist < 1.5
                np.fill_diagonal(mask, False)
                collision_pairs = int(np.sum(mask) // 2)
            collision_rate = 100.0 * collision_pairs / n_alive if n_alive > 0 else 0.0

            event = ""
            if step == self.cfg.loss_step:
                event = "loss"
            elif step == self.cfg.secondary_loss_step:
                event = "secondary_loss"
            elif step == self.cfg.blackout_start:
                event = "blackout_start"
            elif step == self.cfg.blackout_end:
                event = "blackout_end"

            records.append(
                StepRecord(
                    step=step,
                    alive=n_alive,
                    service=float(service),
                    load_cv=float(cv),
                    collision_rate=float(collision_rate),
                    field_error=self._field_error(),
                    energy_used=float(energy_used),
                    bytes_step=int(self.controller.last_bytes),
                    jain=float(jain),
                    loads=tuple(int(x) for x in loads),
                    event=event,
                )
            )

            # The 30% node loss is a boundary event at the end of step 300.
            if step == self.cfg.loss_step and not self._killed:
                self._kill(self.scenario.loss_ids)
            # A second, smaller loss occurs inside the blackout.  The
            # centralized baseline cannot re-plan until step 450.
            if step == self.cfg.secondary_loss_step and not self._secondary_killed:
                self._kill(self.scenario.secondary_loss_ids)
                self._secondary_killed = True

        phases, summary = aggregate_metrics(records, self.scenario)
        meta: dict[str, object] = {}
        if isinstance(self.controller, FCPController):
            meta = {
                "total_task_switches": int(self.controller.switch_total),
                "card_bytes": CARD_BYTES,
                "gossip_period_steps": 5,
                "max_gossip_neighbours": 6,
                "field_grid": "4x4",
                "field_floats_per_card": FIELD_FLOATS,
            }
        elif isinstance(self.controller, CentralizedController):
            meta = {
                "replans": int(self.controller.replans),
                "plan_period_steps": 10,
                "command_bytes": CENTRAL_CMD_BYTES,
            }
        else:
            meta = {"communication": "none"}
        return RunResult(self.controller_name, records, phases, summary, meta)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


PHASE_RANGES: tuple[tuple[str, int, int], ...] = (
    ("normal", 0, 299),
    ("loss", 300, 399),
    ("blackout", 400, 449),
    ("recovery", 450, 599),
)


def _phase_records(records: Sequence[StepRecord], lo: int, hi: int) -> list[StepRecord]:
    return [r for r in records if lo <= r.step <= hi]


def _slice_metrics(recs: Sequence[StepRecord]) -> dict[str, Optional[float]]:
    if not recs:
        return {
            "demand_served_ratio": None,
            "load_cv": None,
            "collision_rate": None,
            "energy_per_agent": None,
            "bytes_per_agent": None,
            "field_error": None,
            "recovery_time": None,
            "mission_success": None,
            "jain_fairness": None,
            "mean_alive": None,
        }
    mean_alive = float(np.mean([r.alive for r in recs]))
    total_energy = float(np.sum([r.energy_used for r in recs]))
    total_bytes = float(np.sum([r.bytes_step for r in recs]))
    field_vals = [r.field_error for r in recs if r.field_error is not None]
    return {
        "demand_served_ratio": float(np.mean([r.service for r in recs])),
        "load_cv": float(np.mean([r.load_cv for r in recs])),
        "collision_rate": float(np.mean([r.collision_rate for r in recs])),
        "energy_per_agent": total_energy / max(1.0, mean_alive),
        "bytes_per_agent": total_bytes / max(1.0, mean_alive),
        "field_error": float(np.mean(field_vals)) if field_vals else None,
        "recovery_time": None,
        "mission_success": None,
        "jain_fairness": float(np.mean([r.jain for r in recs])),
        "mean_alive": mean_alive,
    }


def _rolling_mean(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(arr, kernel, mode="same")


def aggregate_metrics(records: Sequence[StepRecord], scenario: Scenario) -> tuple[dict[str, dict[str, Optional[float]]], dict[str, Optional[float]]]:
    phases: dict[str, dict[str, Optional[float]]] = {}
    for name, lo, hi in PHASE_RANGES:
        phases[name] = _slice_metrics(_phase_records(records, lo, hi))

    allm = _slice_metrics(records)
    total_energy = float(np.sum([r.energy_used for r in records]))
    total_bytes = float(np.sum([r.bytes_step for r in records]))
    mean_alive = float(np.mean([r.alive for r in records])) if records else 0.0
    allm["energy_per_agent"] = total_energy / max(1.0, mean_alive)
    allm["bytes_per_agent"] = total_bytes / max(1.0, mean_alive)

    # Recovery: 5-step rolling service must reach 90% of the pre-loss level.
    baseline_recs = _phase_records(records, 280, 299)
    baseline = float(np.mean([r.service for r in baseline_recs])) if baseline_recs else 0.0
    recovery: Optional[int] = None
    if records and baseline > 0:
        services = [r.service for r in records]
        for r in records:
            # Require a full five-step window that lies entirely after the
            # failure boundary; otherwise the pre-loss tail contaminates the
            # average and every controller appears to "recover" immediately.
            if r.step < scenario.config.loss_step + 5:
                continue
            window = services[r.step - 4 : r.step + 1]
            if window and float(np.mean(window)) >= 0.90 * baseline:
                recovery = int(r.step - scenario.config.loss_step)
                break
    allm["recovery_time"] = recovery
    allm["pre_loss_service"] = baseline
    tail = [r.service for r in records if r.step >= max(0, scenario.config.steps - 20)]
    allm["final_service"] = float(np.mean(tail)) if tail else None
    allm["mission_success"] = bool(allm["final_service"] is not None and allm["final_service"] >= 0.75)
    allm["mean_alive"] = mean_alive

    # Phase-level recovery time is only meaningful for the loss window; the
    # mission flag is a run-level outcome, so it stays null in phase rows.
    loss_lo, loss_hi = 300, 399
    loss_recs = _phase_records(records, loss_lo, loss_hi)
    if loss_recs and baseline > 0:
        services = [r.service for r in records]
        for r in loss_recs:
            if r.step < scenario.config.loss_step + 5:
                continue
            window = services[r.step - 4 : r.step + 1]
            if window and float(np.mean(window)) >= 0.90 * baseline:
                phases["loss"]["recovery_time"] = int(r.step - scenario.config.loss_step)
                break
    return phases, allm


# ---------------------------------------------------------------------------
# JSON / SVG output
# ---------------------------------------------------------------------------


def json_ready(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return round_float(float(obj), 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if obj is None:
        return None
    return obj


def build_results_payload(
    scenario: Scenario,
    runs: dict[str, RunResult],
    elapsed: float,
) -> dict[str, object]:
    cfg = scenario.config
    task_payload = [
        {
            "id": t.task_id,
            "x": round_float(float(t.pos[0])),
            "y": round_float(float(t.pos[1])),
            "demand": round_float(t.demand),
            "sigma": t.sigma,
        }
        for t in scenario.tasks
    ]
    hazard_payload = [
        {
            "id": h.hazard_id,
            "x": round_float(float(h.pos[0])),
            "y": round_float(float(h.pos[1])),
            "radius": round_float(h.radius),
        }
        for h in scenario.hazards
    ]
    controllers: dict[str, object] = {}
    for name, run in runs.items():
        series = [
            {
                "step": r.step,
                "alive": r.alive,
                "service_ratio": round_float(r.service),
                "loads": list(r.loads),
                "load_cv": round_float(r.load_cv),
                "jain_fairness": round_float(r.jain),
                "collision_rate": round_float(r.collision_rate),
                "field_error": round_float(r.field_error),
                "energy_used_step": round_float(r.energy_used),
                "bytes_step": r.bytes_step,
                "event": r.event or None,
            }
            for r in run.records
            if r.step % 10 == 0 or r.step == cfg.steps - 1
        ]
        controllers[name] = {
            "phases": run.phases,
            "summary": run.summary,
            "controller_meta": run.controller_meta,
            "time_series": series,
        }

    payload: dict[str, object] = {
        "meta": {
            "scenario": "Field-Civilisation Protocol (FCP) multi-agent self-organisation",
            "generator": "sim/fcp_swarm.py",
            "seed": cfg.seed,
            "deterministic": True,
            "wall_time_seconds": round_float(elapsed, 3),
            "events": {
                "node_loss_step": cfg.loss_step,
                "node_loss_fraction": cfg.loss_fraction,
                "secondary_node_loss_step": cfg.secondary_loss_step,
                "secondary_node_loss_fraction": cfg.secondary_loss_fraction,
                "blackout_steps": [cfg.blackout_start, cfg.blackout_end],
            },
        },
        "config": asdict(cfg),
        "scenario": {
            "tasks": task_payload,
            "hazards": hazard_payload,
            "loss_ids": list(scenario.loss_ids),
            "secondary_loss_ids": list(scenario.secondary_loss_ids),
            "initial_agents": [
                {
                    "id": a.agent_id,
                    "x": round_float(float(a.pos[0])),
                    "y": round_float(float(a.pos[1])),
                    "capability": round_float(a.capability),
                }
                for a in scenario.initial_agents
            ],
        },
        "controllers": controllers,
    }
    return json_ready(payload)


def format_axis(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def write_svg(
    runs: dict[str, RunResult],
    cfg: Config,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 990, 550
    left, right, top, bottom = 78, 190, 52, 62
    plot_w = width - left - right
    plot_h = height - top - bottom
    total_steps = max(1, cfg.steps - 1)

    def sx(step: float) -> float:
        return left + (step / total_steps) * plot_w

    def sy(value: float) -> float:
        return top + (1.0 - max(0.0, min(1.0, value))) * plot_h

    colors = {"fcp": FCP_COLOR, "centralized": CENTRAL_COLOR, "independent": INDEPENDENT_COLOR}
    labels = {"fcp": "FCP (proposed)", "centralized": "Centralized", "independent": "Independent"}

    parts: list[str] = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
    )
    parts.append("<title>FCP swarm: demand served ratio over time</title>")
    parts.append(
        "<desc>Comparison of FCP, centralized, and independent controllers under node loss "
        "at step 300 and a communication blackout from step 400 to 449.</desc>"
    )
    parts.append(
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>'
    )

    # Phase bands.
    bands = [
        (0, min(300, cfg.steps), "#f7f9fc", "normal"),
        (300, min(400, cfg.steps), "#fff4e5", "loss"),
        (400, min(450, cfg.steps), "#eceff1", "blackout"),
        (450, cfg.steps, "#eef7ee", "recovery"),
    ]
    for lo, hi, color, name in bands:
        if hi <= lo:
            continue
        x0, x1 = sx(lo), sx(hi)
        parts.append(
            f'<rect x="{x0:.2f}" y="{top}" width="{x1 - x0:.2f}" height="{plot_h}" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{(x0 + x1) / 2:.2f}" y="{top + 15}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" fill="#546e7a">{name}</text>'
        )

    # Grid and y ticks.
    for k in range(6):
        val = k / 5
        y = sy(val)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_w}" y2="{y:.2f}" '
            f'stroke="#dce3ea" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12" fill="#37474f">{val:.1f}</text>'
        )

    # X ticks.
    tick_step = 100
    tick = 0
    while tick <= cfg.steps:
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top + plot_h}" x2="{x:.2f}" y2="{top + plot_h + 6}" '
            f'stroke="#78909c" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top + plot_h + 22}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="12" fill="#37474f">{tick}</text>'
        )
        tick += tick_step

    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" '
        f'stroke="#263238" stroke-width="1.4"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" '
        f'stroke="#263238" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{left + plot_w / 2:.2f}" y="{height - 16}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14" fill="#263238">Simulation step</text>'
    )
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_h / 2:.2f})" '
        f'font-family="sans-serif" font-size="14" fill="#263238">Demand served ratio</text>'
    )

    # Event lines.
    events = [
        (cfg.loss_step, "node loss", "#e65100"),
        (cfg.blackout_start, "blackout", "#37474f"),
        (cfg.secondary_loss_step, "secondary loss", "#ad1457"),
        (cfg.blackout_end + 1, "restore", "#2e7d32"),
    ]
    for step, label, color in events:
        if step < 0 or step > cfg.steps:
            continue
        x = sx(step)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_h}" '
            f'stroke="{color}" stroke-width="1.2" stroke-dasharray="5 4" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{x + 3:.2f}" y="{top + plot_h - 6}" font-family="sans-serif" '
            f'font-size="10" fill="{color}" transform="rotate(-90 {x + 3:.2f} {top + plot_h - 6})">{label}</text>'
        )

    # Curves.
    for name in ("fcp", "centralized", "independent"):
        run = runs[name]
        pts: list[str] = []
        for r in run.records:
            if r.step % 5 != 0 and r.step != cfg.steps - 1:
                continue
            pts.append(f"{sx(r.step):.2f},{sy(r.service):.2f}")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[name]}" '
            f'stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    # Legend.
    lx = left + plot_w + 28
    ly = top + 10
    parts.append(
        f'<text x="{lx}" y="{ly}" font-family="sans-serif" font-size="14" '
        f'font-weight="bold" fill="#263238">Controller</text>'
    )
    for k, name in enumerate(("fcp", "centralized", "independent")):
        y = ly + 30 + 26 * k
        parts.append(
            f'<line x1="{lx}" y1="{y - 5}" x2="{lx + 30}" y2="{y - 5}" '
            f'stroke="{colors[name]}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{lx + 38}" y="{y}" font-family="sans-serif" font-size="13" '
            f'fill="#263238">{labels[name]}</text>'
        )

    # Compact summary in the legend area.
    summary_y = ly + 30 + 26 * 3 + 24
    parts.append(
        f'<text x="{lx}" y="{summary_y}" font-family="sans-serif" font-size="12" '
        f'font-weight="bold" fill="#263238">Global mean service</text>'
    )
    for k, name in enumerate(("fcp", "centralized", "independent")):
        value = runs[name].summary.get("demand_served_ratio")
        y = summary_y + 21 + 19 * k
        parts.append(
            f'<text x="{lx}" y="{y}" font-family="sans-serif" font-size="12" '
            f'fill="{colors[name]}">{labels[name].split(" ")[0]}: '
            f'{(value if value is not None else 0):.3f}</text>'
        )
    parts.append(
        f'<text x="{lx}" y="{summary_y + 21 + 19 * 3 + 12}" font-family="sans-serif" '
        f'font-size="11" fill="#546e7a">Shaded: scenario phases</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


# ---------------------------------------------------------------------------
# Console table
# ---------------------------------------------------------------------------


def print_table(runs: dict[str, RunResult], scenario: Scenario, elapsed: float) -> None:
    cfg = scenario.config
    print()
    print("FCP 多智能体自组织仿真 — 三控制器对比")
    print(
        f"种子={cfg.seed}  智能体={cfg.agents}  步数={cfg.steps}  dt={cfg.dt}  "
        f"节点损失={cfg.loss_fraction:.0%}@第{cfg.loss_step}步  黑障={cfg.blackout_start}-{cfg.blackout_end}  "
        f"黑障内二次损失={cfg.secondary_loss_fraction:.0%}@第{cfg.secondary_loss_step}步"
    )
    print(f"运行耗时 {elapsed:.2f} s")
    print()

    header = (
        pad_display("控制器", 12, "left")
        + "|"
        + pad_display("正常", 8, "right")
        + pad_display("损失", 8, "right")
        + pad_display("黑障", 8, "right")
        + pad_display("恢复", 8, "right")
        + "|"
        + pad_display("全局", 8, "right")
        + pad_display("负载CV", 9, "right")
        + pad_display("公平", 7, "right")
        + pad_display("碰撞", 8, "right")
        + pad_display("能耗", 8, "right")
        + pad_display("通信B", 10, "right")
        + pad_display("场域RMSE", 10, "right")
        + pad_display("恢复步", 7, "right")
        + pad_display("成功", 5, "right")
    )
    print(header)
    print("-" * display_width(header))
    names = {"fcp": "fcp", "centralized": "centralized", "independent": "independent"}
    for key in ("fcp", "centralized", "independent"):
        run = runs[key]
        ph = run.phases
        sm = run.summary

        def fv(value: Optional[float], digits: int = 3, width: int = 8) -> str:
            return pad_display("-" if value is None else f"{value:.{digits}f}", width, "right")

        def iv(value: Optional[int], width: int = 7) -> str:
            return pad_display("-" if value is None else str(value), width, "right")

        row = (
            pad_display(names[key], 12, "left")
            + "|"
            + fv(ph["normal"].get("demand_served_ratio"))
            + fv(ph["loss"].get("demand_served_ratio"))
            + fv(ph["blackout"].get("demand_served_ratio"))
            + fv(ph["recovery"].get("demand_served_ratio"))
            + "|"
            + fv(sm.get("demand_served_ratio"))
            + fv(sm.get("load_cv"), 3, 9)
            + fv(sm.get("jain_fairness"), 3, 7)
            + fv(sm.get("collision_rate"), 2, 8)
            + fv(sm.get("energy_per_agent"), 2, 8)
            + fv(sm.get("bytes_per_agent"), 1, 10)
            + fv(sm.get("field_error"), 3, 10)
            + iv(sm.get("recovery_time"))
            + pad_display("是" if sm.get("mission_success") else "否", 5, "right")
        )
        print(row)
    print("-" * display_width(header))
    print("说明：正常/损失/黑障/恢复列为该阶段时间平均需求满足率；全局列为全程平均。")
    print("      碰撞=每步每百名存活智能体的 <1.5 距离冲突次数；能耗=平均每存活智能体消耗；通信按阶段内平均存活数归一。")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Field-Civilisation Protocol (FCP) multi-agent self-organisation simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--agents", type=int, default=48, help="number of agents")
    parser.add_argument("--steps", type=int, default=600, help="number of simulation steps")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument("--out", type=str, default="sim/results.json", help="JSON output path")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.agents < 6:
        raise SystemExit("--agents must be at least 6")
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    if args.steps < 450:
        print("warning: scenario phases extend beyond --steps; missing phases are null", file=sys.stderr)

    cfg = Config(agents=int(args.agents), steps=int(args.steps), seed=int(args.seed))
    t0 = time.perf_counter()
    scenario = build_scenario(cfg)
    runs: dict[str, RunResult] = {}
    for controller_name in ("fcp", "centralized", "independent"):
        runs[controller_name] = Simulation(scenario, controller_name).run()
    elapsed = time.perf_counter() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_results_payload(scenario, runs, elapsed)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    fig_path = out_path.parent / "figures" / "service_over_time.svg"
    write_svg(runs, cfg, fig_path)

    # Make Chinese table output robust in redirected Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    print_table(runs, scenario, elapsed)
    print(f"已写入: {out_path}")
    print(f"已写入: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
