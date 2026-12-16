"""The episode loop of RL on a real robot, without the robot: phases, times, interventions, and the label each end gives.

    IDLE --start--> HOMING --homed--> RUNNING <--takeover on/off--> TAKEOVER
                                         \\________ end / timeout / safety stop / discard ________/ --> IDLE

How an episode ends decides its label (relay_d.acquisition.outcomes):
    success (the operator confirms)   success / success        terminal
    failure (the operator says so)    failure / failure        terminal
    timeout (episode.max_seconds)     failure / timeout        stopped before the end: not terminal
    safety stop (from the executor)   failure / safety_stop    stopped before the end: not terminal
    discard                           the recording is deleted
A takeover does not end the episode: the person's stretches are kept as intervals (seconds from the start), the
per-step intervention flag of the recording.
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from relay_d.acquisition.outcomes import FAILURE, SUCCESS


class EndDetector:
    """task.yaml episode.end: the episode looks finished once the stream went above ``rises_above`` (e.g. a grasp),
    then stayed below ``falls_below`` for ``for_s`` (let go). update() gets every new value; reset() per episode."""

    def __init__(self, rule):
        self.rule = rule
        self.reset()

    def reset(self) -> None:
        self.armed, self._since = False, None

    def update(self, t: float, value: Optional[float]) -> bool:
        if value is None:
            return False
        if value > self.rule.rises_above:
            self.armed, self._since = True, None
        elif self.armed and value < self.rule.falls_below:
            self._since = t if self._since is None else self._since
            return t - self._since >= self.rule.for_s
        else:
            self._since = None
        return False


class Phase(Enum):
    IDLE = "idle"
    HOMING = "homing"
    RUNNING = "running"  # the policy drives
    TAKEOVER = "takeover"  # a person drives


class EpisodeError(RuntimeError):
    """An event that does not fit the current phase (the caller should not have sent it)."""


@dataclass
class Episode:
    index: int
    started: str
    t0: float
    interventions: List[List[float]] = field(default_factory=list)
    safety_events: List[str] = field(default_factory=list)
    peak_tcp_force_n: float = 0.0
    outcome: Optional[str] = None
    end_reason: Optional[str] = None
    duration_s: Optional[float] = None

    def label(self) -> Tuple[str, str, Dict]:
        """(outcome, end_reason, extras) for outcomes.set_outcome."""
        return self.outcome, self.end_reason, {
            "episode": self.index, "duration_s": self.duration_s,
            "interventions": self.interventions,
            "intervention_s": round(sum(e - s for s, e in self.interventions), 2),
            "peak_tcp_force_n": round(self.peak_tcp_force_n, 1), "safety_events": self.safety_events,
        }


class EpisodeLoop:
    def __init__(self, max_seconds: float, clock: Callable[[], float] = time.monotonic, first_index: int = 1):
        self.max_seconds = float(max_seconds)
        self._clock = clock
        self.phase = Phase.IDLE
        self.current: Optional[Episode] = None
        self.finished: List[Episode] = []  # ended and kept (not discarded), oldest first
        self._next_index = first_index

    @property
    def next_index(self) -> int:
        """The number the next episode will get (e.g. to make every 5th an evaluation)."""
        return self._next_index

    def _need(self, *phases: Phase) -> None:
        if self.phase not in phases:
            raise EpisodeError(f"not possible while {self.phase.value}")

    def _elapsed(self) -> float:
        return round(self._clock() - self.current.t0, 2)

    # --- the episode's life
    def start(self) -> None:
        """The operator asks for the next episode: the robot goes to the start pose first."""
        self._need(Phase.IDLE)
        self.phase = Phase.HOMING

    def cancel_start(self) -> None:
        """Homing failed or was aborted: no episode."""
        self._need(Phase.HOMING)
        self.phase = Phase.IDLE

    def homed(self) -> Episode:
        """At the start pose: the episode begins (the policy drives)."""
        self._need(Phase.HOMING)
        self.current = Episode(self._next_index, time.strftime("%Y-%m-%dT%H:%M:%S"), self._clock())
        self._next_index += 1
        self.phase = Phase.RUNNING
        return self.current

    def takeover(self, on: bool) -> None:
        self._need(Phase.RUNNING if on else Phase.TAKEOVER)
        if on:
            self.current.interventions.append([self._elapsed(), None])
        else:
            self.current.interventions[-1][1] = self._elapsed()
        self.phase = Phase.TAKEOVER if on else Phase.RUNNING

    def force(self, newtons: float) -> None:
        if self.current is not None and self.phase in (Phase.RUNNING, Phase.TAKEOVER):
            self.current.peak_tcp_force_n = max(self.current.peak_tcp_force_n, float(newtons))

    def end(self, outcome: str, end_reason: Optional[str] = None) -> Episode:
        """End the episode with its label; it joins ``finished``."""
        self._need(Phase.RUNNING, Phase.TAKEOVER)
        if outcome not in (SUCCESS, FAILURE):
            raise EpisodeError(f"outcome must be success or failure, not {outcome!r}")
        ep = self._close()
        ep.outcome, ep.end_reason = outcome, end_reason or outcome
        self.finished.append(ep)
        return ep

    def safety_stop(self, text: str) -> Episode:
        self._need(Phase.RUNNING, Phase.TAKEOVER)
        self.current.safety_events.append(text)
        return self.end(FAILURE, "safety_stop")

    def tick(self) -> Optional[Episode]:
        """Call often: the episode that just timed out, if any."""
        if self.phase in (Phase.RUNNING, Phase.TAKEOVER) and self._clock() - self.current.t0 >= self.max_seconds:
            return self.end(FAILURE, "timeout")
        return None

    def discard(self) -> Episode:
        """Throw the episode away (its recording is deleted): it is not counted."""
        self._need(Phase.RUNNING, Phase.TAKEOVER)
        return self._close()

    def _close(self) -> Episode:
        ep, self.current = self.current, None
        if ep.interventions and ep.interventions[-1][1] is None:
            ep.interventions[-1][1] = round(self._clock() - ep.t0, 2)
        ep.duration_s = round(self._clock() - ep.t0, 2)
        self.phase = Phase.IDLE
        return ep

    # --- what the operator sees
    def stats(self, last: int = 10) -> Dict:
        recent = self.finished[-last:]
        ok = sum(e.outcome == SUCCESS for e in recent)
        return {"episodes": len(self.finished), "recent": len(recent), "recent_success": ok,
                "recent_success_rate": round(ok / len(recent), 3) if recent else None,
                "recent_interventions": sum(bool(e.interventions) for e in recent)}
