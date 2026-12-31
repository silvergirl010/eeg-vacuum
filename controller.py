"""Safety gate, e-stop with immediate callbacks, room menu, and closed control loop."""
import math
import sys
import threading
from collections import deque
from dataclasses import dataclass

import config
from house_map import ROOM_LETTERS, Navigator
from robot import Cmd


class EStop:
    """Software latch with immediate trigger callbacks.
    NOT a substitute for a physical stop switch."""

    def __init__(self):
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._callbacks = []

    def on_trigger(self, callback):
        """Register a zero-arg callback invoked immediately on trigger()."""
        with self._lock:
            self._callbacks.append(callback)

    def trigger(self):
        self._ev.set()
        with self._lock:
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb()
            except Exception:
                pass

    def reset(self):
        self._ev.clear()

    def is_set(self):
        return self._ev.is_set()

    def listen_stdin(self):
        """Type 's'+Enter = emergency stop, 'r'+Enter = reset."""
        def loop():
            try:
                for line in sys.stdin:
                    txt = line.strip().lower()
                    if txt == "s":
                        self.trigger()
                        print("!! E-STOP latched (type r to reset)", flush=True)
                    elif txt == "r":
                        self.reset()
                        print("e-stop reset", flush=True)
            except (OSError, ValueError):
                pass
        threading.Thread(target=loop, daemon=True).start()


@dataclass(frozen=True)
class GateSnapshot:
    top_class: str
    top_prob: float
    margin: float
    vote: Cmd
    cmd: Cmd
    agree_count: int
    n_confirm: int
    moving_s: float
    max_move_s: float
    locked: bool
    reason: str


class CommandGate:
    """Turns noisy per-window probabilities into conservative commands.

    STOP unless (a) probabilities are valid and confident, (b) N_CONFIRM decisions in a
    row agree, and (c) continuous movement has not exceeded MAX_MOVE_S.
    """

    def __init__(
        self,
        mapping,
        p_min=config.P_MIN,
        margin=config.MARGIN,
        n_confirm=config.N_CONFIRM,
        max_move_s=config.MAX_MOVE_S,
        step_s=config.STEP_S,
    ):
        if n_confirm < 1:
            raise ValueError(f"n_confirm must be >= 1, got {n_confirm}")
        if step_s <= 0:
            raise ValueError(f"step_s must be > 0, got {step_s}")
        self.mapping = dict(mapping)
        self.p_min = float(p_min)
        self.margin = float(margin)
        self.n_confirm = int(n_confirm)
        self.votes = deque(maxlen=self.n_confirm)
        self.max_move_s = float(max_move_s)
        self.step_s = float(step_s)
        self.moving_s = 0.0
        self.locked = False
        self.last_info = self._snapshot("", 0.0, 0.0, Cmd.STOP, Cmd.STOP, "init")

    def _agree_count(self, vote):
        count = 0
        for v in reversed(self.votes):
            if v == vote:
                count += 1
            else:
                break
        return count

    def _snapshot(self, top_class, top_prob, margin, vote, cmd, reason):
        return GateSnapshot(
            top_class=top_class,
            top_prob=float(top_prob),
            margin=float(margin),
            vote=vote,
            cmd=cmd,
            agree_count=self._agree_count(vote) if vote != Cmd.STOP else 0,
            n_confirm=self.n_confirm,
            moving_s=self.moving_s,
            max_move_s=self.max_move_s,
            locked=self.locked,
            reason=reason,
        )

    def reset(self, reason="reset"):
        """Clear voting history, movement timer, and lock (used after E-STOP / stale data)."""
        self.votes.clear()
        self.moving_s = 0.0
        self.locked = False
        self.last_info = self._snapshot("", 0.0, 0.0, Cmd.STOP, Cmd.STOP, reason)

    def reject(self, reason="artifact"):
        """Fail-closed rejection (e.g. EOG/EMG artifact): break vote streak and return STOP."""
        self.votes.clear()
        self.moving_s = 0.0
        self.last_info = self._snapshot("", 0.0, 0.0, Cmd.STOP, Cmd.STOP, reason)
        return Cmd.STOP

    def update(self, proba):
        if not isinstance(proba, dict) or len(proba) < 2:
            return self.reject("invalid_proba")

        values = list(proba.values())
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0 for v in values):
            return self.reject("invalid_proba")

        ranked = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)
        (c1, p1), (_, p2) = ranked[0], ranked[1]
        gap = p1 - p2

        vote = Cmd.STOP
        reason = "low_conf"
        if p1 >= self.p_min and gap >= self.margin:
            vote = Cmd(self.mapping.get(c1, "STOP"))
            reason = "rest" if vote == Cmd.STOP else "confirming"

        self.votes.append(vote)
        agreed = len(self.votes) == self.votes.maxlen and all(v == vote for v in self.votes)
        cmd = vote if agreed else Cmd.STOP

        if self.locked:                      # too long in motion: wait for a STOP vote
            if vote == Cmd.STOP:
                self.locked, self.moving_s = False, 0.0
                reason = "unlocked"
            else:
                reason = "max_move_lock"
            self.last_info = self._snapshot(c1, p1, gap, vote, Cmd.STOP, reason)
            return Cmd.STOP

        if cmd == Cmd.STOP:
            self.moving_s = 0.0
        else:
            self.moving_s += self.step_s
            if self.moving_s > self.max_move_s + 1e-9:
                self.locked = True
                self.last_info = self._snapshot(c1, p1, gap, vote, Cmd.STOP, "max_move_lock")
                return Cmd.STOP
            reason = "ok"

        self.last_info = self._snapshot(c1, p1, gap, vote, cmd, reason)
        return cmd


class RoomMenu:
    """Choose a destination with imagery: LEFT/RIGHT = previous/next room,
    FORWARD held for `confirm_votes` steps = confirm."""

    def __init__(self, rooms=None, confirm_votes=6, cooldown_s=1.5, step_s=config.STEP_S):
        room_list = list(ROOM_LETTERS) if rooms is None else list(rooms)
        if not room_list:
            raise ValueError("RoomMenu requires at least one room")
        if step_s <= 0:
            raise ValueError(f"step_s must be > 0, got {step_s}")
        if confirm_votes < 1:
            raise ValueError(f"confirm_votes must be >= 1, got {confirm_votes}")
        self.rooms = room_list
        self.i = 0
        self.hold = 0
        self.cool = 0
        self.confirm_votes = int(confirm_votes)
        self.cool_steps = max(0, int(round(cooldown_s / step_s)))

    @property
    def selected(self):
        return self.rooms[self.i]

    @property
    def hold_progress(self):
        return self.hold / float(self.confirm_votes)

    def reset(self):
        self.hold = 0
        self.cool = 0

    def update(self, cmd):
        self.cool = max(0, self.cool - 1)
        self.hold = self.hold + 1 if cmd == Cmd.FORWARD else 0
        if self.hold >= self.confirm_votes:
            self.hold = 0
            return self.selected
        if cmd in (Cmd.LEFT, Cmd.RIGHT) and self.cool == 0:
            self.i = (self.i + (1 if cmd == Cmd.RIGHT else -1)) % len(self.rooms)
            self.cool = self.cool_steps
        return None


class ControlLoop:
    """One call to step() = one decision. Same code for sim, replay and live."""

    def __init__(
        self,
        robot,
        mapping,
        mode="drive",
        estop=None,
        step_s=config.STEP_S,
        log=print,
        *,
        house_map=None,
        nav_stuck_s=config.NAV_STUCK_S,
        nav_timeout_s=config.NAV_TIMEOUT_S,
        gate=None,
    ):
        if mode not in ("drive", "goto"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'drive' or 'goto'")
        if mode == "goto" and not hasattr(robot, "pose"):
            raise ValueError(
                "goto mode needs a robot that reports its pose (simulator, or a robot "
                "with SLAM). A bare Roomba has no idea where it is."
            )

        self.robot = robot
        self.mode = mode
        self.step_s = float(step_s)
        self.log = log
        self.estop = estop or EStop()
        self.gate = gate if gate is not None else CommandGate(mapping, step_s=self.step_s)
        self.state = "DRIVE"
        self.goal = None
        self.nav_stuck_s = float(nav_stuck_s)
        self.nav_timeout_s = float(nav_timeout_s)
        self._nav_elapsed_s = 0.0
        self._nav_no_progress_s = 0.0
        self._nav_ref_xy = None

        self.last_proba = {}
        self.last_cmd = Cmd.STOP
        self.last_reason = "init"

        if mode == "goto":
            rooms = list(house_map.room_letters) if house_map is not None else list(ROOM_LETTERS)
            radius = getattr(robot, "radius_m", 0.0)
            self.menu = RoomMenu(rooms=rooms, step_s=self.step_s)
            self.nav = Navigator(house_map=house_map, robot_radius_m=radius)
            self.state = "MENU"

        self.estop.on_trigger(self._on_estop_trigger)

    def _on_estop_trigger(self):
        try:
            self.robot.stop()
        except Exception:
            pass

    def _reset_nav(self):
        self._nav_elapsed_s = 0.0
        self._nav_no_progress_s = 0.0
        self._nav_ref_xy = None
        if self.mode == "goto":
            self.nav.clear()
            self.state = "MENU"
            self.goal = None

    def step_halt(self, reason="stale"):
        """Fail-closed step when EEG is stale, missing, or rejected by artifact detector."""
        if reason == "artifact":
            self.gate.reject(reason)
        else:
            self.gate.reset(reason)
        if self.mode == "goto":
            self.menu.hold = 0
        self.last_cmd = Cmd.STOP
        self.last_reason = reason
        self.robot.send(Cmd.STOP)
        self.robot.advance(self.step_s)
        return Cmd.STOP

    def step(self, proba):
        if self.estop.is_set():
            self.gate.reset("estop")
            if self.mode == "goto":
                self.menu.reset()
                self._reset_nav()
            self.last_cmd = Cmd.STOP
            self.last_reason = "estop"
            self.robot.send(Cmd.STOP)
            self.robot.advance(self.step_s)
            return Cmd.STOP

        self.last_proba = dict(proba) if isinstance(proba, dict) else {}
        gated = self.gate.update(proba)
        cmd = gated
        self.last_reason = self.gate.last_info.reason

        if self.mode == "goto":
            if self.state == "MENU":
                cmd = Cmd.STOP
                before = self.menu.selected
                chosen = self.menu.update(gated)
                if self.menu.selected != before:
                    self.log(f"menu -> {self.menu.selected}")
                if chosen:
                    if self.nav.plan(self.robot.pose[:2], chosen):
                        self.state, self.goal = "NAV", chosen
                        self._nav_elapsed_s = 0.0
                        self._nav_no_progress_s = 0.0
                        self._nav_ref_xy = self.robot.pose[:2]
                        self.log(f"going to: {chosen}")
                    else:
                        self.log(f"no path to: {chosen}")
            else:
                x, y, _ = self.robot.pose
                self._nav_elapsed_s += self.step_s
                if self._nav_ref_xy is None:
                    self._nav_ref_xy = (x, y)
                elif math.hypot(x - self._nav_ref_xy[0], y - self._nav_ref_xy[1]) >= 0.04:
                    self._nav_ref_xy = (x, y)
                    self._nav_no_progress_s = 0.0
                else:
                    self._nav_no_progress_s += self.step_s

                if self._nav_no_progress_s >= self.nav_stuck_s:
                    self.log(f"nav aborted (robot stuck en route to {self.goal})")
                    self._reset_nav()
                    cmd = Cmd.STOP
                    self.last_reason = "nav_stuck"
                elif self._nav_elapsed_s >= self.nav_timeout_s:
                    self.log(f"nav aborted (timeout en route to {self.goal})")
                    self._reset_nav()
                    cmd = Cmd.STOP
                    self.last_reason = "nav_timeout"
                else:
                    name = self.nav.command(self.robot.pose)
                    if name is None:
                        self.log(f"arrived: {self.goal}")
                        self._reset_nav()
                        cmd = Cmd.STOP
                        self.last_reason = "arrived"
                    else:
                        cmd = Cmd(name)
                        self.last_reason = f"nav:{self.goal}"

        self.last_cmd = cmd
        self.robot.send(cmd)
        self.robot.advance(self.step_s)
        return cmd
