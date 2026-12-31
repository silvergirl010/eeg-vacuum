"""Tests for EStop, CommandGate, RoomMenu, and ControlLoop safety invariants."""
import pytest

import config
from controller import CommandGate, ControlLoop, EStop, RoomMenu
from robot import Cmd, Robot, SimRobot


class DummyNoPoseRobot(Robot):
    def __init__(self):
        self.sent = []

    def send(self, cmd: Cmd):
        self.sent.append(Cmd(cmd))


class StuckPoseRobot(Robot):
    """Robot that reports a fixed pose (simulating being physically stuck)."""

    def __init__(self, pose=(1.0, 1.0, 0.0)):
        self._pose = pose
        self.sent = []

    @property
    def pose(self):
        return self._pose

    def send(self, cmd: Cmd):
        self.sent.append(Cmd(cmd))


def test_estop_triggers_immediate_callback():
    es = EStop()
    fired = []
    es.on_trigger(lambda: fired.append("STOP"))
    es.trigger()
    assert es.is_set()
    assert fired == ["STOP"]
    es.reset()
    assert not es.is_set()


def test_command_gate_fail_closed_on_degenerate_and_nan_proba():
    gate = CommandGate(config.MAP_OWN)
    assert gate.update({}) == Cmd.STOP
    assert gate.update({"feet": 1.0}) == Cmd.STOP
    assert gate.update({"feet": float("nan"), "rest": 0.1}) == Cmd.STOP
    assert gate.update({"feet": float("inf"), "rest": 0.0}) == Cmd.STOP
    assert gate.update({"feet": -0.2, "rest": 0.9}) == Cmd.STOP


def test_command_gate_float_precision_max_move_and_reject():
    # 0.1 + 0.1 + 0.1 == 0.30000000000000004 in IEEE 754; must allow full 0.3s (3 moves)
    gate = CommandGate(config.MAP_OWN, n_confirm=1, max_move_s=0.3, step_s=0.1)
    sure_fwd = {"left_hand": 0.05, "right_hand": 0.05, "feet": 0.85, "rest": 0.05}
    cmds = [gate.update(sure_fwd) for _ in range(4)]
    assert cmds == [Cmd.FORWARD, Cmd.FORWARD, Cmd.FORWARD, Cmd.STOP]
    assert gate.locked

    # Reject breaks streak and clears moving_s
    gate.reset()
    assert not gate.locked
    gate2 = CommandGate(config.MAP_OWN, n_confirm=3, max_move_s=6.0, step_s=0.25)
    assert gate2.update(sure_fwd) == Cmd.STOP
    assert gate2.update(sure_fwd) == Cmd.STOP
    assert gate2.reject("artifact") == Cmd.STOP
    assert gate2.last_info.reason == "artifact"
    # After artifact reject, needs full 3 fresh confirmations again
    assert gate2.update(sure_fwd) == Cmd.STOP
    assert gate2.update(sure_fwd) == Cmd.STOP
    assert gate2.update(sure_fwd) == Cmd.FORWARD


def test_control_loop_raises_value_error_for_goto_without_pose():
    r = DummyNoPoseRobot()
    with pytest.raises(ValueError, match="pose"):
        ControlLoop(r, config.MAP_OWN, mode="goto")


def test_control_loop_estop_immediately_stops_and_resets_gate_and_menu():
    r = SimRobot()
    es = EStop()
    loop = ControlLoop(r, config.MAP_OWN, mode="drive", estop=es, log=lambda *_: None)
    sure_fwd = {"left_hand": 0.05, "right_hand": 0.05, "feet": 0.85, "rest": 0.05}

    for _ in range(3):
        cmd = loop.step(sure_fwd)
    assert cmd == Cmd.FORWARD
    assert r.cmd == Cmd.FORWARD

    # Triggering E-STOP stops the robot immediately, before the next step()
    es.trigger()
    assert r.cmd == Cmd.STOP

    assert loop.step(sure_fwd) == Cmd.STOP
    es.reset()

    # Must require N_CONFIRM fresh votes after E-STOP reset rather than lunging forward
    assert loop.step(sure_fwd) == Cmd.STOP
    assert loop.step(sure_fwd) == Cmd.STOP
    assert loop.step(sure_fwd) == Cmd.FORWARD


def test_control_loop_step_halt_resets_gate_streak():
    r = SimRobot()
    loop = ControlLoop(r, config.MAP_OWN, mode="drive", log=lambda *_: None)
    sure_fwd = {"left_hand": 0.05, "right_hand": 0.05, "feet": 0.85, "rest": 0.05}

    loop.step(sure_fwd)
    loop.step(sure_fwd)
    assert loop.step_halt("stale") == Cmd.STOP
    assert r.cmd == Cmd.STOP
    assert loop.last_reason == "stale"

    # Must require N_CONFIRM (3) fresh votes after stale dropout
    assert loop.step(sure_fwd) == Cmd.STOP
    assert loop.step(sure_fwd) == Cmd.STOP
    assert loop.step(sure_fwd) == Cmd.FORWARD


def test_control_loop_nav_aborts_when_robot_is_stuck():
    r = StuckPoseRobot(pose=(11.25, 4.75, 3.14))
    logs = []
    loop = ControlLoop(
        r, config.MAP_OWN, mode="goto", step_s=0.5, nav_stuck_s=2.0, log=logs.append
    )
    assert loop.nav.plan(r.pose[:2], "kitchen")
    loop.state, loop.goal = "NAV", "kitchen"
    unsure = {"left_hand": 0.25, "right_hand": 0.25, "feet": 0.25, "rest": 0.25}

    for _ in range(10):
        cmd = loop.step(unsure)
        if loop.state == "MENU":
            break

    assert loop.state == "MENU"
    assert loop.goal is None
    assert cmd == Cmd.STOP
    assert any("stuck" in m.lower() for m in logs)


def test_room_menu_validation_and_reset():
    with pytest.raises(ValueError):
        RoomMenu(rooms=[])
    with pytest.raises(ValueError):
        RoomMenu(step_s=0.0)
    m = RoomMenu(confirm_votes=3)
    m.update(Cmd.FORWARD)
    m.update(Cmd.FORWARD)
    assert m.hold == 2
    m.reset()
    assert m.hold == 0
    assert m.cool == 0
