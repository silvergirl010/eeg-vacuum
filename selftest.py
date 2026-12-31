"""Offline self-test: no hardware, no internet. Uses synthetic 'EEG' with mu/beta
desynchronisation (ERD) like real motor imagery.   python selftest.py"""
import matplotlib
matplotlib.use("Agg")
import numpy as np

import config
import house_map as hm
from controller import CommandGate, ControlLoop, EStop, RoomMenu
from decoder import MIDecoder, make_windows, preprocess
from robot import Cmd, RoombaOIRobot, SerialASCIIRobot, SimRobot

FS, CH = 250, config.CHANNEL_NAMES
IDX = {n: i for i, n in enumerate(CH)}
ERD = {"left_hand": ["C4", "FC4", "CP4"], "right_hand": ["C3", "FC3", "CP3"],
       "feet": ["Cz"], "rest": []}
rng = np.random.default_rng(0)


def fake_epoch(cls, secs=4.0):
    t = np.arange(int(secs * FS)) / FS
    x = rng.normal(0, 4, (len(CH), t.size))
    for c in range(len(CH)):
        ph = rng.uniform(0, 6.28, 2)
        x[c] += 6 * np.sin(2 * np.pi * 10 * t + ph[0]) + 3 * np.sin(2 * np.pi * 21 * t + ph[1])
    for name in ERD[cls]:                      # event-related desynchronisation
        i = IDX[name]
        x[i] = rng.normal(0, 4, t.size) + 0.2 * x[i]      # rhythm power drops
    return x


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    assert cond, msg


# Decoder
classes = list(ERD)
E = [fake_epoch(c) for c in classes for _ in range(20)]
y = [c for c in classes for _ in range(20)]
W, wy, g = make_windows(np.array(E), y, FS)
dec = MIDecoder()
acc = np.mean(dec.cv_predict(W, wy, g) == wy)
check(acc > 0.7, f"decoder grouped-CV accuracy on synthetic ERD = {acc:.0%} (chance 25%)")
dec.fit(W, wy)

# Safety gate
gate = CommandGate(config.MAP_OWN)
sure = {"left_hand": .05, "right_hand": .05, "feet": .85, "rest": .05}
unsure = {"left_hand": .3, "right_hand": .3, "feet": .2, "rest": .2}
out = [gate.update(sure) for _ in range(4)]
check(out[:2] == [Cmd.STOP] * 2 and out[3] == Cmd.FORWARD, "gate needs N_CONFIRM agreeing votes before FORWARD")
check(gate.update(unsure) == Cmd.STOP, "low confidence -> STOP")
gate = CommandGate(config.MAP_OWN)
seq = [gate.update(sure) for _ in range(40)]
check(Cmd.STOP in seq[10:], "continuous-move limit forces a STOP")

# Closed loop (drive mode)
robot, es = SimRobot(), EStop()
loop = ControlLoop(robot, config.MAP_OWN, "drive", es, log=lambda *_: None)
x0 = robot.x
for _ in range(12):
    loop.step(sure)
check(robot.x < x0 - 0.3, "feet imagery drives the sim robot forward (towards west)")
es.trigger()
x1 = robot.x
for _ in range(12):
    loop.step(sure)
check(abs(robot.x - x1) < 1e-6, "e-stop latch overrides the decoder")

# End-to-end synthetic recording
robot2 = SimRobot()
loop2 = ControlLoop(robot2, config.MAP_OWN, "drive", EStop(), log=lambda *_: None)
ep = fake_epoch("feet", 8)
x0, n = robot2.x, int(config.WINDOW_S * FS)
for s in range(0, ep.shape[1] - n + 1, int(config.STEP_S * FS)):
    loop2.step(dec.proba(preprocess(ep[:, s:s + n], FS)))
check(robot2.x < x0 - 0.2, "decoder -> gate -> robot works end-to-end on a 'feet' recording")

# House map and go-to-room
for r in hm.ROOM_LETTERS:
    check(hm.astar(hm.room_cell("dock"), hm.room_cell(r)) is not None, f"A* path dock -> {r}")
robot3, logs = SimRobot(), []
loop3 = ControlLoop(robot3, config.MAP_OWN, "goto", EStop(), log=logs.append)
menu = loop3.menu
menu.i = menu.rooms.index("kitchen")
loop3.nav.plan(robot3.pose[:2], "kitchen"); loop3.state, loop3.goal = "NAV", "kitchen"
for _ in range(600):
    loop3.step(unsure)
    if loop3.state == "MENU":
        break
cell = hm.cell_of(*robot3.pose[:2])
check(hm.HOUSE[cell[0]][cell[1]] == "K", f"navigator reached the kitchen (cell {cell})")

m = RoomMenu()
res = [m.update(Cmd.FORWARD) for _ in range(7)]
check(res[:5] == [None] * 5 and res[5] == "living", "menu confirms only after FORWARD is held 6 steps")
m = RoomMenu(); before = m.selected
m.update(Cmd.RIGHT)
check(m.selected != before, "menu: RIGHT selects the next room")

# Serial protocols
class Fake:
    def __init__(self, reply=b"\x00"):
        self.w, self.reply = [], reply
    def write(self, b): self.w.append(bytes(b))
    def read(self, n): return self.reply
    def reset_input_buffer(self): pass
    def close(self): pass

f = Fake(); r = SerialASCIIRobot("x", ser=f); r.send(Cmd.LEFT)
check(f.w == [b"L\n"], "ASCII robot sends 'L\\n'")
f = Fake(); r = RoombaOIRobot("x", speed_mm_s=100, ser=f)
check(f.w[:2] == [bytes([128]), bytes([131])], "Roomba: START then SAFE")
f.w.clear(); r.send(Cmd.FORWARD)
check(f.w[-1] == bytes([145, 0, 100, 0, 100]), "Roomba: DRIVE_DIRECT right=100,left=100")
f.w.clear(); r.send(Cmd.RIGHT)
check(f.w[-1] == bytes([145]) + (-50).to_bytes(2, "big", signed=True) + (50).to_bytes(2, "big", signed=True),
      "Roomba: right turn = right wheel back, left wheel forward")
f = Fake(reply=b"\x01"); r = RoombaOIRobot("x", speed_mm_s=100, ser=f); f.w.clear()
r.send(Cmd.FORWARD)
check(f.w[-1] == bytes([145, 0, 0, 0, 0]), "Roomba: bumper pressed -> FORWARD becomes STOP")
f = Fake(reply=b"")
try:
    RoombaOIRobot("x", ser=f)
    check(False, "Roomba constructor must fail when the robot is silent")
except RuntimeError:
    check(True, "Roomba: silent robot (wrong baud/wiring) -> clear error at start-up")
f = Fake(reply=b"\x00"); r = RoombaOIRobot("x", speed_mm_s=100, ser=f)
f.reply = b""; f.w.clear(); r.send(Cmd.FORWARD)
check(f.w[-1] == bytes([145, 0, 0, 0, 0]), "Roomba: sensor read times out -> FORWARD becomes STOP (fail closed)")
print("\nALL TESTS PASSED")
