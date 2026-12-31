"""Tests for SimRobot, bidirectional SerialASCIIRobot, and fail-closed RoombaOIRobot."""
import pytest

import house_map as hm
from robot import Cmd, RoombaOIRobot, SerialASCIIRobot, SimRobot


class FakeSerial:
    def __init__(self, replies=None, fail_on_write=False):
        self.writes = []
        self.replies = list(replies) if replies is not None else [b"\x00"]
        self.fail_on_write = fail_on_write
        self.closed = False

    def write(self, data):
        if self.fail_on_write:
            raise OSError("serial cable disconnected")
        self.writes.append(bytes(data))
        return len(data)

    def read(self, n):
        if not self.replies:
            return b""
        item = self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)
        return item[:n]

    def readline(self):
        if not self.replies:
            return b""
        return self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)

    def reset_input_buffer(self):
        pass

    def close(self):
        self.closed = True


def test_sim_robot_exact_substep_integration_and_bounded_trail():
    r = SimRobot(start_room="hall", speed_m_s=1.0, radius_m=0.17, max_trail=10)
    x0 = r.x
    r.send(Cmd.FORWARD)
    # seconds=0.01 < dt=0.05 must advance exactly 0.01 m west, not 0.05 m
    r.advance(0.01, dt=0.05)
    assert pytest.approx(r.x, abs=1e-6) == x0 - 0.01

    for _ in range(30):
        r.advance(0.05)
    assert len(r.trail) <= 10


def test_sim_robot_cannot_escape_walls_or_clip_with_radius():
    m = hm.HouseMap.default()
    r = SimRobot(start_room="dock", house_map=m, radius_m=0.17, speed_m_s=0.5)
    # Drive straight west into the far wall for a long time
    r.send(Cmd.FORWARD)
    for _ in range(200):
        r.advance(0.2)
        assert m.is_free_point(r.x, r.y, radius=0.17)


def test_roomba_closes_serial_on_failed_init_and_clamps_speed():
    fake = FakeSerial(replies=[b""])
    with pytest.raises(RuntimeError):
        RoombaOIRobot("COM9", ser=fake, _owns_ser=True)
    assert fake.closed

    fake2 = FakeSerial(replies=[b"\x00"])
    r = RoombaOIRobot("COM9", speed_mm_s=999, ser=fake2)
    assert r.v == 500
    fake2.writes.clear()
    r.send(Cmd.FORWARD)
    assert fake2.writes[-1] == bytes([145]) + (500).to_bytes(2, "big", signed=True) * 2


def test_roomba_wheel_drop_blocks_all_moves_while_bumper_allows_backing_away():
    # Bit 2 (right wheel drop, 0x04) blocks every movement direction
    fake = FakeSerial(replies=[b"\x00"])
    r = RoombaOIRobot("COM9", speed_mm_s=100, ser=fake)
    fake.replies = [b"\x04"]
    for cmd in (Cmd.FORWARD, Cmd.BACKWARD, Cmd.LEFT, Cmd.RIGHT):
        fake.writes.clear()
        r.send(cmd)
        assert fake.writes[-1] == bytes([145, 0, 0, 0, 0]), f"wheel drop must block {cmd}"

    # Bit 0 = right bumper (0b0001 = 0x01) -> blocks FORWARD, allows BACKWARD/LEFT/RIGHT
    fake.replies = [b"\x01"]
    fake.writes.clear()
    r.send(Cmd.FORWARD)
    assert fake.writes[-1] == bytes([145, 0, 0, 0, 0])

    fake.writes.clear()
    r.send(Cmd.BACKWARD)
    assert fake.writes[-1] == bytes([145]) + (-100).to_bytes(2, "big", signed=True) * 2


def test_roomba_cliff_check_and_disconnect_cleanup():
    # Startup OK (packet 7 = 0x00), then cliff packet reports cliff front-left = 1
    fake = FakeSerial(replies=[b"\x00", b"\x00", b"\x00\x01\x00\x00"])
    r = RoombaOIRobot("COM9", speed_mm_s=100, ser=fake, check_cliffs=True)
    fake.writes.clear()
    r.send(Cmd.FORWARD)
    assert fake.writes[-1] == bytes([145, 0, 0, 0, 0])

    # Unplugged cable on close() must still close serial without crashing
    fake.fail_on_write = True
    r.close()
    assert fake.closed


def test_serial_ascii_bidirectional_ack_and_hardware_halt():
    # Silent ESP32 in ack mode -> fails startup and closes serial
    silent = FakeSerial(replies=[b""])
    with pytest.raises(RuntimeError):
        SerialASCIIRobot("COM5", ser=silent, ack=True, _owns_ser=True)
    assert silent.closed

    # Healthy ESP32 responding OK then HALT (bumper)
    esp = FakeSerial(replies=[b"OK S B0 C0 E0\n", b"OK F B0 C0 E0\n", b"HALT B1 C0 E0\n", b"OK S B1 C0 E0\n"])
    r = SerialASCIIRobot("COM5", ser=esp, ack=True)
    assert not r.halted

    r.send(Cmd.FORWARD)
    assert not r.halted
    assert r.telemetry["bumper"] is False

    # Hardware bumper triggers HALT -> fail closed & send STOP
    r.send(Cmd.FORWARD)
    assert r.halted
    assert r.telemetry["bumper"] is True
    assert esp.writes[-1] == b"S\n"

    # Close still closes port on I/O error
    esp.fail_on_write = True
    r.close()
    assert esp.closed
