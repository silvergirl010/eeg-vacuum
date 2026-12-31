"""Robot back-ends. All of them speak the same 5 commands.

  SimRobot         - 2-D simulator on a HouseMap with circular collision checks
  SerialASCIIRobot - sends 'F','B','L','R','S' + newline to an ESP32/Arduino
                     (supports optional bidirectional ACK + bumper/cliff/e-stop telemetry)
  RoombaOIRobot    - iRobot Open Interface (Roomba 500/600/700 series via the
                     Mini-DIN port, Create 2) through a 5 V TTL serial adapter
"""
import math
import struct
import time
from collections import deque
from enum import Enum

import config
import house_map as hm


class Cmd(str, Enum):
    STOP = "STOP"
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class Robot:
    def send(self, cmd: Cmd):
        raise NotImplementedError

    def advance(self, seconds: float):
        """Only the simulator needs this; real robots move by themselves."""

    def stop(self):
        self.send(Cmd.STOP)

    def close(self):
        self.stop()


# 2-D simulator
class SimRobot(Robot):
    def __init__(
        self,
        start_room="dock",
        speed_m_s=0.30,
        turn_deg_s=70.0,
        *,
        house_map=None,
        radius_m=config.ROBOT_RADIUS_M,
        max_trail=5000,
    ):
        self.house_map = house_map if house_map is not None else hm.DEFAULT_MAP
        self.radius_m = float(radius_m)
        self.x, self.y = self.house_map.center_of(self.house_map.room_cell(start_room))
        self.theta = math.pi              # facing west (left on the plot)
        self.v = float(speed_m_s)
        self.w = math.radians(turn_deg_s)
        self.cmd = Cmd.STOP
        self.trail = deque([(self.x, self.y)], maxlen=max(2, int(max_trail)))

    @property
    def pose(self):
        return self.x, self.y, self.theta

    def send(self, cmd: Cmd):
        self.cmd = Cmd(cmd)

    def advance(self, seconds, dt=0.05):
        if seconds <= 0.0:
            return
        n_steps = max(1, int(math.ceil(seconds / dt)))
        step_dt = seconds / n_steps
        for _ in range(n_steps):
            c = self.cmd
            if c in (Cmd.FORWARD, Cmd.BACKWARD):
                s = self.v * step_dt * (1.0 if c == Cmd.FORWARD else -1.0)
                nx = self.x + s * math.cos(self.theta)
                ny = self.y + s * math.sin(self.theta)
                if self.house_map.is_free_point(nx, ny, radius=self.radius_m):
                    self.x, self.y = nx, ny
            elif c == Cmd.LEFT:
                self.theta -= self.w * step_dt        # y is down => left = decreasing angle
            elif c == Cmd.RIGHT:
                self.theta += self.w * step_dt
        self.theta = hm.wrap(self.theta)
        if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 1e-6:
            self.trail.append((self.x, self.y))


# Generic ASCII serial
class SerialASCIIRobot(Robot):
    """Protocol: one ASCII letter + '\\n' per command (F B L R S).

    The microcontroller MUST stop by itself if it hears nothing for ~0.6 s
    (see firmware_esp32.ino). With `ack=True`, enables the bidirectional safety
    protocol: probes `?\\n` on startup and parses `OK`/`HALT B<0|1> C<0|1> E<0|1>`
    status replies on every command (fail-closed on timeout or sensor hazard).
    """

    CODES = {Cmd.STOP: "S", Cmd.FORWARD: "F", Cmd.BACKWARD: "B", Cmd.LEFT: "L", Cmd.RIGHT: "R"}

    def __init__(self, port, baud=115200, ser=None, *, ack=False, timeout=0.1, _owns_ser=None):
        owns = (ser is None) if _owns_ser is None else bool(_owns_ser)
        if ser is None:
            import serial
            ser = serial.Serial(port, baud, timeout=timeout)
        self.ser = ser
        self.ack = bool(ack)
        self._owns_ser = owns
        self.halted = False
        self.last_error = None
        self.telemetry = {"bumper": False, "cliff": False, "estop": False, "halted": False}

        if self.ack:
            try:
                if not self.ping():
                    raise RuntimeError(
                        "No valid ACK from ESP32/Arduino. Check baud rate, wiring, and "
                        "that firmware_esp32.ino is flashed."
                    )
            except Exception:
                if self._owns_ser:
                    try:
                        self.ser.close()
                    except Exception:
                        pass
                raise

    @staticmethod
    def _parse_reply(raw):
        """Parse 'OK <cmd> B0 C0 E0' or 'HALT B1 C0 E0' -> (ok_flag, telemetry_dict) or None."""
        if not raw:
            return None
        text = raw.decode("ascii", errors="ignore").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        if not text:
            return None
        parts = text.split()
        head = parts[0].upper()
        if head not in ("OK", "HALT"):
            return None
        flags = {"bumper": False, "cliff": False, "estop": False, "halted": head == "HALT"}
        for tok in parts[1:]:
            up = tok.upper()
            if len(up) == 2 and up[1] in ("0", "1"):
                val = up[1] == "1"
                if up[0] == "B":
                    flags["bumper"] = val
                elif up[0] == "C":
                    flags["cliff"] = val
                elif up[0] == "E":
                    flags["estop"] = val
        return (head == "OK"), flags

    def _write_line(self, code):
        self.ser.write((code + "\n").encode("ascii"))

    def ping(self):
        """Probe controller with '?\\n' and verify a valid status reply."""
        try:
            if hasattr(self.ser, "reset_input_buffer"):
                self.ser.reset_input_buffer()
            self._write_line("?")
            raw = self.ser.readline()
        except OSError as exc:
            self.last_error = str(exc)
            self.halted = True
            return False
        parsed = self._parse_reply(raw)
        if parsed is None:
            return False
        ok, flags = parsed
        self.telemetry = flags
        self.halted = not ok or flags["halted"]
        return True

    def send(self, cmd: Cmd):
        cmd = Cmd(cmd)
        code = self.CODES[cmd]
        try:
            if self.ack and hasattr(self.ser, "reset_input_buffer"):
                self.ser.reset_input_buffer()
            self._write_line(code)
            if not self.ack:
                return
            raw = self.ser.readline()
        except OSError as exc:
            self.last_error = str(exc)
            self.halted = True
            return

        parsed = self._parse_reply(raw)
        if parsed is None:
            self.halted = True
            self.telemetry["halted"] = True
            if cmd != Cmd.STOP:
                try:
                    self._write_line("S")
                except OSError:
                    pass
            return

        ok, flags = parsed
        self.telemetry = flags
        hazard = (not ok) or flags["halted"] or flags["cliff"] or flags["estop"] or (
            flags["bumper"] and cmd == Cmd.FORWARD
        )
        self.halted = hazard
        if hazard and cmd != Cmd.STOP:
            try:
                self._write_line("S")
            except OSError:
                pass

    def close(self):
        try:
            self.stop()
        except OSError:
            pass
        finally:
            try:
                self.ser.close()
            except OSError:
                pass


# iRobot Open Interface
class RoombaOIRobot(Robot):
    START, SAFE, DRIVE_DIRECT, SENSORS, QUERY_LIST = 128, 131, 145, 142, 149
    PACKET_BUMPS_DROPS = 7
    CLIFF_PACKETS = (9, 10, 11, 12)
    MAX_WHEEL_MM_S = 500

    def __init__(
        self,
        port,
        baud=115200,
        speed_mm_s=config.SPEED_MM_S,
        ser=None,
        *,
        check_cliffs=False,
        _owns_ser=None,
    ):
        owns = (ser is None) if _owns_ser is None else bool(_owns_ser)
        if ser is None:
            import serial
            ser = serial.Serial(port, baud, timeout=0.1)
        self.ser = ser
        self._owns_ser = owns
        self.check_cliffs = bool(check_cliffs)
        self.v = max(0, min(self.MAX_WHEEL_MM_S, int(speed_mm_s)))
        self.last_error = None

        try:
            self.ser.write(bytes([self.START]))
            time.sleep(0.1)
            # Safe mode drops to Passive on cliff/wheel-drop; verify against your model's OI spec.
            self.ser.write(bytes([self.SAFE]))
            time.sleep(0.1)
            if self._read_flags() is None:      # no answer = wrong baud rate / wiring / robot asleep
                raise RuntimeError(
                    "No answer from the robot. Check baud rate (57600 or 115200), "
                    "wiring, ground, and that the robot is awake."
                )
        except Exception:
            if self._owns_ser:
                try:
                    self.ser.close()
                except Exception:
                    pass
            raise

    def _clamp(self, vel):
        return max(-self.MAX_WHEEL_MM_S, min(self.MAX_WHEEL_MM_S, int(vel)))

    def _drive(self, right, left):   # OI byte order: right wheel first, then left (mm/s)
        r_v, l_v = self._clamp(right), self._clamp(left)
        try:
            self.ser.write(struct.pack(">Bhh", self.DRIVE_DIRECT, r_v, l_v))
        except OSError as exc:
            self.last_error = str(exc)

    def _read_flags(self):
        """Packet 7 byte (bits 0-1 = bumpers, bits 2-3 = wheel drops) or None on silence/error."""
        try:
            self.ser.reset_input_buffer()
            self.ser.write(bytes([self.SENSORS, self.PACKET_BUMPS_DROPS]))
            b = self.ser.read(1)
            return b[0] if b else None
        except OSError as exc:
            self.last_error = str(exc)
            return None

    def _read_cliffs(self):
        """Query cliff packets 9-12 via OI QUERY_LIST. Returns True if any cliff active or silent."""
        try:
            self.ser.reset_input_buffer()
            self.ser.write(bytes([self.QUERY_LIST, len(self.CLIFF_PACKETS), *self.CLIFF_PACKETS]))
            b = self.ser.read(len(self.CLIFF_PACKETS))
            if len(b) < len(self.CLIFF_PACKETS):
                return True  # fail closed on timeout / partial reply
            return any(x != 0 for x in b)
        except OSError as exc:
            self.last_error = str(exc)
            return True

    def bumped(self):
        """True if a bumper is pressed, a wheel dropped, or the robot does not answer.
        Fail CLOSED: silence is treated as danger."""
        flags = self._read_flags()
        return flags is None or (flags & 0b1111) != 0

    def _hazard_for(self, cmd: Cmd):
        """Evaluate sensor hazards fail-closed for any non-STOP command."""
        flags = self._read_flags()
        if flags is None:
            return True                           # silent or disconnected -> stop
        if (flags & 0b1100) != 0:
            return True                           # wheel drop blocks all movement
        if cmd == Cmd.FORWARD and (flags & 0b0011) != 0:
            return True                           # front bumper blocks forward motion
        if self.check_cliffs and self._read_cliffs():
            return True                           # cliff detected or silent -> stop
        return False

    def send(self, cmd: Cmd):
        cmd, v = Cmd(cmd), self.v
        if cmd != Cmd.STOP and self._hazard_for(cmd):
            cmd = Cmd.STOP
        right, left = {
            Cmd.STOP: (0, 0),
            Cmd.FORWARD: (v, v),
            Cmd.BACKWARD: (-v, -v),
            Cmd.LEFT: (v // 2, -v // 2),
            Cmd.RIGHT: (-v // 2, v // 2),
        }[cmd]
        self._drive(right, left)

    def close(self):
        try:
            self.stop()
            self.ser.write(bytes([self.START]))   # back to Passive
        except OSError:
            pass
        finally:
            try:
                self.ser.close()
            except OSError:
                pass
