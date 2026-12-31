"""House map (built-in or custom JSON/YAML), bounds-safe A* planner, path smoothing,
and a go-to-room navigator.

Grid legend:  '#' wall, '.' doorway, letters = rooms (free floor).
Each cell is cell_m metres wide. x grows to the right, y grows DOWN.
"""
import heapq
import json
import math
from pathlib import Path

import numpy as np

CELL_M = 0.5
HOUSE = [
    "########################",
    "#LLLLLLLL#KKKKKKK#BBBBB#",
    "#LLLLLLLL#KKKKKKK#BBBBB#",
    "#LLLLLLLL#KKKKKKK#BBBBB#",
    "#LLLLLLLL.KKKKKKK.BBBBB#",
    "#LLLLLLLL#KKKKKKK#BBBBB#",
    "####.#######.######.####",
    "#HHHHHHHHHHHHHHHHHHHHHH#",
    "#HHHHHHHHHHHHHHHHHHHHHH#",
    "#HHHHHHHHHHHHHHHHHHHHHD#",
    "########################",
]
ROOM_LETTERS = {"living": "L", "kitchen": "K", "bedroom": "B", "hall": "H", "dock": "D"}


class HouseMap:
    """2-D occupancy grid with named rooms, circular collision checks, and A* planning."""

    def __init__(self, grid, room_letters, cell_m=CELL_M):
        if not grid or not isinstance(grid, (list, tuple)):
            raise ValueError("grid must be a non-empty list of strings")
        widths = {len(row) for row in grid}
        if len(widths) != 1 or 0 in widths:
            raise ValueError("grid must be rectangular with non-empty rows")
        if cell_m <= 0:
            raise ValueError(f"cell_m must be > 0, got {cell_m}")
        if not room_letters:
            raise ValueError("room_letters must be non-empty")

        self.grid = [str(row) for row in grid]
        self.room_letters = dict(room_letters)
        self.cell_m = float(cell_m)
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.free = np.array([[ch != "#" for ch in row] for row in self.grid], dtype=bool)

        for name, letter in self.room_letters.items():
            if not any(ch == letter for row in self.grid for ch in row):
                raise ValueError(f"Room {name!r} (letter {letter!r}) not found in grid")

    @classmethod
    def default(cls):
        return cls(HOUSE, ROOM_LETTERS, CELL_M)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Map config must be a mapping with keys 'grid', 'rooms', and optional 'cell_m'")
        if "grid" not in data or "rooms" not in data:
            raise ValueError("Map config must contain 'grid' and 'rooms'")
        return cls(
            grid=data["grid"],
            room_letters=data["rooms"],
            cell_m=float(data.get("cell_m", CELL_M)),
        )

    @classmethod
    def from_file(cls, path):
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        suffix = p.suffix.lower()
        if suffix == ".json":
            data = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            import yaml
            data = yaml.safe_load(text)
        else:
            raise ValueError(f"Unsupported map format {suffix!r}; use .json, .yaml, or .yml")
        return cls.from_dict(data)

    @property
    def width_m(self):
        return self.cols * self.cell_m

    @property
    def height_m(self):
        return self.rows * self.cell_m

    def in_bounds(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_free_cell(self, r, c):
        return self.in_bounds(r, c) and bool(self.free[r, c])

    def cell_of(self, x, y):
        return int(math.floor(y / self.cell_m)), int(math.floor(x / self.cell_m))

    def center_of(self, cell):
        return (cell[1] + 0.5) * self.cell_m, (cell[0] + 0.5) * self.cell_m

    def is_free_point(self, x, y, radius=0.0):
        """True iff a circular robot at (x, y) with given radius stays inside map and clear of walls."""
        r_m = float(radius)
        if r_m < 0.0:
            raise ValueError(f"radius must be >= 0, got {r_m}")
        if x - r_m < 0.0 or y - r_m < 0.0 or x + r_m > self.width_m or y + r_m > self.height_m:
            return False
        if r_m == 0.0:
            return self.is_free_cell(*self.cell_of(x, y))

        s = self.cell_m
        c0 = max(0, int(math.floor((x - r_m) / s)))
        c1 = min(self.cols - 1, int(math.floor((x + r_m) / s)))
        r0 = max(0, int(math.floor((y - r_m) / s)))
        r1 = min(self.rows - 1, int(math.floor((y + r_m) / s)))
        r_sq = r_m * r_m - 1e-12
        for rr in range(r0, r1 + 1):
            y0, y1 = rr * s, (rr + 1) * s
            cy = min(max(y, y0), y1)
            dy = y - cy
            for cc in range(c0, c1 + 1):
                if not self.free[rr, cc]:
                    x0, x1 = cc * s, (cc + 1) * s
                    cx = min(max(x, x0), x1)
                    dx = x - cx
                    if dx * dx + dy * dy < r_sq:
                        return False
        return True

    def is_segment_clear(self, p0, p1, radius=0.0, step_m=0.05):
        """True iff every point along segment p0 -> p1 clears walls by `radius`."""
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_steps = max(1, int(math.ceil(dist / step_m)))
        for i in range(n_steps + 1):
            t = i / n_steps
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            if not self.is_free_point(x, y, radius=radius):
                return False
        return True

    def room_cell(self, room):
        """Free cell of the room that is closest to the room's centroid."""
        if room not in self.room_letters:
            raise KeyError(f"Unknown room {room!r}; known: {list(self.room_letters)}")
        letter = self.room_letters[room]
        cells = [(r, c) for r, row in enumerate(self.grid) for c, ch in enumerate(row) if ch == letter]
        mr = sum(r for r, _ in cells) / len(cells)
        mc = sum(c for _, c in cells) / len(cells)
        return min(cells, key=lambda p: (p[0] - mr) ** 2 + (p[1] - mc) ** 2)

    def astar(self, start, goal):
        """4-connected Manhattan A* with strict bounds and free-cell validation."""
        if not (self.is_free_cell(*start) and self.is_free_cell(*goal)):
            return None
        h = lambda a: abs(a[0] - goal[0]) + abs(a[1] - goal[1])
        heap = [(h(start), 0, start, None)]
        came, best = {}, {start: 0}
        while heap:
            _, g, cur, parent = heapq.heappop(heap)
            if cur in came:
                continue
            came[cur] = parent
            if cur == goal:
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (cur[0] + dr, cur[1] + dc)
                if self.is_free_cell(*n) and g + 1 < best.get(n, 1e9):
                    best[n] = g + 1
                    heapq.heappush(heap, (g + 1 + h(n), g + 1, n, cur))
        if goal not in came:
            return None
        path, cur = [], goal
        while cur is not None:
            path.append(cur)
            cur = came[cur]
        return path[::-1]

    def smooth_path(self, points, radius=0.0):
        """Greedy line-of-sight smoothing preserving circular wall clearance."""
        if len(points) <= 2:
            return list(points)
        margin = radius + 0.02 if radius > 0.0 else 0.0
        smoothed = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self.is_segment_clear(points[i], points[j], radius=margin):
                j -= 1
            smoothed.append(points[j])
            i = j
        return smoothed


DEFAULT_MAP = HouseMap.default()
FREE = DEFAULT_MAP.free


def cell_of(x, y):
    return DEFAULT_MAP.cell_of(x, y)


def center_of(cell):
    return DEFAULT_MAP.center_of(cell)


def room_cell(room):
    return DEFAULT_MAP.room_cell(room)


def astar(start, goal, free=None):
    """Module-level A* compatible with legacy callers (optionally passing a custom free bool grid)."""
    if free is None or free is FREE:
        return DEFAULT_MAP.astar(start, goal)
    rows, cols = free.shape
    in_b = lambda p: 0 <= p[0] < rows and 0 <= p[1] < cols and bool(free[p[0], p[1]])
    if not (in_b(start) and in_b(goal)):
        return None
    h = lambda a: abs(a[0] - goal[0]) + abs(a[1] - goal[1])
    heap = [(h(start), 0, start, None)]
    came, best = {}, {start: 0}
    while heap:
        _, g, cur, parent = heapq.heappop(heap)
        if cur in came:
            continue
        came[cur] = parent
        if cur == goal:
            break
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (cur[0] + dr, cur[1] + dc)
            if in_b(n) and g + 1 < best.get(n, 1e9):
                best[n] = g + 1
                heapq.heappush(heap, (g + 1 + h(n), g + 1, n, cur))
    if goal not in came:
        return None
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = came[cur]
    return path[::-1]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Navigator:
    """Shared autonomy: the user picks the GOAL, this class produces commands.

    Needs the robot pose (x, y, theta). A simulator provides it for free;
    a real robot needs a localisation source (LiDAR SLAM, ROS2 Nav2, ...).
    """

    def __init__(self, turn_tol_deg=18, reach_m=0.14, house_map=None, robot_radius_m=0.0, smooth=True):
        self.house_map = house_map if house_map is not None else DEFAULT_MAP
        self.robot_radius_m = float(robot_radius_m)
        self.smooth = bool(smooth)
        self.waypoints = []
        self.planned_path = []
        self.turn_tol = math.radians(turn_tol_deg)
        self.reach = float(reach_m)

    def clear(self):
        self.waypoints = []
        self.planned_path = []

    def plan(self, xy, room):
        start_cell = self.house_map.cell_of(*xy)
        goal_cell = self.house_map.room_cell(room)
        path = self.house_map.astar(start_cell, goal_cell)
        if not path:
            self.clear()
            return False
        pts = [self.house_map.center_of(c) for c in path]
        if self.smooth:
            pts = self.house_map.smooth_path(pts, radius=self.robot_radius_m)
        self.planned_path = list(pts)
        self.waypoints = list(pts)
        return True

    def command(self, pose):
        """Return a Cmd name ('FORWARD'/'LEFT'/'RIGHT') or None when arrived."""
        x, y, th = pose
        while self.waypoints and math.hypot(self.waypoints[0][0] - x, self.waypoints[0][1] - y) < self.reach:
            self.waypoints.pop(0)
        if not self.waypoints:
            return None
        wx, wy = self.waypoints[0]
        err = wrap(math.atan2(wy - y, wx - x) - th)
        if abs(err) > self.turn_tol:
            return "RIGHT" if err > 0 else "LEFT"   # y points down => +angle = clockwise
        return "FORWARD"
