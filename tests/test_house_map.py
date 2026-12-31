"""Tests for HouseMap, custom JSON/YAML loading, collision clearance, A*, and Navigator."""
import json

import pytest
import yaml

import house_map as hm
from robot import Cmd, SimRobot


def test_house_map_bounds_and_circular_wall_clearance():
    m = hm.HouseMap.default()
    # Negative indices must not wrap around to the opposite side of the map
    assert not m.is_free_cell(-1, -1)
    assert not m.is_free_cell(0, -1)
    assert not m.is_free_cell(99, 99)
    assert not m.is_free_point(-0.2, 1.0, radius=0.0)
    assert not m.is_free_point(1.0, -0.2, radius=0.0)

    # Center of kitchen is free even with 17 cm vacuum radius
    kx, ky = m.center_of(m.room_cell("kitchen"))
    assert m.is_free_point(kx, ky, radius=0.17)

    # Just inside top wall (row 1 starts at y=0.5 m): y=0.55 is 5 cm from wall
    assert m.is_free_point(kx, 0.55, radius=0.0)
    assert not m.is_free_point(kx, 0.55, radius=0.17)


def test_astar_rejects_wall_and_out_of_bounds():
    m = hm.HouseMap.default()
    goal = m.room_cell("kitchen")
    assert m.astar((0, 0), goal) is None
    assert m.astar((-1, 2), goal) is None
    assert m.astar(goal, (0, 0)) is None
    assert m.astar(goal, (99, 99)) is None


def test_house_map_loads_json_and_yaml(tmp_path):
    custom = {
        "cell_m": 0.5,
        "rooms": {"office": "O", "dock": "D"},
        "grid": [
            "########",
            "#OOO.DD#",
            "#OOO#DD#",
            "########",
        ],
    }
    json_path = tmp_path / "home.json"
    yaml_path = tmp_path / "home.yaml"
    json_path.write_text(json.dumps(custom), encoding="utf-8")
    yaml_path.write_text(yaml.safe_dump(custom), encoding="utf-8")

    for path in (json_path, yaml_path):
        m = hm.HouseMap.from_file(path)
        assert set(m.room_letters) == {"office", "dock"}
        p = m.astar(m.room_cell("dock"), m.room_cell("office"))
        assert p is not None and p[0] == m.room_cell("dock") and p[-1] == m.room_cell("office")

    # Malformed non-rectangular grid must fail cleanly
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"cell_m": 0.5, "rooms": {"a": "A"}, "grid": ["###", "#A"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="rectangular"):
        hm.HouseMap.from_file(bad)


def test_navigator_drives_finite_radius_robot_to_every_room():
    m = hm.HouseMap.default()
    for target in m.room_letters:
        r = SimRobot(start_room="dock", house_map=m, radius_m=0.17)
        nav = hm.Navigator(house_map=m, robot_radius_m=0.17, smooth=True)
        assert nav.plan(r.pose[:2], target), f"no plan to {target}"
        for _ in range(700):
            cmd = nav.command(r.pose)
            if cmd is None:
                break
            r.send(Cmd(cmd))
            r.advance(0.25)
        else:
            pytest.fail(f"robot with radius=0.17m did not reach {target} (stuck at {r.pose})")

        cell = m.cell_of(*r.pose[:2])
        assert m.grid[cell[0]][cell[1]] == m.room_letters[target]
