"""Optional live matplotlib telemetry monitor for the simulated house and BCI state.

Imports matplotlib.pyplot lazily only when `enabled=True` so headless servers
and `--no-gui` runs never fail trying to initialise a display backend.
"""
import numpy as np

import config
import house_map as hm

# 2 core colors (navy, teal) + 1 safety accent (crimson) + neutrals
PALETTE = {
    "navy": "#1e3a5f",
    "navy_tint": "#e2e8f0",
    "teal": "#0f766e",
    "teal_dark": "#115e59",
    "teal_tint": "#ccfbf1",
    "crimson": "#b91c1c",
    "crimson_edge": "#7f1d1d",
    "crimson_dark": "#991b1b",
    "crimson_tint": "#fee2e2",
    "floor": "#f8fafc",
    "wall": "#475569",
    "ink": "#0f172a",
    "muted": "#475569",
    "border": "#cbd5e1",
    "surface": "#ffffff",
}


class SimView:
    def __init__(self, robot, estop=None, enabled=True, *, loop=None, house_map=None):
        self.robot = robot
        self.estop = estop
        self.loop = loop
        self.house_map = house_map if house_map is not None else getattr(robot, "house_map", hm.DEFAULT_MAP)
        self.enabled = bool(enabled)
        self.closed = False
        self._plt = None
        if not self.enabled:
            return

        import matplotlib
        import matplotlib.colors as mcolors
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt

        self._plt = plt
        self.fig = plt.figure(figsize=(11.5, 5.0), constrained_layout=True, facecolor=PALETTE["surface"])
        gs = self.fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0])
        self.ax = self.fig.add_subplot(gs[0, 0])
        self.hud = self.fig.add_subplot(gs[0, 1])

        grid = np.where(self.house_map.free, 1.0, 0.0)
        cmap = mcolors.ListedColormap([PALETTE["wall"], PALETTE["floor"]])
        self.ax.imshow(
            grid,
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            extent=(0, self.house_map.width_m, self.house_map.height_m, 0),
        )
        self.room_labels = {}
        for name, letter in self.house_map.room_letters.items():
            cells = [
                (r, c)
                for r, row in enumerate(self.house_map.grid)
                for c, ch in enumerate(row)
                if ch == letter
            ]
            cx, cy = self.house_map.center_of(self.house_map.room_cell(name))
            min_r = min(r for r, _ in cells)
            max_r = max(r for r, _ in cells)
            # Place label near top of multi-row rooms so arriving at centroid never covers text
            label_y = (min_r + 0.65) * self.house_map.cell_m if max_r > min_r else cy
            txt = self.ax.text(
                cx,
                label_y,
                name,
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["navy"],
                zorder=4,
                bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["surface"], ec="none", alpha=0.88),
            )
            self.room_labels[name] = txt

        (self.plan_line,) = self.ax.plot(
            [], [], "--", color=PALETTE["navy"], lw=1.6, alpha=0.75, label="A* plan"
        )
        (self.trail,) = self.ax.plot(
            [], [], "-", color=PALETTE["teal"], lw=2.0, alpha=0.95, label="trail"
        )
        rad = max(0.08, float(getattr(robot, "radius_m", config.ROBOT_RADIUS_M)))
        self.body = patches.Circle(
            (robot.x, robot.y),
            radius=rad,
            fc=PALETTE["crimson"],
            ec=PALETTE["crimson_edge"],
            lw=1.5,
            zorder=5,
        )
        self.ax.add_patch(self.body)
        (self.nose,) = self.ax.plot([], [], "-", color=PALETTE["surface"], lw=2.2, zorder=6)
        self.ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92, edgecolor=PALETTE["border"])
        self.title_txt = self.ax.set_title("EEG Robot Vacuum Simulator", fontsize=10, loc="left", pad=8, color=PALETTE["ink"])
        self.ax.set_xlim(0, self.house_map.width_m)
        self.ax.set_ylim(self.house_map.height_m, 0)
        self.ax.set_aspect("equal")
        self.ax.set_xticks([])
        self.ax.set_yticks([])

        self._init_hud()

        self.fig.canvas.mpl_connect("close_event", self._on_close)
        if estop is not None:
            self.fig.canvas.mpl_connect("key_press_event", self._key)
        if matplotlib.get_backend().lower() != "agg":
            plt.ion()
            plt.show(block=False)

    def _init_hud(self):
        self.hud.set_xlim(0.0, 1.05)
        self.hud.set_ylim(-0.6, 4.4)
        self.hud.set_title("BCI Telemetry & Safety Gate", fontsize=10, loc="left", pad=8, color=PALETTE["ink"])
        self.hud.axvline(config.P_MIN, color=PALETTE["muted"], ls=":", lw=1.2)
        self.hud.text(
            config.P_MIN + 0.02,
            0.97,
            f"P_MIN={config.P_MIN:.2f}",
            transform=self.hud.get_xaxis_transform(),
            fontsize=7.5,
            color=PALETTE["muted"],
            va="top",
        )
        self.hud.set_xlabel("Class probability", fontsize=8.5, color=PALETTE["ink"])
        self.hud.set_yticks([])
        self.hud.spines["top"].set_visible(False)
        self.hud.spines["right"].set_visible(False)
        self.hud.spines["left"].set_color(PALETTE["border"])
        self.hud.spines["bottom"].set_color(PALETTE["border"])

        self._bar_classes = []
        self._bars = []
        self._bar_texts = []
        self.empty_txt = self.hud.text(
            0.5,
            0.58,
            "Waiting for EEG window...\nKeep relaxed while buffer fills.",
            transform=self.hud.transAxes,
            fontsize=8.5,
            color=PALETTE["muted"],
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.45", fc=PALETTE["floor"], ec=PALETTE["border"], alpha=0.95),
        )
        # Monospace aligns key-value telemetry columns cleanly during 4 Hz updates
        self.hud_status = self.hud.text(
            0.02,
            0.03,
            "",
            transform=self.hud.transAxes,
            fontsize=8.2,
            family="monospace",
            color=PALETTE["ink"],
            va="bottom",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["floor"], ec=PALETTE["border"], alpha=0.95),
        )

    def _rebuild_bars(self, classes):
        for b in self._bars:
            b.remove()
        for t in self._bar_texts:
            t.remove()
        self._bar_classes = list(classes)
        n = max(1, len(self._bar_classes))
        ys = np.linspace(n + 0.6, 1.6, n)
        self.hud.set_ylim(-0.4, n + 1.5)
        self.hud.set_yticks(ys)
        self.hud.set_yticklabels(self._bar_classes, fontsize=8.5, color=PALETTE["ink"])
        self._bars = list(self.hud.barh(ys, [0.0] * n, height=0.52, color=PALETTE["navy"], alpha=0.85))
        self._bar_texts = [
            self.hud.text(0.02, y, "0.00", va="center", ha="left", fontsize=8, color=PALETTE["ink"])
            for y in ys
        ]

    def _set_bars_visible(self, visible):
        for b in self._bars:
            b.set_visible(visible)
        for t in self._bar_texts:
            t.set_visible(visible)
        if not visible:
            self.hud.set_yticks([])

    def _on_close(self, _ev):
        self.closed = True
        self.enabled = False

    def _key(self, ev):
        if ev.key == " ":
            self.estop.trigger()
        elif ev.key == "r":
            self.estop.reset()

    def _empty_state_message(self):
        if self.estop and self.estop.is_set():
            return "E-STOP latched\nRobot halted. Press 'r' to reset.", True
        reason = getattr(self.loop, "last_reason", "") if self.loop is not None else ""
        if reason == "stale":
            return "EEG stream stale or disconnected\nWaiting for fresh samples (robot halted).", True
        if reason == "artifact":
            return "Signal artifact rejected\nRelax jaw and eyes to resume.", True
        return "Waiting for EEG window...\nKeep relaxed while buffer fills.", False

    def _render_frame(self, text="", proba=None):
        x, y, th = self.robot.pose
        t = np.asarray(self.robot.trail, dtype=float)
        if t.size:
            self.trail.set_data(t[:, 0], t[:, 1])
        self.body.center = (x, y)
        rad = self.body.radius
        self.nose.set_data([x, x + rad * 1.35 * np.cos(th)], [y, y + rad * 1.35 * np.sin(th)])

        goal = getattr(self.loop, "goal", None) if self.loop is not None else None
        nav = getattr(self.loop, "nav", None) if self.loop is not None else None
        if nav is not None and nav.planned_path:
            pp = np.asarray(nav.planned_path, dtype=float)
            self.plan_line.set_data(pp[:, 0], pp[:, 1])
        else:
            self.plan_line.set_data([], [])

        selected_room = (
            self.loop.menu.selected
            if (self.loop is not None and getattr(self.loop, "mode", None) == "goto" and self.loop.state == "MENU")
            else None
        )
        for name, lbl in self.room_labels.items():
            patch = lbl.get_bbox_patch()
            if name == goal:
                lbl.set_color(PALETTE["teal_dark"])
                patch.set_facecolor(PALETTE["teal_tint"])
                patch.set_edgecolor(PALETTE["teal"])
                patch.set_linewidth(1.0)
            elif name == selected_room:
                lbl.set_color(PALETTE["navy"])
                patch.set_facecolor(PALETTE["navy_tint"])
                patch.set_edgecolor(PALETTE["navy"])
                patch.set_linewidth(1.1)
            else:
                lbl.set_color(PALETTE["navy"])
                patch.set_facecolor(PALETTE["surface"])
                patch.set_edgecolor("none")
                patch.set_linewidth(0.0)

        estop_active = bool(self.estop and self.estop.is_set())
        estop_flag = "  [E-STOP]" if estop_active else ""
        self.title_txt.set_text(f"{text}{estop_flag}   (SPACE = e-stop, r = reset)")

        p_dict = proba if proba is not None else (getattr(self.loop, "last_proba", None) or {})
        reason = getattr(self.loop, "last_reason", "") if self.loop is not None else ""
        halt_view = estop_active or reason in ("stale", "artifact") or not p_dict
        if halt_view:
            self._set_bars_visible(False)
            msg, is_alert = self._empty_state_message()
            self.empty_txt.set_text(msg)
            self.empty_txt.set_visible(True)
            self.empty_txt.set_color(PALETTE["crimson_dark"] if is_alert else PALETTE["muted"])
            ep = self.empty_txt.get_bbox_patch()
            ep.set_facecolor(PALETTE["crimson_tint"] if is_alert else PALETTE["floor"])
            ep.set_edgecolor(PALETTE["crimson"] if is_alert else PALETTE["border"])
        else:
            self.empty_txt.set_visible(False)
            keys = sorted(p_dict.keys())
            if keys != self._bar_classes:
                self._rebuild_bars(keys)
            else:
                self._set_bars_visible(True)
            top_cls = max(p_dict, key=p_dict.get)
            for cls, bar, txt in zip(self._bar_classes, self._bars, self._bar_texts):
                val = float(p_dict.get(cls, 0.0))
                bar.set_width(max(0.0, min(1.0, val)))
                bar.set_color(PALETTE["teal"] if (cls == top_cls and val >= config.P_MIN) else PALETTE["navy"])
                txt.set_x(min(0.92, val + 0.02))
                txt.set_text(f"{val:.2f}")

        lines = []
        alert_status = estop_active or reason in ("stale", "artifact")
        if self.loop is not None:
            info = self.loop.gate.last_info
            lines.append(f"CMD:    {self.loop.last_cmd.value} ({self.loop.last_reason})")
            shown_move = min(info.moving_s, info.max_move_s)
            lines.append(f"VOTES:  {info.agree_count}/{info.n_confirm}   MOVE: {shown_move:.1f}/{info.max_move_s:.1f}s")
            if info.locked:
                alert_status = True
                lines.append("GATE:   LOCKED (relax to re-arm)")
            if self.loop.mode == "goto":
                if self.loop.state == "MENU":
                    lines.append(f"MENU:   {self.loop.menu.selected} (hold {self.loop.menu.hold}/{self.loop.menu.confirm_votes})")
                else:
                    lines.append(f"NAV:    -> {self.loop.goal}")
        elif text:
            lines.append(text)
        if estop_active:
            lines.append("STATUS: E-STOP LATCHED")
        self.hud_status.set_text("\n".join(lines))
        sp = self.hud_status.get_bbox_patch()
        self.hud_status.set_color(PALETTE["crimson_dark"] if alert_status else PALETTE["ink"])
        sp.set_facecolor(PALETTE["crimson_tint"] if alert_status else PALETTE["floor"])
        sp.set_edgecolor(PALETTE["crimson"] if alert_status else PALETTE["border"])

    def update(self, text="", proba=None):
        if not self.enabled or self.closed:
            return
        self._render_frame(text=text, proba=proba)
        self.fig.canvas.draw_idle()
        self._plt.pause(0.001)

    def save_snapshot(self, path, text="", proba=None, dpi=140):
        """Render the current state and save it to an image file."""
        if not self.enabled:
            raise RuntimeError("SimView must be initialized with enabled=True to save a snapshot")
        self._render_frame(text=text, proba=proba)
        self.fig.savefig(path, dpi=dpi)

    def close(self):
        if self._plt is not None and not self.closed:
            self._plt.close(self.fig)
            self.closed = True
            self.enabled = False
