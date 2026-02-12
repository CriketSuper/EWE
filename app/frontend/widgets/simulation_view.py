import contextlib
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget


class SimulationView(QWidget):
    def __init__(self, orchestrator: object | None = None, allow_edit: bool = False, parent: QWidget = None) -> None:
        super().__init__(parent)
        self.orchestrator = orchestrator
        self.allow_edit = allow_edit
        self.last_payload: Optional[dict] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.layout_widget = pg.GraphicsLayoutWidget()
        layout.addWidget(self.layout_widget)

        self.view_box = self.layout_widget.addViewBox()
        self.view_box.setAspectLocked(True)

        self.img_item = pg.ImageItem()
        self.view_box.addItem(self.img_item)

        self.links_item = pg.PlotDataItem()
        self.links_item.setZValue(10)
        self.view_box.addItem(self.links_item)

        self.probes_item = pg.ScatterPlotItem(size=6, brush=pg.mkBrush(255, 0, 255, 180), pen=None)
        self.probes_item.setZValue(11)
        self.view_box.addItem(self.probes_item)

        self.web_overlay_item = pg.PlotDataItem()
        self.web_overlay_item.setZValue(9)
        self.view_box.addItem(self.web_overlay_item)

    def set_payload(self, payload: Optional[dict]) -> None:
        self.last_payload = payload

    def render_frame(self) -> None:
        if self.last_payload is None:
            return

        payload = self.last_payload
        state = payload.get("state")
        if state is None:
            return

        view_mode = payload.get("view_mode", "state")

        if view_mode == "stability":
            stability_map = payload.get("stability_map")
            threshold = 3
            if self.orchestrator is not None and getattr(self.orchestrator, "config", None) is not None:
                threshold = getattr(self.orchestrator.config.analysis.stability, "threshold", 3)

            if stability_map is not None:
                alive_mask = state == 1
                color_map = np.zeros((state.shape[0], state.shape[1], 3), dtype=np.float32)

                static_alive = alive_mask & (stability_map <= threshold)
                active_alive = alive_mask & (stability_map > threshold)
                color_map[static_alive] = [0.0, 0.0, 1.0]

                if np.any(active_alive):
                    active_vals = stability_map[active_alive].astype(np.float32)
                    max_v = float(np.max(active_vals)) if active_vals.size else 1.0
                    if max_v <= 0:
                        max_v = 1.0
                    t = np.clip(active_vals / max_v, 0.0, 1.0)
                    r = np.clip(3.0 * t, 0.0, 1.0)
                    g = np.clip(3.0 * t - 1.0, 0.0, 1.0)
                    b = np.clip(3.0 * t - 2.0, 0.0, 1.0)
                    color_map[active_alive] = np.stack([r, g, b], axis=1)

                self.img_item.setImage(color_map, autoLevels=False, levels=(0, 1))
            else:
                self.img_item.setImage(state, autoLevels=False, levels=(0, 1))
        else:
            self.img_item.setImage(state, autoLevels=False, levels=(0, 1))

        self._clear_overlays()
        grid_size = state.shape[0]

        links_data = None
        pen = None

        if view_mode == "mi":
            links_data = payload.get("mi_links")
            pen = pg.mkPen((0, 255, 255, 180), width=1)
        elif view_mode == "structural":
            links_data = payload.get("structural_links")
            pen = pg.mkPen((0, 255, 0, 180), width=1)
        elif view_mode in ("web", "web_topology"):
            links_data = payload.get("non_local_web_links")
            pen = pg.mkPen((255, 165, 0, 120), width=0.6)

        if links_data:
            self._set_links_overlay(self.links_item, self.probes_item, links_data, grid_size, pen)

        if payload.get("show_web_overlay") and payload.get("non_local_web_links"):
            self._set_lines_only_overlay(
                self.web_overlay_item,
                payload["non_local_web_links"],
                grid_size,
                pg.mkPen((255, 165, 0, 90), width=0.5),
            )

    def _clear_overlays(self) -> None:
        with contextlib.suppress(Exception):
            self.links_item.setData([], [])
            self.web_overlay_item.setData([], [])
        with contextlib.suppress(Exception):
            self.probes_item.setData([])

    def _set_links_overlay(
        self,
        lines_item: pg.PlotDataItem,
        probes_item: pg.ScatterPlotItem,
        links_data: dict,
        grid_size: int,
        pen: object,
    ) -> None:
        xs: list[float] = []
        ys: list[float] = []
        points = []

        for probe_idx, targets in links_data.items():
            try:
                py, px = divmod(int(probe_idx), int(grid_size))
            except Exception:
                continue
            plot_py = grid_size - 1 - py
            points.append({"pos": (px, plot_py)})

            for target_info in targets or []:
                try:
                    tidx = int(target_info.get("target_idx"))
                except Exception:
                    continue
                ty, tx = divmod(tidx, grid_size)
                plot_ty = grid_size - 1 - ty
                xs.extend([px, tx, np.nan])
                ys.extend([plot_py, plot_ty, np.nan])

        lines_item.setPen(pen)
        lines_item.setData(xs, ys)
        probes_item.setData(points)

    def _set_lines_only_overlay(
        self,
        lines_item: pg.PlotDataItem,
        links_data: dict,
        grid_size: int,
        pen: object,
    ) -> None:
        xs: list[float] = []
        ys: list[float] = []

        for probe_idx, targets in links_data.items():
            try:
                py, px = divmod(int(probe_idx), int(grid_size))
            except Exception:
                continue
            plot_py = grid_size - 1 - py

            for target_info in targets or []:
                try:
                    tidx = int(target_info.get("target_idx"))
                except Exception:
                    continue
                ty, tx = divmod(tidx, grid_size)
                plot_ty = grid_size - 1 - ty
                xs.extend([px, tx, np.nan])
                ys.extend([plot_py, plot_ty, np.nan])

        lines_item.setPen(pen)
        lines_item.setData(xs, ys)
