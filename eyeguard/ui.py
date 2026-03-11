"""
EyeGuard UI — Modern PyQt6 control panel with live monitoring dashboard.

Layout:  sidebar (camera preview + nav)  |  content (monitor / settings pages)
"""

import collections
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

logger = logging.getLogger("eyeguard.ui")

_HAS_QT = False
try:
    from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, QSize
    from PyQt6.QtGui import (
        QAction,
        QBrush,
        QColor,
        QFont,
        QIcon,
        QImage,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
    )
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QFrame,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMenu,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QStackedWidget,
        QSystemTrayIcon,
        QVBoxLayout,
        QWidget,
    )

    _HAS_QT = True
except ImportError:
    logger.warning("PyQt6 not installed — running in headless mode")

from .config import LiveConfig, save_config
from .utils import get_resource_path


# ── Helpers ──────────────────────────────────────────────────────────


def _create_icon_pixmap(
    color: str = "#4CAF50", letter: str = "E", size: int = 64
) -> "QPixmap":
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor("transparent"))
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(QColor("transparent"))
    m = size // 16
    p.drawEllipse(m, m, size - 2 * m, size - 2 * m)
    p.setPen(QColor("white"))
    p.setFont(QFont("Sans", size * 7 // 16, QFont.Weight.Bold))
    p.drawText(pixmap.rect(), 0x0084, letter)  # AlignCenter
    p.end()
    return pixmap


def _detect_cameras(max_index: int = 8) -> list[tuple[int, str]]:
    cameras: list[tuple[int, str]] = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cameras.append((i, f"Camera {i}  ({w}\u00d7{h})"))
            cap.release()
    return cameras


def _frame_to_qimage(frame: np.ndarray, target_width: int = 320) -> "QImage":
    h, w = frame.shape[:2]
    scale = target_width / w
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return QImage(
        rgb.data, nw, nh, nw * 3, QImage.Format.Format_RGB888
    ).copy()


# ── Catppuccin Mocha palette ────────────────────────────────────────


class _C:
    BASE = "#1e1e2e"
    MANTLE = "#181825"
    CRUST = "#11111b"
    SURFACE0 = "#313244"
    SURFACE1 = "#45475a"
    SURFACE2 = "#585b70"
    OVERLAY0 = "#6c7086"
    TEXT = "#cdd6f4"
    SUBTEXT0 = "#a6adc8"
    SUBTEXT1 = "#bac2de"
    BLUE = "#89b4fa"
    GREEN = "#a6e3a1"
    RED = "#f38ba8"
    YELLOW = "#f9e2af"
    PEACH = "#fab387"
    TEAL = "#94e2d5"
    LAVENDER = "#b4befe"


# ── Stylesheet ──────────────────────────────────────────────────────

_STYLESHEET = """
/* ---- base ---- */
QMainWindow { background: #1e1e2e; }
QWidget {
    color: #cdd6f4;
    font-family: 'Segoe UI', 'Ubuntu', 'Noto Sans', sans-serif;
    font-size: 13px;
}

/* ---- sidebar ---- */
#sidebar {
    background: #181825;
    border-right: 1px solid #313244;
}

/* ---- nav buttons ---- */
#navBtn {
    text-align: left;
    padding: 10px 16px;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 0;
    background: transparent;
    color: #a6adc8;
    font-weight: 500;
}
#navBtn:hover { background: #313244; color: #cdd6f4; }
#navBtn[selected="true"] {
    background: #313244;
    color: #89b4fa;
    border-left: 3px solid #89b4fa;
    font-weight: bold;
}

/* ---- status header ---- */
#statusHeader {
    background: #181825;
    border: 1px solid #313244;
    border-radius: 10px;
}

/* ---- metric cards ---- */
#metricCard {
    background: #181825;
    border: 1px solid #313244;
    border-radius: 10px;
}
#metricName {
    font-size: 11px;
    color: #a6adc8;
    font-weight: bold;
    letter-spacing: 1px;
}
#metricValue {
    font-size: 26px;
    font-weight: bold;
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
}
#metricBar {
    background: #313244;
    border: none;
    border-radius: 2px;
    max-height: 4px;
    min-height: 4px;
}
#metricBar::chunk { border-radius: 2px; }

/* ---- settings cards ---- */
QGroupBox {
    background: #181825;
    border: 1px solid #313244;
    border-radius: 10px;
    margin-top: 18px;
    padding: 16px 14px 12px 14px;
    font-weight: bold;
    font-size: 13px;
    color: #bac2de;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 8px;
}

/* ---- form inputs ---- */
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {
    background: #313244;
    border: 1px solid #45475a;
    border-radius: 6px;
    padding: 5px 10px;
    color: #cdd6f4;
    min-height: 20px;
}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {
    border: 1px solid #89b4fa;
}
QComboBox::drop-down { border: none; width: 28px; }
QComboBox QAbstractItemView {
    background: #313244;
    color: #cdd6f4;
    selection-background-color: #45475a;
    border: 1px solid #45475a;
}

/* ---- buttons ---- */
QPushButton {
    background: #45475a;
    border: 1px solid #585b70;
    border-radius: 6px;
    padding: 7px 18px;
    color: #cdd6f4;
    font-weight: 500;
}
QPushButton:hover { background: #585b70; }
QPushButton:pressed { background: #6c7086; }
#accentBtn {
    background: #89b4fa;
    color: #181825;
    border: none;
    font-weight: bold;
}
#accentBtn:hover { background: #b4befe; }
#testBtn {
    background: #fab387;
    color: #181825;
    border: none;
    font-weight: bold;
}
#testBtn:hover { background: #f9e2af; }

/* ---- slider ---- */
QSlider::groove:horizontal {
    height: 6px;
    background: #313244;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    width: 18px; height: 18px; margin: -6px 0;
    background: #89b4fa; border-radius: 9px;
}
QSlider::sub-page:horizontal {
    background: #89b4fa; border-radius: 3px;
}

/* ---- pause / quit ---- */
#pauseBtn {
    background: #f38ba8; color: #181825;
    font-weight: bold; border: none;
    padding: 8px 20px; border-radius: 6px;
}
#pauseBtn:hover { background: #eba0ac; }
#pauseBtn[paused="true"] { background: #a6e3a1; }
#pauseBtn[paused="true"]:hover { background: #94e2d5; }
#quitBtn {
    background: transparent;
    border: 1px solid #45475a;
    color: #a6adc8;
    padding: 8px 20px;
}
#quitBtn:hover {
    background: #f38ba8; color: #181825; border-color: #f38ba8;
}

/* ---- checkbox ---- */
QCheckBox { spacing: 8px; }
QCheckBox::indicator {
    width: 18px; height: 18px; border-radius: 4px;
    border: 2px solid #45475a; background: #313244;
}
QCheckBox::indicator:checked {
    background: #89b4fa; border-color: #89b4fa;
}

/* ---- scroll ---- */
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical {
    background: #1e1e2e; width: 8px; border-radius: 4px;
}
QScrollBar::handle:vertical {
    background: #45475a; border-radius: 4px; min-height: 30px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

/* ---- bottom bar ---- */
#bottomBar {
    background: #181825;
    border-top: 1px solid #313244;
}

/* ---- small helpers ---- */
#metricsLine {
    font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace;
    font-size: 12px;
    color: #a6adc8;
}
#sideStatus {
    font-size: 12px;
    padding: 4px;
}
"""


# =====================================================================
#  Widget definitions  (only when PyQt6 is available)
# =====================================================================

if _HAS_QT:

    # ── Metric Card ─────────────────────────────────────────────

    class _MetricCard(QFrame):
        """Compact card displaying a single metric with accent color."""

        def __init__(self, name: str, accent: str, unit: str = "", parent=None):
            super().__init__(parent)
            self.setObjectName("metricCard")
            self._accent = accent
            self._unit = unit

            self.setFixedHeight(100)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )

            lay = QVBoxLayout(self)
            lay.setContentsMargins(14, 10, 14, 10)
            lay.setSpacing(2)

            self._name_lbl = QLabel(name.upper())
            self._name_lbl.setObjectName("metricName")
            lay.addWidget(self._name_lbl)

            self._val_lbl = QLabel("\u2014")
            self._val_lbl.setObjectName("metricValue")
            self._val_lbl.setStyleSheet("color: %s;" % accent)
            lay.addWidget(self._val_lbl)

            lay.addStretch()

            self._bar = QProgressBar()
            self._bar.setObjectName("metricBar")
            self._bar.setRange(0, 1000)
            self._bar.setValue(0)
            self._bar.setTextVisible(False)
            self._bar.setStyleSheet(
                "QProgressBar::chunk { background: %s; border-radius: 2px; }" % accent
            )
            lay.addWidget(self._bar)

        def set_value(self, value: float, bar_frac: float) -> None:
            if self._unit:
                self._val_lbl.setText("%+.1f%s" % (value, self._unit))
            else:
                self._val_lbl.setText("%.2f" % value)
            self._bar.setValue(int(max(0.0, min(1.0, bar_frac)) * 1000))

    # ── EAR History Graph ───────────────────────────────────────

    class _EarGraph(QWidget):
        """Custom-painted rolling EAR history."""

        MAX_POINTS = 200

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setMinimumHeight(170)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self._data = collections.deque(maxlen=self.MAX_POINTS)
            self._threshold = 0.21

        def add_point(self, ear: float) -> None:
            self._data.append(ear)
            self.update()

        def set_threshold(self, val: float) -> None:
            self._threshold = val

        def paintEvent(self, event):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()

            ml, mt, mr, mb = 44, 28, 14, 8
            pw, ph = w - ml - mr, h - mt - mb
            if pw < 20 or ph < 20:
                p.end()
                return

            # background
            p.fillRect(self.rect(), QColor(_C.MANTLE))

            # rounded border
            border_path = QPainterPath()
            border_path.addRoundedRect(
                0.5, 0.5, w - 1.0, h - 1.0, 10.0, 10.0
            )
            p.setPen(QPen(QColor(_C.SURFACE0), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(border_path)

            # title
            p.setPen(QColor(_C.SUBTEXT0))
            p.setFont(QFont("Sans", 10, QFont.Weight.Bold))
            p.drawText(
                ml, 6, pw, 18,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "EAR  HISTORY",
            )

            y_max = 0.50
            y_ticks = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]

            # grid + Y labels
            p.setFont(QFont("Monospace", 9))
            for yv in y_ticks:
                y = mt + ph - (yv / y_max) * ph
                p.setPen(QPen(QColor(_C.SURFACE0), 1))
                p.drawLine(ml, int(y), ml + pw, int(y))
                p.setPen(QColor(_C.SUBTEXT0))
                p.drawText(
                    0, int(y) - 8, ml - 6, 16,
                    Qt.AlignmentFlag.AlignRight
                    | Qt.AlignmentFlag.AlignVCenter,
                    "%.1f" % yv,
                )

            # threshold line
            y_thr = int(mt + ph - (self._threshold / y_max) * ph)
            p.setPen(QPen(QColor(_C.RED), 1, Qt.PenStyle.DashLine))
            p.drawLine(ml, y_thr, ml + pw, y_thr)
            p.setFont(QFont("Sans", 8))
            p.setPen(QColor(_C.RED))
            p.drawText(
                ml + pw - 70, y_thr - 14, 68, 14,
                Qt.AlignmentFlag.AlignRight
                | Qt.AlignmentFlag.AlignVCenter,
                "threshold",
            )

            # data line + fill
            n = len(self._data)
            if n >= 2:
                x_step = pw / (self.MAX_POINTS - 1)
                start_x = ml + pw - (n - 1) * x_step

                path = QPainterPath()
                for i, val in enumerate(self._data):
                    x = start_x + i * x_step
                    y = mt + ph - (min(val, y_max) / y_max) * ph
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)

                # gradient fill below curve
                fill = QPainterPath(path)
                last_x = start_x + (n - 1) * x_step
                fill.lineTo(last_x, mt + ph)
                fill.lineTo(start_x, mt + ph)
                fill.closeSubpath()

                c_top = QColor(_C.GREEN)
                c_top.setAlpha(60)
                c_bot = QColor(_C.GREEN)
                c_bot.setAlpha(5)
                grad = QLinearGradient(0, mt, 0, mt + ph)
                grad.setColorAt(0.0, c_top)
                grad.setColorAt(1.0, c_bot)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(grad))
                p.drawPath(fill)

                # line
                p.setPen(QPen(QColor(_C.GREEN), 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)

            elif n == 0:
                p.setPen(QColor(_C.SUBTEXT0))
                p.setFont(QFont("Sans", 11))
                p.drawText(
                    ml, mt, pw, ph,
                    Qt.AlignmentFlag.AlignCenter,
                    "Waiting for data\u2026",
                )

            p.end()

    # ── Nav button ──────────────────────────────────────────────

    class _NavButton(QPushButton):
        def __init__(self, icon_text: str, label: str, parent=None):
            super().__init__("  %s   %s" % (icon_text, label), parent)
            self.setObjectName("navBtn")
            self.setFixedHeight(42)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setProperty("selected", False)

        def set_selected(self, on: bool) -> None:
            self.setProperty("selected", on)
            self.style().unpolish(self)
            self.style().polish(self)

    # ── Monitor page ────────────────────────────────────────────

    class _MonitorPage(QWidget):
        """Dashboard: status header, metric cards, EAR history graph."""

        def __init__(self, parent=None):
            super().__init__(parent)
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(12)

            # ── status header ──
            hdr = QFrame()
            hdr.setObjectName("statusHeader")
            hl = QVBoxLayout(hdr)
            hl.setContentsMargins(16, 12, 16, 12)
            hl.setSpacing(4)

            row = QHBoxLayout()
            row.setSpacing(10)
            self._dot = QLabel()
            self._dot.setFixedSize(18, 18)
            row.addWidget(self._dot)
            self._state_lbl = QLabel("Initializing\u2026")
            self._state_lbl.setStyleSheet(
                "font-size: 20px; font-weight: bold;"
            )
            row.addWidget(self._state_lbl)
            row.addStretch()
            hl.addLayout(row)

            self._metrics_lbl = QLabel(
                "EAR: \u2014   IPR-X: \u2014   IPR-Y: \u2014   Yaw: \u2014   Pitch: \u2014"
            )
            self._metrics_lbl.setObjectName("metricsLine")
            hl.addWidget(self._metrics_lbl)
            lay.addWidget(hdr)

            # ── metric cards (2x2) ──
            grid = QGridLayout()
            grid.setSpacing(10)
            self._ear_card = _MetricCard("EAR", _C.GREEN)
            self._ipr_card = _MetricCard("IPR-X", _C.BLUE)
            self._yaw_card = _MetricCard("Yaw", _C.TEAL, unit="\u00b0")
            self._pitch_card = _MetricCard("Pitch", _C.LAVENDER, unit="\u00b0")
            grid.addWidget(self._ear_card, 0, 0)
            grid.addWidget(self._ipr_card, 0, 1)
            grid.addWidget(self._yaw_card, 1, 0)
            grid.addWidget(self._pitch_card, 1, 1)
            lay.addLayout(grid)

            # ── EAR graph ──
            self._graph = _EarGraph()
            lay.addWidget(self._graph, stretch=1)

        def update_status(self, tooltip: str, color: str) -> None:
            pm = QPixmap(18, 18)
            pm.fill(QColor("transparent"))
            ptr = QPainter(pm)
            ptr.setRenderHint(QPainter.RenderHint.Antialiasing)
            ptr.setBrush(QColor(color))
            ptr.setPen(Qt.PenStyle.NoPen)
            ptr.drawEllipse(2, 2, 14, 14)
            ptr.end()
            self._dot.setPixmap(pm)

            short = tooltip.replace("EyeGuard \u2014 ", "").replace(
                "EyeGuard", "Monitoring"
            )
            self._state_lbl.setText(short)
            self._state_lbl.setStyleSheet(
                "font-size: 20px; font-weight: bold; color: %s;" % color
            )

        def update_metrics(
            self,
            ear: float,
            ipr_x: float,
            ipr_y: float,
            yaw: float,
            pitch: float,
        ) -> None:
            self._metrics_lbl.setText(
                "EAR: %.2f    IPR-X: %.2f    "
                "IPR-Y: %.2f    Yaw: %+.1f\u00b0    "
                "Pitch: %+.1f\u00b0"
                % (ear, ipr_x, ipr_y, yaw, pitch)
            )
            self._ear_card.set_value(ear, min(ear / 0.5, 1.0))
            self._ipr_card.set_value(ipr_x, ipr_x)
            self._yaw_card.set_value(yaw, (yaw + 90) / 180)
            self._pitch_card.set_value(pitch, (pitch + 90) / 180)
            self._graph.add_point(ear)

        def set_ear_threshold(self, val: float) -> None:
            self._graph.set_threshold(val)

    # ── Settings page ───────────────────────────────────────────

    class _SettingsPage(QScrollArea):
        """All settings in a single scrollable area."""

        def __init__(self, live_config: LiveConfig, parent=None):
            super().__init__(parent)
            self._cfg = live_config
            self.setWidgetResizable(True)
            self.setFrameShape(QFrame.Shape.NoFrame)

            container = QWidget()
            lay = QVBoxLayout(container)
            lay.setContentsMargins(0, 0, 8, 0)
            lay.setSpacing(10)

            # ── Camera ──────────────────────────────
            cam_g = QGroupBox("Camera")
            cam_l = QFormLayout()
            cam_l.setSpacing(10)

            cam_row = QHBoxLayout()
            self._cam_combo = QComboBox()
            self._scan_btn = QPushButton("\u27f3 Scan")
            self._scan_btn.setFixedWidth(80)
            self._scan_btn.clicked.connect(self._scan_cameras)
            cam_row.addWidget(self._cam_combo, stretch=1)
            cam_row.addWidget(self._scan_btn)
            cam_l.addRow("Device:", cam_row)

            self._fps_spin = QSpinBox()
            self._fps_spin.setRange(1, 60)
            self._fps_spin.setValue(self._cfg.camera.fps)
            cam_l.addRow("Target FPS:", self._fps_spin)

            apply_cam = QPushButton("Apply Camera")
            apply_cam.setObjectName("accentBtn")
            apply_cam.clicked.connect(self._apply_camera)
            cam_l.addRow(apply_cam)
            cam_g.setLayout(cam_l)
            lay.addWidget(cam_g)

            # ── Alarm & Volume ──────────────────────
            alarm_g = QGroupBox("Alarm && Volume")
            alarm_l = QFormLayout()
            alarm_l.setSpacing(10)

            vol_row = QHBoxLayout()
            vol_row.setSpacing(10)
            vol_row.addWidget(QLabel("\U0001f508"))
            self._vol_slider = QSlider(Qt.Orientation.Horizontal)
            self._vol_slider.setRange(0, 100)
            self._vol_slider.setValue(int(self._cfg.alarm.volume * 100))
            self._vol_slider.valueChanged.connect(self._on_vol)
            vol_row.addWidget(self._vol_slider, stretch=1)
            self._vol_lbl = QLabel("%d%%" % int(self._cfg.alarm.volume * 100))
            self._vol_lbl.setFixedWidth(42)
            self._vol_lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight
                | Qt.AlignmentFlag.AlignVCenter
            )
            vol_row.addWidget(self._vol_lbl)
            vol_row.addWidget(QLabel("\U0001f50a"))
            alarm_l.addRow("Volume:", vol_row)

            def_row = QHBoxLayout()
            self._alarm_edit = QLineEdit(self._cfg.alarm.sound_file)
            self._alarm_edit.setReadOnly(True)
            def_row.addWidget(self._alarm_edit, stretch=1)
            browse_def = QPushButton("Browse\u2026")
            browse_def.clicked.connect(lambda: self._browse("default"))
            def_row.addWidget(browse_def)
            alarm_l.addRow("Default sound:", def_row)

            esc_row = QHBoxLayout()
            self._esc_edit = QLineEdit(self._cfg.alarm.escalated_sound_file)
            self._esc_edit.setReadOnly(True)
            esc_row.addWidget(self._esc_edit, stretch=1)
            browse_esc = QPushButton("Browse\u2026")
            browse_esc.clicked.connect(lambda: self._browse("escalated"))
            esc_row.addWidget(browse_esc)
            alarm_l.addRow("Escalated sound:", esc_row)

            self._cooldown_spin = QDoubleSpinBox()
            self._cooldown_spin.setRange(1.0, 60.0)
            self._cooldown_spin.setSingleStep(1.0)
            self._cooldown_spin.setValue(self._cfg.timing.alarm_cooldown)
            alarm_l.addRow("Cooldown (sec):", self._cooldown_spin)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(10)
            test_btn = QPushButton("\U0001f514  Test Alarm")
            test_btn.setObjectName("testBtn")
            test_btn.clicked.connect(self._test_alarm)
            btn_row.addWidget(test_btn)
            apply_alarm = QPushButton("Apply Alarm")
            apply_alarm.setObjectName("accentBtn")
            apply_alarm.clicked.connect(self._apply_alarm)
            btn_row.addWidget(apply_alarm)
            alarm_l.addRow(btn_row)
            alarm_g.setLayout(alarm_l)
            lay.addWidget(alarm_g)

            # ── Detection ───────────────────────────
            det_g = QGroupBox("Detection")
            det_l = QFormLayout()
            det_l.setSpacing(10)

            self._ear_spin = QDoubleSpinBox()
            self._ear_spin.setRange(0.05, 0.50)
            self._ear_spin.setSingleStep(0.01)
            self._ear_spin.setDecimals(2)
            self._ear_spin.setValue(self._cfg.detection.ear_threshold)
            det_l.addRow("EAR threshold:", self._ear_spin)

            self._yaw_spin = QDoubleSpinBox()
            self._yaw_spin.setRange(5.0, 90.0)
            self._yaw_spin.setSingleStep(5.0)
            self._yaw_spin.setValue(self._cfg.detection.head_yaw_max)
            det_l.addRow("Max head yaw (\u00b0):", self._yaw_spin)

            self._pitch_spin = QDoubleSpinBox()
            self._pitch_spin.setRange(5.0, 90.0)
            self._pitch_spin.setSingleStep(5.0)
            self._pitch_spin.setValue(self._cfg.detection.head_pitch_max)
            det_l.addRow("Max head pitch (\u00b0):", self._pitch_spin)

            det_g.setLayout(det_l)
            lay.addWidget(det_g)

            # ── Timing ──────────────────────────────
            time_g = QGroupBox("Timing (seconds)")
            time_l = QFormLayout()
            time_l.setSpacing(10)

            self._unfocused_spin = QDoubleSpinBox()
            self._unfocused_spin.setRange(0.5, 30.0)
            self._unfocused_spin.setSingleStep(0.5)
            self._unfocused_spin.setValue(self._cfg.timing.unfocused_timeout)
            time_l.addRow("Unfocused timeout:", self._unfocused_spin)

            self._eyes_spin = QDoubleSpinBox()
            self._eyes_spin.setRange(0.5, 30.0)
            self._eyes_spin.setSingleStep(0.5)
            self._eyes_spin.setValue(self._cfg.timing.eyes_closed_timeout)
            time_l.addRow("Eyes closed timeout:", self._eyes_spin)

            self._noface_spin = QDoubleSpinBox()
            self._noface_spin.setRange(1.0, 60.0)
            self._noface_spin.setSingleStep(1.0)
            self._noface_spin.setValue(self._cfg.timing.no_face_timeout)
            time_l.addRow("No face timeout:", self._noface_spin)

            self._esc_timeout_spin = QDoubleSpinBox()
            self._esc_timeout_spin.setRange(5.0, 120.0)
            self._esc_timeout_spin.setSingleStep(5.0)
            self._esc_timeout_spin.setValue(self._cfg.timing.escalation_timeout)
            time_l.addRow("Escalation timeout:", self._esc_timeout_spin)

            time_g.setLayout(time_l)
            lay.addWidget(time_g)

            # ── Misc ────────────────────────────────
            self._multi_chk = QCheckBox(
                "Multi-monitor mode (wider yaw tolerance)"
            )
            self._multi_chk.setChecked(self._cfg.ui.multi_monitor_mode)
            lay.addWidget(self._multi_chk)

            apply_det = QPushButton("Apply Settings")
            apply_det.setObjectName("accentBtn")
            apply_det.clicked.connect(self._apply_detection)
            lay.addWidget(apply_det)

            lay.addStretch()
            self.setWidget(container)
            self._scan_cameras()

        # ── slots ──

        def _scan_cameras(self) -> None:
            self._cam_combo.clear()
            cams = _detect_cameras()
            cur = self._cfg.camera.device_id
            idx = 0
            for i, (dev_id, label) in enumerate(cams):
                self._cam_combo.addItem(label, dev_id)
                if dev_id == cur:
                    idx = i
            if not cams:
                self._cam_combo.addItem("No cameras found", -1)
            else:
                self._cam_combo.setCurrentIndex(idx)

        def _apply_camera(self) -> None:
            dev_id = self._cam_combo.currentData()
            if dev_id is None or dev_id < 0:
                return
            self._cfg.update(
                camera={"device_id": dev_id, "fps": self._fps_spin.value()}
            )
            save_config(self._cfg)
            logger.info("Camera settings saved")

        def _on_vol(self, value: int) -> None:
            self._vol_lbl.setText("%d%%" % value)
            self._cfg.update(alarm={"volume": value / 100.0})

        def _browse(self, which: str) -> None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select WAV File", "",
                "WAV Files (*.wav);;All Files (*)",
            )
            if not path:
                return
            if which == "default":
                self._alarm_edit.setText(path)
            else:
                self._esc_edit.setText(path)

        def _test_alarm(self) -> None:
            """Play the default alarm briefly via subprocess."""
            from .alert import _AUDIO_PLAYER, _write_scaled_wav

            sound = self._alarm_edit.text()
            path = get_resource_path(sound)
            if not path.exists():
                path = Path(sound)
            if path.exists() and _AUDIO_PLAYER:
                vol = self._vol_slider.value() / 100.0
                tmp = Path(tempfile.mkdtemp(prefix="eyeguard_")) / "test.wav"
                if _write_scaled_wav(path, tmp, vol):
                    subprocess.Popen(
                        _AUDIO_PLAYER + [str(tmp)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return
            print("\a", end="", flush=True)

        def _apply_alarm(self) -> None:
            self._cfg.update(
                alarm={
                    "sound_file": self._alarm_edit.text(),
                    "escalated_sound_file": self._esc_edit.text(),
                    "volume": self._vol_slider.value() / 100.0,
                },
                timing={"alarm_cooldown": self._cooldown_spin.value()},
            )
            save_config(self._cfg)
            logger.info("Alarm settings saved")

        def _apply_detection(self) -> None:
            self._cfg.update(
                detection={
                    "ear_threshold": self._ear_spin.value(),
                    "head_yaw_max": self._yaw_spin.value(),
                    "head_pitch_max": self._pitch_spin.value(),
                },
                timing={
                    "unfocused_timeout": self._unfocused_spin.value(),
                    "eyes_closed_timeout": self._eyes_spin.value(),
                    "no_face_timeout": self._noface_spin.value(),
                    "escalation_timeout": self._esc_timeout_spin.value(),
                },
                ui={"multi_monitor_mode": self._multi_chk.isChecked()},
            )
            save_config(self._cfg)
            logger.info("Detection / timing settings saved")

    # ── Side panel ──────────────────────────────────────────────

    class _SidePanel(QWidget):
        """Camera preview at top, sidebar navigation below."""

        nav_changed: Optional[Callable[[int], None]] = None

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setObjectName("sidebar")
            self.setFixedWidth(280)

            lay = QVBoxLayout(self)
            lay.setContentsMargins(10, 10, 10, 10)
            lay.setSpacing(8)

            # camera preview
            self._preview = QLabel("No Camera Feed")
            self._preview.setFixedSize(260, 195)
            self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._preview.setStyleSheet(
                "background: %s; border: 1px solid %s;"
                " border-radius: 8px; color: %s; font-size: 12px;"
                % (_C.CRUST, _C.SURFACE0, _C.SUBTEXT0)
            )
            lay.addWidget(
                self._preview, alignment=Qt.AlignmentFlag.AlignHCenter
            )

            # sidebar status indicator (always visible)
            self._side_status = QLabel("\u25cf Initializing\u2026")
            self._side_status.setObjectName("sideStatus")
            self._side_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._side_status.setStyleSheet("color: %s;" % _C.SUBTEXT0)
            lay.addWidget(self._side_status)

            lay.addSpacing(4)

            # nav buttons
            self._mon_btn = _NavButton("\U0001f4ca", "Monitor")
            self._set_btn = _NavButton("\u2699", "Settings")
            self._mon_btn.clicked.connect(lambda: self._select(0))
            self._set_btn.clicked.connect(lambda: self._select(1))
            lay.addWidget(self._mon_btn)
            lay.addWidget(self._set_btn)
            lay.addStretch()

            self._mon_btn.set_selected(True)

        def _select(self, idx: int) -> None:
            self._mon_btn.set_selected(idx == 0)
            self._set_btn.set_selected(idx == 1)
            if self.nav_changed:
                self.nav_changed(idx)

        def update_preview(self, frame: np.ndarray) -> None:
            qimg = _frame_to_qimage(frame, target_width=260)
            pm = QPixmap.fromImage(qimg).scaled(
                260, 195,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            # clip to rounded rect
            rounded = QPixmap(pm.size())
            rounded.fill(QColor("transparent"))
            ptr = QPainter(rounded)
            ptr.setRenderHint(QPainter.RenderHint.Antialiasing)
            clip = QPainterPath()
            clip.addRoundedRect(
                0.0, 0.0, float(pm.width()), float(pm.height()), 8.0, 8.0
            )
            ptr.setClipPath(clip)
            ptr.drawPixmap(0, 0, pm)
            ptr.end()
            self._preview.setPixmap(rounded)

        def update_status(self, text: str, color: str) -> None:
            short = text.replace("EyeGuard \u2014 ", "").replace(
                "EyeGuard", "Monitoring"
            )
            self._side_status.setText("\u25cf  %s" % short)
            self._side_status.setStyleSheet(
                "color: %s; font-size: 12px; padding: 4px;" % color
            )

        def clear_preview(self) -> None:
            self._preview.clear()
            self._preview.setText("No Camera Feed")

    # =================================================================
    #  ControlPanel - Main window
    # =================================================================

    class ControlPanelUpdater(QObject):
        """Thread-safe signal bridge."""

        status_signal = pyqtSignal(str, str)
        metrics_signal = pyqtSignal(float, float, float, float, float)
        frame_signal = pyqtSignal(object)
        notification_signal = pyqtSignal(str, str)

    class ControlPanel(QMainWindow):
        """Main EyeGuard control panel window."""

        def __init__(
            self,
            app,
            live_config,
            on_pause,
            on_resume,
            on_quit,
        ):
            super().__init__()
            self._app = app
            self._cfg = live_config
            self._on_pause = on_pause
            self._on_resume = on_resume
            self._on_quit = on_quit
            self._is_paused = False

            self.setWindowTitle("EyeGuard \u2014 Control Panel")
            self.setMinimumSize(920, 620)
            self.resize(1060, 700)

            self._updater = ControlPanelUpdater()
            self._updater.status_signal.connect(self._on_status)
            self._updater.metrics_signal.connect(self._on_metrics)
            self._updater.frame_signal.connect(self._on_frame)
            self._updater.notification_signal.connect(self._on_notif)

            self._build_ui()
            self._build_tray()
            self.setStyleSheet(_STYLESHEET)

        # ── UI construction ──

        def _build_ui(self) -> None:
            central = QWidget()
            self.setCentralWidget(central)
            root = QVBoxLayout(central)
            root.setContentsMargins(0, 0, 0, 0)
            root.setSpacing(0)

            # body: sidebar + content
            body = QHBoxLayout()
            body.setContentsMargins(0, 0, 0, 0)
            body.setSpacing(0)

            self._side = _SidePanel()
            self._side.nav_changed = self._on_nav
            body.addWidget(self._side)

            # content pages
            self._stack = QStackedWidget()
            self._monitor = _MonitorPage()
            self._monitor.set_ear_threshold(
                self._cfg.detection.ear_threshold
            )
            self._settings = _SettingsPage(self._cfg)
            self._stack.addWidget(self._monitor)
            self._stack.addWidget(self._settings)

            content = QWidget()
            cl = QVBoxLayout(content)
            cl.setContentsMargins(16, 12, 16, 8)
            cl.addWidget(self._stack)
            body.addWidget(content, stretch=1)

            root.addLayout(body, stretch=1)

            # ── bottom bar ──
            bottom = QFrame()
            bottom.setObjectName("bottomBar")
            bottom.setFixedHeight(52)
            bl = QHBoxLayout(bottom)
            bl.setContentsMargins(16, 8, 16, 8)

            self._pause_btn = QPushButton("\u23f8  Pause Monitoring")
            self._pause_btn.setObjectName("pauseBtn")
            self._pause_btn.setProperty("paused", False)
            self._pause_btn.clicked.connect(self._toggle_pause)
            bl.addWidget(self._pause_btn)

            bl.addStretch()

            quit_btn = QPushButton("\u2715  Quit")
            quit_btn.setObjectName("quitBtn")
            quit_btn.clicked.connect(self._quit)
            bl.addWidget(quit_btn)

            root.addWidget(bottom)

        def _build_tray(self) -> None:
            self._tray = QSystemTrayIcon()
            self._set_tray_icon("#4CAF50")
            self._tray.setToolTip("EyeGuard \u2014 Monitoring")

            menu = QMenu()
            show_act = QAction("Show Control Panel")
            show_act.triggered.connect(self._show_window)
            menu.addAction(show_act)
            self._tray_pause = QAction("\u23f8 Pause")
            self._tray_pause.triggered.connect(self._toggle_pause)
            menu.addAction(self._tray_pause)
            menu.addSeparator()
            quit_act = QAction("\u2715 Quit")
            quit_act.triggered.connect(self._quit)
            menu.addAction(quit_act)

            self._tray.setContextMenu(menu)
            self._tray.activated.connect(self._on_tray_click)
            self._tray.show()

        # ── thread-safe public API (called from processing thread) ──

        def request_status_update(self, tooltip: str, color: str) -> None:
            self._updater.status_signal.emit(tooltip, color)

        def request_metrics_update(
            self,
            ear: float = 0.0,
            ipr_x: float = 0.5,
            ipr_y: float = 0.5,
            yaw: float = 0.0,
            pitch: float = 0.0,
        ) -> None:
            self._updater.metrics_signal.emit(ear, ipr_x, ipr_y, yaw, pitch)

        def request_frame_update(self, frame: np.ndarray) -> None:
            self._updater.frame_signal.emit(frame)

        def show_notification(self, title: str, message: str) -> None:
            self._updater.notification_signal.emit(title, message)

        # ── slots ──

        def _on_status(self, tooltip: str, color: str) -> None:
            self._monitor.update_status(tooltip, color)
            self._side.update_status(tooltip, color)
            self._tray.setToolTip(tooltip)
            self._set_tray_icon(color)

        def _on_metrics(
            self, ear: float, ipr_x: float, ipr_y: float,
            yaw: float, pitch: float,
        ) -> None:
            self._monitor.update_metrics(ear, ipr_x, ipr_y, yaw, pitch)
            # keep graph threshold in sync with config
            self._monitor.set_ear_threshold(
                self._cfg.detection.ear_threshold
            )

        def _on_frame(self, frame: object) -> None:
            if isinstance(frame, np.ndarray):
                self._side.update_preview(frame)

        def _on_notif(self, title: str, message: str) -> None:
            self._tray.showMessage(
                title, message,
                QSystemTrayIcon.MessageIcon.Warning, 5000,
            )

        def _on_nav(self, index: int) -> None:
            self._stack.setCurrentIndex(index)

        # ── actions ──

        def _toggle_pause(self) -> None:
            if self._is_paused:
                self._is_paused = False
                self._pause_btn.setText("\u23f8  Pause Monitoring")
                self._pause_btn.setProperty("paused", False)
                self._tray_pause.setText("\u23f8 Pause")
                self._on_resume()
            else:
                self._is_paused = True
                self._pause_btn.setText("\u25b6  Resume Monitoring")
                self._pause_btn.setProperty("paused", True)
                self._tray_pause.setText("\u25b6 Resume")
                self._monitor.update_status("Paused", "#9E9E9E")
                self._side.update_status("Paused", "#9E9E9E")
                self._on_pause()
            self._pause_btn.style().unpolish(self._pause_btn)
            self._pause_btn.style().polish(self._pause_btn)

        def _show_window(self) -> None:
            self.show()
            self.raise_()
            self.activateWindow()

        def _quit(self) -> None:
            self._on_quit()
            self._tray.hide()
            self._app.quit()

        def _set_tray_icon(self, color: str) -> None:
            self._tray.setIcon(QIcon(_create_icon_pixmap(color, "E")))

        def _on_tray_click(self, reason) -> None:
            if reason == QSystemTrayIcon.ActivationReason.Trigger:
                self._show_window()

        def closeEvent(self, event) -> None:
            event.ignore()
            self.hide()

    # ── Legacy-compatible wrapper ───────────────────────────────

    class EyeGuardTray:
        """Drop-in replacement that creates a ControlPanel."""

        def __init__(self, app, live_config, on_pause, on_resume, on_quit):
            self._panel = ControlPanel(
                app=app,
                live_config=live_config,
                on_pause=on_pause,
                on_resume=on_resume,
                on_quit=on_quit,
            )
            self._panel.show()

        def request_status_update(self, tooltip: str, color: str) -> None:
            self._panel.request_status_update(tooltip, color)

        def request_metrics_update(self, **kwargs) -> None:
            self._panel.request_metrics_update(**kwargs)

        def request_frame_update(self, frame: np.ndarray) -> None:
            self._panel.request_frame_update(frame)

        def show_notification(self, title: str, message: str) -> None:
            self._panel.show_notification(title, message)


# ── Headless fallback ───────────────────────────────────────────────


class HeadlessTray:
    """No-op tray for when Qt is unavailable."""

    def request_status_update(self, tooltip: str, color: str) -> None:
        logger.info("Status: %s", tooltip)

    def request_metrics_update(self, **kwargs) -> None:
        pass

    def request_frame_update(self, frame) -> None:
        pass

    def show_notification(self, title: str, message: str) -> None:
        logger.warning("%s: %s", title, message)
