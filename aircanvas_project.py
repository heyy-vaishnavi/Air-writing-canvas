from __future__ import annotations

import argparse
import copy
import ctypes
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


APP_NAME = "Air Writing Canvas"
WINDOW_NAME = "Air Writing Canvas - Camera"
CANVAS_NAME = "Air Writing Canvas - Whiteboard"


@dataclass
class AppConfig:
    camera_index: int = 0
    width: int = 960
    height: int = 640
    ui_height: int = 86
    camera_width: int = 960
    camera_height: int = 540
    max_undo: int = 25
    brush_size: int = 7
    autosave_seconds: int = 45
    save_root: str = "sessions"
    export_root: str = "exports"
    detection_confidence: float = 0.65
    tracking_confidence: float = 0.65


@dataclass
class Stroke:
    tool: str
    color: Tuple[int, int, int]
    size: int
    points: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Page:
    template: str = "blank"
    strokes: List[Stroke] = field(default_factory=list)


@dataclass
class SessionData:
    created_at: str
    pages: List[Page]
    active_page: int


class AirWritingCanvasApp:
    RIGHT_ARROW_KEYS = {2555904, 65363}
    LEFT_ARROW_KEYS = {2424832, 65361}
    CTRL_N_KEYS = {14}

    palette = [
        (0, 165, 255),    # 1: ORANGE (default)
        (255, 0, 0),      # 2: BLUE
        (0, 180, 0),      # 3: GREEN
        (0, 0, 255),      # 4: RED
        (0, 255, 255),    # 5: YELLOW
        (238, 130, 238),  # 6: VIOLET
        (203, 192, 255),  # 7: PINK
        (63, 133, 205),   # 8: BROWN
        (255, 255, 255),  # 9: WHITE
        (0, 0, 0),        # 0: BLACK
    ]
    palette_labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]
    templates = ["blank", "ruled", "grid"]

    def __init__(self, config: AppConfig):
        self.cfg = config
        self.base_dir = Path(__file__).resolve().parent
        self.save_dir = self.base_dir / self.cfg.save_root
        self.export_dir = self.base_dir / self.cfg.export_root
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.export_dir.mkdir(parents=True, exist_ok=True)

        self._setup_logging()

        self.pages: List[Page] = [Page()]
        self.active_page = 0
        self.active_color_index = 0
        self.brush_size = self.cfg.brush_size
        self.active_tool = "pen"
        self.current_stroke: Optional[Stroke] = None
        self.last_point: Optional[Tuple[int, int]] = None
        self.cursor_point: Optional[Tuple[int, int]] = None
        self.smooth_alpha = 0.75
        self.pointer_history = deque(maxlen=3)
        self.prev_stable_point: Optional[Tuple[int, int]] = None
        self.max_pointer_jump = 90

        self.undo_stack: List[dict] = []
        self.redo_stack: List[dict] = []

        self.last_undo_gesture = 0.0
        self.undo_cooldown = 0.9
        self.undo_hold_delay = 0.45
        self.undo_gesture_start: Optional[float] = None

        self._cache_invalidated = True
        self.cached_canvas: Optional[np.ndarray] = None
        self.cached_template_bg: Optional[np.ndarray] = None
        self.cached_page_idx = -1
        self.cached_strokes_count = 0
        self.cached_template: Optional[str] = None

        self.hover_target: Optional[str] = None
        self.hover_frames = 0
        self.hover_threshold = 7
        self.last_button_action_time = 0.0
        self.button_action_cooldown = 1.0
        self.pen_ready_delay = 1.0
        self.pen_gesture_start: Optional[float] = None

        self.last_autosave = time.time()
        self.fullscreen = False
        self.ui_height = self.cfg.ui_height
        self.frame_view = (0, 0, self.cfg.width, self.cfg.height)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=self.cfg.detection_confidence,
            min_tracking_confidence=self.cfg.tracking_confidence,
            model_complexity=0,
        )

    def _setup_logging(self) -> None:
        log_path = self.base_dir / "aircanvas.log"
        logging.basicConfig(
            filename=str(log_path),
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        logging.info("%s initialized", APP_NAME)

    def snapshot(self) -> dict:
        return {
            "pages": copy.deepcopy(self.pages),
            "active_page": self.active_page,
            "active_color_index": self.active_color_index,
            "brush_size": self.brush_size,
        }

    def restore(self, snap: dict) -> None:
        self.pages = copy.deepcopy(snap["pages"])
        self.active_page = snap["active_page"]
        self.active_color_index = snap["active_color_index"]
        self.brush_size = snap["brush_size"]
        self.current_stroke = None
        self.last_point = None
        self._cache_invalidated = True

    def push_undo(self) -> None:
        self.undo_stack.append(self.snapshot())
        if len(self.undo_stack) > self.cfg.max_undo:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> None:
        if not self.undo_stack:
            return
        self.redo_stack.append(self.snapshot())
        self.restore(self.undo_stack.pop())

    def redo(self) -> None:
        if not self.redo_stack:
            return
        self.undo_stack.append(self.snapshot())
        self.restore(self.redo_stack.pop())

    def current_page(self) -> Page:
        return self.pages[self.active_page]

    def begin_stroke(self) -> None:
        self.push_undo()
        tool = self.active_tool
        if tool == "eraser":
            color = (255, 255, 255)
            size = max(18, self.brush_size * 3)
        else:
            color = self.palette[self.active_color_index]
            size = self.brush_size
        self.current_stroke = Stroke(tool=tool, color=color, size=size)

    def add_point(self, point: Tuple[int, int]) -> None:
        if self.current_stroke is None:
            self.begin_stroke()

        if self.last_point is not None:
            sx = int(self.last_point[0] * (1.0 - self.smooth_alpha) + point[0] * self.smooth_alpha)
            sy = int(self.last_point[1] * (1.0 - self.smooth_alpha) + point[1] * self.smooth_alpha)
            point = (sx, sy)

        self.current_stroke.points.append(point)
        self.last_point = point

    def end_stroke(self) -> None:
        if self.current_stroke and self.current_stroke.points:
            self.current_page().strokes.append(self.current_stroke)
        self.current_stroke = None
        self.last_point = None

    def clear_page(self) -> None:
        self.push_undo()
        self.current_page().strokes.clear()
        self._cache_invalidated = True

    def change_template(self) -> None:
        self.push_undo()
        page = self.current_page()
        idx = self.templates.index(page.template)
        page.template = self.templates[(idx + 1) % len(self.templates)]
        self._cache_invalidated = True

    def add_page(self) -> None:
        self.push_undo()
        self.pages.append(Page())
        self.active_page = len(self.pages) - 1

    def next_page(self) -> None:
        if not self.pages:
            return
        self.end_stroke()
        self.active_page = (self.active_page + 1) % len(self.pages)

    def prev_page(self) -> None:
        if not self.pages:
            return
        self.end_stroke()
        self.active_page = (self.active_page - 1) % len(self.pages)

    def draw_template(self, canvas: np.ndarray, template: str) -> None:
        canvas[:] = 255
        h, w, _ = canvas.shape
        if template == "ruled":
            for y in range(self.ui_height + 40, h, 35):
                cv2.line(canvas, (0, y), (w, y), (220, 220, 220), 1)
        elif template == "grid":
            step = 40
            for x in range(0, w, step):
                cv2.line(canvas, (x, self.ui_height), (x, h), (230, 230, 230), 1)
            for y in range(self.ui_height, h, step):
                cv2.line(canvas, (0, y), (w, y), (230, 230, 230), 1)

    def render_stroke(self, canvas: np.ndarray, stroke: Stroke) -> None:
        pts = stroke.points
        if not pts:
            return
        if len(pts) == 1:
            cv2.circle(canvas, pts[0], max(1, stroke.size // 2), stroke.color, -1)
            return
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], stroke.color, stroke.size, cv2.LINE_AA)

    def apply_eraser_stroke(self, canvas: np.ndarray, template_bg: np.ndarray, stroke: Stroke) -> None:
        pts = stroke.points
        if not pts:
            return

        mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
        if len(pts) == 1:
            cv2.circle(mask, pts[0], max(1, stroke.size // 2), 255, -1, cv2.LINE_AA)
        else:
            for i in range(1, len(pts)):
                cv2.line(mask, pts[i - 1], pts[i], 255, stroke.size, cv2.LINE_AA)
            cv2.circle(mask, pts[0], max(1, stroke.size // 2), 255, -1, cv2.LINE_AA)
            cv2.circle(mask, pts[-1], max(1, stroke.size // 2), 255, -1, cv2.LINE_AA)

        canvas[mask > 0] = template_bg[mask > 0]

    def render_canvas(self, show_cursor: bool = True) -> np.ndarray:
        page = self.current_page()

        # Check if we need to do a full redraw
        if (getattr(self, "_cache_invalidated", True) or 
            getattr(self, "cached_canvas", None) is None or 
            getattr(self, "cached_page_idx", -1) != self.active_page or 
            getattr(self, "cached_strokes_count", -1) > len(page.strokes) or
            getattr(self, "cached_template", None) != page.template):
            
            self.cached_canvas = np.ones((self.cfg.height, self.cfg.width, 3), dtype=np.uint8) * 255
            self.draw_template(self.cached_canvas, page.template)
            self.cached_template_bg = self.cached_canvas.copy()
            self.cached_page_idx = self.active_page
            self.cached_strokes_count = 0
            self.cached_template = page.template
            self._cache_invalidated = False

        # Draw any new committed strokes incrementally
        while self.cached_strokes_count < len(page.strokes):
            stroke = page.strokes[self.cached_strokes_count]
            if stroke.tool == "eraser":
                self.apply_eraser_stroke(self.cached_canvas, self.cached_template_bg, stroke)
            else:
                self.render_stroke(self.cached_canvas, stroke)
            self.cached_strokes_count += 1
            
        canvas = self.cached_canvas.copy()

        if self.current_stroke is not None:
            if self.current_stroke.tool == "eraser":
                self.apply_eraser_stroke(canvas, self.cached_template_bg, self.current_stroke)
            else:
                self.render_stroke(canvas, self.current_stroke)

        if show_cursor and self.cursor_point is not None:
            x, y = self.cursor_point
            if y > self.ui_height:
                cv2.circle(canvas, (x, y), 8, (40, 40, 40), 1, cv2.LINE_AA)
                cv2.line(canvas, (x - 12, y), (x + 12, y), (40, 40, 40), 1, cv2.LINE_AA)
                cv2.line(canvas, (x, y - 12), (x, y + 12), (40, 40, 40), 1, cv2.LINE_AA)

        return canvas

    def save_export_png(self) -> Path:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out = self.export_dir / f"whiteboard_page_{self.active_page + 1}_{ts}.png"
        canvas = self.render_canvas(show_cursor=False)
        cv2.imwrite(str(out), canvas)
        return out

    def serialize_session(self) -> dict:
        pages_blob = []
        for page in self.pages:
            strokes_blob = []
            for stroke in page.strokes:
                strokes_blob.append(
                    {
                        "tool": stroke.tool,
                        "color": list(stroke.color),
                        "size": stroke.size,
                        "points": [[int(x), int(y)] for x, y in stroke.points],
                    }
                )
            pages_blob.append({"template": page.template, "strokes": strokes_blob})

        return {
            "app": APP_NAME,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "active_page": self.active_page,
            "pages": pages_blob,
        }

    def save_session(self, autosave: bool = False) -> Path:
        ts = time.strftime("%Y%m%d_%H%M%S")
        label = "autosave" if autosave else "manual"
        folder = self.save_dir / f"session_{ts}_{label}"
        folder.mkdir(parents=True, exist_ok=True)

        data = self.serialize_session()
        with open(folder / "session.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        for i in range(len(self.pages)):
            old_active = self.active_page
            self.active_page = i
            img = self.render_canvas(show_cursor=False)
            cv2.imwrite(str(folder / f"page_{i + 1}.png"), img)
            self.active_page = old_active

        return folder

    def load_latest_session(self) -> Optional[Path]:
        folders = sorted(
            [p for p in self.save_dir.glob("session_*") if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not folders:
            return None

        autosave_folders = [p for p in folders if p.name.endswith("_autosave")]
        manual_folders = [p for p in folders if not p.name.endswith("_autosave")]
        candidate_folders = autosave_folders if autosave_folders else manual_folders

        for folder in candidate_folders:
            session_path = folder / "session.json"
            if not session_path.exists():
                continue

            try:
                with open(session_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue

            pages: List[Page] = []
            try:
                for p in payload.get("pages", []):
                    strokes: List[Stroke] = []
                    for s in p.get("strokes", []):
                        points = [(int(x), int(y)) for x, y in s.get("points", [])]
                        color_list = s.get("color", [0, 0, 0])
                        stroke = Stroke(
                            tool=s.get("tool", "pen"),
                            color=(int(color_list[0]), int(color_list[1]), int(color_list[2])),
                            size=int(s.get("size", self.brush_size)),
                            points=points,
                        )
                        strokes.append(stroke)
                    pages.append(Page(template=p.get("template", "blank"), strokes=strokes))
            except (TypeError, ValueError, IndexError):
                continue

            if not pages:
                pages = [Page()]

            self.push_undo()
            self.pages = pages
            self.active_page = min(int(payload.get("active_page", 0)), len(self.pages) - 1)
            self.current_stroke = None
            self.last_point = None
            return folder

        return None

    def get_finger_states(self, hand_landmarks) -> List[int]:
        lm = hand_landmarks.landmark
        tips = [4, 8, 12, 16, 20]
        fingers = []

        fingers.append(1 if lm[tips[0]].x < lm[tips[0] - 1].x else 0)
        for tip in tips[1:]:
            fingers.append(1 if lm[tip].y < lm[tip - 2].y else 0)
        return fingers

    def build_buttons(self) -> List[dict]:
        button_h = 42
        x = 10
        y = 10
        max_x = self.cfg.width - 10
        gap = 8
        buttons = []

        def add(label: str, w: int, action: str, color: Tuple[int, int, int] = (70, 70, 70)):
            nonlocal x, y
            if x + w > max_x:
                x = 10
                y += button_h + gap
            buttons.append(
                {"label": label, "rect": (x, y, x + w, y + button_h), "action": action, "color": color}
            )
            x += w + gap

        add("CLEAR", 92, "clear", (48, 70, 170))
        add("UNDO", 86, "undo", (72, 72, 72))
        add("REDO", 86, "redo", (72, 72, 72))
        add("SAVE", 86, "save", (56, 126, 56))
        add("SESSION", 110, "session", (98, 78, 36))
        add("LOAD", 86, "load", (110, 60, 20))
        add("TEMPLATE", 120, "template", (112, 56, 110))
        add("-", 38, "brush_down", (65, 65, 65))
        add("+", 38, "brush_up", (65, 65, 65))

        self.ui_height = max(self.cfg.ui_height, y + button_h + 10)
        return buttons

    def run_action(self, action: str) -> str:
        if action == "clear":
            self.clear_page()
            return "Page cleared"
        if action == "undo":
            self.undo()
            return "Undo"
        if action == "redo":
            self.redo()
            return "Redo"
        if action == "save":
            self.end_stroke()
            p = self.save_export_png()
            return f"Exported {p.name}"
        if action == "session":
            self.end_stroke()
            p = self.save_session(autosave=False)
            return f"Session saved: {p.name}"
        if action == "load":
            self.end_stroke()
            p = self.load_latest_session()
            return "No session found" if p is None else f"Loaded: {p.name}"
        if action == "template":
            self.change_template()
            return f"Template: {self.current_page().template}"
        if action == "brush_down":
            self.brush_size = max(1, self.brush_size - 1)
            return f"Brush: {self.brush_size}"
        if action == "brush_up":
            self.brush_size = min(60, self.brush_size + 1)
            return f"Brush: {self.brush_size}"
        if action.startswith("color_"):
            idx = int(action.split("_")[1])
            self.active_color_index = idx
            self.active_tool = "pen"
            return f"Color: {self.palette_labels[idx]}"
        if action == "prev_page":
            self.prev_page()
            return f"Page {self.active_page + 1}/{len(self.pages)}"
        if action == "next_page":
            self.next_page()
            return f"Page {self.active_page + 1}/{len(self.pages)}"
        if action == "new_page":
            self.add_page()
            return f"New page {self.active_page + 1}"
        return ""

    def draw_ui(self, preview: np.ndarray, status: str, buttons: List[dict]) -> None:
        # Soft translucent toolbar over camera preview for better readability.
        toolbar = preview.copy()
        cv2.rectangle(toolbar, (0, 0), (self.cfg.width, self.ui_height), (24, 32, 44), -1)
        cv2.addWeighted(toolbar, 0.8, preview, 0.2, 0, preview)
        cv2.line(preview, (0, self.ui_height), (self.cfg.width, self.ui_height), (0, 185, 255), 2, cv2.LINE_AA)

        for b in buttons:
            x1, y1, x2, y2 = b["rect"]
            color = b["color"]
            hovered = b["action"] == self.hover_target
            fill = tuple(min(255, c + 34) for c in color) if hovered else color
            border_col = (255, 255, 255) if hovered else (20, 20, 20)

            cv2.rectangle(preview, (x1, y1), (x2, y2), fill, -1)
            cv2.rectangle(preview, (x1, y1), (x2, y2), border_col, 1, cv2.LINE_AA)

            progress = 0.0
            if hovered and self.hover_threshold > 0:
                progress = min(1.0, self.hover_frames / float(self.hover_threshold))
            if progress > 0:
                pw = max(1, int((x2 - x1) * progress))
                cv2.rectangle(preview, (x1, y2 - 5), (x1 + pw, y2 - 1), (0, 220, 255), -1)

            txt_col = (255, 255, 255) if sum(fill) < 420 else (20, 20, 20)
            (tw, th), _ = cv2.getTextSize(b["label"], cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            tx = x1 + ((x2 - x1) - tw) // 2
            ty = y1 + ((y2 - y1) + th) // 2
            cv2.putText(preview, b["label"], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_col, 1, cv2.LINE_AA)

        self.draw_color_legend(preview)

        mode = "ERASER" if self.active_tool == "eraser" else "PEN"
        hud = (
            f"Mode: {mode}  Brush: {self.brush_size}px  "
            f"Template: {self.current_page().template}  "
            f"Page: {self.active_page + 1}/{len(self.pages)}"
        )
        status_h = 34
        cv2.rectangle(preview, (0, self.ui_height + 1), (self.cfg.width, self.ui_height + status_h), (244, 248, 252), -1)
        cv2.putText(preview, status, (12, self.ui_height + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (18, 18, 18), 2, cv2.LINE_AA)

        hud_y = self.cfg.height - 16
        cv2.rectangle(preview, (8, self.cfg.height - 40), (min(self.cfg.width - 8, 8 + len(hud) * 10), self.cfg.height - 6), (250, 250, 250), -1)
        cv2.putText(preview, hud, (10, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)

    def draw_color_legend(self, preview: np.ndarray) -> None:
        """Draw compact numbered color circles for key-based color selection."""
        radius = 12
        gap = 7
        x = self.cfg.width - (len(self.palette) * (radius * 2 + gap)) - 16
        x = max(10, x)
        y = max(24, self.ui_height - 18)

        for i, color in enumerate(self.palette):
            key_label = str((i + 1) % 10)  # 1..9,0
            center = (x + radius, y)
            cv2.circle(preview, center, radius, color, -1, cv2.LINE_AA)
            cv2.circle(preview, center, radius, (0, 0, 0), 1, cv2.LINE_AA)
            text_col = (0, 0, 0) if sum(color) > 360 else (255, 255, 255)
            cv2.putText(preview, key_label, (center[0] - 4, center[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_col, 1, cv2.LINE_AA)
            if i == self.active_color_index:
                cv2.circle(preview, center, radius + 3, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(preview, center, radius + 5, (0, 0, 0), 1, cv2.LINE_AA)
            x += radius * 2 + gap

    def process_hover_button(self, point: Tuple[int, int], buttons: List[dict]) -> Optional[str]:
        x, y = point
        target = None
        for b in buttons:
            x1, y1, x2, y2 = b["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                target = b["action"]
                break

        if target is None:
            self.hover_target = None
            self.hover_frames = 0
            return None

        if target == self.hover_target:
            self.hover_frames += 1
        else:
            self.hover_target = target
            self.hover_frames = 1

        if self.hover_frames >= self.hover_threshold:
            if time.time() - self.last_button_action_time >= self.button_action_cooldown:
                self.hover_target = None
                self.hover_frames = 0
                self.last_button_action_time = time.time()
                return target

        return None

    def stabilize_point(self, point: Tuple[int, int]) -> Tuple[int, int]:
        if self.prev_stable_point is not None:
            dx = point[0] - self.prev_stable_point[0]
            dy = point[1] - self.prev_stable_point[1]
            if dx * dx + dy * dy > self.max_pointer_jump * self.max_pointer_jump:
                point = (
                    int(self.prev_stable_point[0] * 0.7 + point[0] * 0.3),
                    int(self.prev_stable_point[1] * 0.7 + point[1] * 0.3),
                )

        self.pointer_history.append(point)
        xs = sorted(p[0] for p in self.pointer_history)
        ys = sorted(p[1] for p in self.pointer_history)
        mid = len(xs) // 2
        stable = (xs[mid], ys[mid])
        self.prev_stable_point = stable
        return stable

    def point_on_any_button(self, point: Tuple[int, int], buttons: List[dict]) -> bool:
        x, y = point
        for b in buttons:
            x1, y1, x2, y2 = b["rect"]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return True
        return False

    def fit_preview_frame(self, frame: np.ndarray) -> np.ndarray:
        src_h, src_w = frame.shape[:2]
        target_w, target_h = self.cfg.width, self.cfg.height
        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, int(src_w * scale))
        new_h = max(1, int(src_h * scale))
        interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interpolation)

        preview = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x_off = (target_w - new_w) // 2
        y_off = (target_h - new_h) // 2
        preview[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        self.frame_view = (x_off, y_off, new_w, new_h)
        return preview

    def landmark_to_screen(self, landmark) -> Tuple[int, int]:
        x_off, y_off, view_w, view_h = self.frame_view
        x = int(x_off + landmark.x * view_w)
        y = int(y_off + landmark.y * view_h)
        x = max(0, min(self.cfg.width - 1, x))
        y = max(0, min(self.cfg.height - 1, y))
        return (x, y)

    def is_ctrl_pressed(self) -> bool:
        if os.name == "nt":
            return bool(ctypes.windll.user32.GetKeyState(0x11) & 0x8000)
        return False

    def handle_keys(self, key: int, key_low: int, ctrl_pressed: bool) -> Optional[str]:
        if key in (ord("q"), 27):
            return "quit"
        if key_low in (ord("+"), ord("=")):
            return self.run_action("brush_up")
        if key_low in (ord("-"), ord("_")):
            return self.run_action("brush_down")
        if key_low == ord("u"):
            return self.run_action("undo")
        if key_low == ord("r"):
            return self.run_action("redo")
        if key_low == ord("c"):
            return self.run_action("clear")
        if key_low == ord("s"):
            return self.run_action("save")
        if key_low == ord("t"):
            return self.run_action("template")
        if key_low == ord("l"):
            return self.run_action("load")
        if key_low == ord("w"):
            self.active_tool = "eraser" if self.active_tool == "pen" else "pen"
            return f"Mode: {self.active_tool.upper()}"
        if key_low == ord("f"):
            return self.toggle_fullscreen()
        if key_low in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7"), ord("8"), ord("9"), ord("0")):
            key_char = chr(key_low)
            index = 9 if key_char == "0" else int(key_char) - 1
            self.active_color_index = index
            self.active_tool = "pen"
            return f"Color: {key_char}"
        if (ctrl_pressed and key_low in (ord("n"), ord("N"))) or key in self.CTRL_N_KEYS:
            return self.run_action("new_page")
        if (ctrl_pressed and key in self.RIGHT_ARROW_KEYS) or key in self.RIGHT_ARROW_KEYS:
            return self.run_action("next_page")
        if (ctrl_pressed and key in self.LEFT_ARROW_KEYS) or key in self.LEFT_ARROW_KEYS:
            return self.run_action("prev_page")
        return None

    def maybe_autosave(self) -> Optional[str]:
        now = time.time()
        if now - self.last_autosave < self.cfg.autosave_seconds:
            return None
        out = self.save_session(autosave=True)
        self.last_autosave = now
        return f"Autosaved: {out.name}"

    def windows_open(self) -> bool:
        for win in (WINDOW_NAME, CANVAS_NAME):
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False
        return True

    def toggle_fullscreen(self) -> str:
        self.fullscreen = not self.fullscreen
        if self.fullscreen and os.name == "nt":
            screen_w = ctypes.windll.user32.GetSystemMetrics(0)
            screen_h = ctypes.windll.user32.GetSystemMetrics(1)
            target_w = max(640, screen_w - 40)
            target_h = max(480, screen_h - 120)
            cv2.resizeWindow(WINDOW_NAME, target_w, target_h)
            cv2.resizeWindow(CANVAS_NAME, target_w, target_h)
        else:
            cv2.resizeWindow(WINDOW_NAME, self.cfg.width, self.cfg.height)
            cv2.resizeWindow(CANVAS_NAME, self.cfg.width, self.cfg.height)
        return "Fullscreen ON" if self.fullscreen else "Fullscreen OFF"

    def run(self) -> None:
        cap = cv2.VideoCapture(self.cfg.camera_index, cv2.CAP_DSHOW if os.name == "nt" else 0)
        if not cap.isOpened():
            print("Error: cannot open camera. Try --camera-index 1 or close other camera apps.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        window_flags = cv2.WINDOW_NORMAL
        if hasattr(cv2, "WINDOW_KEEPRATIO"):
            window_flags |= cv2.WINDOW_KEEPRATIO
        cv2.namedWindow(WINDOW_NAME, window_flags)
        cv2.namedWindow(CANVAS_NAME, window_flags)
        cv2.resizeWindow(WINDOW_NAME, self.cfg.width, self.cfg.height)
        cv2.resizeWindow(CANVAS_NAME, self.cfg.width, self.cfg.height)

        status = "Ready. Hover on top buttons to trigger actions."
        buttons = self.build_buttons()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    status = "Camera frame unavailable"
                    break

                frame = cv2.flip(frame, 1)
                preview = self.fit_preview_frame(frame)

                mp_frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(mp_frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = self.hands.process(rgb)

                draw_point = None
                pen_active = False

                if results and results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]
                    fingers = self.get_finger_states(hand)
                    non_thumb_open = sum(fingers[1:])
                    index_open = fingers[1] == 1
                    middle_open = fingers[2] == 1
                    ring_open = fingers[3] == 1
                    pinky_open = fingers[4] == 1

                    tip = hand.landmark[8]
                    draw_point = self.stabilize_point(self.landmark_to_screen(tip))
                    self.cursor_point = draw_point
                    cv2.circle(preview, draw_point, 8, (0, 250, 80), -1)

                    if non_thumb_open >= 4:
                        self.active_tool = "eraser"
                        pen_active = True
                        self.pen_gesture_start = None
                        self.undo_gesture_start = None
                    elif non_thumb_open == 0:
                        pen_active = False
                        self.pen_gesture_start = None
                        self.undo_gesture_start = None
                        self.end_stroke()
                    elif index_open and middle_open and not ring_open and not pinky_open:
                        now = time.time()
                        if self.undo_gesture_start is None:
                            self.undo_gesture_start = now
                        elif (
                            now - self.undo_gesture_start >= self.undo_hold_delay
                            and now - self.last_undo_gesture > self.undo_cooldown
                        ):
                            self.undo()
                            self.last_undo_gesture = now
                            status = "Undo (gesture)"
                            self.undo_gesture_start = None
                        pen_active = False
                        self.pen_gesture_start = None
                        self.end_stroke()
                    elif index_open and not middle_open and not ring_open and not pinky_open:
                        self.active_tool = "pen"
                        now = time.time()
                        if self.pen_gesture_start is None:
                            self.pen_gesture_start = now
                        pen_active = (now - self.pen_gesture_start) >= self.pen_ready_delay
                        if not pen_active:
                            remaining = max(0.0, self.pen_ready_delay - (now - self.pen_gesture_start))
                            status = f"Hold draw gesture: {remaining:.1f}s"
                    else:
                        pen_active = False
                        self.pen_gesture_start = None
                        self.undo_gesture_start = None
                        self.end_stroke()
                else:
                    self.cursor_point = None
                    self.pointer_history.clear()
                    self.prev_stable_point = None
                    self.pen_gesture_start = None
                    self.undo_gesture_start = None
                    self.end_stroke()

                if draw_point and self.point_on_any_button(draw_point, buttons):
                    action = self.process_hover_button(draw_point, buttons)
                    if action:
                        status = self.run_action(action)
                    self.end_stroke()
                elif draw_point and pen_active and draw_point[1] > self.ui_height:
                    self.add_point(draw_point)
                else:
                    self.end_stroke()

                auto_msg = self.maybe_autosave()
                if auto_msg:
                    status = auto_msg

                canvas = self.render_canvas(show_cursor=True)
                self.draw_ui(preview, status, buttons)

                cv2.imshow(WINDOW_NAME, preview)
                cv2.imshow(CANVAS_NAME, canvas)

                key = cv2.waitKeyEx(1)
                key_low = key & 0xFF
                ctrl_pressed = self.is_ctrl_pressed()
                key_msg = self.handle_keys(key, key_low, ctrl_pressed)
                if key_msg == "quit":
                    break
                if key_msg:
                    status = key_msg

                if not self.windows_open():
                    break

        except KeyboardInterrupt:
            pass
        finally:
            self.end_stroke()
            cap.release()
            cv2.destroyAllWindows()
            self.hands.close()


def parse_args() -> AppConfig:
    parser = argparse.ArgumentParser(description="Air Writing Canvas: gesture-powered real-world whiteboard")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--camera-width", type=int, default=960)
    parser.add_argument("--camera-height", type=int, default=540)
    parser.add_argument("--autosave-seconds", type=int, default=45)

    args = parser.parse_args()
    return AppConfig(
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        camera_width=max(640, args.camera_width),
        camera_height=max(480, args.camera_height),
        autosave_seconds=max(10, args.autosave_seconds),
    )


def main() -> None:
    cfg = parse_args()
    app = AirWritingCanvasApp(cfg)
    app.run()


if __name__ == "__main__":
    main()
