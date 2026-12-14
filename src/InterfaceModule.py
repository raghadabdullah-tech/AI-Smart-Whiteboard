import time
from pathlib import Path

import cv2
import numpy as np


WIDTH = 1280
TOOLBAR_HEIGHT = 100

HEADER_DIR = Path(__file__).resolve().parent.parent / "Header"

# (name, label) for the six drawing tools, left to right
TOOLS = [
    ("pencil", "Pencil"),
    ("marker", "Marker"),
    ("eraser", "Eraser"),
    ("line", "Line"),
    ("rectangle", "Rect"),
    ("circle", "Circle"),
]

# BGR. Black and white are left out on purpose: black is the empty canvas,
# and white would be invisible in the saved PNG (white background).
COLORS = [
    ("Magenta", (255, 0, 255)),
    ("Red", (40, 40, 230)),
    ("Orange", (0, 140, 255)),
    ("Yellow", (0, 225, 255)),
    ("Green", (60, 200, 60)),
    ("Cyan", (230, 210, 0)),
    ("Blue", (235, 120, 30)),
    ("Purple", (200, 60, 140)),
]

ACTIONS = [
    ("size_down", "Size -"),
    ("size_up", "Size +"),
    ("symmetry", "Mirror"),
    ("undo", "Undo"),
    ("redo", "Redo"),
    ("save", "Save"),
]


def build_buttons():
    """Button rectangles as (kind, name, x1, y1, x2, y2). Canva art must match these."""
    buttons = []

    for i, (name, _) in enumerate(TOOLS):
        x = 4 + i * 92
        buttons.append(("tool", name, x, 6, x + 88, 94))

    for i, (name, _) in enumerate(COLORS):
        x = 560 + (i % 4) * 50
        y = 2 + (i // 4) * 49
        buttons.append(("color", name, x, y, x + 47, y + 47))

    for i, (name, _) in enumerate(ACTIONS):
        x = 764 + i * 86
        buttons.append(("action", name, x, 6, x + 82, 94))

    return buttons


BUTTONS = build_buttons()


def put_centered(img, text, cx, y, scale=0.5, color=(235, 235, 235), thickness=1):
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
    cv2.putText(img, text, (cx - width // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_icon(img, name, cx, cy):
    c = (235, 235, 235)
    aa = cv2.LINE_AA

    def poly(points, fill=False):
        pts = np.array([(cx + x, cy + y) for x, y in points], np.int32)
        if fill:
            cv2.fillPoly(img, [pts], c, aa)
        else:
            cv2.polylines(img, [pts], True, c, 2, aa)

    def line(a, b, t=2):
        cv2.line(img, (cx + a[0], cy + a[1]), (cx + b[0], cy + b[1]), c, t, aa)

    if name == "pencil":
        poly([(-14, 14), (-11, 4), (8, -15), (15, -8), (-4, 11)])
        poly([(-14, 14), (-11, 7), (-7, 11)], True)
    elif name == "marker":
        poly([(-8, 6), (7, -14), (15, -8), (0, 12)])
        poly([(-8, 6), (0, 12), (-9, 14), (-13, 11)], True)
    elif name == "eraser":
        poly([(-16, 4), (-1, -13), (15, -1), (2, 14), (-7, 14)])
        line((-8, -5), (8, 8))
    elif name == "line":
        line((-14, 13), (14, -13), 3)
    elif name == "rectangle":
        poly([(-17, -12), (17, -12), (17, 12), (-17, 12)])
    elif name == "circle":
        cv2.circle(img, (cx, cy), 15, c, 2, aa)
    elif name == "size_down":
        line((-12, 0), (12, 0), 3)
    elif name == "size_up":
        line((-12, 0), (12, 0), 3)
        line((0, -12), (0, 12), 3)
    elif name == "symmetry":
        line((0, -16), (0, 16), 1)
        poly([(-5, -10), (-5, 10), (-17, 10)])
        poly([(5, -10), (5, 10), (17, 10)], True)
    elif name in ("undo", "redo"):
        s = 1 if name == "undo" else -1
        cv2.ellipse(img, (cx, cy + 3), (13, 12), 0, 180, 360, c, 2, aa)
        line((13 * s, 3), (13 * s, 10))
        poly([(-19 * s, 2), (-7 * s, 2), (-13 * s, 12)], True)
    elif name == "save":
        line((0, -15), (0, 4), 3)
        poly([(-8, -1), (8, -1), (0, 9)], True)
        line((-15, 8), (-15, 15))
        line((-15, 15), (15, 15))
        line((15, 15), (15, 8))


def render_header(selected_tool):
    """Built-in header art, used when there is no PNG for this tool."""
    header = np.full((TOOLBAR_HEIGHT, WIDTH, 3), (38, 30, 28), np.uint8)
    labels = dict(TOOLS + ACTIONS)
    colors = dict(COLORS)

    for kind, name, x1, y1, x2, y2 in BUTTONS:
        if kind == "color":
            cv2.rectangle(header, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), colors[name], cv2.FILLED)
            continue

        fill = (140, 90, 50) if name == selected_tool else (62, 50, 46)
        cv2.rectangle(header, (x1, y1), (x2, y2), fill, cv2.FILLED)
        draw_icon(header, name, (x1 + x2) // 2, y1 + 34)
        put_centered(header, labels[name], (x1 + x2) // 2, y2 - 10)

    return header


class Interface:

    ACTION_DWELL = 0.35    # seconds of hovering before an action button fires
    REPEAT_EVERY = 0.35    # size buttons keep stepping while held
    CLEAR_HOLD = 2.0       # matches HandTrackingModule's open-palm time
    MIN_SIZE, MAX_SIZE = 2, 40
    MIN_ERASER, MAX_ERASER = 20, 150

    def __init__(self):
        self.headers = {name: self.load_header(name) for name, _ in TOOLS}

        self.hand = None
        self.hovered = None
        self.hover_since = 0
        self.last_fire = None

        self.flash = None          # (button, end time)
        self.message = ""
        self.message_until = 0
        self.palm_since = None
        self.cleared = False

    def load_header(self, name):
        image = cv2.imread(str(HEADER_DIR / f"{name}.png"))
        if image is None:
            return render_header(name)
        return cv2.resize(image, (WIDTH, TOOLBAR_HEIGHT))

    # ---------- state ----------

    @staticmethod
    def current_tool(settings):
        if settings["tool"] == "freehand":
            return settings["brush_type"]
        return settings["tool"]

    def notify(self, text):
        self.message = text
        self.message_until = time.monotonic() + 1.5

    def button_at(self, x, y):
        for button in BUTTONS:
            _, _, x1, y1, x2, y2 = button
            if x1 <= x <= x2 and y1 <= y <= y2:
                return button
        return None

    def update(self, frame, hand_data, settings):
        now = time.monotonic()
        self.hand = hand_data
        gesture = hand_data["gesture"]

        settings["toolbar_height"] = TOOLBAR_HEIGHT
        settings["mode"] = "selection" if gesture == "select" else "drawing"

        self.track_clear(gesture, now)

        button = None
        if hand_data["detected"] and gesture == "select":
            button = self.button_at(hand_data["x"], hand_data["y"])

        entered = button != self.hovered
        if entered:
            self.hovered = button
            self.hover_since = now
            self.last_fire = None

        if button is None:
            return settings

        kind, name = button[0], button[1]

        if kind == "tool":
            if entered:
                self.select_tool(name, settings)
                self.press(button, now)

        elif kind == "color":
            if entered:
                settings["color"] = dict(COLORS)[name]
                # picking a colour while erasing returns to the pencil
                if self.current_tool(settings) == "eraser":
                    self.select_tool("pencil", settings)
                self.press(button, now)
                self.notify(f"Colour: {name}")

        elif now - self.hover_since >= self.ACTION_DWELL:
            repeatable = name in ("size_down", "size_up")
            first = self.last_fire is None
            if first or (repeatable and now - self.last_fire >= self.REPEAT_EVERY):
                self.last_fire = now
                self.press(button, now)
                self.run_action(name, settings)

        return settings

    def select_tool(self, name, settings):
        if name in ("pencil", "marker"):
            settings["tool"] = "freehand"
            settings["brush_type"] = name
        else:
            settings["tool"] = name
            settings["brush_type"] = "pencil"
        self.notify(f"Tool: {dict(TOOLS)[name]}")

    def run_action(self, name, settings):
        if name in ("size_down", "size_up"):
            sign = 1 if name == "size_up" else -1
            if self.current_tool(settings) == "eraser":
                size = settings["eraser_size"] + sign * 10
                settings["eraser_size"] = min(self.MAX_ERASER, max(self.MIN_ERASER, size))
                self.notify(f"Eraser size: {settings['eraser_size']}")
            else:
                size = settings["brush_size"] + sign * 2
                settings["brush_size"] = min(self.MAX_SIZE, max(self.MIN_SIZE, size))
                self.notify(f"Thickness: {settings['brush_size']}")

        elif name == "symmetry":
            settings["symmetry"] = not settings["symmetry"]
            self.notify("Mirror on (pencil, marker, eraser)"
                        if settings["symmetry"] else "Mirror off")

        else:
            # undo / redo / save are carried out by CanvasTools
            settings["action"] = name
            self.notify({"undo": "Undo", "redo": "Redo", "save": "Saved to outputs folder"}[name])

    def press(self, button, now):
        self.flash = (button, now + 0.2)

    def track_clear(self, gesture, now):
        if gesture == "clear":
            self.cleared = True
            self.palm_since = None
            self.notify("Canvas cleared")
        elif gesture == "open_palm":
            if self.palm_since is None and not self.cleared:
                self.palm_since = now
        else:
            self.palm_since = None
            self.cleared = False

    # ---------- drawing ----------

    def draw(self, frame, settings):
        now = time.monotonic()
        tool = self.current_tool(settings)
        width = frame.shape[1]

        frame[:TOOLBAR_HEIGHT] = self.headers[tool]

        self.draw_highlights(frame, settings, tool, now)

        if settings["symmetry"]:
            for y in range(TOOLBAR_HEIGHT + 5, frame.shape[0] - 45, 24):
                cv2.line(frame, (width // 2, y), (width // 2, y + 12), (200, 200, 200), 1)

        self.draw_cursor(frame, settings, tool)
        self.draw_status(frame, settings, tool)

        if now < self.message_until:
            self.draw_message(frame, self.message, TOOLBAR_HEIGHT + 35)

        if self.palm_since is not None:
            progress = min(1.0, (now - self.palm_since) / self.CLEAR_HOLD)
            self.draw_message(frame, "Hold to clear", TOOLBAR_HEIGHT + 80)
            x = width // 2 - 100
            cv2.rectangle(frame, (x, 195), (x + 200, 205), (60, 60, 60), cv2.FILLED)
            cv2.rectangle(frame, (x, 195), (x + int(200 * progress), 205), (0, 200, 255), cv2.FILLED)

        return frame

    def draw_highlights(self, frame, settings, tool, now):
        colors = dict(COLORS)

        for button in BUTTONS:
            kind, name, x1, y1, x2, y2 = button

            selected = (
                (kind == "tool" and name == tool)
                or (kind == "color" and colors[name] == tuple(settings["color"]))
                or (name == "symmetry" and settings["symmetry"])
            )
            if selected:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)

            if button == self.hovered:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                # dwell bar on action buttons
                if kind == "action" and self.last_fire is None:
                    progress = min(1.0, (now - self.hover_since) / self.ACTION_DWELL)
                    cv2.rectangle(frame, (x1, y2 - 5), (x1 + int((x2 - x1) * progress), y2), (0, 255, 255), cv2.FILLED)

        if self.flash and now < self.flash[1]:
            _, _, x1, y1, x2, y2 = self.flash[0]
            roi = frame[y1:y2, x1:x2]
            roi[:] = cv2.addWeighted(roi, 0.5, np.full_like(roi, 255), 0.5, 0)

    def draw_cursor(self, frame, settings, tool):
        hand = self.hand
        if not hand or not hand["detected"]:
            return

        point = (hand["x"], hand["y"])

        if hand["gesture"] == "select":
            cv2.circle(frame, point, 14, (0, 255, 255), 2, cv2.LINE_AA)
        elif point[1] >= TOOLBAR_HEIGHT:

            if tool == "eraser":
                cv2.circle(frame, point, max(1, settings["eraser_size"] // 2), (255, 255, 255), 2, cv2.LINE_AA)
            else:
                size = settings["brush_size"] * (2 if tool == "marker" else 1)
                cv2.circle(frame, point, max(3, size // 2 + 2), tuple(settings["color"]), 2, cv2.LINE_AA)

    def draw_status(self, frame, settings, tool):
        height, width = frame.shape[:2]
        top = height - 40

        bar = frame[top:height]
        bar[:] = (bar * 0.25).astype(np.uint8)

        gesture = self.hand["gesture"] if self.hand else "none"
        mode = {"draw": "Erasing" if tool == "eraser" else "Drawing",
                "select": "Selecting",
                "open_palm": "Clearing",
                "clear": "Clearing"}.get(gesture, "Paused")

        color = tuple(settings["color"])
        color_name = next((n for n, c in COLORS if c == color), "Custom")
        size = settings["eraser_size"] if tool == "eraser" else settings["brush_size"]

        cv2.rectangle(frame, (16, top + 9), (38, top + 31), color, cv2.FILLED)
        cv2.rectangle(frame, (16, top + 9), (38, top + 31), (255, 255, 255), 1)

        fields = [
            (50, color_name),
            (200, f"Brush: {dict(TOOLS)[tool]}"),
            (400, f"Thickness: {size}"),
            (600, f"Mode: {mode}"),
            (830, f"Mirror: {'On' if settings['symmetry'] else 'Off'}"),
            (1000, f"FPS: {self.hand['fps'] if self.hand else 0}"),
            (width - 120, "Q: quit"),
        ]
        for x, text in fields:
            cv2.putText(frame, text, (x, top + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

    def draw_message(self, frame, text, y):
        cx = frame.shape[1] // 2
        half = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] // 2 + 16
        cv2.rectangle(frame, (cx - half, y - 26), (cx + half, y + 12),(38, 30, 28), cv2.FILLED)
        put_centered(frame, text, cx, y, 0.7, (255, 255, 255), 2)
