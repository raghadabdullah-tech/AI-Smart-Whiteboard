import cv2
import numpy as np
import os
import time
from pathlib import Path


class CanvasTools:

    def __init__(self):

        # The last version of the canvas (updated when a stroke ends)
        self.current = None

        # History lists
        self.undo_stack = []
        self.redo_stack = []
        self.max_history = 20

        # Used to detect when a stroke ends
        self.was_drawing = False

        # Canvas from the previous frame (used for symmetry)
        self.prev_canvas = None

    def update(self, canvas, hand_data, settings): # runs every frame

        # First frame: set up the starting state
        if self.current is None:
            self.current = canvas.copy()
            self.prev_canvas = canvas.copy()

        gesture = hand_data["gesture"]
        action = settings["action"]

        is_drawing = (
            hand_data["detected"] and gesture == "draw" and settings["mode"] == "drawing"
        )

        # Symmetry (shapes are not mirrored)
        if is_drawing and settings["symmetry"] and settings["tool"] not in ["circle", "rectangle", "line"]:
            self.mirror_new_pixels(canvas)

        # History
        # if the stroke just ended, save it
        if self.was_drawing and not is_drawing: # were drawing before, but not now
            if not np.array_equal(canvas, self.current):
                self.save_history()
                self.current = canvas.copy()

        self.was_drawing = is_drawing

        # Clear
        if gesture == "clear":
            if np.any(canvas): # True if there is anything on the canvas.
                self.save_history()
                canvas[:] = 0
                self.current = canvas.copy()

        # Undo
        if action == "undo" and not is_drawing:
            if len(self.undo_stack) > 0: # If undo was requested (not in the middle of a stroke), and the undo pile is not empty
                self.redo_stack.append(self.current.copy())
                self.current = self.undo_stack.pop()
                canvas[:] = self.current
        # Redo
        elif action == "redo" and not is_drawing:
            if len(self.redo_stack) > 0:
                self.undo_stack.append(self.current.copy())
                self.current = self.redo_stack.pop()
                canvas[:] = self.current
        # Save
        elif action == "save":
            self.save_png(canvas)

        # Remember this frame for the next one
        self.prev_canvas = canvas.copy()

        return canvas

    # Save history
    def save_history(self):
        # Put the current state in the undo list
        self.undo_stack.append(self.current.copy())

        # Keep the list small to save memory
        if len(self.undo_stack) > self.max_history:
            self.undo_stack.pop(0)

        # A new action makes the old redo list invalid
        self.redo_stack.clear()


    def mirror_new_pixels(self, canvas):
        # Pixels that changed since the last frame = what was just drawn
        changed = np.any(canvas != self.prev_canvas, axis=2)

        # Flip the canvas
        flipped = canvas[:, ::-1].copy()

        # Copy the new pixels to the mirrored position
        mirror_mask = changed[:, ::-1]
        canvas[mirror_mask] = flipped[mirror_mask]

    # Save as png
    def save_png(self, canvas):
        # White background
        image = np.full(canvas.shape, 255, dtype=np.uint8)
        drawn = np.any(canvas != 0, axis=2)
        image[drawn] = canvas[drawn]

        # outputs/ folder in the project root
        folder = Path(__file__).resolve().parent.parent / "outputs"
        os.makedirs(folder, exist_ok=True)

        name = "drawing_" + time.strftime("%Y%m%d_%H%M%S") + ".png"
        path = folder / name

        cv2.imwrite(str(path), image)
        print("Saved:", path)
