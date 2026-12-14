import cv2
import numpy as np


class DrawingEngine:

    def __init__(self):

        #first part tracks the index by previous position so it connects points and creates lines
        self.prev_x = None
        self.prev_y = None

        #starting point for a shape & shape before preview
        self.shape_start = None
        self.shape_base = None

        self.previous_tool = None


    def update(self, canvas, hand_data, settings):

        detected = hand_data["detected"]
        gesture = hand_data["gesture"]

        if not detected:
            self.reset_drawing()
            return canvas

        x = hand_data["x"]
        y = hand_data["y"]

        # keeps track of drawing area boundaries
        height, width = canvas.shape[:2]

        toolbar_height = settings["toolbar_height"]

        if y is None or x is None:
            self.reset_drawing()
            return canvas

        if y < toolbar_height or y >= height:
            self.reset_drawing()
            return canvas

        if x < 0 or x >= width:
            self.reset_drawing()
            return canvas

        # drawing must only happen in draw setting (to allow for erasers and so on)
        # stops when gestures are not detected.
        if settings["mode"] != "drawing":
            self.reset_drawing()
            return canvas

        if gesture != "draw":

            self.shape_start = None
            self.shape_base = None

            self.reset_drawing()
            return canvas

        tool = settings["tool"]
        brush_type = settings["brush_type"]

        
        current_tool = (
            "eraser" if tool == "eraser" or brush_type == "eraser"
            else tool + "_" + brush_type
        )

        if current_tool != self.previous_tool:
            self.prev_x = None
            self.prev_y = None
            self.shape_start = None
            self.shape_base = None
            self.previous_tool = current_tool

        if tool == "eraser" or brush_type == "eraser":

            self.erase(
                canvas,
                x,
                y,
                settings["eraser_size"]
            )

        elif tool in ["circle", "rectangle", "line"]:

            self.draw_shape(
                canvas,
                x,
                y,
                tool,
                settings
            )

        elif tool == "freehand":

            self.draw_freehand(
                canvas,
                x,
                y,
                settings
            )

        return canvas

    def draw_freehand(self, canvas, x, y, settings):

        color = tuple(settings["color"])
        size = max(1, int(settings["brush_size"]))
        brush_type = settings["brush_type"]

        # First point of a new stroke
        if self.prev_x is None:

            if brush_type == "pencil":
                radius = max(1, size // 4)
            else:
                radius = max(1, (size * 3) // 2)

            cv2.circle(
                canvas,
                (x, y),
                radius,
                color,
                cv2.FILLED
                )

        else:

            self.draw_brush(
                canvas,
                (self.prev_x, self.prev_y),
                (x, y),
                color,
                size,
                brush_type
            )

        # Store current position
        self.prev_x = x
        self.prev_y = y


    # for brush types we only have pencil & markers because a highlighter is far too complicated
    # it needs the whole drawing board to be seperated into "layers" for transparency.

    def draw_brush(self, canvas, start, end, color, size, brush_type):

        if brush_type == "pencil":

            thickness = max(1, size // 2)

            cv2.line(
                canvas,
                start,
                end,
                color,
                thickness,
                cv2.LINE_8
            )

        elif brush_type == "marker":

            thickness = size * 3

            cv2.line(
                canvas,
                start,
                end,
                color,
                thickness,
                cv2.LINE_AA
            )

            radius = max(1, thickness // 2)

            cv2.circle(canvas, start, radius, color, cv2.FILLED)
            cv2.circle(canvas, end, radius, color, cv2.FILLED)

    def erase(self, canvas, x, y, size):

        size = max(1, int(size))

        # Erase at the current position
        if self.prev_x is None:

            cv2.circle(
                canvas,
                (x, y),
                max(1, size // 2),
                (0, 0, 0),
                cv2.FILLED
            )

        else:

            # Erase continuously between positions
            cv2.line(
                canvas,
                (self.prev_x, self.prev_y),
                (x, y),
                (0, 0, 0),
                size,
                cv2.LINE_AA
            )

        self.prev_x = x
        self.prev_y = y

    def draw_shape(self, canvas, x, y, shape, settings):

        color = tuple(settings["color"])
        size = max(1, int(settings["brush_size"]))

        # First position: save starting point
        if self.shape_start is None:

            self.shape_start = (x, y)

            # Save original canvas for shape previews
            self.shape_base = canvas.copy()

            return canvas

        # Restore canvas before drawing the next preview
        canvas[:] = self.shape_base

        start_x, start_y = self.shape_start

        # Draw rectangle
        if shape == "rectangle":

            cv2.rectangle(
                canvas,
                (start_x, start_y),
                (x, y),
                color,
                size,
                cv2.LINE_AA
            )

        # Draw circle
        elif shape == "circle":

            radius = int(
                np.hypot(
                    x - start_x,
                    y - start_y
                )
            )

            cv2.circle(
                canvas,
                (start_x, start_y),
                radius,
                color,
                size,
                cv2.LINE_AA
            )

        # Draw straight line
        elif shape == "line":

            cv2.line(
                canvas,
                (start_x, start_y),
                (x, y),
                color,
                size,
                cv2.LINE_AA
            )

        return canvas


    def reset_drawing(self):

        self.prev_x = None
        self.prev_y = None

        self.shape_start = None
        self.shape_base = None
