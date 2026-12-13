
import cv2
import numpy as np

from HandTrackingModule import HandDetector
from DrawingModule import DrawingEngine
from CanvasTools import CanvasTools
from InterfaceModule import Interface


WIDTH = 1280
HEIGHT = 720


def main():

    detector = HandDetector()
    drawing = DrawingEngine()
    tools = CanvasTools()
    interface = Interface()

    cap = cv2.VideoCapture(0)
    cap.set(3, WIDTH)
    cap.set(4, HEIGHT)

    canvas = np.zeros(
        (HEIGHT, WIDTH, 3), dtype=np.uint8
    )

    # Shared project settings
    settings = {
        "color": (255, 0, 255),
        "brush_size": 10,
        "eraser_size": 50,
        "brush_type": "pencil",
        "tool": "freehand",
        "symmetry": False,
        "mode": "drawing",
        "toolbar_height": 100,
        "action": None
    }

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.resize(frame, (WIDTH, HEIGHT))
            frame = cv2.flip(frame, 1)

            # Member 1: Hand tracking
            hand_data = detector.detect_hand(frame)

            # Member 4: Tool selection
            settings["action"] = None
            settings = interface.update(
                frame, hand_data, settings
            )

            # Member 2: Drawing engine
            canvas = drawing.update(
                canvas, hand_data, settings
            )

            # Member 3: Advanced canvas tools
            canvas = tools.update(
                canvas, hand_data, settings
            )

            # Combine drawing and webcam
            mask = np.any(canvas != 0, axis=2)
            frame[mask] = canvas[mask]

            # Member 4: Display interface
            frame = interface.draw(frame, settings)

            cv2.putText(
                frame,
                f"FPS: {hand_data['fps']}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                frame,
                f"Gesture: {hand_data['gesture'].upper()}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            cv2.imshow("AI Smart Whiteboard", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
