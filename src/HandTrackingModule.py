
import cv2
import mediapipe as mp
import time
import math
from pathlib import Path


class HandDetector:

    def __init__(self):

        model_path = (
            Path(__file__).resolve().parent.parent
            / "models" / "hand_landmarker.task"
        )

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(model_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1
        )

        self.detector = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

        self.connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17)
        ]

        self.prev_time = time.monotonic()
        self.last_timestamp = -1
        self.smooth_x = None
        self.smooth_y = None
        self.smoothing = 0.4

        self.palm_start = None
        self.clear_triggered = False

    def distance(self, p1, p2):
        return math.hypot(
            p1[0] - p2[0],
            p1[1] - p2[1]
        )

    def fingers_up(self, lmList):

        fingers = []

        # Thumb detection
        thumb_distance = self.distance(
            lmList[4], lmList[9]
        )

        thumb_joint_distance = self.distance(
            lmList[3], lmList[9]
        )

        fingers.append(
            int(thumb_distance > thumb_joint_distance * 1.15)
        )

        # Other four fingers
        for tip in [8, 12, 16, 20]:
            fingers.append(
                int(lmList[tip][1] < lmList[tip - 2][1])
            )

        return fingers

    def detect_hand(self, img, draw=True):

        current_time = time.monotonic()
        elapsed = current_time - self.prev_time
        fps = 1 / elapsed if elapsed > 0 else 0
        self.prev_time = current_time

        imgRGB = cv2.cvtColor(
            img, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imgRGB
        )

        timestamp = max(
            time.monotonic_ns() // 1000000,
            self.last_timestamp + 1
        )

        self.last_timestamp = timestamp

        result = self.detector.detect_for_video(
            mp_image, timestamp
        )

        hand_data = {
            "detected": False,
            "x": None,
            "y": None,
            "gesture": "none",
            "fingers": [0, 0, 0, 0, 0],
            "fps": round(fps, 1),
            "pinch_distance": None,
            "pinching": False
        }

        if not result.hand_landmarks:

            self.smooth_x = None
            self.smooth_y = None
            self.palm_start = None
            self.clear_triggered = False

            return hand_data

        hand = result.hand_landmarks[0]

        h, w, _ = img.shape

        lmList = []

        for lm in hand:
            cx = int(lm.x * w)
            cy = int(lm.y * h)
            lmList.append((cx, cy))

        if draw:

            for start, end in self.connections:
                cv2.line(
                    img, lmList[start], lmList[end],
                    (255, 255, 255), 2
                )

            for cx, cy in lmList:
                cv2.circle(
                    img, (cx, cy), 5,
                    (0, 255, 0), cv2.FILLED
                )

        fingers = self.fingers_up(lmList)

        x, y = lmList[8]

        # Finger position smoothing
        if self.smooth_x is None:
            self.smooth_x = x
            self.smooth_y = y
        else:
            self.smooth_x += self.smoothing * (
                x - self.smooth_x
            )
            self.smooth_y += self.smoothing * (
                y - self.smooth_y
            )

        x = max(0, min(w - 1, int(self.smooth_x)))
        y = max(0, min(h - 1, int(self.smooth_y)))

        gesture = "pause"

        # Drawing mode
        if fingers[1:] == [1, 0, 0, 0]:
            gesture = "draw"

        # Selection mode
        elif fingers[1:] == [1, 1, 0, 0]:
            gesture = "select"

        # Open palm
        elif fingers == [1, 1, 1, 1, 1]:

            gesture = "open_palm"

            if self.palm_start is None:
                self.palm_start = current_time

            hold_time = current_time - self.palm_start

            if hold_time >= 2 and not self.clear_triggered:
                gesture = "clear"
                self.clear_triggered = True

        if fingers != [1, 1, 1, 1, 1]:
            self.palm_start = None
            self.clear_triggered = False

        # Pinch detection
        pinch_distance = self.distance(
            lmList[4], lmList[8]
        )

        palm_size = self.distance(
            lmList[0], lmList[9]
        )

        pinching = (
            palm_size > 0
            and pinch_distance < palm_size * 0.25
        )

        hand_data.update({
            "detected": True,
            "x": x,
            "y": y,
            "gesture": gesture,
            "fingers": fingers,
            "pinch_distance": round(pinch_distance, 1),
            "pinching": pinching
        })

        if draw:
            cv2.circle(
                img, (x, y), 10,
                (255, 0, 255), cv2.FILLED
            )

        return hand_data

    def close(self):
        self.detector.close()


# Independent testing
def main():

    detector = HandDetector()

    cap = cv2.VideoCapture(0)

    cap.set(3, 1280)
    cap.set(4, 720)

    try:

        while True:

            success, img = cap.read()

            if not success:
                break

            img = cv2.resize(img, (1280, 720))
            img = cv2.flip(img, 1)

            hand_data = detector.detect_hand(img)

            cv2.putText(
                img,
                "FPS: " + str(hand_data["fps"]),
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                img,
                "Fingers: " + str(hand_data["fingers"]),
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.putText(
                img,
                "Mode: " + hand_data["gesture"].upper(),
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2
            )

            if detector.palm_start is not None:

                hold = min(
                    2, time.monotonic() - detector.palm_start
                )

                cv2.putText(
                    img,
                    f"Clear: {hold:.1f}/2 seconds",
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2
                )

            if hand_data["pinching"]:
                cv2.putText(
                    img, "Pinch detected",
                    (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 0, 255), 2
                )

            cv2.imshow("AI Smart Whiteboard", img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

