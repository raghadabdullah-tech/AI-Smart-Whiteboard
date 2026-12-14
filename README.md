
# AI Smart Whiteboard


## Setup

Open the project in VS Code and run these commands in CMD:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python src/main.py

## Project Structure

```text
AI-Smart-Whiteboard-main/
├── Header/
│   ├── circle.png
│   ├── eraser.png
│   ├── line.png
│   ├── marker.png
│   ├── pencil.png
│   ├── rectangle.png
│   └── .gitkeep                 # Currently unused
├── models/
│   └── hand_landmarker.task     # MediaPipe hand tracking model
├── outputs/                     # Saved drawings
│   └── .gitkeep
├── src/
│   ├── CanvasTools.py           # Undo, redo, clear, mirror and save
│   ├── DrawingModule.py         # Freehand, shapes and eraser
│   ├── HandTrackingModule.py    # Hand detection and gestures
│   ├── InterfaceModule.py       # Toolbar, status bar and feedback
│   ├── main.py                  # Entry point
│   └── make_header.py           # Generates placeholder toolbar images
├── .gitignore
├── README.md
└── requirements.txt
```
##  Member Contribution

- HandTrackingModule.py — Raghad Abdallah
- DrawingModule.py — Nourhan Ismail
- CanvasTools.py — Sedra Albasha
- InterfaceModule.py — Sedra Alramadan


## Gestures

- Index finger: Draw
- Index + middle fingers: Select
- Closed fist: Pause
- Open palm for 2 seconds: Clear


## Important Notes

- Camera and canvas size: 1280 x 720.
- Toolbar height: 100 pixels.
- Colors are in BGR format.
- Press Q to close the camera.
- Drawings are saved to `outputs/`..


