Vayu Lekhak - Gesture Whiteboard
================================

Vayu Lekhak is a hand-gesture whiteboard made with OpenCV + MediaPipe.
You can draw in air, erase, switch templates, save sessions, and export pages.

It is designed to be simple to use for class demos, interviews, and quick notes.

Features
--------
- Hand-tracked drawing with smooth pointer
- Eraser mode with larger eraser size
- Undo / redo
- Template backgrounds:
  - Blank
  - Ruled
  - Grid
- Multi-page whiteboard
- Autosave session
- Export current page as PNG
- Number-based color selection (`1..9, 0`)

Requirements
------------
- Python 3.10+
- `opencv-python`
- `mediapipe`
- `numpy`

Install
-------
```bash
pip install opencv-python mediapipe numpy
```

Run
---
```bash
python vayu-lekhak.py
```

Optional arguments:
```bash
python vayu-lekhak.py --camera-index 0 --width 960 --height 640 --camera-width 960 --camera-height 540 --autosave-seconds 45
```

How Gestures Work
-----------------
- `Only index finger up`: draw (writing starts after ~1 second hold)
- `Open palm`: eraser mode
- `Fist`: pen up (stop writing)
- `Index + middle finger`: undo gesture (must be held briefly to avoid accidental undo)

Color Selection (Keyboard)
--------------------------
Use number keys to choose color quickly:

- `1`: Orange (default)
- `2`: Blue
- `3`: Green
- `4`: Red
- `5`: Yellow
- `6`: Violet
- `7`: Pink
- `8`: Brown
- `9`: White
- `0`: Black

You will also see a small numbered color legend on screen.

Top Toolbar Buttons (Hover)
---------------------------
Hover your pointer on a button to trigger it:
- `CLEAR`
- `UNDO`
- `REDO`
- `SAVE` (export current page PNG)
- `SESSION` (save full session)
- `LOAD` (load latest session)
- `TEMPLATE`
- `-` and `+` (brush size)

Important:
- Button re-trigger has a 1-second delay to prevent accidental multiple clicks.

Keyboard Shortcuts
------------------
- `q` or `Esc`: quit
- `+` / `-`: brush size up/down
- `u` / `r`: undo / redo
- `c`: clear current page
- `s`: export current page PNG
- `l`: load latest session
- `t`: change template
- `w`: toggle pen/eraser
- `f`: toggle large window mode
- `Ctrl + N`: new page
- `Right Arrow`: next page
- `Left Arrow`: previous page

Output Folders
--------------
- `exports/`: exported PNG files
- `sessions/`: saved sessions (`session.json` + page images)

Notes for Best Tracking
-----------------------
- Use good lighting on your hand.
- Keep your hand clearly visible and not too close to camera.
- Use a stable camera position.
- If camera does not open, try another index:
  - `python vayu-lekhak.py --camera-index 1`
