# Image Processing – Lab 4

Rock-Paper-Scissors hand-gesture game using MediaPipe, with the **movement gate** from the lab 3 Exo2 exercise.

The game code comes from [`yz89089/rps-mediapipe`](https://github.com/yz89089/rps-mediapipe) (accessed 09 Dec 2026), unchanged except the spots marked `(added)` in the source header: instead of locking the player's gesture when the countdown reaches 0 (which can catch a hand still moving into place), the frame difference (`cv2.absdiff`) measures movement in the video — the choice is only locked once the image stops changing. The SPACE key is no longer needed; games run by themselves and the 3 s countdown acts as the timeout between two games.

## Files

| File | Description |
| --- | --- |
| `starter-Game.py` | The game (MediaPipe hand tracking + movement gate) |
| `report.tex` / `report.pdf` | Lab 4 report (source / compiled) |
| `requirements.txt` | Pinned dependencies |

## Run

```powershell
# create the venv once
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# run the game (MediaPipe 0.10.x is required: the game uses
# mediapipe.solutions.hands, removed in MediaPipe 1.x)
.\.venv\Scripts\python.exe starter-Game.py
```

Each game: 3 s countdown → show your sign and hold it → when the image stops moving, both choices reveal at once. `ESC` quits, `R` restarts the match.

Every run is also recorded to `recording_<date>_<time>.mp4` (written by `cv2.VideoWriter` in `show()`), so you get the exact OpenCV output without any screen-recording software.

## AI disclosure

The game is the repo's code copied from the link above; the header and the spots marked `(added)` were written with OpenCode (model MiMo-V2.6-Pro), following the lab 1–3 exercises.
