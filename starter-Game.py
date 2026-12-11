# Rock-Paper-Scissors with MediaPipe - GitHub game + movement gate.
#
# SOURCE (the game code below is this repository's starter-Game.py, unchanged
# except the spots marked "(added)"):
#   https://github.com/yz89089/rps-mediapipe
#   (accessed 09 Dec 2026)
#
# (added) THE MOVEMENT GATE (lab 3 Exo2 of the course, code below):
#   the repo locks the player's gesture when the countdown reaches 0, which
#   can read a hand still moving into place. Now the frame difference
#   (cv2.absdiff between two frames) measures the movement of the video: the
#   choice is only locked when the image stops changing ("the player made a
#   choice" = moved, then froze on a stable gesture). The SPACE key is not
#   needed anymore: the games run by themselves, the 3 s countdown is the
#   timeout between two games. Everything else - the countdown, the
#   synchronized reveal, the scoring, the animations - is the repo's code.
#
# HOW TO RUN:
#   .\.venv\Scripts\python.exe starter-Game.py
#   (MediaPipe 0.10.x in the venv: the repo uses mediapipe.solutions.hands,
#    which was removed in MediaPipe 1.x)
#   Each game: 3 s countdown -> show your sign and hold it -> the image stops
#   moving -> both choices reveal at once. ESC quits, R restarts the match.
#
# AI DISCLOSURE: the game is the repo's code copied from the link above; the
# header and the spots marked "(added)" were written with OpenCode
# (model MiMo-V2.6-Pro), following the lab 1-3 exercises.

import cv2 
import time
import random
import mediapipe as mp

import numpy as np  # (added) the lab 3 code below needs numpy

# -----------------------
# (added) LAB 3 EXO2 CODE (frame difference / movement detection).
# Kept exactly as written in class (it used to be a separate file
# motion.py; everything is in this one file now). The game calls
# moving_pixels() every frame further below.
# -----------------------
# Kernel for the dilation operation, created once:
k = np.ones((3, 3), np.uint8)

# Minimum blob area (in pixels) kept on the binary image.
# Small specks below this are considered noise. Lab 3 Exo2 uses 300; here it
# is 1500 because the webcam sensor noise survives the blur and would read as
# movement (measured: noise ratio 0.026 with 300, 0.000 with 1500, while a
# moving hand gives ~0.09). Tune to your camera/scene.
MIN_AREA = 1500

# Threshold applied to the difference image:
THRESH = 15


def moving_pixels(t0, t1):
    # Lab 3 Exo2: difference between the two frames.
    d = cv2.absdiff(t1, t0)
    grey = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)

    # Blur to remove noise, then binary threshold:
    blur = cv2.GaussianBlur(grey, (3, 3), 0)
    ret, th = cv2.threshold(blur, THRESH, 255, cv2.THRESH_BINARY)

    # Remove small isolated blobs (noise) before dilating.
    # Dilation would otherwise grow them into bigger, harder-to-ignore areas.
    num, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    clean = np.zeros_like(th)
    for i in range(1, num):  # label 0 is the background
        if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
            clean[labels == i] = 255

    # Dilate so that boundaries are easier to find:
    dilated = cv2.dilate(clean, k, iterations=2)

    contours, hierarchy = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Fraction of pixels that moved (0.0 = the movement is null).
    ratio = float(np.count_nonzero(dilated)) / dilated.size
    return ratio, contours

# -----------------------
# Config
# -----------------------
COUNTDOWN_SEC = 3            # countdown time every match
WIN_SCORE = 2                # 3 matches 2 wins
SHOW_RESULT_SEC = 1.5        # time to show win/lose/draw result
FPS_TEXT_POS = (10, 30)

# (added) movement gate - lab 3 (see the code above): frame difference -----
MVT_EPS = 0.002        # movement ratio under this = the image is constant
STILL_FRAMES = 10      # constant this many frames in a row = the player froze
STABLE_FRAMES = 3      # same gesture this many frames in a row = a real choice
CAPTURE_TIMEOUT_S = 8  # lock the choice anyway if the scene never goes still

prev_frame = None
moved = False
still = 0
last_gesture = None
gesture_count = 0


def reset_motion():
    global prev_frame, moved, still, last_gesture, gesture_count
    prev_frame = None
    moved = False
    still = 0
    last_gesture = None
    gesture_count = 0


def update_motion(frame):
    """Lab 3: frame difference -> contours of what moved + the mvt state."""
    global prev_frame, moved, still
    contours = []
    if prev_frame is not None:
        ratio, contours = moving_pixels(prev_frame, frame)
        if ratio >= MVT_EPS:
            moved = True
            still = 0
        else:
            still += 1
    prev_frame = frame.copy()
    return contours


def gesture_stable(gesture):
    """Same gesture for STABLE_FRAMES frames = the player really chose it."""
    global last_gesture, gesture_count
    if gesture == last_gesture:
        gesture_count += 1
    else:
        last_gesture = gesture
        gesture_count = 1
    return gesture in ('rock', 'paper', 'scissors') and gesture_count >= STABLE_FRAMES
# -------------------------------------------------------------------------

# -----------------------
# MediaPipe Hands
# -----------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------
# Tools: classify gesture
# -----------------------
def finger_states(landmarks, handedness_label):
    def is_finger_extended(tip, pip, mcp):
        return (tip.y < pip.y) and (pip.y < mcp.y)

    index  = is_finger_extended(landmarks[8],  landmarks[6],  landmarks[5])
    middle = is_finger_extended(landmarks[12], landmarks[10], landmarks[9])
    ring   = is_finger_extended(landmarks[16], landmarks[14], landmarks[13])
    pinky  = is_finger_extended(landmarks[20], landmarks[18], landmarks[17])

    if handedness_label == 'Right':
        thumb = landmarks[4].x < landmarks[2].x
    else:
        thumb = landmarks[4].x > landmarks[2].x

    return thumb, index, middle, ring, pinky

def classify_gesture(landmarks, handedness_label):
    thumb, idx, mid, ring, pinky = finger_states(landmarks, handedness_label)
    extended = [thumb, idx, mid, ring, pinky]
    count_ext = sum(extended)

    if count_ext >= 4 and idx and mid and ring and pinky:
        return 'paper'
    if idx and mid and (not ring) and (not pinky):
        return 'scissors'
    if count_ext <= 1 and (not idx) and (not mid) and (not ring) and (not pinky):
        return 'rock'
    return 'unknown'

# -----------------------
# Decide the winner
# -----------------------
def judge(player, comp):
    if player == comp:
        return 'draw'
    rules = {'rock': 'scissors', 'scissors': 'paper', 'paper': 'rock'}
    return 'win' if rules.get(player, None) == comp else 'lose'

# -----------------------
#  Screen assist
# -----------------------
def draw_center_text(img, text, color=(255,255,255), scale=2, thickness=3, dy=0):
    h, w = img.shape[:2]
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = (w - size[0]) // 2
    y = (h + size[1]) // 2 + dy
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

def draw_choice_block(img, label, position='left'):
    h, w = img.shape[:2]
    block_w, block_h = 220, 80
    y1 = 30
    x1 = 30 if position == 'left' else w - 30 - block_w
    x2, y2 = x1 + block_w, y1 + block_h
    cv2.rectangle(img, (x1, y1), (x2, y2), (200,200,200), 2)
    cv2.putText(img, label, (x1 + 15, y1 + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3, cv2.LINE_AA)

def draw_choice_block(img, label, position='left'):
    h, w = img.shape[:2]
    block_w, block_h = 220, 80
    y1 = 50
    x1 = 30 if position == 'left' else w - 30 - block_w
    x2, y2 = x1 + block_w, y1 + block_h

    # draw rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), (200,200,200), 2)

    # auto scale text to fit in the block
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.5
    thickness = 3
    max_width = block_w - 20   # leave some margin
    text_size, _ = cv2.getTextSize(label, font, scale, thickness)

    # if the text is too wide, reset scale
    while text_size[0] > max_width and scale > 0.5:
        scale -= 0.1
        text_size, _ = cv2.getTextSize(label, font, scale, thickness)

    # auto center text
    text_w, text_h = text_size
    x_text = x1 + (block_w - text_w) // 2
    y_text = y1 + (block_h + text_h) // 2  # 注意OpenCV的y是基线，所以+text_h/2

    # draw text
    cv2.putText(img, label, (x_text, y_text), font, scale, (0,255,0), thickness, cv2.LINE_AA)

def win_lose_flash(frame, result, t0, duration=SHOW_RESULT_SEC):
    elapsed = time.time() - t0
    phase = int(elapsed * 6) % 2
    if result == 'win':
        color = (0, 255, 0) if phase == 0 else (0, 180, 0)
        draw_center_text(frame, "YOU WIN!", color, 2.0, 4)
    elif result == 'lose':
        color = (0, 0, 255) if phase == 0 else (0, 0, 180)
        draw_center_text(frame, "YOU LOSE!", color, 2.0, 4)
    else:
        draw_center_text(frame, "DRAW", (255,255,0), 2.0, 4)

# -----------------------
# Game State
# -----------------------
player_score = 0
computer_score = 0
state = 'waiting'
count_start = None
reveal_time = None
player_choice = None
computer_choice = None
hold_start = None  # (added) start of the 'holding' state (movement gate)

cap = cv2.VideoCapture(0)
prev = time.time()
fps = 0

# (added) screen recording: every frame shown in the "RPS" window is also written
# to recording_<date>_<time>.mp4 next to this script. No screen-recorder needed:
# show() below replaces the plain cv2.imshow calls.
rec = None
rec_path = time.strftime("recording_%Y-%m-%d_%H%M%S.mp4")

def show(frame):
    global rec
    if rec is None:
        h, w = frame.shape[:2]
        rec_fps = cap.get(cv2.CAP_PROP_FPS)
        if not rec_fps or rec_fps < 5 or rec_fps > 60:
            rec_fps = 30.0
        rec = cv2.VideoWriter(rec_path, cv2.VideoWriter_fourcc(*'mp4v'), rec_fps, (w, h))
        print(f"(added) recording video to {rec_path}")
    cv2.imshow("RPS", frame)
    rec.write(frame)

try:
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        # resize 
        frame = cv2.resize(frame, (960, 720))

        # (added) lab 3: frame difference (moving_pixels above). The green contours are
        # what moved; 'moved'/'still' tell when the player froze on a sign.
        contours = update_motion(frame)
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

        # FPS
        now = time.time()
        fps = 0.9*fps + 0.1*(1.0/(now - prev))
        prev = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        # draw hand landmarks
        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style()
                )

        # scores and FPS
        score_text = f"YOU {player_score} : {computer_score} CPU"
        cv2.putText(frame, score_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {int(fps)}", FPS_TEXT_POS, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,180), 1)

        # final score
        if player_score == WIN_SCORE or computer_score == WIN_SCORE:
            final = "MATCH WIN!" if player_score > computer_score else "MATCH LOSE!"
            draw_center_text(frame, final, (0,255,0) if player_score>computer_score else (0,0,255), 2.2, 5, dy=-40)
            draw_center_text(frame, "Press R to restart, ESC to quit", (255,255,255), 0.9, 2, dy=40)
            show(frame)
            key = cv2.waitKey(5) & 0xFF
            if key == 27: break
            if key in (ord('r'), ord('R')):
                player_score = 0
                computer_score = 0
                player_choice = None
                computer_choice = None
                state = 'waiting'
            continue

        # state machine
        if state == 'waiting':
            # (added) no SPACE needed anymore: every game starts by itself.
            # The 3 s countdown of 'counting' is the timeout between games.
            player_choice = None
            computer_choice = None
            count_start = time.time()
            reset_motion()  # (added) new round: the player must choose again
            state = 'counting'

        elif state == 'counting':
            remain = COUNTDOWN_SEC - (time.time() - count_start)
            n = max(0, int(remain) + 1)
            draw_center_text(frame, f"{n}", (0,255,255), 3.0, 6)

            if results.multi_hand_landmarks and results.multi_handedness and len(results.multi_handedness) >= 1:
                lm = results.multi_hand_landmarks[0].landmark
                handed = results.multi_handedness[0].classification[0].label
                player_choice = classify_gesture(lm, handed)

            if remain <= 0:
                hold_start = time.time()
                state = 'holding'  # (added) lab 3: wait for the movement gate

            show(frame)
            if cv2.waitKey(5) & 0xFF == 27: break

        # (added) lab 3: the countdown is over. The frame difference waits
        # until the image stops changing - the player froze on their sign
        # ("the player made a choice") - and only then the choice is locked
        # and the round is revealed (the CPU still plays at the same moment,
        # so the reveal stays synchronized). If the scene never goes still,
        # the choice is locked anyway after CAPTURE_TIMEOUT_S.
        elif state == 'holding':
            if results.multi_hand_landmarks and results.multi_handedness and len(results.multi_handedness) >= 1:
                lm = results.multi_hand_landmarks[0].landmark
                handed = results.multi_handedness[0].classification[0].label
                player_choice = classify_gesture(lm, handed)

            settled = moved and still >= STILL_FRAMES and gesture_stable(player_choice)
            if settled or time.time() - hold_start > CAPTURE_TIMEOUT_S:
                p = player_choice if player_choice in ('rock','paper','scissors') else 'unknown'
                c = random.choice(['rock','paper','scissors'])
                player_choice, computer_choice = p, c
                reveal_time = time.time()
                state = 'reveal'

            hint = 'Hold your sign still...' if moved else 'Show your sign!'
            draw_center_text(frame, hint, (255,255,255), 1.2, 2, dy=60)
            show(frame)
            if cv2.waitKey(5) & 0xFF == 27: break

        elif state == 'reveal':
            draw_choice_block(frame, f"YOU: {player_choice.upper() if player_choice!='unknown' else '???'}", 'left')
            draw_choice_block(frame, f"CPU: {computer_choice.upper()}", 'right')
            draw_center_text(frame, "SHOOT!", (255,255,255), 1.4, 3, dy=60)

            show(frame)
            if cv2.waitKey(5) & 0xFF == 27: break

            if time.time() - reveal_time >= 0.8:
                result = 'draw' if player_choice == 'unknown' else judge(player_choice, computer_choice)
                result_time = time.time()
                if result == 'win': player_score += 1
                elif result == 'lose': computer_score += 1
                state = ('result', result, result_time)

        elif isinstance(state, tuple) and state[0] == 'result':
            _, result, t0 = state
            draw_choice_block(frame, f"YOU: {player_choice.upper() if player_choice!='unknown' else '???'}", 'left')
            draw_choice_block(frame, f"CPU: {computer_choice.upper()}", 'right')
            win_lose_flash(frame, result, t0)

            show(frame)
            key = cv2.waitKey(5) & 0xFF
            if key == 27: break
            if time.time() - t0 > SHOW_RESULT_SEC:
                state = 'waiting'

finally:
    cap.release()
    if rec is not None:  # (added) finish the recording
        rec.release()
        print(f"(added) video saved to {rec_path}")
    cv2.destroyAllWindows()
    hands.close()
