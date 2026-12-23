import sys, csv, pickle
from collections import Counter, deque
import cv2
import numpy as np
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SIGNS = list("ABCDEFGHIKLMNOPQRSTUVWXY")   # letters to record
SAMPLES = 150        # frames per round
ROUNDS = 2           # each letter is recorded twice, in different positions
MIN_CONF = 0.4       # ignore guesses below 40% sure
WINDOW = 20          # look at the last 20 frames...
VOTES = 14           # ...and type a letter if it won 14 of them
DATA = "signs.csv"
MODEL = "model.p"

hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)
draw = mp.solutions.drawing_utils
TIPS = [4, 8, 12, 16, 20]                  # fingertips
THUMB_TARGETS = [5, 6, 9, 10, 13, 14, 17, 18]


def get_hand(frame):
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_landmarks:
        return None
    hand = result.multi_hand_landmarks[0]
    draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

    pts = np.array([[p.x, p.y, p.z] for p in hand.landmark])
    pts -= pts[0]                                      # measure from the wrist
    if result.multi_handedness[0].classification[0].label == "Left":
        pts[:, 0] *= -1                                # left hand works like right
    pts /= np.abs(pts[:, :2]).max() or 1               # same size near or far

    # distances between fingertips, and from thumb tip to finger joints
    dists = [np.linalg.norm(pts[a] - pts[b])
             for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
    dists += [np.linalg.norm(pts[4] - pts[j]) for j in THUMB_TARGETS]
    return np.concatenate([pts.flatten(), dists])


def show(frame, text, y, color=(0, 255, 0), size=0.9):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)


def camera():
    cap = cv2.VideoCapture(0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield cv2.flip(frame, 1)


def collect():
    tips = ["Normal position", "Move closer or farther, tilt a little"]
    cam = camera()
    with open(DATA, "a", newline="") as f:
        writer = csv.writer(f)
        for sign in SIGNS:
            for r in range(ROUNDS):
                for frame in cam:                  # wait for SPACE
                    get_hand(frame)
                    show(frame, f"Letter {sign}  (round {r + 1}/{ROUNDS})", 40, (0, 255, 255))
                    show(frame, tips[r % len(tips)], 80)
                    show(frame, "SPACE = record   Q = quit", 120, (255, 255, 255), 0.7)
                    cv2.imshow("Sign", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(" "):
                        break
                    if key == ord("q"):
                        return
                count = 0
                for frame in cam:                  # record
                    features = get_hand(frame)
                    if features is not None:
                        writer.writerow([sign, *features])
                        count += 1
                    show(frame, f"Recording {sign}: {count}/{SAMPLES}", 40, (0, 0, 255))
                    cv2.imshow("Sign", frame)
                    cv2.waitKey(1)
                    if count >= SAMPLES:
                        break
    print("Done! Now run: python sign.py train")


def train():
    rows = list(csv.reader(open(DATA)))
    y = [r[0] for r in rows]
    X = [[float(v) for v in r[1:]] for r in rows]
    counts = Counter(y)
    print("Samples per letter:", dict(sorted(counts.items())))
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y)
    model = RandomForestClassifier(n_estimators=300, n_jobs=-1).fit(X_tr, y_tr)
    print("Accuracy:", round(model.score(X_te, y_te), 4))
    pickle.dump(model, open(MODEL, "wb"))


def run():
    import pyttsx3
    voice = pyttsx3.init()
    model = pickle.load(open(MODEL, "rb"))
    text, typed = "", None
    recent = deque(maxlen=WINDOW)
    for frame in camera():
        h, w = frame.shape[:2]
        features = get_hand(frame)
        guess, conf, progress = "-", 0.0, 0.0

        if features is None:
            recent.clear()
            typed = None                           # hand removed: same letter allowed again
        else:
            probs = model.predict_proba([features])[0]
            best = probs.argmax()
            guess, conf = model.classes_[best], probs[best]
            recent.append(guess if conf >= MIN_CONF else None)
            top, votes = Counter(recent).most_common(1)[0]
            if top and top != typed:
                progress = votes / VOTES
                if votes >= VOTES:                 # stable enough: type it
                    text += top
                    typed = top
                    recent.clear()

        color = (0, 255, 0) if conf >= MIN_CONF else (0, 165, 255)
        show(frame, f"Sign: {guess} {conf:.0%}", 40, color)
        show(frame, f"Text: {text[-25:]}", 85, (255, 255, 255))
        show(frame, "SPACE  BKSP  S speak  C clear  Q quit", h - 20, (255, 255, 255), 0.6)
        cv2.rectangle(frame, (0, h - 50), (int(w * min(progress, 1)), h - 40), (0, 255, 0), -1)
        cv2.imshow("Sign", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            text += " "
        if key == 8:                               # backspace
            text = text[:-1]
        if key == ord("c"):
            text = ""
        if key == ord("s") and text.strip():       # speak
            voice.say(text)
            voice.runAndWait()


if __name__ == "__main__":
    {"collect": collect, "train": train, "run": run}[sys.argv[1]]()
