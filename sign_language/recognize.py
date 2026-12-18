"""
Step 3 - recognise signs live and build words.

Run:
    python recognize.py

Hold a sign steady for about a second and the letter is added to the text.
To type the same letter twice, drop your hand for a moment between them.

Keys:  SPACE = add a space   BACKSPACE = delete last   C = clear   ESC = quit
"""

import argparse
import time
from collections import Counter, deque

import cv2
import joblib

from common import (LANDMARKER_NAME, MODEL_FILE, Clock, create_landmarker,
                    detect, draw_hands, frame_features, resolve_landmarker)

HISTORY = 10      # frames used for voting
NEEDED = 7        # votes (out of HISTORY) needed for a stable letter


def stable_letter(history):
    votes = Counter(v for v in history if v is not None)
    if not votes:
        return None
    letter, n = votes.most_common(1)[0]
    return letter if n >= NEEDED else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=LANDMARKER_NAME)
    ap.add_argument("--min-conf", type=float, default=0.6,
                    help="ignore predictions less confident than this")
    ap.add_argument("--hold", type=float, default=1.0,
                    help="seconds to hold a sign before it is typed")
    ap.add_argument("--debug", action="store_true", help="show top-3 guesses")
    args = ap.parse_args()

    if not MODEL_FILE.exists():
        raise SystemExit("No trained model yet. Run train_model.py first.")
    bundle = joblib.load(MODEL_FILE)
    clf, hands = bundle["model"], bundle["hands"]

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    clock = Clock()
    history = deque(maxlen=HISTORY)
    text = ""
    hold_letter, hold_start, armed = None, 0.0, True

    with create_landmarker(resolve_landmarker(args.model), hands) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = detect(lm, frame, clock.ms())
            draw_hands(frame, result)

            feats = frame_features(result, hands)
            guess, conf, top3 = None, 0.0, []
            if feats is not None:
                proba = clf.predict_proba(feats.reshape(1, -1))[0]
                order = proba.argsort()[::-1]
                top3 = [(clf.classes_[i], proba[i]) for i in order[:3]]
                conf = float(proba[order[0]])
                if conf >= args.min_conf:
                    guess = str(clf.classes_[order[0]])
            history.append(guess)

            stable = stable_letter(history)
            now = time.time()
            if stable is None:
                hold_letter, armed = None, True
            elif stable != hold_letter:
                hold_letter, hold_start, armed = stable, now, True

            progress = 0.0
            if stable is not None:
                progress = min(1.0, (now - hold_start) / args.hold)
                if armed and progress >= 1.0:
                    text += stable
                    armed = False

            shown = stable if stable else "?"
            colour = (0, 220, 0) if stable else (160, 160, 160)
            cv2.putText(frame, shown, (20, 110), cv2.FONT_HERSHEY_SIMPLEX,
                        3.2, colour, 6, cv2.LINE_AA)
            cv2.putText(frame, f"{conf * 100:.0f}%", (20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
            cv2.rectangle(frame, (20, 165), (220, 180), (90, 90, 90), 1)
            cv2.rectangle(frame, (20, 165),
                          (20 + int(200 * progress), 180), colour, -1)

            if args.debug:
                for i, (c, p) in enumerate(top3):
                    cv2.putText(frame, f"{c}: {p * 100:4.0f}%",
                                (20, 215 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
            cv2.putText(frame, text[-32:] + "_", (16, h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2,
                        cv2.LINE_AA)

            cv2.imshow("sign language recogniser", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == 32:
                text += " "
            elif key == 8:
                text = text[:-1]
            elif key == ord("c"):
                text = ""

    cap.release()
    cv2.destroyAllWindows()
    if text:
        print("Final text:", text)


if __name__ == "__main__":
    main()
