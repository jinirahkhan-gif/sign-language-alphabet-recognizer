"""
Step 1 - record training data for the alphabet.

Hold a sign in front of the camera, then press its letter key on the keyboard.
The script records --samples frames of your hand shape for that letter.
Slowly move and tilt your hand a little while it records, so the model sees
variety. Record every letter 3 times or more, each time with a slightly
different distance, angle or lighting.

Run:
    python collect_data.py                 (one-handed signs)
    python collect_data.py --hands 2       (signs that use both hands)

Keys:  a-z / 0-9 = record that label    ESC = quit
"""

import argparse
import csv
from collections import Counter

import cv2

from common import (DATA_FILE, FEATURES_PER_HAND, LANDMARKER_NAME, Clock,
                    create_landmarker, detect, draw_hands, frame_features,
                    resolve_landmarker)


def load_existing():
    counts, last_burst, hands = Counter(), -1, None
    if DATA_FILE.exists():
        with open(DATA_FILE, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header:
                hands = (len(header) - 2) // FEATURES_PER_HAND
            for row in reader:
                counts[row[0]] += 1
                last_burst = max(last_burst, int(row[1]))
    return counts, last_burst, hands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=LANDMARKER_NAME)
    ap.add_argument("--hands", type=int, default=1, choices=[1, 2])
    ap.add_argument("--samples", type=int, default=200,
                    help="frames to record per key press")
    args = ap.parse_args()

    model = resolve_landmarker(args.model)
    counts, last_burst, file_hands = load_existing()
    if file_hands is not None and file_hands != args.hands:
        raise SystemExit(
            f"{DATA_FILE.name} was recorded with --hands {file_hands}. "
            f"Run with --hands {file_hands}, or delete the file to start over."
        )

    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not DATA_FILE.exists()
    out = open(DATA_FILE, "a", newline="")
    writer = csv.writer(out)
    if new_file:
        n = FEATURES_PER_HAND * args.hands
        writer.writerow(["label", "burst"] + [f"f{i}" for i in range(n)])

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    clock = Clock()
    recording = None  # [label, burst_id, count]

    with create_landmarker(model, args.hands) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            result = detect(landmarker, frame, clock.ms())
            feats = frame_features(result, args.hands)
            draw_hands(frame, result)

            if recording and feats is not None:
                label, burst, n = recording
                writer.writerow([label, burst] + [f"{v:.5f}" for v in feats])
                counts[label] += 1
                recording[2] += 1
                if recording[2] >= args.samples:
                    out.flush()
                    recording = None

            if recording:
                label, _, n = recording
                text = f"Recording {label}: {n}/{args.samples}"
                colour = (0, 0, 255)
            elif feats is None:
                text, colour = "No hand found", (160, 160, 160)
            else:
                text, colour = "Hand OK - press a letter key", (0, 220, 0)
            cv2.putText(frame, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, colour, 2, cv2.LINE_AA)

            summary = "  ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
            cv2.putText(frame, summary[-70:] or "no data yet",
                        (16, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("collect sign data", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if recording is None and (ord("a") <= key <= ord("z")
                                      or ord("0") <= key <= ord("9")):
                last_burst += 1
                recording = [chr(key).upper(), last_burst, 0]

    out.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved to {DATA_FILE}")
    print("Samples per label:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
