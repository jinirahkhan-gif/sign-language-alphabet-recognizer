# Sign Language Alphabet Recognizer

Real-time hand sign recognition from a webcam. It tracks 21 hand landmarks with
MediaPipe, turns them into position- and size-independent features, and
classifies them with a Random Forest trained on **your own recordings**. Hold a
sign steady for about a second and the letter is typed into a text bar, so you
can spell words.

Works for any sign set you record (ASL, ISL, custom signs) because the labels
are whatever keys you press while recording.

## Setup

```
pip install -r requirements.txt
```

Put `hand_landmarker.task` in this folder. Download:
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## Use

**1. Record data.** Make a sign, then press its letter key. The script records
200 frames for that letter. Slowly tilt and move your hand while it records.
Record every letter at least 3 times, each time with a slightly different
distance, angle or lighting. ESC to quit.

```
python collect_data.py            # one-handed signs
python collect_data.py --hands 2  # signs that use both hands
```

**2. Train.**

```
python train_model.py
```

It prints accuracy on recordings the model never saw (the last recording of
each letter is held out), a per-letter report and the most confused pairs.

**3. Recognize.**

```
python recognize.py
```

Hold a sign for about a second to type it. To type the same letter twice, drop
your hand between them. SPACE adds a space, BACKSPACE deletes, C clears, ESC
quits. Use `--debug` to see the top 3 guesses, `--hold 0.7` for faster typing.

## Tips and limits

- Use the same hand for recording and recognizing.
- A single recording of a letter makes the accuracy look better than it is.
  `train_model.py` warns you when that happens.
- Letters that look alike (for example M/N or U/V in ASL) get confused first.
  Record more takes of those.
- Motion letters (J and Z in ASL) cannot be told apart from a single frame, so
  this static recognizer skips them.
- A model trained only on your hand works best for you. For other people, record
  with more people and different backgrounds.
