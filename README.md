# SignSpeak: Real-Time Sign Language to Text and Speech Translator

SignSpeak recognizes American Sign Language (ASL) alphabet signs from an ordinary webcam and turns them into on-screen text and spoken audio. It runs offline on your own computer.

## Features
- 24 ASL letters (J and Z are left out because they need hand movement)
- Hold a sign to type it, and build words and sentences
- Offline text-to-speech
- Works with the left or right hand
- Built-in data recording and model training

## How it works
1. MediaPipe finds 21 points on the hand in every video frame.
2. The points are normalized, and distances between fingers are added as features.
3. A Random Forest classifier predicts the letter.
4. A letter is typed when it wins 14 of the last 20 frames.

## Setup
Use Python 3.10, 3.11 or 3.12 (64-bit). The commands below are for Windows.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
The trained model is not included, so record your own signs first.

```
python sign.py collect
python sign.py train
python sign.py run
```

| Key | Action |
|---|---|
| SPACE | add a space |
| BACKSPACE | delete last letter |
| S | speak the text |
| C | clear the text |
| Q | quit |

## Tech stack
Python, OpenCV, MediaPipe, scikit-learn, pyttsx3

## Limitations
- Recognizes single letters, not full signed words
- Similar letters (M/N, A/S/T/E) can be confused
- Accuracy depends on lighting and on the recorded data
