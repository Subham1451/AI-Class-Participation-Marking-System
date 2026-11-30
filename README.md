# ClassVoice — Local Classroom Participation Assistant

An offline, CPU-only web application for teachers to transcribe classroom audio, identify enrolled speakers (`T`, `S01`, `S02`, ...), measure topic relevance and contribution type, and review suggested participation scores.

**AI-assisted: the system suggests scores. The teacher makes the final decision.**

---

## Privacy & Local Execution
- Runs 100% locally on **Windows 11, Python 3.11, CPU only** (no GPU, no cloud APIs, no external uploads).
- Audio files and transcripts stay in your local `data/` folder.
- Real student names are never stored or shown; speakers use IDs (`T` for teacher, `S01`, `S02`, ...).

---

## Beginner Setup Steps (Windows 11)

### 1. Prerequisites
1. Install **Python 3.11** (64-bit) from [python.org](https://www.python.org/downloads/windows/) — check **"Add python.exe to PATH"** during install.
2. Install **Node.js (LTS)** from [nodejs.org](https://nodejs.org/) (needed once to build the frontend interface).
3. Install **FFmpeg** (if not already available) or ensure `ffmpeg` is on your PATH, or run `winget install Gyan.FFmpeg`.

### 2. Create a Python virtual environment & install packages
Open **Command Prompt** or **PowerShell** inside the project folder and run:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Important note:** `requirements.txt` pins `av<17` because newer versions of PyAV (`17+`) break `faster-whisper`'s audio loading. Do not upgrade `av` past 16.x.

### 3. Build the frontend once
```bat
npm install
npm run build
```

### 4. Start the app (One-command launch)
```bat
python start.py
```
(Or double-click `start.bat` on Windows.)

Your browser will open automatically to `http://127.0.0.1:8000`.
- On the first launch, the small text classifiers train once on `data/annotations/synthetic_utterances.csv` and save to `data/models/` so future launches start fast.
- Larger audio models (`faster-whisper` `small` `int8` and SpeechBrain `spkrec-ecapa-voxceleb`) load in a background thread while the status bar updates from **Loading models in background** to **Models ready**.

---

## Running the Automated Tests & Session 1 CLI Check

### Automated unit tests (scoring rules & 6-dimension formula)
```bat
pytest tests/test_scoring_rules.py -v
```

### Command-line test on Session 1 recordings
Place `enroll_T`, `enroll_S01`..`enroll_S04`, and `session1_scene1`..`session1_scene4` in `data/raw_audio/`, then run:
```bat
python -m tests.run_session1_cli
```

---

## Folder Structure
- `backend/` — FastAPI server (`main.py`), read-only constants/weights (`config.py`), SQLite database (`database.py`), background job runner (`jobs.py`), precomputed Session 1 demo (`demo_data.py`), and the original pipeline package (`backend/pipeline/transcribe.py`, `identify_speakers.py`, `cp_model.py`).
- `src/` — React + Vite + Tailwind frontend UI.
- `tests/` — Automated rule tests (`test_scoring_rules.py`) and Session 1 CLI test (`run_session1_cli.py`).
- `data/` — Local SQLite DB (`app.db`), trained models (`models/`), uploaded sessions (`sessions/<id>/`), synthetic training set (`annotations/`), and raw test audio (`raw_audio/`).
- `server.ts` — Lightweight Node/Express preview bridge used for Demo Mode when running in cloud preview sandboxes without Python ML wheels.
