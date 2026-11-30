"""Central read-only configuration for pipeline parameters, weights, thresholds, and rubric anchors."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
RAW_AUDIO_DIR = DATA_DIR / "raw_audio"
MODELS_DIR = DATA_DIR / "models"
SESSIONS_DIR = DATA_DIR / "sessions"
PRETRAINED_DIR = ROOT_DIR / "pretrained_models"
DB_PATH = DATA_DIR / "app.db"
SYNTHETIC_CSV_PATH = ANNOTATIONS_DIR / "synthetic_utterances.csv"

EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".mp4", ".flac", ".mpeg"}

# --- Step 1: Speech-to-text (transcribe.py v3) ---
WHISPER_MODEL_SIZE = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
SAMPLE_RATE = 16000
DEFAULT_VOCAB_HINT = (
    "A class discussion about decision trees, random forests, "
    "overfitting, clustering and k-means."
)
VAD_PARAMS = {
    "threshold": 0.3,
    "min_silence_duration_ms": 250,
    "min_speech_duration_ms": 100,
    "speech_pad_ms": 300,
}
GAP_MIN_SECONDS = 1.5
SPEECH_ABOVE_FLOOR_DB = 12
SPEECH_FRACTION = 0.25
LOW_LOGPROB_THRESHOLD = -1.0
HALLUCINATION_TAIL_SECONDS = 3.0
HALLUCINATIONS = {
    "thank you for watching",
    "thanks for watching",
    "thank you for listening",
    "please subscribe",
    "bye",
    "thank you",
}

# --- Step 2: Speaker identification (identify_speakers.py v2) ---
SPEAKER_WIN_SECONDS = 1.5
SPEAKER_HOP_SECONDS = 0.5
MIN_RUN_SECONDS = 0.5
LOW_SPEAKER_SCORE = 0.25
LOW_SPEAKER_MARGIN = 0.05
WORD_DISTANCE_OFFSET = 0.2

# --- Step 3 & 4: Contribution analysis & scoring (cp_model.py + Section 6A) ---
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LOGISTIC_C = 2.0
LOGISTIC_MAX_ITER = 3000
RIDGE_ALPHA = 1.0
REPEAT_SIMILARITY_THRESHOLD = 0.85
SUPERFICIAL_CAP = 1.5
AUTO_TOPIC_THRESHOLD = 0.35

CATEGORY_NAMES = {
    1: "High-value contribution",
    2: "Relevant contribution",
    3: "Clarification question",
    4: "Extension",
    5: "Critical contribution",
    6: "Superficial contribution",
    7: "Unrelated contribution",
    8: "Insufficient evidence (needs review)",
}

# Section 6A exact formula weights (read-only)
SCORING_WEIGHTS = {
    "R": 0.20,
    "C": 0.25,
    "D_eff": 0.25,
    "V": 0.30,
}

# Section 6A dimensions and anchor descriptions
RUBRIC_DIMENSIONS = [
    {
        "key": "R",
        "name": "Relevance",
        "question": "Is it about what the class is discussing now (or a concept explicitly linked to it)?",
        "anchors": {
            0: "No connection to the course",
            1: "Course-level theme only, not the current concept",
            2: "Loosely connected, or only a reaction (\"Yes sir\")",
            3: "On topic but general",
            4: "Directly about the current concept",
            5: "Addresses the exact point or question raised",
        },
    },
    {
        "key": "C",
        "name": "Correctness",
        "question": "Is the content correct? (For a question: is the premise sound?)",
        "anchors": {
            0: "Clearly wrong",
            1: "Mostly wrong (major misconception)",
            2: "Partly wrong (contains a misconception)",
            3: "Acceptable but trivial, or nothing incorrect said (default for agreement)",
            4: "Correct",
            5: "Correct and precise",
        },
    },
    {
        "key": "D",
        "name": "Depth",
        "question": "How much conceptual substance? (D can never exceed C + 1)",
        "anchors": {
            0: "None",
            1: "A fragment or keyword",
            2: "Correct but basic",
            3: "Adds a reason or detail",
            4: "Explains a mechanism or gives a reasoned argument",
            5: "Complete, precise reasoning",
        },
    },
    {
        "key": "CT",
        "name": "Critical thinking",
        "question": "Does it challenge, compare or evaluate an idea with a reason?",
        "anchors": {
            0: "Absent",
            1: "Very slight questioning",
            2: "Slight comparison or evaluation",
            3: "Clearly present",
            4: "Strong critical evaluation",
            5: "Rigorous challenge or comparison with clear reasoning",
        },
    },
    {
        "key": "E",
        "name": "Extension",
        "question": "Does it link two concepts, explain why or how, build on someone, or (for a question) move the discussion forward?",
        "anchors": {
            0: "Absent",
            1: "Very slight link",
            2: "Slight elaboration",
            3: "Clearly present",
            4: "Strong connection or forward-moving question",
            5: "Deep synthesis linking concepts or building on peers",
        },
    },
    {
        "key": "A",
        "name": "Application",
        "question": "Does it give an example or apply the concept to a real situation?",
        "anchors": {
            0: "Absent",
            1: "Very slight hint of an example",
            2: "Slight or generic example",
            3: "Clearly present",
            4: "Strong real-world application",
            5: "Specific, correct, real-world application",
        },
    },
]
