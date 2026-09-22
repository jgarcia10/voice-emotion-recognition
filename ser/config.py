from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SR = 16000
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)
N_MELS = 64
N_FFT = 400          # 25 ms
HOP = 160            # 10 ms
MEL_FRAMES = 1 + CLIP_SAMPLES // HOP

LABELS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
EXTRA_LABELS = ["boredom", "calm"]   # kept only in single-corpus language models
LANGUAGES = ["de", "en", "es", "pt"]
SEED = 1337

FEATURE_VERSION = "1"  # bump whenever ser.features output changes

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = ROOT / "runs"
WEIGHTS_DIR = ROOT / "api" / "weights"
STATS_DIR = ROOT / "web" / "public" / "stats"
