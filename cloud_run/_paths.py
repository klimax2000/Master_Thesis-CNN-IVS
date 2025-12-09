from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent

# AML auto-uploads anything under ./outputs/**
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", ROOT / "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = OUTPUT_DIR / "Results" / "sequential_runs"
LOGS_DIR = OUTPUT_DIR / "logs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
for p in (RESULTS_DIR, LOGS_DIR, CKPT_DIR):
    p.mkdir(parents=True, exist_ok=True)


def resolve_rel(p):
    """turn 'something.ext' or 'data/file.ext' into an absolute path under ROOT."""
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)
