from pathlib import Path

(Path(__file__).resolve().parents[1] / "local").mkdir(mode=0o700, exist_ok=True)
