"""Run only the sex-scene detector for a film and merge it into an existing review, using the
profanity/nudity detector JSONs kept by `analyze --keep-detector-json --work-dir DIR`.

    python add_scenes.py VIDEO REVIEW.json DETECTOR_DIR
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
from cleanfilter import scenes  # noqa: E402

video, review_path, ddir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
doc = json.loads(review_path.read_text(encoding="utf-8"))
prof = json.loads((ddir / f"{video.stem}.profanity.json").read_text(encoding="utf-8"))
nud = json.loads((ddir / f"{video.stem}.nudity.json").read_text(encoding="utf-8"))
doc["segments"] = [s for s in doc["segments"] if s.get("category") != "sex scene"]
sc = scenes.detect(video, words=prof.get("words"), nudity_segments=nud.get("segments"))
scenes.merge_into_review(doc, sc["segments"], sc["info"])
review_path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"[scenes] {len(sc['segments'])} segments, {sc['info'].get('elapsed_s')} s -> {review_path}")
