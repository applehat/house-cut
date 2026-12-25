"""cleanfilter command-line interface."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__, media
from .segments import read_json, write_json
from .wordlist import DEFAULT_TIERS

VIDEO_EXTS = {".mkv", ".mp4", ".m4v", ".avi", ".mov", ".ts", ".m2ts", ".webm", ".wmv"}


def _csv(s: str | None) -> list[str] | None:
    if s is None or s.strip().lower() in ("", "default"):
        return None
    if s.strip().lower() == "all":
        return None  # caller handles; see _tiers
    return [x.strip().lower() for x in s.split(",") if x.strip()]


def _tiers(s: str | None) -> list[str] | None:
    if s and s.strip().lower() == "all":
        return ["all"]
    return _csv(s) or DEFAULT_TIERS


def _all_tiers() -> list[str]:
    from .wordlist import WordList
    return sorted(WordList.load().tiers)


def config_dir() -> Path:
    env = os.environ.get("CLEANFILTER_CONFIG")
    if env:
        return Path(env)
    if Path("/config").is_dir() and Path("/config/profanity.txt").exists():
        return Path("/config")
    from .wordlist import project_root
    return project_root() / "config"


def wordlist_path(arg: str | None) -> str:
    if arg:
        return arg
    from .wordlist import default_wordlist_path
    return str(default_wordlist_path())


def review_dir(arg: str | None) -> Path | None:
    d = arg or os.environ.get("CLEANFILTER_REVIEW_DIR")
    return Path(d) if d else None


def work_dir(video: Path, arg: str | None) -> Path:
    """Where detector JSON/EDL go: --work-dir, $CLEANFILTER_WORK_DIR, else next to the film."""
    d = arg or os.environ.get("CLEANFILTER_WORK_DIR")
    p = Path(d) if d else video.parent
    p.mkdir(parents=True, exist_ok=True)
    return p


def saved_review(video: Path, a) -> Path:
    """The review to read for a film. --review-dir means that folder and no other; without it every folder the
    settings point to is looked in, as the web page does."""
    from . import review
    if a.review_dir:
        return review.review_path_for(video, Path(a.review_dir))
    wd = os.environ.get("CLEANFILTER_WORK_DIR")
    return review.find_review(video, review_dir(None), Path(wd) if wd else None)


def out_dir(arg: str | None) -> str | None:
    return arg or os.environ.get("CLEANFILTER_OUTPUT_DIR") or None


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


# ------------------------------------------------------------------ commands
def cmd_detect_profanity(a) -> int:
    from .profanity import detect
    video = Path(a.video)
    res = detect(video, source=a.source, sub_file=a.subs, model=a.model, compute_type=a.compute_type,
                 threads=a.threads, language=None if a.language == "auto" else a.language,
                 wordlist=wordlist_path(a.wordlist), tiers=_tiers(a.tiers),
                 pad_before=a.pad_before, pad_after=a.pad_after, audio_stream=a.audio_stream,
                 device=a.device, backend=a.backend, vad=a.vad, thorough=a.thorough, mode=a.mode,
                 close_pass=a.close_pass)
    out = Path(a.output) if a.output else work_dir(video, a.work_dir) / f"{video.stem}.profanity.json"
    write_json(out, res)
    dur = res["duration"] or 1
    print(f"[profanity] {video.name}: {len(res['segments'])} mute segments via {res['source']} "
          f"in {res['elapsed_s']}s ({res['elapsed_s'] / dur * 60:.1f}s per minute of video) -> {out}",
          file=sys.stderr)
    for s in res["segments"]:
        print(f"  {s['start']:9.3f} - {s['end']:9.3f}  {s.get('tier', ''):9s} {s.get('label', '')}", file=sys.stderr)
    return 0


def _class_thresholds(spec: str | None) -> dict | None:
    """'MALE_GENITALIA_EXPOSED=0.55,BUTTOCKS_EXPOSED=0.5' -> dict; 'none' -> {} (no overrides)."""
    if spec is None:
        return None
    if spec.strip().lower() in ("", "none"):
        return {}
    out = {}
    for part in spec.split(","):
        k, _, v = part.partition("=")
        out[k.strip().upper()] = float(v)
    return out


def _nudity_confirm_kwargs(a) -> dict:
    return dict(model=a.nudity_model, letterbox_crop=not a.no_letterbox_crop,
                class_thresholds=_class_thresholds(a.class_thresholds), confirm_fps=a.confirm_fps,
                confirm_min_frames=a.confirm_min_frames, confirm_max_gap=a.confirm_max_gap,
                box_margin=a.box_margin, tonemap=not getattr(a, "no_tonemap", False),
                verify=not getattr(a, "no_verify", False),
                verify_accept=getattr(a, "verify_accept", 0.2),
                shot_coverage=not getattr(a, "no_shot_coverage", False))


def cmd_detect_nudity(a) -> int:
    from .nudity import detect
    video = Path(a.video)
    res = detect(video, fps=a.fps, threshold=a.threshold, include_suggestive=a.include_suggestive,
                 classes=_csv(a.classes), pad=a.pad, merge_gap=a.merge_gap, min_hits=a.min_hits,
                 policy=a.policy, cut_longer_than=a.cut_longer_than, cut_classes=_csv(a.cut_classes),
                 device=a.device, resolution=a.resolution, **_nudity_confirm_kwargs(a))
    out = Path(a.output) if a.output else work_dir(video, a.work_dir) / f"{video.stem}.nudity.json"
    write_json(out, res)
    dur = res["duration"] or 1
    print(f"[nudity] {video.name}: {len(res['segments'])} segments from {res['frames_sampled']} frames "
          f"in {res['elapsed_s']}s ({res['elapsed_s'] / dur * 60:.1f}s per minute of video) -> {out}",
          file=sys.stderr)
    for s in res["segments"]:
        print(f"  {s['start']:9.3f} - {s['end']:9.3f}  {s['action']:4s} {s.get('label', '')}", file=sys.stderr)
    return 0


def cmd_detect_scenes(a) -> int:
    from . import scenes
    video = Path(a.video)
    nud = read_json(a.nudity).get("segments") if a.nudity else None
    if nud and nud and "category" in nud[0]:  # a review file: use its nudity segments
        nud = [s for s in nud if s.get("category") == "nudity"]
    res = scenes.detect(video, device=a.device, prompts=a.prompts, nudity_segments=nud)
    out = Path(a.output) if a.output else work_dir(video, a.work_dir) / f"{video.stem}.scenes.json"
    write_json(out, res)
    i = res["info"]
    print(f"[scenes] {video.name}: {len(res['segments'])} segments from {i['blocks']} blocks, "
          f"{i['frames_scored']} frames in {i['elapsed_s']}s -> {out}", file=sys.stderr)
    for s in res["segments"]:
        print(f"  {s['start']:9.3f} - {s['end']:9.3f}  {s['action']:4s} conf={s['confidence']:.2f}  {s['reason']}",
              file=sys.stderr)
    return 0


def cmd_detect_crude(a) -> int:
    from . import crude
    src = Path(a.input)
    words = cues = None
    video = None
    if src.suffix.lower() in (".srt", ".vtt"):
        from .subtitles import parse_cues
        cues = parse_cues(src.read_text(encoding="utf-8", errors="replace"))
    elif src.suffix.lower() == ".json":
        data = read_json(src)
        words = data.get("words")  # a profanity JSON from Whisper (--keep-detector-json)
        if a.subs:
            from .subtitles import parse_cues
            cues = parse_cues(Path(a.subs).read_text(encoding="utf-8", errors="replace"))
        else:
            cues = []
    else:
        video = src
        if a.subs:
            from .subtitles import parse_cues
            cues = parse_cues(Path(a.subs).read_text(encoding="utf-8", errors="replace"))
    pj = read_json(a.profanity) if a.profanity else None
    close = (pj.get("close_pass") or {}) if pj else {}
    res = crude.detect(video, words=words, cues=cues, wordlist=wordlist_path(a.wordlist), tiers=_tiers(a.tiers),
                       audio_stream=close.get("audio_stream"), clock_offsets=close.get("clock_offsets_s"),
                       words_muted=pj is not None,
                       muted_spans=[(s["start"], s["end"]) for s in pj.get("segments", [])] if pj else None,
                       use_llm=a.llm, device=a.device, mute_threshold=a.mute_threshold, review_threshold=a.review_threshold)
    out = Path(a.output) if a.output else src.with_name(f"{src.stem}.crude.json")
    write_json(out, res)
    i = res["info"]
    print(f"[crude] {src.name}: {i['segments']} crude-sentence segments ({i['muted']} muted) from "
          f"{i['lines']['transcript']} transcript + {i['lines']['subtitles']} subtitle lines in {i['elapsed_s']}s -> {out}",
          file=sys.stderr)
    return 0


LANGUAGE_KEYS = ("words", "centre_words", "transcript", "whisper", "thorough", "mode")


def language_path_for(video: Path, a) -> Path:
    """Next to the review file: what the language pass heard, so a changed word list can be applied
    without transcribing the film again."""
    from . import review
    rp = review.new_review_path(video, review_dir(a.review_dir), work_dir(video, a.work_dir))
    name = rp.name[: -len(".cleanfilter.json")] if rp.name.endswith(".cleanfilter.json") else rp.stem
    return rp.with_name(name + ".cleanfilter.language.json")


def load_language(path: Path, video: Path, a) -> dict | None:
    """The saved words of this exact file, unless the owner asked to transcribe again."""
    if getattr(a, "transcribe_again", False) or not path.exists():
        return None
    try:
        d = read_json(path)
        st = video.stat()
        if d.get("schema") != "cleanfilter-language" or d.get("size") != st.st_size or d.get("mtime") != int(st.st_mtime):
            return None
        return d if d.get("words") else None
    except (OSError, ValueError):
        return None


def save_language(path: Path, video: Path, prof: dict, **more) -> None:
    """more: "crude_lines" (places of crude lines) and "mute_plan" (channel decisions), known later in the run."""
    if not prof.get("words") or not prof.get("close_pass"):
        return
    try:
        st, close = video.stat(), prof["close_pass"]
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"schema": "cleanfilter-language", "version": 1, "video": video.name, "size": st.st_size,
                          "mtime": int(st.st_mtime), **{k: prof[k] for k in LANGUAGE_KEYS if k in prof},
                          "close_pass": {"audio_stream": close.get("audio_stream"),
                                         "targets": close.get("targets", []) + close.get("dropped_duplicates", [])}, **more})
    except OSError as e:
        print(f"[profanity] could not save the transcript for later ({e})", file=sys.stderr, flush=True)


def analyze_one(video: Path, a) -> Path:
    t0 = time.time()
    import tempfile
    # the steps share the film's decoded audio: it is kept for later runs, or here when that is not possible
    with tempfile.TemporaryDirectory(prefix="cleanfilter-audio-", ignore_cleanup_errors=True) as audio_dir:
        return _analyze(video, a, t0, audio_dir)


def _analyze(video: Path, a, t0: float, audio_dir: str) -> Path:
    from . import profanity, nudity, review
    prof = nud = None
    lang_file = language_path_for(video, a)
    known = load_language(lang_file, video, a) or {}
    known_lines, known_plan = dict(known.get("crude_lines") or {}), known.get("mute_plan")
    keep = {"crude_lines": known_lines, **({"mute_plan": known_plan} if known_plan else {})}
    if not a.no_profanity:
        prof = profanity.detect(video, reuse=known or None, source=a.source, model=a.model, compute_type=a.compute_type,
                                threads=a.threads, language=None if a.language == "auto" else a.language,
                                wordlist=wordlist_path(a.wordlist), tiers=_tiers(a.tiers),
                                pad_before=a.pad_before, pad_after=a.pad_after, device=a.device,
                                backend=a.backend, vad=a.vad, thorough=a.thorough, mode=a.mode,
                                close_pass=a.close_pass, audio_dir=audio_dir)
        save_language(lang_file, video, prof, **keep)
        print(f"[profanity] {video.name}: {len(prof['segments'])} mute segments via {prof['source']} "
              f"in {prof['elapsed_s']}s", file=sys.stderr, flush=True)
    if not a.no_nudity:
        nud = nudity.detect(video, fps=a.fps, threshold=a.threshold, include_suggestive=a.include_suggestive,
                            pad=a.nudity_pad, merge_gap=a.merge_gap, min_hits=a.min_hits,
                            policy=a.policy, cut_longer_than=a.cut_longer_than,
                            cut_classes=_csv(a.cut_classes), device=a.device, **_nudity_confirm_kwargs(a))
        cf = nud.get("confirm") or {}
        print(f"[nudity] {video.name}: {len(nud['segments'])} segments from {nud['frames_sampled']} frames "
              f"in {nud['elapsed_s']}s (decoder {nud.get('decoder')}; {cf.get('confirmed', '?')} confirmed, "
              f"{cf.get('unconfirmed', 0)} unconfirmed kept for review)", file=sys.stderr, flush=True)
    wd = work_dir(video, a.work_dir)
    if prof and a.keep_detector_json:
        write_json(wd / f"{video.stem}.profanity.json", prof)
    if nud and a.keep_detector_json:
        write_json(wd / f"{video.stem}.nudity.json", nud)
    analysis = {
        "elapsed_s": round(time.time() - t0, 2),
        "profanity": None if not prof else {k: prof.get(k) for k in ("source", "tiers", "padding", "elapsed_s")}
        | ({"whisper": prof["whisper"]} if "whisper" in prof else {"subtitles": prof.get("subtitles")}),
        "nudity": None if not nud else {k: nud.get(k) for k in
                                        ("fps", "device", "decoder", "model", "input", "letterbox", "threshold",
                                         "class_thresholds", "classes", "policy", "padding", "merge_gap",
                                         "confirm", "frames_sampled", "elapsed_s")},
        "tiers": _tiers(a.tiers),
        "wordlist": wordlist_path(a.wordlist),
    }
    analysis["language"] = None if a.language == "auto" else a.language
    if prof and prof.get("audio"):
        analysis["audio"] = prof["audio"]
    if prof and "whisper" in prof:
        w = prof["whisper"]
        d = doc_dur = float(prof.get("duration") or 0) or 1.0
        analysis["transcription"] = {
            "backend": w.get("backend"), "model": w.get("model"), "device": w.get("device"),
            "vad": w.get("vad"), "model_load_s": w.get("model_load_s"),
            "transcribe_s": w.get("transcribe_s"), "profanity_elapsed_s": prof.get("elapsed_s"),
            "audio_duration_s": round(doc_dur, 3),
            "transcribe_s_per_min": round(float(w.get("transcribe_s") or 0) / d * 60, 2),
            "profanity_s_per_min": round(float(prof.get("elapsed_s") or 0) / d * 60, 2),
        }
        if prof.get("thorough"):
            th = prof["thorough"]
            analysis["transcription"]["thorough"] = {k: th[k] for k in
                                                     ("layout", "channels", "skipped", "centre_hits", "added",
                                                      "elapsed_s") if k in th}
    sc = None
    if getattr(a, "scenes", False):
        from . import scenes
        sc = scenes.detect(video, words=(prof or {}).get("words"), nudity_segments=(nud or {}).get("segments"),
                           device=a.device, prompts=a.scene_prompts)
        print(f"[scenes] {video.name}: {len(sc['segments'])} segments "
              f"({sum(1 for s in sc['segments'] if s['action'] == 'cut')} suggested cuts) "
              f"in {sc['info']['elapsed_s']}s", file=sys.stderr, flush=True)
        if a.keep_detector_json:
            write_json(wd / f"{video.stem}.scenes.json", sc)
        analysis["elapsed_s"] = round(time.time() - t0, 2)
    cr = None
    if getattr(a, "crude", False):
        from . import crude, media as _media
        close = (prof or {}).get("close_pass") or {}
        try:
            cr = crude.detect(video, words=(prof or {}).get("words"), wordlist=wordlist_path(a.wordlist),
                              tiers=_tiers(a.tiers), device=a.device, audio_dir=audio_dir, known_lines=known_lines,
                              audio_stream=close.get("audio_stream"), clock_offsets=close.get("clock_offsets_s"),
                              use_llm=a.llm, words_muted=prof is not None,
                              muted_spans=[(s["start"], s["end"]) for s in prof.get("segments", [])] if prof else None,
                              duration=float((prof or nud or {}).get("duration") or 0) or _media.duration(video))
        except Exception as e:  # on by default: a failed download must not throw the rest of the analysis away
            print(f"[crude] WARNING: crude-line detection failed and was skipped: {e}", file=sys.stderr, flush=True)
            analysis["crude"] = {"error": str(e)[:500]}
    if cr is not None:
        ci = cr["info"]
        print(f"[crude] {video.name}: {ci['segments']} crude-sentence segments ({ci['muted']} muted, "
              f"rest review-only) from {ci['lines']['transcript']} transcript + {ci['lines']['subtitles']} "
              f"subtitle lines in {ci['elapsed_s']}s", file=sys.stderr, flush=True)
        if a.keep_detector_json:
            write_json(wd / f"{video.stem}.crude.json", cr)
        analysis["elapsed_s"] = round(time.time() - t0, 2)
    doc = review.build(video, prof, nud, analysis)
    if prof and prof.get("transcript"):
        # kept for bridge-card summaries and dialogue-gap snapping of cut edges
        doc["transcript"] = [{"start": t["start"], "end": t["end"], "text": t["text"]} for t in prof["transcript"]]
    if sc is not None:
        from . import scenes
        scenes.merge_into_review(doc, sc["segments"], sc["info"])
    if cr is not None:
        from . import crude
        crude.merge_into_review(doc, cr["segments"], cr["info"])
    try:    # shown in the review; the render decides whatever is missing here
        from . import muteplan
        t1 = time.time()
        muteplan.restore(doc, known_plan)
        if muteplan.ensure(video, doc, transcribe=True, scratch=audio_dir):
            analysis["mute_plan_s"] = round(time.time() - t1, 1)
            analysis["elapsed_s"] = round(time.time() - t0, 2)
    except Exception as e:
        print(f"[centre] WARNING: could not decide which mutes silence every channel: {e}", file=sys.stderr, flush=True)
    if prof:
        from . import muteplan
        save_language(lang_file, video, prof, **{**keep, "mute_plan": muteplan.saved_form(doc)})
    rp = review.new_review_path(video, review_dir(a.review_dir), wd)
    rp.parent.mkdir(parents=True, exist_ok=True)
    if rp.exists() and not a.overwrite:
        old = read_json(rp)
        raise SystemExit(f"Review file exists: {rp} (status {old.get('status')}); use --overwrite to replace it")
    if prof and rp.exists():
        try:
            from . import verify
            from .wordlist import WordList
            n = verify.carry_over(read_json(rp), doc, WordList.load(wordlist_path(a.wordlist), _tiers(a.tiers)))
            if n:
                print(f"[analyze] {n} repairs of earlier mute checks are kept", file=sys.stderr, flush=True)
        except Exception as e:      # an old or damaged review: the new one stands on its own
            print(f"[analyze] the repairs of earlier mute checks could not be kept: {e}", file=sys.stderr, flush=True)
    write_json(rp, doc)
    dur = doc["video"]["duration"] or 1
    print(f"[analyze] {video.name}: {len(doc['segments'])} segments, status={doc['status']}, "
          f"{analysis['elapsed_s']}s ({analysis['elapsed_s'] / dur * 60:.1f}s per minute) -> {rp}", file=sys.stderr)
    return rp


def _videos_in(folder: Path, recursive: bool) -> list[Path]:
    it = folder.rglob("*") if recursive else folder.glob("*")
    out = []
    for p in sorted(it):
        if p.suffix.lower() in VIDEO_EXTS and "{edition-" not in p.name.lower() and p.is_file():
            out.append(p)
    return out


def cmd_analyze(a) -> int:
    target = Path(a.video)
    if target.is_dir():
        vids = _videos_in(target, a.recursive)
        if a.limit:
            vids = vids[:a.limit]
        print(f"[analyze] {len(vids)} videos in {target}", file=sys.stderr)
        for v in vids:
            try:
                analyze_one(v, a)
            except SystemExit as e:
                print(f"  skip {v.name}: {e}", file=sys.stderr)
        return 0
    analyze_one(target, a)
    return 0


def cmd_approve(a) -> int:
    from .review import approve
    for p in a.review:
        doc = approve(Path(p), a.by)
        print(f"[approve] {p}: status={doc['status']} by {doc['approved_by']}", file=sys.stderr)
    return 0


def cmd_show(a) -> int:
    doc = read_json(a.review)
    if a.json:
        _print(doc)
        return 0
    print(f"{doc.get('video', {}).get('name')}  status={doc.get('status')}  segments={len(doc.get('segments', []))}")
    for s in doc.get("segments", []):
        flag = "" if s["action"] == s.get("suggested_action") else f" (suggested {s.get('suggested_action')})"
        print(f"  {s['id']}  {s['start']:9.3f} - {s['end']:9.3f}  {s['action']:4s}{flag}  "
              f"conf={s.get('confidence')}  {s.get('reason')}")
    return 0


def cmd_make_edl(a) -> int:
    from . import edl, review
    inputs = list(a.inputs or []) + [x for x in (a.profanity, a.nudity) if x]
    if not inputs:
        raise SystemExit("make-edl needs detector JSON files or a review JSON")
    review_docs = [read_json(p) for p in inputs if p.endswith(".json") and read_json(p).get("schema") == review.SCHEMA]
    if review_docs:
        doc = review_docs[0]
        segs = review.to_render_segments(doc)
        combined = {"type": "combined", "video": doc["video"]["path"], "duration": doc["video"]["duration"],
                    "status": doc["status"], "segments": segs}
    else:
        combined = edl.combine(inputs, video=a.video)
    base = Path(a.output) if a.output else Path(inputs[0]).with_suffix("")
    if str(base).endswith(".cleanfilter"):
        base = Path(str(base)[: -len(".cleanfilter")] + ".cleanfilter")
    edl_path = base if str(base).endswith(".edl") else Path(str(base) + ".edl")
    json_path = Path(a.json) if a.json else edl_path.with_suffix(".combined.json")
    edl.write_edl(edl_path, combined)
    write_json(json_path, combined)
    print(f"[make-edl] {len(combined['segments'])} segments -> {edl_path}, {json_path}", file=sys.stderr)
    return 0


def _run_verify(video: Path, review_json: str, a, fix: bool, changed_only: bool = False) -> dict | None:
    """Verification pass for render/verify commands; prints one machine-readable result line.
    Never raises: a failed check must not stop a render."""
    import json
    from . import outsettings, render, verify
    # with any sound but "original" the clean edition holds one track, made from the main one
    sound = getattr(a, "sound", None) or outsettings.load(config_dir()).get("sound") or render.default_sound()
    try:
        res = verify.run(video, review_json, fix=fix, rounds=a.verify_rounds, passes=max(1, a.verify_passes),
                         changed_only=changed_only,
                         main_only=sound != "original" and not getattr(a, "keep_other_audio", False), mute_mode=getattr(a, "mute_mode", None),
                         stream=getattr(a, "audio_stream", None), model=getattr(a, "model", None),
                         device=getattr(a, "device", "auto"), backend=getattr(a, "backend", None),
                         threshold_db=getattr(a, "centre_threshold", -12.0),
                         wordlist=wordlist_path(getattr(a, "wordlist", None)))
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(f"[verify] could not run: {e}", file=sys.stderr, flush=True)
        print("[verify-result] " + json.dumps({"error": str(e)}), file=sys.stderr, flush=True)
        return None
    short = {k: res[k] for k in ("initial_count", "remaining", "fix", "mute_mode", "elapsed_s", "passes", "settled")}
    short["rounds"] = len(res["rounds"])
    short["changes"] = len(res["changes"])
    short["by_kind"] = {k: sum(1 for i in res["items"] if i["kind"] == k) for k in ("leak", "miss")}
    short["path"] = str(verify.verify_path_for(Path(review_json)))
    print(f"[verify] {verify.summary_line(res)}", file=sys.stderr, flush=True)
    print("[verify-result] " + json.dumps(short), file=sys.stderr, flush=True)
    return res


def cmd_verify(a) -> int:
    video = Path(a.video)
    rj = a.review
    if not rj:
        rj = str(saved_review(video, a))
        if not Path(rj).exists():
            raise SystemExit(f"No --review given and no review file at {rj}")
    res = _run_verify(video, rj, a, a.fix)
    if res is None:
        return 1
    for it in res["items"]:
        where = (f"segment {it['segment_id']} ({it['side']})" if it["kind"] == "leak" else "no segment")
        print(f"  {it['start']:9.3f}  {str(it['word'])[:24]:24s} {where}", file=sys.stderr)
    return 0


def cmd_narrow(a) -> int:
    """Mute only the crude words of the crude lines in a finished review (the language model is not asked)."""
    from . import crude, review
    video = Path(a.video)
    rp = Path(a.review) if a.review else saved_review(video, a)
    if not rp.exists():
        raise SystemExit(f"No review file at {rp}")
    doc = read_json(rp)
    if doc.get("schema") != review.SCHEMA:
        raise SystemExit(f"{rp} is not a review file")
    r = crude.narrow(doc, video)
    if doc.get("status") == "approved":
        doc["status"], doc["approved_at"], doc["approved_by"] = "pending_review", None, None
    out = Path(a.output) if a.output else rp
    review.save(out, doc)
    print(f"[crude] {r['narrowed']} of {r['lines']} muted crude lines now mute only their crude words: "
          f"{r['before_s']:.0f} s of silence became {r['after_s']:.0f} s. {r['left_audible']} mild lines left audible, "
          f"{r['runs_split']} runs of swearing muted word by word -> {out} (needs approval)", file=sys.stderr)
    return 0


def cmd_render(a) -> int:
    from . import loudness as loud_mod, render as render_mod
    from .render import render
    video = Path(a.video)
    edl = a.edl
    if not edl:
        cand = saved_review(video, a)
        if not cand.exists():
            raise SystemExit(f"No --edl given and no review file at {cand}")
        edl = str(cand)
    if a.verify_fix and not a.dry_run and str(edl).lower().endswith(".json"):
        _run_verify(video, str(edl), a, True, changed_only=not a.verify_full)   # fixes the review first; the result is the final state
    res = render(video, edl, out=a.output, edition=a.edition, out_dir=out_dir(a.out_dir), bleep=a.bleep,
                 force=a.overwrite, dry_run=a.dry_run, full_encode=a.full_encode, encoder=a.encoder, out_codec=a.codec,
                 blur_method=a.blur_method, blur_strength=a.blur_strength, blur_boxes=a.blur_boxes,
                 blur_margin=a.blur_margin, subtitles=not a.no_subtitles, mask_subs=not a.no_mask_subs,
                 sidecar=True if a.sidecar_subs else None,
                 wordlist=wordlist_path(a.wordlist),
                 tiers=None if (a.tiers or "default").strip().lower() == "default" else _tiers(a.tiers),
                 force_unapproved=a.force, subtitle_style=a.subtitle_style, substitutions=a.substitutions,
                 hard_cuts=a.hard_cuts, snap=not a.no_snap, mute_mode=a.mute_mode,
                 centre_threshold_db=a.centre_threshold, keep_other_audio=a.keep_other_audio,
                 picture=a.picture or render_mod.default_picture(), sound=a.sound or render_mod.default_sound(),
                 loudness=a.loudness or loud_mod.default_loudness(),
                 cuts_default=a.cuts or (os.environ.get("CLEANFILTER_CUTS") or "blank").strip().lower())
    if a.dry_run:
        print(res["command"])
        _print({k: v for k, v in res.items() if k != "command"})
        return 0
    print(f"[render] -> {res['output']}  ({res['elapsed_s']}s, video: {res['notes'].get('video')}, "
          f"mutes={res['mutes']} cuts={res['skips']} blanked={res.get('blanks', 0)} blurs={res['blurs']}, "
          f"picture: {res.get('picture')}, sound: {res.get('sound')}, loudness: {res.get('loudness')})", file=sys.stderr)
    for s in res["subtitles"]:
        print(f"  subs {s['origin']}: {s.get('input_cues', 0)} cues, dropped {s.get('dropped_in_cut', 0)}, "
              f"clipped {s.get('clipped', 0)}, cleaned {s.get('masked_words', 0)} words ({s.get('style', '-')}), "
              f"kept {s.get('kept_words', 0)}, sentences {s.get('sentences_replaced', 0)}", file=sys.stderr)
    for s in res["sidecars"]:
        print(f"  sidecar {s}", file=sys.stderr)
    for c in res.get("cuts", []):
        card = f"  card {c['card_s']}s: {c['card_title']}. {c['card_text']}" if c.get("card_title") else ""
        print(f"  cut {c['start']:.3f}-{c['end']:.3f} {c['treatment']}{card}", file=sys.stderr)
    if a.verify and not a.verify_fix and str(edl).lower().endswith(".json"):
        _run_verify(video, str(edl), a, False)   # after the output exists; never changes the exit code
    if a.report:
        write_json(a.report, res)
    return 0


def cmd_loudness_samples(a) -> int:
    from . import loudness
    video = Path(a.video)
    if not video.is_file():
        raise SystemExit(f"No such file: {video}")
    rp = Path(a.review) if a.review else saved_review(video, a)
    if a.review and not rp.exists():
        raise SystemExit(f"No review file at {rp}")
    # never next to the film unless asked: the library would show the excerpts as films
    folder = Path(a.out_dir) if a.out_dir else config_dir() / "loudness-samples"
    res = loudness.samples(video, folder, None if a.at is None else loudness.parse_time(a.at), a.seconds, a.sound,
                           rp if rp.exists() else None)
    for r in res:
        print(f"{loudness.LABELS[r['setting']]:15s} {r['I']:6.1f} LUFS  range {r['LRA']:4.1f} LU  peak {r['peak']:5.1f} dBTP  "
              f"{Path(r['path']).name}")
    print(f"In {folder}; the file 'all settings' has each one as a sound track, to switch while it plays")
    return 0


def cmd_summarize(a) -> int:
    from . import review, summary
    from .wordlist import WordList
    rp = Path(a.review)
    doc = read_json(rp)
    if doc.get("schema") != review.SCHEMA:
        raise SystemExit(f"{rp} is not a review file")
    video = Path(a.video) if a.video else Path((doc.get("video") or {}).get("path") or "")
    wl = WordList.load(wordlist_path(a.wordlist), _tiers(a.tiers))
    res = summary.fill_review(doc, video if str(video) and video.exists() else None, wl,
                              overwrite=a.overwrite, model=a.model, device=a.device)
    if not res:
        print("[summary] no bridge cuts without card text", file=sys.stderr)
        return 0
    if not a.dry_run and any(r["source"] == "model" for r in res):
        if doc.get("status") == "approved":
            doc["status"], doc["approved_at"], doc["approved_by"] = "pending_review", None, None
            print("[summary] card text changed: review status reset to pending_review", file=sys.stderr)
        review.save(rp, doc)
    _print([{k: r.get(k) for k in ("id", "source", "text", "reason", "model", "dialogue_source", "stats")} for r in res])
    return 0


def cmd_info(a) -> int:
    from . import devices, encoders
    info = {"version": __version__, "devices": devices.summary(),
            "encoders": {e: encoders.works(e) for e in
                         ("h264_nvenc", "hevc_nvenc", "h264_qsv", "hevc_qsv", "h264_vaapi", "hevc_vaapi")},
            "config_dir": str(config_dir()), "wordlist": wordlist_path(None)}
    chosen = encoders.choose("h264", "auto")
    info["auto_encoder_h264"] = chosen["encoder"]
    from .profanity import choose_backend, default_model
    choice = choose_backend("auto")
    be = choice["backend"]
    info["whisper"] = whisper_status()
    _print(info)
    return 0


def whisper_status() -> dict:
    """Which transcription backend/model 'auto' resolves to, plus whisper.cpp availability."""
    from . import whispercpp
    from .profanity import choose_backend, default_model
    choice = choose_backend("auto")
    be = choice["backend"]
    exe = whispercpp.binary()
    st = {"backend": be, "device": choice["device"], "reason": choice["reason"],
          "requested": os.environ.get("CLEANFILTER_WHISPER_BACKEND") or "auto",
          "model": default_model(be), "whispercpp_bin": exe,
          "models_dir": str(whispercpp.models_dir()),
          "downloaded_models": sorted(p.name for p in whispercpp.models_dir().glob("ggml-*.bin"))
          if whispercpp.models_dir().is_dir() else []}
    if exe:
        bi = whispercpp.binary_info(exe)
        st["whispercpp_cuda_build"] = bi["cuda_build"]
        st["whispercpp_vad"] = bi["vad"]
    return st


def cmd_compare_reviews(a) -> int:
    from .compare import compare, format_report
    res = compare(read_json(a.a), read_json(a.b), tolerance=a.tolerance)
    if a.json:
        _print(res)
    else:
        print(format_report(res, a.a, a.b))
    if a.output:
        write_json(Path(a.output), res)
    return 0


def cmd_serve(a) -> int:
    import uvicorn
    from .web import WebSettings, create_app

    libs = [Path(p) for p in a.library] if a.library else None
    settings = WebSettings(
        libraries=libs if libs else WebSettings().libraries,
        review_dir=Path(a.review_dir) if a.review_dir else WebSettings().review_dir,
        work_dir=Path(a.work_dir) if a.work_dir else WebSettings().work_dir,
        output_mode=a.output_mode or ("clean-library" if a.clean_library and not os.environ.get("CLEANFILTER_OUTPUT_MODE")
                                      else WebSettings().output_mode),
        output_dir=Path(a.out_dir) if a.out_dir else WebSettings().output_dir,
        clean_library=Path(a.clean_library) if a.clean_library else WebSettings().clean_library,
        edition=a.edition or WebSettings().edition,
    )
    app = create_app(settings)
    print(f"[serve] House Cut web UI on http://{a.host}:{a.port} (libraries: {[str(p) for p in settings.libraries]}, "
          f"output_mode={settings.output_mode})", file=sys.stderr)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cleanfilter", description="Local content filter for a Plex library")
    p.add_argument("--version", action="version", version=__version__)
    sp = p.add_subparsers(dest="cmd", required=True)

    def common_paths(q):
        q.add_argument("--work-dir", help="where detector JSON/EDL are written, and the review when no review folder is set (default: next to video)")
        q.add_argument("--wordlist", help="wordlist file (default: $CLEANFILTER_CONFIG/profanity.txt)")

    def prof_opts(q):
        q.add_argument("--source", choices=["auto", "whisper", "subs", "both"], default="whisper",
                       help="whisper (default, accurate word timing); subs = fast subtitle pass; "
                            "auto = subs if present else whisper; both = whisper + subtitle comparison")
        q.add_argument("--backend", choices=["auto", "whispercpp", "faster-whisper"],
                       default=os.environ.get("CLEANFILTER_WHISPER_BACKEND", "auto"),
                       help="transcription backend: auto (default) = faster-whisper on CUDA if the GPU is sm_53+, "
                            "else whisper.cpp on CUDA if an NVIDIA GPU and a CUDA whisper-cli exist, "
                            "else faster-whisper on CPU")
        q.add_argument("--model", default=os.environ.get("CLEANFILTER_WHISPER_MODEL") or None,
                       help="model (default: large-v3-turbo for whisper.cpp, small for faster-whisper). "
                            "whisper.cpp also accepts e.g. large-v3-turbo-q5_0 / -q8_0 or a ggml .bin path")
        q.add_argument("--vad", action=argparse.BooleanOptionalAction, default=True,
                       help="voice activity detection during transcription (default: on)")
        q.add_argument("--thorough", action=argparse.BooleanOptionalAction, default=None,
                       help="also transcribe the centre channel alone (surround tracks only) and add the "
                            "words the main pass missed. Default: on when transcription runs on a GPU "
                            "(about 2 minutes extra per film), off on CPU. --no-thorough turns it off")
        q.add_argument("--transcribe-again", action="store_true",
                       help="transcribe the film again even when an earlier analysis saved what it heard "
                            "(default: reuse it, so a changed word list takes minutes instead of a full pass)")
        q.add_argument("--mode", choices=["full", "guided"], default=None,
                       help="with subtitles: full (default) = whole-film Whisper pass plus a close look at every "
                            "listed word; guided = only look around the subtitle lines with listed words (faster, "
                            "misses words the subtitles leave out). $CLEANFILTER_PROFANITY_MODE sets the default")
        q.add_argument("--close-pass", action=argparse.BooleanOptionalAction, default=None,
                       help="time every listed word with a close look at the audio around it (default: on); "
                            "--no-close-pass uses Whisper's own word times as before")
        q.add_argument("--compute-type", default="int8")
        q.add_argument("--threads", type=int, default=int(os.environ.get("CLEANFILTER_THREADS", "0")))
        q.add_argument("--language", default="en")
        q.add_argument("--tiers", default="default", help="comma list, e.g. strong,blasphemy; 'all' includes mild")
        q.add_argument("--pad-before", type=float, default=0.08)
        q.add_argument("--pad-after", type=float, default=0.40,
                       help="seconds muted after the word (default 0.40: whisper.cpp word ends come early; see docs/reference/multipass-report.md)")
        q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    def nud_opts(q, prefix=False):
        q.add_argument("--fps", type=float, default=2.0)
        q.add_argument("--threshold", type=float, default=0.45)
        q.add_argument("--include-suggestive", action="store_true")
        q.add_argument("--nudity-pad" if prefix else "--pad", type=float, default=0.5)
        q.add_argument("--merge-gap", type=float, default=1.5)
        q.add_argument("--min-hits", type=int, default=1)
        q.add_argument("--policy", choices=["auto", "cut", "blur"], default="auto",
                       help="auto: cut if explicit class or longer than --cut-longer-than, else blur")
        q.add_argument("--cut-longer-than", type=float, default=10.0)
        q.add_argument("--cut-classes", help="comma list of NudeNet classes that force a cut in auto policy")
        q.add_argument("--nudity-model", default=os.environ.get("CLEANFILTER_NUDITY_MODEL", "auto"),
                       help="320n (bundled), 640m (larger, GPU recommended), auto (640m when inference runs on "
                            "CUDA, else 320n), or a path to NudeNet ONNX weights. 640m.onnx (~104 MB) is downloaded "
                            "on first use into the models dir (/config/models) and sha256-checked; set "
                            "CLEANFILTER_NUDENET_DOWNLOAD=0 to never download (offline setups; then 640m is used "
                            "only if 640m.onnx is already there or CLEANFILTER_NUDENET_640M points to it). If the "
                            "download fails the scan falls back to 320n with a warning")
        q.add_argument("--no-letterbox-crop", action="store_true",
                       help="feed the whole frame padded to a square (old behaviour) instead of cropping black bars")
        q.add_argument("--class-thresholds",
                       help="per-class confirmation thresholds, e.g. MALE_GENITALIA_EXPOSED=0.55 "
                            "(default; 'none' disables overrides)")
        q.add_argument("--confirm-fps", type=float, default=12.0,
                       help="dense re-sample rate used to confirm each hit (0 = trust single frames)")
        q.add_argument("--confirm-min-frames", type=int, default=5,
                       help="consecutive dense frames (same class, consistent box) needed to confirm")
        q.add_argument("--confirm-max-gap", type=int, default=2,
                       help="missed dense frames tolerated inside a confirming run")
        q.add_argument("--box-margin", type=float, default=0.25,
                       help="grow confirmed blur boxes by this fraction of their size on each side")
        q.add_argument("--no-verify", action="store_true",
                       help="skip the second opinion (SigLIP looks at every NudeNet box with context and rejects "
                            "costumes, faces, hands, objects); rejected detections are otherwise left out of the review")
        q.add_argument("--verify-accept", type=float, default=0.2,
                       help="second-opinion score a segment needs to stand (median over its frames, 0-1)")
        q.add_argument("--no-shot-coverage", action="store_true",
                       help="blur only around the detections instead of each accepted shot from its first frame "
                            "to its last (the blur then flickers when the detector misses frames)")
        q.add_argument("--no-tonemap", action="store_true",
                       help="feed HDR frames to NudeNet without tone-mapping them to SDR (old behaviour)")
        if not prefix:
            q.add_argument("--classes")
            q.add_argument("--resolution", type=int, default=None,
                           help="model input height (default 320 for 320n, 448 for 640m with crop)")
            q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    q = sp.add_parser("detect-profanity", help="find words to mute")
    q.add_argument("video")
    q.add_argument("-o", "--output")
    q.add_argument("--subs", help="subtitle file to use instead of auto-discovery")
    q.add_argument("--audio-stream", type=int, default=None,
                       help="audio stream index to transcribe (default: pick the main English track)")
    prof_opts(q)
    common_paths(q)
    q.set_defaults(func=cmd_detect_profanity)

    q = sp.add_parser("detect-nudity", help="find visual segments to cut or blur")
    q.add_argument("video")
    q.add_argument("-o", "--output")
    nud_opts(q)
    common_paths(q)
    q.set_defaults(func=cmd_detect_nudity)

    q = sp.add_parser("detect-scenes", help="find sex scenes (zero-shot image model on keyframes)")
    q.add_argument("video")
    q.add_argument("-o", "--output")
    q.add_argument("--prompts", help="prompt file (default: $CLEANFILTER_CONFIG/scene-prompts.txt)")
    q.add_argument("--nudity", help="nudity or review JSON whose nudity segments are used as a weak cue")
    q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    common_paths(q)
    q.set_defaults(func=cmd_detect_scenes)

    q = sp.add_parser("detect-crude", help="find crude and sexual lines (language model from Settings, or the local filter) in a video, .srt or Whisper JSON")
    q.add_argument("input", help="video file, .srt/.vtt subtitle file, or profanity JSON with Whisper words")
    q.add_argument("-o", "--output")
    q.add_argument("--subs", help="subtitle file to judge instead of the embedded track (with a video or JSON input)")
    q.add_argument("--wordlist")
    q.add_argument("--tiers", default="default")
    q.add_argument("--mute-threshold", type=float, help="score that mutes a line (default: 0.5)")
    q.add_argument("--review-threshold", type=float, help="score that adds a line for review (default: 0.25)")
    q.add_argument("--llm", action=argparse.BooleanOptionalAction, default=True,
                   help="use the language model from Settings or CLEANFILTER_LLM_*, when there is one (default: on); "
                        "--no-llm keeps everything local with the weaker filter")
    q.add_argument("--profanity", help="profanity JSON of the same film: gives the subtitle clock offsets and audio track")
    q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    q.set_defaults(func=cmd_detect_crude)

    q = sp.add_parser("analyze", help="run detectors and write <video>.cleanfilter.json (status pending_review)")
    q.add_argument("video", help="video file or folder")
    q.add_argument("--recursive", action="store_true")
    q.add_argument("--limit", type=int)
    q.add_argument("--review-dir", help="where review JSON goes (default: next to video)")
    q.add_argument("--overwrite", action="store_true", help="replace an existing review file")
    q.add_argument("--keep-detector-json", action="store_true")
    q.add_argument("--no-profanity", action="store_true")
    q.add_argument("--no-nudity", action="store_true")
    q.add_argument("--scenes", action=argparse.BooleanOptionalAction, default=True,
                   help="sex-scene detection with a zero-shot image model (default: on; --no-scenes to skip)")
    q.add_argument("--scene-prompts", help="prompt file (default: $CLEANFILTER_CONFIG/scene-prompts.txt)")
    q.add_argument("--crude", action=argparse.BooleanOptionalAction, default=True,
                   help="crude-line filter: mute lines that are sexual or crude by meaning, judged by the "
                        "language model set up in Settings or by a weaker local filter (default: on; --no-crude turns it off)")
    q.add_argument("--llm", action=argparse.BooleanOptionalAction, default=True,
                   help="use the language model from Settings or CLEANFILTER_LLM_*, when there is one (default: on); "
                        "--no-llm keeps everything local with the weaker filter")
    prof_opts(q)
    nud_opts(q, prefix=True)
    common_paths(q)
    q.set_defaults(func=cmd_analyze)

    q = sp.add_parser("approve", help="mark review file(s) approved so render will run")
    q.add_argument("review", nargs="+")
    q.add_argument("--by")
    q.set_defaults(func=cmd_approve)

    q = sp.add_parser("show", help="print a review file")
    q.add_argument("review")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_show)

    q = sp.add_parser("make-edl", help="combine segments into .edl + combined JSON")
    q.add_argument("inputs", nargs="*")
    q.add_argument("--profanity")
    q.add_argument("--nudity")
    q.add_argument("--video")
    q.add_argument("-o", "--output")
    q.add_argument("--json")
    q.set_defaults(func=cmd_make_edl)

    q = sp.add_parser("render", help="render the cleaned edition (requires an approved review file)")
    q.add_argument("video")
    q.add_argument("--edl", help="approved review JSON (default: <video>.cleanfilter.json), or .edl with --force")
    q.add_argument("-o", "--output")
    q.add_argument("--out-dir")
    q.add_argument("--review-dir")
    q.add_argument("--edition", default="Clean")
    q.add_argument("--bleep", action="store_true")
    q.add_argument("--force", action="store_true", help="render even if the review is not approved")
    q.add_argument("--overwrite", action="store_true", help="overwrite an existing output file")
    q.add_argument("--full-encode", action="store_true",
                   help="encode the picture again even when only mutes or subtitles changed (by default the picture "
                        "is then copied from the existing clean copy)")
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--encoder", choices=["auto", "nvenc", "qsv", "vaapi", "software"], default="auto")
    q.add_argument("--codec", choices=["auto", "h264", "hevc"], default="auto")
    q.add_argument("--blur-method", choices=["gaussian", "box", "pixelate"], default="gaussian")
    q.add_argument("--blur-strength", type=float, default=1.0)
    q.add_argument("--blur-boxes", choices=["interpolate", "hold"], default="interpolate")
    q.add_argument("--blur-margin", type=float, default=0.15)
    q.add_argument("--no-subtitles", action="store_true")
    q.add_argument("--sidecar-subs", action="store_true",
                   help="also write the clean subtitles next to the output (name.en.srt, name.en.forced.srt); "
                        "by default they are only embedded in the MKV")
    q.add_argument("--no-mask-subs", action="store_true")
    q.add_argument("--tiers", default="default",
                   help="wordlist tiers for subtitle cleaning (default: the tiers the film was analysed with)")
    q.add_argument("--wordlist")
    q.add_argument("--subtitle-style", choices=["stars", "clean", "playful", "remove"],
                   help="how muted words look in subtitles (default: the film's review setting, else "
                        "$CLEANFILTER_SUBTITLE_STYLE, else stars)")
    q.add_argument("--substitutions",
                   help="substitution map for clean/playful subtitles (default: $CLEANFILTER_CONFIG/subtitle-substitutions.txt)")
    q.add_argument("--report", help="write render report JSON here")
    q.add_argument("--hard-cuts", action="store_true",
                   help="old-style hard splices: no snapping, no fades, no bridge cards")
    q.add_argument("--no-snap", action="store_true",
                   help="keep cut edges exactly as reviewed (fades and bridge cards still apply)")
    q.add_argument("--verify", action="store_true",
                   help="after rendering, listen to the clean audio and report listed words still recognisable "
                        "(the output is never blocked by this)")
    q.add_argument("--verify-fix", action="store_true",
                   help="before rendering, verify and repair the review: widen mutes that leak a word and add "
                        "mutes for words nobody listed, up to --verify-rounds rounds; new segments are "
                        "marked source=verify. The whole film is listened to until a pass hears nothing (up to "
                        "--verify-passes times); a later render only listens where the review has changed")
    q.add_argument("--verify-rounds", type=int, default=3, help="most repairs in a row before the next pass (default 3)")
    q.add_argument("--verify-passes", type=int, default=4, help="most times --verify-fix listens to the whole film (default 4)")
    q.add_argument("--verify-full", action="store_true",
                   help="with --verify-fix: listen to the whole film also when only a few mutes changed since the last check")
    q.add_argument("--picture", choices=["original", "1080p-sdr", "4k-sdr", "4k-hdr"], default=None,
                   help="picture of the clean edition: 1080p-sdr (default; scaled down and HDR converted to SDR, "
                        "small files), 4k-sdr, 4k-hdr (lower bitrate only) or original (untouched when nothing "
                        "has to change it). A source that already fits is copied. $CLEANFILTER_PICTURE sets the default")
    q.add_argument("--sound", choices=["original", "5.1", "stereo", "both"], default=None,
                   help="sound of the clean edition, made after the mutes: both (default: a stereo track with the "
                        "dialogue at full level, played by default, plus a 5.1 track), stereo, 5.1, or original "
                        "(every kept track in its own layout). $CLEANFILTER_SOUND sets the default")
    q.add_argument("--loudness", choices=["off", "clearer", "night"], default=None,
                   help="make the sound comfortable on a TV at normal volume, after the mutes: off (default), clearer "
                        "(speech up, loud scenes gently down) or night (stronger). The sound is then always encoded "
                        "again, also with --sound original. $CLEANFILTER_LOUDNESS sets the default")
    q.add_argument("--cuts", choices=["blank", "splice"], default=None,
                   help="what a cut without its own setting does: blank (default; black screen and silence, the "
                        "film keeps its length) or splice (the scene is removed, with a fade or a card). "
                        "$CLEANFILTER_CUTS sets the default")
    q.add_argument("--keep-other-audio", action="store_true",
                   help="keep every audio track of the source. By default the clean edition keeps the main "
                        "track (first, default) and tracks in the same language that line up with it, and drops "
                        "other-language and commentary tracks, because the mutes are timed to the analysed dialogue")
    q.add_argument("--mute-mode", choices=["all", "centre"], default=None,
                   help="all: silence every channel over a mute. centre: on surround tracks silence the centre "
                        "(dialogue) channel, and the other channels only where they carry the word too, so music "
                        "and effects play through (default: the film's review setting, else centre)")
    q.add_argument("--centre-threshold", type=float, default=-12.0,
                   help="--mute-mode centre: tag a mute \"loud music here\" where the other channels are above "
                        "this many dB relative to the centre channel (default -12); a tag only")
    q.set_defaults(func=cmd_render)

    q = sp.add_parser("loudness-samples", help="write the same excerpt of a film in every loudness setting, to pick one by ear")
    q.add_argument("video")
    q.add_argument("--at", help="where the excerpt starts, 1:02:03 or seconds (default: 40%% into the film)")
    q.add_argument("--seconds", type=float, default=60.0)
    q.add_argument("--sound", choices=["stereo", "5.1", "both", "original"], default="stereo", help="as for render (default: stereo)")
    q.add_argument("--out-dir", help="folder for the files (default: loudness-samples in the config folder)")
    q.add_argument("--review", help="review JSON whose mutes are applied (default: the video's review file, if there is one)")
    q.add_argument("--review-dir")
    q.set_defaults(func=cmd_loudness_samples)

    q = sp.add_parser("verify", help="listen to a review's clean audio and report listed words still recognisable")
    q.add_argument("video")
    q.add_argument("--review", help="review JSON (default: the video's review file)")
    q.add_argument("--fix", action="store_true", help="widen leaking mutes / add missing ones and repeat")
    q.add_argument("--verify-rounds", type=int, default=3, help="most repairs in a row with --fix (default 3)")
    q.add_argument("--verify-passes", type=int, default=4, help="most times --fix listens to the whole film (default 4)")
    q.add_argument("--mute-mode", choices=["all", "centre"], default=None, help="as for render (default: the review's)")
    q.add_argument("--centre-threshold", type=float, default=-12.0)
    q.add_argument("--audio-stream", type=int, default=None)
    q.add_argument("--model", default=os.environ.get("CLEANFILTER_WHISPER_MODEL") or None)
    q.add_argument("--backend", choices=["auto", "whispercpp", "faster-whisper"], default=None)
    q.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    q.add_argument("--review-dir")
    q.set_defaults(func=cmd_verify)

    q = sp.add_parser("narrow-crude", help="mute only the crude words of the crude lines in a finished review, "
                      "without asking the language model again")
    q.add_argument("video")
    q.add_argument("--review", help="review JSON (default: the video's review file)")
    q.add_argument("--review-dir")
    q.add_argument("-o", "--output", help="write the changed review here instead of over the review file")
    q.set_defaults(func=cmd_narrow)

    q = sp.add_parser("summarize", help="write bridge-card text for long cuts in a review file (local model)")
    q.add_argument("review", help="review JSON (<video>.cleanfilter.json)")
    q.add_argument("--video", help="video file (default: the path stored in the review file)")
    q.add_argument("--overwrite", action="store_true", help="replace card text that is already there")
    q.add_argument("--model", help="summary model (default: $CLEANFILTER_SUMMARY_MODEL or qwen3-4b)")
    q.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    q.add_argument("--dry-run", action="store_true", help="print the cards, do not save them")
    q.add_argument("--tiers", default="default")
    q.add_argument("--wordlist")
    q.set_defaults(func=cmd_summarize)

    q = sp.add_parser("compare-reviews", help="compare two analysis results (review or profanity JSON) of the same title")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--tolerance", type=float, default=3.0, help="max start-time distance (s) for matching segments")
    q.add_argument("--json", action="store_true")
    q.add_argument("-o", "--output", help="write comparison JSON here")
    q.set_defaults(func=cmd_compare_reviews)

    q = sp.add_parser("info", help="show detected devices and working encoders")
    q.set_defaults(func=cmd_info)

    q = sp.add_parser("serve", help="start the web review UI")
    q.add_argument("--host", default="0.0.0.0")
    q.add_argument("--port", type=int, default=int(os.environ.get("CLEANFILTER_PORT", "8787")))
    q.add_argument("--library", action="append", help="library root path (repeatable; default: $CLEANFILTER_LIBRARIES or /data)")
    q.add_argument("--review-dir", help="directory for .cleanfilter.json review files")
    q.add_argument("--work-dir", help="directory for temporary/work files")
    q.add_argument("--output-mode", choices=["same-folder", "separate-dir", "clean-library"], help="where Clean editions are written")
    q.add_argument("--clean-library", help="root of a separate clean library (output mode clean-library): Title (Year)/Title (Year).mkv inside it; default $CLEANFILTER_CLEAN_LIBRARY")
    q.add_argument("--out-dir", help="output directory when --output-mode separate-dir is used")
    q.add_argument("--edition", help="Plex edition name (default: Clean)")
    q.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    media.require_tools()
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
