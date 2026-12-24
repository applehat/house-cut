/* Review screen. Classic script loaded after index.html's inline script; shares its globals
   (api, toast, fmtTime, esc, switchTab, currentVideoId, currentVideo, currentReview, dirty, ...). */
"use strict";

const RV_ACTIONS = ["mute", "blur", "cut", "keep"];
const RV_CLIP_GRID = 5, RV_CLIP_LEN = 12;
// Language is audio-only: a spoken word can be muted or kept, never blurred or cut.
// Picture detections can be blurred, cut or kept. Manual segments may use anything.
const RV_VISUAL_CATS = { "nudity": 1, "sex scene": 1 };
function rvIsLanguage(s) { const c = s.category || "manual"; return c !== "manual" && !RV_VISUAL_CATS[c]; }
function rvActionsFor(s) {
  const c = s.category || "manual";
  if (c === "manual") return RV_ACTIONS;
  return RV_VISUAL_CATS[c] ? ["blur", "cut", "keep"] : ["mute", "keep"];
}
/* ---- what a mute silences ----
   Language rows offer Mute all (every speaker goes silent), Mute dialogue (only the dialogue channel; music
   and effects play on) and Keep. The one that will really happen is lit, with the reason next to it. The
   automatic choice (s.mute_auto) comes from the server and is what the render uses too; a tap on another
   choice sets s.mute_all, which always wins. */
const RV_SOUND_WHY = { shouted: "shouted", heard: "the word is also in the other speakers", spoken: "normal speech" };
function rvFilmMutesAll() { const a = currentReview && currentReview.audio; return !!a && a.mute_mode === "all"; }
function rvNoCentre() { const p = currentReview && currentReview.mute_plan; return !!p && p.centre === false; }
// {all: true | false | null (not known yet), why, by}
function rvSound(s) {
  if (rvNoCentre()) return { all: true, why: "", by: "film" };
  if (rvFilmMutesAll()) return { all: true, why: "this film is set to Everything", by: "film" };
  if (s.mute_all === true || s.mute_all === false) {
    if (s.mute_all && !s.mute_by && (s.source === "verify" || s.widened)) return { all: true, why: "the mute check still heard the word", by: "check" };
    return { all: s.mute_all, why: "your choice", by: "you" };
  }
  const d = s.mute_auto;
  if (!d) return { all: null, why: "", by: "auto" };
  return { all: !!d.all, why: RV_SOUND_WHY[d.why] || "", by: "auto", listened: d.listened };
}
function rvThreeWay(s) { return rvIsLanguage(s) && !rvNoCentre(); }
// the buttons of a segment, as [value for rvSetAction, label, lit?, colour class, tooltip, disabled?]
function rvChoices(s) {
  if (!rvThreeWay(s)) {
    return rvActionsFor(s).map(function(x) { return [x, rvCap(x), s.action === x, "sel-" + x, "", false]; });
  }
  const m = s.action === "mute", snd = rvSound(s), fixed = rvFilmMutesAll();
  return [
    ["mute:all", "Mute all", m && snd.all === true, "sel-muteall", "Every speaker goes silent", false],
    ["mute:dlg", "Mute dialogue", m && snd.all === false, "sel-mute", fixed ? "This film is set to silence everything (Muting on surround tracks, at the top)" : "Only the dialogue channel goes silent; music and effects play on", fixed],
    ["keep", "Keep", s.action === "keep", "sel-keep", "Leave it as it is", false],
  ];
}
function rvChoiceBtns(s, cls) {
  return rvChoices(s).map(function(c) {
    const k = [cls || "", c[2] ? c[3] : ""].join(" ").trim();
    return '<button data-a="' + c[0] + '"' + (k ? ' class="' + k + '"' : "") + ' aria-pressed="' + (c[2] ? "true" : "false") + '"' + (c[4] ? ' title="' + esc(c[4]) + '"' : "") + (c[5] ? " disabled" : "") + ">" + esc(c[1]) + "</button>";
  }).join("");
}
// only where the automatic choice leaves that music playing: a shouted word is Mute all already
function rvLoudMusic(s) { return s.action === "mute" && !!(s.mute_auto && s.mute_auto.music && !s.mute_auto.all) && rvThreeWay(s); }
// one line under a muted row: what goes silent and why
function rvSoundHtml(s) {
  if (s.action !== "mute" || !rvThreeWay(s)) return "";
  const x = rvSound(s);
  let t = x.all === null ? (rv.soundErr ? "Muted; the render decides whether everything goes silent" : "Muted; working out what goes silent\u2026") : (x.all ? "Everything goes silent" : "Music and effects play on") + (x.why ? ": " + x.why : "");
  if (x.by === "you" && s.mute_auto && !!s.mute_auto.all !== x.all) t += " (automatic: " + (s.mute_auto.all ? "Mute all, " : "Mute dialogue, ") + (RV_SOUND_WHY[s.mute_auto.why] || "") + ")";
  return '<div class="rv-sound">' + esc(t) + "</div>";
}
function rvMusicPill(s) {
  return rvLoudMusic(s) ? '<span class="pill warn" title="Music or effects are loud in the other speakers during this word. Pick Mute all if it still gives the word away.">loud music here</span>' : "";
}
function rvSoundKeys(s) {
  if (s.action !== "mute" || !rvThreeWay(s)) return [];
  const x = rvSound(s), out = x.all === null ? [] : [x.all ? "all" : "dlg"];
  if (rvLoudMusic(s)) out.push("music");
  if (x.by === "you") out.push("you");
  return out;
}
// set what a muted segment silences; choosing what the automatic would do anyway leaves it automatic
function rvSetSound(s, all) {
  const d = s.mute_auto;
  if (all == null || (d && !!d.all === all)) { delete s.mute_all; delete s.mute_by; }
  else { s.mute_all = all; s.mute_by = "you"; }
}
// fetch the automatic choices (the server works out the ones that are missing)
async function rvLoadSound() {
  const vid = currentVideoId;
  if (!vid || !currentReview) return;
  rv.soundErr = "";
  try {
    const d = await api("/api/review/" + encodeURIComponent(vid) + "/mute-plan", { method: "POST" });
    if (vid !== currentVideoId || !currentReview) return;
    currentReview.mute_plan = d.mute_plan;
    for (const s of rvSegs()) if (d.decisions[s.id]) s.mute_auto = d.decisions[s.id];
  } catch (e) {
    if (vid !== currentVideoId || !currentReview) return;
    rv.soundErr = e.message || "error";
  }
  const y = window.scrollY;
  rvRenderAll();
  window.scrollTo(0, y);
  RvPlayer.refreshClean();
}
function rvRenderSoundNote() {
  const el = rvEl("rvSoundNote");
  const segs = rvSegs().filter(function(s) { return s.action === "mute" && rvIsLanguage(s); });
  let t = "";
  if (!segs.length) t = "";
  else if (rvNoCentre()) t = "This soundtrack (" + (currentReview.mute_plan.layout || "unknown layout") + ") has no separate dialogue channel, so every mute silences everything.";
  else if (rv.soundErr) t = "Could not work out what each mute silences: " + rv.soundErr;
  else if (!rvFilmMutesAll() && segs.some(function(s) { return s.mute_all == null && s.mute_auto && !s.mute_auto.all && !s.mute_auto.listened; }))
    t = "The other speakers have not been listened to yet. Run check (or the render) does that, and switches a row to Mute all if the word is there too.";
  el.textContent = t;
  el.style.display = t ? "" : "none";
}
// what the clean edition does to the subtitle text of a muted word: per-film style (review JSON
// "subtitles": {"style"}), else the server default; previews come from /api/subtitles/preview
const RV_SUB_STYLES = { stars: "*****", clean: "Clean words", playful: "Playful words", remove: "Remove the word" };
const RV_CRUDE = "crude sentence";
const RV_SENTENCE_MASK = "[...]";
function rvSubStyle() {
  const st = currentReview && currentReview.subtitles && currentReview.subtitles.style;
  return st || (typeof sysInfo !== "undefined" && sysInfo && sysInfo.subtitle_style_default) || "stars";
}
// What a muted crude line without text of the reviewer's own reads as (subclean.Cleaner._line_text): the
// line with [...] for the crude words.
function rvCrudeSub(s) {
  const line = s.crude && s.crude.line, words = String((s.crude && s.crude.words) || "").replace(/[.,!?;:\s]+$/, "");
  if (!line || !words || line.replace(/[.,!?;:\s]+$/, "") === words || line.indexOf(words) < 0) return RV_SENTENCE_MASK;
  return line.split(words).join(RV_SENTENCE_MASK);
}
const RV_SNAP = 0.05;
const RV_ICON_PLAY = '<svg viewBox="0 0 24 24"><path d="M7 4.5v15l13-7.5z"/></svg>';
const RV_ICON_PAUSE = '<svg viewBox="0 0 24 24"><path d="M6 4h4.5v16H6zM13.5 4H18v16h-4.5z"/></svg>';
const RV_ICON_CHECK = '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7"/></svg>';

/* cut treatment (see cutplan.py): bridge = fade to a short card, plain = gentle cut, obscure = reserved */
const RV_BRIDGE_MIN_S = 5;
// A cut without its own setting follows the Render dialog's "Cut scenes" choice; the server default is a
// black screen with silence, which keeps the film's length (nothing is spliced).
function rvDefaultTreatment(s) {
  if (typeof sysInfo === "undefined" || !sysInfo || sysInfo.cuts_default !== "splice") return "blank";
  return s.category === "sex scene" || (s.end - s.start) >= RV_BRIDGE_MIN_S ? "bridge" : "plain";
}
function rvTreatment(s) { return ["bridge", "plain", "obscure", "blank"].indexOf(s.treatment) !== -1 ? s.treatment : rvDefaultTreatment(s); }
function rvSkipped(sec) { const t = Math.max(1, Math.round(sec)); const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), x = t % 60; return h ? h + ":" + String(m).padStart(2, "0") + ":" + String(x).padStart(2, "0") : m + ":" + String(x).padStart(2, "0"); }

function rvLoad(key, dflt) { try { const v = localStorage.getItem(key); return v == null ? dflt : v; } catch (e) { return dflt; } }
function rvStore(key, val) { try { localStorage.setItem(key, val); } catch (e) {} }
function rvEl(id) { return document.getElementById(id); }
function rvClamp(x, lo, hi) { return Math.min(hi, Math.max(lo, x)); }

const rv = {
  sel: null,
  fCat: "", fTier: "", fStr: "", fSound: "", soundErr: "", unrev: false, view: "time",
  lead: Number(rvLoad("rv_lead", "3")) || 3,
  preview: rvLoad("rv_preview", "1") !== "0",
  expanded: new Set(),
  undoSnap: null, undoTimer: null,
  q: { active: false, order: [], pos: 0, stopAt: null, done: false },
  rev: 0, saving: null, saveTimer: null, saveErr: "",
  drag: null, scrub: null,
  byId: new Map(), sorted: [],
  ovEls: new Map(),
  win: { start: 0, span: 30 },
  dEls: null,
  fxKey: "", lastTimeText: "", idCounter: 0, cutFlashTimer: null,
};

/* ================= formatting helpers ================= */

function rvT2(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = (s % 60).toFixed(2).padStart(5, "0");
  return h > 0 ? h + ":" + String(m).padStart(2, "0") + ":" + r : String(m).padStart(2, "0") + ":" + r;
}
function rvClock(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? h + ":" + String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0") : m + ":" + String(r).padStart(2, "0");
}
function rvDurText(sec) {
  const s = Math.round(Number(sec) || 0);
  if (!s) return "";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h > 0 ? h + "h " + m + "m" : m + "m " + (s % 60) + "s";
}
function rvCap(s) { s = String(s || ""); return s.charAt(0).toUpperCase() + s.slice(1); }
function rvSnapT(t) { return Math.round(t / RV_SNAP) * RV_SNAP; }
function rvRound(t) { return Math.round(t * 1000) / 1000; }
function rvTierCls(tier) {
  return tier === "strong" ? "err" : tier === "moderate" ? "warn" : tier === "blasphemy" ? "purple" : tier === "mild" ? "" : "info";
}
function rvCatCls(cat) { return cat === "nudity" ? "purple" : cat === "profanity" ? "info" : cat === "manual" ? "" : "warn"; }
function rvWord(s) {
  const raw = String(s.label != null && s.label !== "" ? s.label : (s.reason || "")).toLowerCase().trim();
  return raw.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "") || raw || "(unknown)";
}

/* ================= data helpers ================= */

function rvSegs() { return currentReview && currentReview.segments ? currentReview.segments : []; }
function rvSelSeg() { return rv.sel ? rv.byId.get(rv.sel) || null : null; }
function rvDur() {
  const d = RvPlayer.dur || (currentVideo && Number(currentVideo.duration)) || 0;
  if (d > 0) return d;
  let m = 0;
  for (const s of rvSegs()) m = Math.max(m, Number(s.end) || 0);
  return m + 10;
}
function rvIndex() {
  const segs = rvSegs();
  rv.byId = new Map();
  for (const s of segs) {
    if (!s.id) s.id = rvNewId();
    rv.byId.set(s.id, s);
  }
  rv.sorted = segs.slice().sort(function(a, b) { return a.start - b.start || a.end - b.end; });
}
function rvNewId() { rv.idCounter++; return "m" + Date.now().toString(36) + rv.idCounter; }
function rvReviewedCount() { let n = 0; for (const s of rvSegs()) if (s.reviewed) n++; return n; }
/* ---- kinds, tiers and strength ----
   The list is filtered by the kind of content first (Language, Nudity, Sex scenes, ...). Word tiers
   only exist for Language. Every item is a machine suggestion; the analyzer marks the ones it is
   unsure about with confirmed=false and suggests leaving them alone ("keep"). The UI calls those
   "less certain" and shows them faded in place, never hidden. */
const RV_KIND_LABEL = { "profanity": "Language", "nudity": "Nudity", "sex scene": "Sex scenes", "crude sentence": "Crude sentences", "manual": "Manual" };
const RV_KIND_ORDER = ["profanity", "nudity", "sex scene", "crude sentence", "manual"];
function rvKindOf(s) { return s.category || "manual"; }
function rvKindLabel(k) { return RV_KIND_LABEL[k] || rvCap(k); }
function rvKindPill(k) { return k === "profanity" ? "language" : k; }
function rvKindNoun(k) { return k === "profanity" ? "language" : k === "nudity" || k === "manual" ? k : k + "s"; }
function rvTiers(s) { return String(s.tier || "").split(",").map(function(t) { return t.trim().toLowerCase(); }).filter(Boolean); }
function rvLessCertain(s) { return s.confirmed === false; }
// less certain and still at the suggested "keep": the review queue skips these
function rvParked(s) { return rvLessCertain(s) && s.action === "keep"; }
function rvKindKeys(m) {
  return Object.keys(m).sort(function(a, b) {
    const ia = RV_KIND_ORDER.indexOf(a), ib = RV_KIND_ORDER.indexOf(b);
    return (ia < 0 ? 50 : ia) - (ib < 0 ? 50 : ib) || a.localeCompare(b);
  });
}
// the kind the list is showing: the chosen one, or the only kind in the film
function rvCatNow() {
  if (rv.fCat) return rv.fCat;
  const ks = new Set(rvSegs().map(rvKindOf));
  return ks.size === 1 ? Array.from(ks)[0] : "";
}
function rvMatch(s, f) {
  if (f.unrev && s.reviewed) return false;
  if (f.cat && rvKindOf(s) !== f.cat) return false;
  if (f.tier && rvTiers(s).indexOf(f.tier) === -1) return false;
  if (f.sound && rvSoundKeys(s).indexOf(f.sound) === -1) return false;
  if (f.str && (f.str === "less") !== rvLessCertain(s)) return false;
  return true;
}
function rvFilt(skip) {
  const f = { cat: rvCatNow(), tier: rv.fTier, str: rv.fStr, sound: rv.fSound, unrev: rv.unrev };
  if (skip) f[skip] = "";
  return f;
}
function rvPass(s) { return rvMatch(s, rvFilt()); }
// "Why it was flagged", in plain words, from what the detector stored
function rvWhy(s) {
  const c = Array.isArray(s.confirm) ? s.confirm[0] : s.confirm;
  if (c && c.frames) return "seen in " + (c.hit_frames || 0) + " of " + c.frames + " nearby frames";
  const r = String(s.reason || "");
  if (s.category === "sex scene") {
    const m = r.match(/(\d+) of (\d+) shots clearly look/), p = r.match(/peak ([01](?:\.\d+)?)/);
    if (m) return m[1] + " of " + m[2] + " shots clearly look sexual or nude to the image model" + (p ? ", strongest frame " + Math.round(Number(p[1]) * 100) + "%" : "");
  }
  if (s.category === RV_CRUDE && s.crude && s.crude.score != null) return (s.crude.why ? String(s.crude.why) + (s.crude.category && s.crude.category !== s.crude.why ? " (" + s.crude.category + ")" : "") + ", " : "") + "crude-language score " + Math.round(Number(s.crude.score) * 100) + "%" + (rvLessCertain(s) ? ", below the mute threshold" : "");
  return "";
}
function rvPretty(label) {
  return String(label).split(",").map(function(p) { return p.trim().replace(/_/g, " ").toLowerCase().replace(/^./, function(c) { return c.toUpperCase(); }); }).join(", ");
}
function rvLabel(s) {
  const raw = s.label != null && s.label !== "" ? String(s.label) : (s.reason || "");
  return s.category === "nudity" ? rvPretty(raw) : raw;
}
function rvSnapshotNow() { return JSON.stringify(rvSegs()); }

/* ================= player abstraction ================= */

const RvPlayer = {
  v: null, vid: null, info: null, dur: 0, mode: "clip",
  clipStart: 0, clipLen: 0, hasClip: false, wantPlay: false, target: 0,
  token: 0, timer: null, pendingSeek: null, raf: 0,
  onTime: null, onState: null, onMsg: null,
  clean: false, loadedSig: null, refreshTimer: null,

  init(videoEl) {
    const self = this;
    this.v = videoEl;
    const v = videoEl;
    v.addEventListener("loadedmetadata", function() {
      if (!v.getAttribute("src")) return;
      self.hasClip = true;
      if (self.pendingSeek != null) {
        try { v.currentTime = self.pendingSeek; } catch (e) {}
        self.pendingSeek = null;
      }
      if (self.wantPlay) v.play().catch(function() {});
      self._emit();
      self._pfPump();
    });
    v.addEventListener("canplay", function() { if (v.getAttribute("src")) self._msg(null); });
    v.addEventListener("playing", function() { self._msg(null); self._startLoop(); self._state(); });
    v.addEventListener("waiting", function() { if (self.wantPlay && v.getAttribute("src")) self._msg("loading", "Buffering..."); });
    v.addEventListener("timeupdate", function() { self._emit(); });
    v.addEventListener("seeked", function() { self._emit(); });
    v.addEventListener("ended", function() {
      if (self.mode === "clip" && self.wantPlay) {
        const next = self.clipStart + (isFinite(v.duration) ? v.duration : self.clipLen);
        if (next < (self.dur || Infinity) - 0.2) { self.seek(next, true); return; }
      }
      self.wantPlay = false;
      self._state();
    });
    v.addEventListener("error", function() {
      if (!v.getAttribute("src")) return;
      self.wantPlay = false;
      self._msg("err", self.mode === "clip" ? "Could not load the preview clip." : "This file cannot be played in the browser.");
      self._state();
    });
  },

  attach(vid, info, dur) {
    this.reset();
    this.vid = vid; this.info = info || null; this.dur = Number(dur) || 0;
    this.clean = !!rv.preview;
    this._setMode();
    this._msg("idle", "Select a segment or press play");
  },

  // The clean preview is audio processed by the server with the renderer's mute graph, so it is always
  // a clip; only the untouched original can be streamed straight from the file.
  _setMode() {
    const i = this.info;
    this.mode = !this.clean && i && i.browser_playable && i.stream_url ? "stream" : "clip";
  },

  // Original / Clean switch: reload the audio for the current position in the other variant.
  setClean(on) {
    on = !!on;
    if (on === this.clean) return;
    const t = this.hasClip ? this.currentMovieTime : this.target, play = this.wantPlay;
    this.clean = on;
    clearTimeout(this.timer); this.timer = null;
    this.token++; this._pfDrop(); this._pfDone.clear();
    try { this.v.pause(); } catch (e) {}
    if (this.v.getAttribute("src")) { this.v.removeAttribute("src"); this.v.load(); }
    this.hasClip = false; this.pendingSeek = null; this.loadedSig = null;
    this._setMode();
    if (this.vid) this.seek(t, play);
  },

  // What the clean clip for window w silences: the mute segments as they stand in the review right now
  // (unsaved keep / mute changes included), in the form the clip endpoint takes.
  _mutesFor(w) {
    const segs = (currentReview && currentReview.segments) || [];
    const out = [];
    for (const s of segs) {
      if (s.action !== "mute" || !(s.end > w.cs && s.start < w.ce)) continue;
      out.push([Number(s.start), Number(s.end), { "true": "a", "false": "c" }[String(rvSound(s).all)] || ""]);
    }
    out.sort(function(a, b) { return a[0] - b[0]; });
    return out.map(function(m) { return m[0].toFixed(3) + "-" + m[1].toFixed(3) + (m[2] ? "-" + m[2] : ""); }).join(",");
  },
  _muteMode() {
    const a = currentReview && currentReview.audio;
    return a && a.mute_mode === "all" ? "all" : "centre";
  },

  // A segment was switched or moved while its clip is loaded: fetch the clip again with the new mutes.
  refreshClean() {
    if (!this.clean || this.mode !== "clip" || !this.hasClip || this.timer || this.loadedSig == null) return;
    const w = { cs: this.clipStart, ce: this.clipStart + this.clipLen };
    if (this._sig(w) === this.loadedSig) { clearTimeout(this.refreshTimer); this.refreshTimer = null; return; }
    if (this.refreshTimer) return;
    const self = this;
    this.refreshTimer = setTimeout(function() {
      self.refreshTimer = null;
      if (!self.hasClip || self._sig({ cs: self.clipStart, ce: self.clipStart + self.clipLen }) === self.loadedSig) return;
      const t = self.currentMovieTime;
      self._pfDone.clear();
      self.hasClip = false;
      self.seek(t, self.wantPlay);
    }, 300);
  },
  _sig(w) { return this._muteMode() + "|" + this._mutesFor(w); },

  reset() {
    clearTimeout(this.timer);
    this.token++;
    this._pfDrop(); this._pfDone.clear();
    this.wantPlay = false; this.hasClip = false; this.pendingSeek = null; this.target = 0;
    if (this.v) {
      try { this.v.pause(); } catch (e) {}
      this.v.muted = false;
      if (this.v.getAttribute("src")) { this.v.removeAttribute("src"); this.v.load(); }
    }
  },

  get currentMovieTime() {
    if (!this.hasClip) return this.target;
    return this.mode === "stream" ? this.v.currentTime : this.clipStart + this.v.currentTime;
  },
  get playing() { return this.wantPlay; },

  setTarget(t) { if (!this.hasClip && !this.timer) { this.target = Math.max(0, t); this._emit(); } },

  _len() { return isFinite(this.v.duration) && this.v.duration > 0 ? this.v.duration : this.clipLen; },

  seek(t, play) {
    const v = this.v;
    t = rvClamp(Number(t) || 0, 0, this.dur || Infinity);
    if (typeof play === "boolean") this.wantPlay = play;
    this.target = t;
    if (this.mode === "stream") {
      const url = this.info.stream_url;
      if (v.getAttribute("src") !== url) {
        this.hasClip = false; this.pendingSeek = t;
        v.src = url; v.load();
        this._msg("loading", "Loading video...");
      } else if (v.readyState >= 1) {
        v.currentTime = t;
        if (this.wantPlay) v.play().catch(function() {});
      } else {
        this.pendingSeek = t;
      }
      this._emit(); this._state();
      return;
    }
    if (this.hasClip && t >= this.clipStart && t <= this.clipStart + this._len() - 0.3) {
      v.currentTime = t - this.clipStart;
      if (this.wantPlay && v.paused) v.play().catch(function() {});
      this._msg(null);
      this._emit(); this._state();
      return;
    }
    // a new clip window is needed; wait briefly so scrubbing never fires a burst of requests
    try { v.pause(); } catch (e) {}
    this.hasClip = false;
    this._msg("loading", "Loading clip...");
    clearTimeout(this.timer);
    const tok = ++this.token, self = this;
    this.timer = setTimeout(function() { self.timer = null; self._load(t, tok); }, 220);
    this._emit(); this._state();
  },

  // Clips are short windows on a fixed 5 s grid: short so a 4K source transcodes in a few seconds,
  // on a grid so neighbouring segments and prefetches hit the same cached clip.
  _window(t) {
    const dur = this.dur || Infinity;
    let cs = Math.max(0, Math.floor(t / RV_CLIP_GRID) * RV_CLIP_GRID);
    let ce = Math.min(dur, cs + RV_CLIP_LEN);
    if (ce - cs < 1) cs = Math.max(0, ce - RV_CLIP_GRID);
    return { cs: cs, ce: isFinite(ce) ? ce : cs + RV_CLIP_LEN };
  },
  _url(w) {
    let u = "/api/media/" + encodeURIComponent(this.vid) + "/clip?start=" + w.cs + "&end=" + w.ce + "&pad=0";
    // "r" changes whenever the muting rules change, so a browser never replays a clip made with older rules
    if (this.clean) u += "&r=6&clean=1&mode=" + this._muteMode() + "&mutes=" + encodeURIComponent(this._mutesFor(w));
    return u;
  },

  _load(t, tok) {
    if (tok !== this.token) return;
    const w = this._window(t);
    this.clipStart = w.cs; this.clipLen = w.ce - w.cs; this.pendingSeek = t - w.cs;
    this.loadedSig = this.clean ? this._sig(w) : null;
    this._pfDrop();
    this.v.src = this._url(w);
    this.v.load();
    // warm the window that continuous playback will need next
    this.prefetch([w.ce]);
  },

  // Ask the server to build clips we are likely to need next (one at a time; it builds serially).
  // The response body is discarded; the point is the server-side cache.
  prefetch(times) {
    if (this.mode !== "clip" || !this.vid) return;
    for (const t of times) {
      if (!(t >= 0) || (this.dur && t >= this.dur - 0.5)) continue;
      const u = this._url(this._window(t));
      if (this._pfDone.has(u) || this._pfQ.indexOf(u) !== -1) continue;
      this._pfQ.push(u);
    }
    this._pfPump();
  },
  _pfQ: [], _pfDone: new Set(), _pfCtl: null,
  _pfPump() {
    if (this._pfCtl || !this._pfQ.length) return;
    // the clip being opened goes first: the server builds one clip at a time
    if (this.timer || (!this.hasClip && this.v && this.v.getAttribute("src"))) return;
    const self = this, u = this._pfQ.shift();
    const ctl = this._pfCtl = new AbortController();
    fetch(u, { signal: ctl.signal }).then(function(r) { if (r.ok) self._pfDone.add(u); return r.body ? r.body.cancel() : null; })
      .catch(function() {})
      .then(function() { if (self._pfCtl === ctl) { self._pfCtl = null; self._pfPump(); } });
  },
  _pfDrop() {
    this._pfQ.length = 0;
    if (this._pfCtl) { try { this._pfCtl.abort(); } catch (e) {} this._pfCtl = null; }
  },

  play() {
    this.wantPlay = true;
    if (this.hasClip) {
      if (this.mode === "clip" && this.v.ended) this.seek(this.currentMovieTime, true);
      else this.v.play().catch(function() {});
      this._state();
    } else if (!this.timer) {
      this.seek(this.target, true);
    } else {
      this._state();
    }
  },
  pause() {
    this.wantPlay = false;
    try { this.v.pause(); } catch (e) {}
    this._state();
  },

  _startLoop() {
    if (this.raf) return;
    const self = this;
    const step = function() {
      if (!self.v || self.v.paused || self.v.ended) { self.raf = 0; return; }
      self._emit();
      self.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  },
  _emit() { if (this.onTime) this.onTime(this.currentMovieTime); },
  _state() { if (this.onState) this.onState(); },
  _msg(kind, text) { if (this.onMsg) this.onMsg(kind, text); },
};

/* ================= pending list ================= */

async function loadPending() {
  const el = rvEl("pendingList");
  try {
    const d = await api("/api/reviews/pending");
    const items = d.items || [];
    if (!items.length) {
      el.innerHTML = '<div class="card empty" style="grid-column:1/-1;">No reviews are waiting. Analyze a title from the Library tab to create one.</div>';
      return;
    }
    el.innerHTML = items.map(function(it) {
      const c = it.segment_counts || {};
      const counts = ["mute", "cut", "blur", "keep"].filter(function(a) { return c[a]; }).map(function(a) {
        const cls = a === "mute" ? "info" : a === "cut" ? "err" : a === "blur" ? "purple" : "ok";
        return '<span class="pill ' + cls + '">' + c[a] + " " + a + "</span>";
      }).join("");
      const cc = it.category_counts || {};
      const bits = rvKindKeys(cc).map(function(k) { return esc(rvKindLabel(k)) + " " + cc[k]; });
      let when = "";
      if (it.updated_at) {
        const dt = new Date(it.updated_at);
        when = isNaN(dt.getTime()) ? String(it.updated_at) : dt.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
      }
      return '<div class="card rv-card" role="button" tabindex="0" data-id="' + esc(it.id) + '">' +
        '<div class="rv-card-title">' + esc(it.name) + "</div>" +
        '<div class="subtext">' + esc(rvDurText(it.duration)) + (it.duration ? " &middot; " : "") + (c.total || 0) + " segments" +
          (it.has_clean_edition ? " &middot; Clean edition exists" : "") + "</div>" +
        '<div class="rv-card-row">' + counts + "</div>" +
        (bits.length ? '<div class="subtext">' + bits.join(" &middot; ") + "</div>" : "") +
        (when ? '<div class="subtext">Updated ' + esc(when) + "</div>" : "") +
      "</div>";
    }).join("");
  } catch (e) {
    el.innerHTML = '<div class="card empty" style="grid-column:1/-1;">Could not load pending reviews: ' + esc(e.message) + "</div>";
  }
}

/* ================= tab / open / close ================= */

function rvShow(which) {
  rvEl("reviewPending").style.display = which === "pending" ? "" : "none";
  rvEl("reviewLoading").style.display = which === "loading" ? "" : "none";
  rvEl("reviewContent").style.display = which === "content" ? "" : "none";
}

function reviewTabShown() {
  if (currentVideoId && currentVideo) rvShow("content");
  else if (currentVideoId) rvShow("loading");
  else { rvShow("pending"); loadPending(); }
}

function reviewTabHidden() { RvPlayer.pause(); }

async function reviewBack() {
  if (dirty) {
    await saveReview({ auto: true });
    if (dirty && !confirm("Your latest changes could not be saved. Leave anyway?")) return;
  }
  rvTeardown();
  currentVideoId = null; currentVideo = null; currentReview = null; dirty = false;
  setHash("review");
  rvShow("pending");
  loadPending();
}

function rvTeardown() {
  rvSubsReset();
  clearTimeout(rv.saveTimer);
  clearTimeout(rv.undoTimer);
  rvEl("rvUndo").classList.remove("show");
  RvPlayer.reset();
  rv.q = { active: false, order: [], pos: 0, stopAt: null, done: false };
  rv.sel = null; rv.drag = null; rv.scrub = null; rv.undoSnap = null; rv.saveErr = "";
  rv.fCat = ""; rv.fTier = ""; rv.fStr = ""; rv.fSound = ""; rv.soundErr = ""; rv.unrev = false; rv.expanded = new Set(); rvPopClose();
  rv.byId = new Map(); rv.sorted = []; rv.fxKey = "";
  rvEl("rvFx").innerHTML = "";
  rvEl("rvMuted").style.display = "none";
  rvEl("rvCut").style.display = "none";
  rv.check = { busy: false, res: null, done: {}, token: ((rv.check && rv.check.token) || 0) + 1 };
  rvEl("rvCheck").classList.remove("open");
  rvEl("rvCheckList").innerHTML = "";
  rvEl("rvCheckState").textContent = "";
  rvEl("rvCheckRun").disabled = false;
}

async function openReview(videoId) {
  if (currentVideoId && currentVideoId !== videoId && dirty) await saveReview({ auto: true });
  rvTeardown();
  currentVideoId = videoId; currentVideo = null; currentReview = null; dirty = false;
  switchTab("review");
  try {
    const res = await Promise.all([
      api("/api/review/" + encodeURIComponent(videoId)),
      api("/api/media/" + encodeURIComponent(videoId) + "/info").catch(function() { return null; }),
    ]);
    if (currentVideoId !== videoId) return;
    currentVideo = res[0].video;
    currentReview = res[0].review;
    const info = res[1];
    RvPlayer.attach(videoId, info, (info && info.duration) || (currentVideo && currentVideo.duration) || (currentReview && currentReview.video && currentReview.video.duration) || 0);
    rvInitScreen();
    rvShow("content");
    window.scrollTo(0, 0);
  } catch (e) {
    toast("Could not open review: " + e.message);
    if (currentVideoId === videoId) { currentVideoId = null; currentVideo = null; currentReview = null; setHash("review"); rvShow("pending"); loadPending(); }
  }
}

function rvInitScreen() {
  rvEl("revTitle").textContent = currentVideo.name;
  rvEl("revPath").textContent = currentVideo.rel_path || "";
  rvEl("tpLead").value = String(rv.lead);
  rvSyncPreviewSwitch();
  rvSubsInit();
  loadJobs();
  rvEl("noReviewBanner").style.display = currentReview ? "none" : "block";
  rvEl("reviewGrid").style.display = currentReview ? "" : "none";
  rvEl("rvBulk").open = window.innerWidth > 980;
  rvUpdateHeader();
  if (!currentReview) return;
  rvIndex();
  const first = rv.sorted.find(function(s) { return !s.reviewed; }) || rv.sorted[0] || null;
  rv.sel = first ? first.id : null;
  if (first) { rvSetWindow(first); RvPlayer.setTarget(Math.max(0, first.start - rv.lead)); }
  rvRenderAll();
  rvTick(RvPlayer.currentMovieTime);
  rvPlayState();
  rvLoadSound();
}

/* ================= the job of this film ================= */
// The same card as on the Jobs tab: a waiting or running job of the open film, and how it ended if that
// happened while the page was open.
const rvJob = { id: null, vid: null, open: rvLoad("rv_jobsteps", "") === "1", html: "", ended: "" };

function rvJobShow(jobs) {
  const el = rvEl("rvJob");
  if (rvJob.vid !== currentVideoId) { rvJob.vid = currentVideoId; rvJob.id = null; rvJob.ended = ""; }
  const mine = jobs.filter(function(j) { return j.video_id === currentVideoId; });
  const j = mine.find(function(x) { return x.status === "running"; }) || mine.filter(jobActive).pop() ||
    mine.find(function(x) { return x.id === rvJob.id; });
  let html = "";
  if (j && currentVideo) {
    rvJob.id = j.id;
    html = jobBody(j, { steps: rvJob.open }) + '<div class="job-acts"><button class="sm" data-rvjob="steps">' + (rvJob.open ? "Hide steps" : "Show steps") + "</button>" +
      (j.status === "done" && j.kind === "analyze" ? '<button class="sm primary" data-rvjob="reload">Open the new review</button>' : "") +
      jobCancelBtn(j) + (jobActive(j) ? "" : '<button class="sm" data-rvjob="close">Close</button>') + "</div>";
    if (j.status === "done" && j.kind === "render" && rvJob.ended !== j.id) {
      currentVideo.has_clean_edition = true;
      rvUpdateHeader();
    }
    if (!jobActive(j)) rvJob.ended = j.id;
  }
  if (html === rvJob.html) return;
  rvJob.html = html;
  el.innerHTML = html;
  el.style.display = html ? "" : "none";
}

document.addEventListener("click", function(ev) {
  const b = ev.target.closest && ev.target.closest("[data-rvjob]");
  if (!b) return;
  const what = b.dataset.rvjob;
  if (what === "steps") { rvJob.open = !rvJob.open; rvStore("rv_jobsteps", rvJob.open ? "1" : ""); }
  else rvJob.id = null;
  if (what === "reload") openReview(currentVideoId);
  loadJobs();
});

/* ================= header / save ================= */

function rvUpdateHeader() {
  if (!currentVideo) return;
  const st = currentReview ? currentReview.status : "none";
  const stEl = rvEl("revStatusBadge");
  stEl.className = "pill " + (st === "approved" ? "ok" : st === "pending_review" ? "warn" : "");
  stEl.textContent = st === "approved" ? "Approved" : st === "pending_review" ? "Pending review" : "Not scanned";
  rvEl("revCleanBadge").style.display = currentVideo.has_clean_edition ? "inline-block" : "none";
  rvEl("approveBtn").disabled = !currentReview;
  const sb = rvEl("saveBtn");
  sb.disabled = !currentReview;
  sb.className = dirty ? "primary" : "";
  sb.textContent = dirty ? "Save *" : "Save";
  rvEl("renderBtn").disabled = !(currentReview && currentReview.status === "approved" && !dirty);
  const ss = rvEl("saveState");
  let cls = "rv-savestate", txt = "";
  if (!currentReview) txt = "";
  else if (rv.saving) { txt = "Saving..."; cls += " dirty"; }
  else if (rv.saveErr) { txt = "Save failed"; cls += " err"; ss.title = rv.saveErr; }
  else if (dirty) { txt = "Unsaved changes"; cls += " dirty"; }
  else { txt = "All changes saved"; cls += " ok"; }
  ss.className = cls;
  ss.textContent = txt;
}

function rvMarkDirty() {
  rvSubsSchedule();
  dirty = true;
  rv.rev++;
  rv.saveErr = "";
  rvUpdateHeader();
  clearTimeout(rv.saveTimer);
  rv.saveTimer = setTimeout(rvAutosaveTick, 1500);
}

function rvAutosaveTick() {
  if (!dirty) return;
  if (rv.drag || rv.saving) { rv.saveTimer = setTimeout(rvAutosaveTick, 600); return; }
  saveReview({ auto: true });
}

function rvLastRepair(r) { return ((r && r.repairs) || []).reduce(function(n, x) { return Math.max(n, x.n || 0); }, 0); }

async function saveReview(opts) {
  opts = opts || {};
  if (!currentReview || !currentVideoId) return;
  while (rv.saving) await rv.saving;
  if (opts.auto && !dirty) return;
  clearTimeout(rv.saveTimer);
  for (const s of currentReview.segments) {
    if (!(Number(s.end) > Number(s.start))) {
      if (!opts.auto) toast("Segment end must be greater than start (" + fmtTime(s.start) + ")");
      return;
    }
  }
  const vid = currentVideoId, rev = rv.rev, seen = rvLastRepair(currentReview);
  const body = JSON.stringify({ segments: currentReview.segments.map(function(s) {
    const o = Object.assign({}, s); o.reviewed = !!s.reviewed; return o;
  }), subtitles: { style: (currentReview.subtitles && currentReview.subtitles.style) || null },
    audio: { mute_mode: (currentReview.audio && currentReview.audio.mute_mode) || null }, repair_seen: seen });
  const p = (async function() {
    try {
      const data = await api("/api/review/" + encodeURIComponent(vid), { method: "PUT", body: body });
      if (vid !== currentVideoId) return;
      currentVideo = data.video;
      const repaired = rvLastRepair(data.review) !== seen;   // a mute repair ran while this page was open: show its mutes
      for (const k of Object.keys(data.review || {})) if (k !== "segments" && !(repaired && k === "repairs")) currentReview[k] = data.review[k];
      if (repaired && rv.rev === rev) {
        currentReview.segments = data.review.segments;
        currentReview.repairs = data.review.repairs;
        rvIndex();
        if (rv.sel && !rv.byId.has(rv.sel)) rv.sel = rv.sorted.length ? rv.sorted[0].id : null;
        rvRenderAll();
        rvLoadSound();
        toast("The mute repair changed some mutes; they are shown now");
      }
      if (data.review && !data.review.subtitles && rv.rev === rev) delete currentReview.subtitles;
      if (data.review && !data.review.audio && rv.rev === rev) delete currentReview.audio;
      rv.saveErr = "";
      if (rv.rev === rev) dirty = false;
      else { clearTimeout(rv.saveTimer); rv.saveTimer = setTimeout(rvAutosaveTick, 800); }
      if (!opts.auto && !(repaired && !dirty)) toast("Review saved");     // the message about the repair stays up
    } catch (e) {
      rv.saveErr = e.message || "error";
      if (!opts.auto) toast("Save failed: " + rv.saveErr);
    }
  })();
  rv.saving = p;
  rvUpdateHeader();
  try { await p; } finally { rv.saving = null; rvUpdateHeader(); }
}

async function approveReview() {
  if (!currentReview || !currentVideoId) return;
  try {
    if (dirty) {
      await saveReview();
      if (dirty) return;
    }
    const data = await api("/api/review/" + encodeURIComponent(currentVideoId) + "/approve", {
      method: "POST",
      body: JSON.stringify({ by: "web-ui" }),
    });
    currentVideo = data.video;
    currentReview.status = data.review.status;
    for (const k of Object.keys(data.review || {})) if (k !== "segments") currentReview[k] = data.review[k];
    dirty = false;
    rvUpdateHeader();
    toast("Review approved. You can render the Clean edition now.");
  } catch (e) {
    toast("Approve failed: " + e.message);
  }
}

window.addEventListener("beforeunload", function(ev) { if (dirty) { ev.preventDefault(); ev.returnValue = ""; } });

/* ================= undo ================= */

function rvSnapshot() { rv.undoSnap = rvSnapshotNow(); }
function rvOfferUndo(msg) {
  rvEl("rvUndoMsg").textContent = msg;
  const u = rvEl("rvUndo");
  u.classList.add("show");
  clearTimeout(rv.undoTimer);
  rv.undoTimer = setTimeout(function() { u.classList.remove("show"); }, 9000);
}
function rvUndo() {
  rvEl("rvUndo").classList.remove("show");
  clearTimeout(rv.undoTimer);
  if (!rv.undoSnap || !currentReview) return;
  currentReview.segments = JSON.parse(rv.undoSnap);
  rv.undoSnap = null;
  rvIndex();
  if (rv.sel && !rv.byId.has(rv.sel)) rv.sel = rv.sorted.length ? rv.sorted[0].id : null;
  const s = rvSelSeg();
  if (s) rvSetWindow(s);
  rvMarkDirty();
  rvRenderAll();
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  toast("Undone");
}

/* ================= rendering ================= */

function rvRenderAll() {
  rvRenderSubStyle();
  rvRenderMuteMode();
  rvRenderBulk();
  rvRenderFilters();
  rvRenderList();
  rvRenderOverview();
  rvRenderDetail();
  rvRenderPanel();
  rvRenderQueue();
}

function rvRenderSummary() {
  let shown = 0, rev = 0;
  for (const s of rvSegs()) if (rvPass(s)) { shown++; if (s.reviewed) rev++; }
  rvEl("segSummary").textContent = shown + (shown === 1 ? " item" : " items") + (rv.unrev ? " left to review" : "");
}

function rvCounts(key, f) {
  const m = {};
  for (const s of rvSegs()) {
    if (f && !rvMatch(s, f)) continue;
    const ks = key === "cat" ? [rvKindOf(s)] : key === "tier" ? rvTiers(s) : key === "sound" ? rvSoundKeys(s) : [rvLessCertain(s) ? "less" : "likely"];
    for (const k of ks) m[k] = (m[k] || 0) + 1;
  }
  return m;
}
const RV_TIER_ORDER = ["strong", "moderate", "blasphemy", "mild"];
function rvTierKeys(m) {
  return Object.keys(m).sort(function(a, b) {
    const ia = RV_TIER_ORDER.indexOf(a), ib = RV_TIER_ORDER.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || m[b] - m[a];
  });
}
// Sub-filters that apply to the kind on show. Each returns null when it would not split the list.
function rvTierChoices() {
  if (rvCatNow() !== "profanity") return null;
  const m = rvCounts("tier", rvFilt("tier"));
  return Object.keys(m).length >= 2 ? m : null;
}
function rvStrChoices() {
  if (!rvCatNow()) return null;
  const m = rvCounts("str", rvFilt("str"));
  return m.likely && m.less ? m : null;
}
const RV_SOUND_CHIPS = [["all", "Mute all", "Every speaker goes silent"], ["dlg", "Mute dialogue", "Only the dialogue channel goes silent"],
  ["music", "Loud music here", "Music or effects are loud in the other speakers during the word"], ["you", "Changed by you", "Mutes where you picked something else than the automatic choice"]];
function rvSoundChoices() {
  if (rvNoCentre() || rvFilmMutesAll() || RV_VISUAL_CATS[rvCatNow()]) return null;
  const m = rvCounts("sound", rvFilt("sound"));
  return (m.all && m.dlg) || m.music || m.you || rv.fSound ? m : null;
}
// drop a sub-filter that no longer applies (another kind, or nothing left to split)
function rvNormFilters() {
  if (rv.fTier) { const t = rvTierChoices(); if (!t || !t[rv.fTier]) rv.fTier = ""; }
  if (rv.fStr) { const m = rvStrChoices(); if (!m || !m[rv.fStr]) rv.fStr = ""; }
  if (rv.fSound && !(rvSoundChoices() || {})[rv.fSound]) rv.fSound = "";
}
function rvViewNow() { return rvCatNow() === "profanity" ? rv.view : "time"; }

function rvRenderFilters() {
  rvNormFilters();
  const chip = function(kind, val, label, n, active, title) {
    return '<span class="chip' + (active ? " active" : "") + '" role="button" tabindex="0" aria-pressed="' + (active ? "true" : "false") + '" data-' + kind + '="' + esc(val) + '"' +
      (title ? ' title="' + esc(title) + '"' : "") + ">" + esc(label) + (n != null ? '<span class="n">' + n + "</span>" : "") + "</span>";
  };
  const allKinds = rvKindKeys(rvCounts("cat"));
  // picking a kind clears the word and strength sub-filters, so kind counts ignore them
  const cats = rvCounts("cat", { unrev: rv.unrev });
  let total = 0;
  for (const k in cats) total += cats[k];
  rvEl("rvChipsCat").innerHTML = allKinds.length > 1
    ? chip("cat", "", "All", total, !rv.fCat) + allKinds.map(function(k) { return chip("cat", k, rvKindLabel(k), cats[k] || 0, rv.fCat === k); }).join("")
    : allKinds.map(function(k) { return chip("cat", k, rvKindLabel(k), cats[k] || 0, true); }).join("");
  const tiers = rvTierChoices();
  let n = 0;
  if (tiers) { const f = rvFilt("tier"); for (const s of rvSegs()) if (rvMatch(s, f)) n++; }
  rvEl("rvChipsTier").innerHTML = tiers
    ? chip("tier", "", "All words", n, !rv.fTier) + rvTierKeys(tiers).map(function(k) { return chip("tier", k, rvCap(k), tiers[k], rv.fTier === k); }).join("")
    : "";
  const str = rvStrChoices();
  rvEl("rvChipsStr").innerHTML = str
    ? chip("str", "", "All", str.likely + str.less, !rv.fStr) +
      chip("str", "likely", "Likely", str.likely, rv.fStr === "likely", "The detector is fairly sure about these") +
      chip("str", "less", "Less certain", str.less, rv.fStr === "less", "The detector is unsure; it suggests leaving these as they are")
    : "";
  const snd = rvSoundChoices();
  rvEl("rvChipsSound").innerHTML = snd
    ? chip("sound", "", "Any mute", null, !rv.fSound) + RV_SOUND_CHIPS.filter(function(c) { return snd[c[0]]; }).map(function(c) { return chip("sound", c[0], c[1], snd[c[0]], rv.fSound === c[0], c[2]); }).join("")
    : "";
  rvEl("rvChipsSub").style.display = tiers || str || snd || rvCatNow() === "profanity" ? "" : "none";
  rvEl("rvViewSwitch").style.display = rvCatNow() === "profanity" ? "" : "none";
  rvEl("vwTime").classList.toggle("active", rvViewNow() === "time");
  rvEl("vwWord").classList.toggle("active", rvViewNow() === "word");
  rvEl("rvUnrevChip").classList.toggle("active", rv.unrev);
  rvEl("rvUnrevChip").setAttribute("aria-pressed", rv.unrev ? "true" : "false");
  rvRenderSummary();
}

function rvThumbSrc(s, w) {
  if (!RV_VISUAL_CATS[s.category] || !s.samples || !s.samples.length || !s.id || !currentVideoId) return "";
  let best = s.samples[0], bs = -1;
  for (const sm of s.samples) {
    const sc = rvSampleScore(sm);
    if (sc > bs) { bs = sc; best = sm; }
  }
  const t = Number(best.t);
  if (!isFinite(t)) return "";
  return "/api/media/" + encodeURIComponent(currentVideoId) + "/frame?t=" + t.toFixed(2) + "&w=" + (w || 480) + "&segment=" + encodeURIComponent(s.id) + "&boxes=true";
}

// strongest evidence in one sampled frame: a detected box's score, or the frame's own scene score
function rvSampleScore(sm) {
  let m = Number(sm.score) || 0;
  for (const b of (sm.boxes || [])) m = Math.max(m, Number(b[5]) || 0);
  return m;
}

function rvScoreText(s) {
  if (s.confidence == null || !(Number(s.confidence) < 1)) return "";
  return "score " + Math.round(Number(s.confidence) * 100) + "%";
}

// What the clean subtitles show for a muted segment, as one row line: the custom text, "[...]" for a crude
// line, or the replacement word (filled in by rvFillRowSubs: it depends on the subtitle style).
function rvRowSubHtml(s) {
  if (s.action !== "mute") return "";
  const crude = s.category === RV_CRUDE, lang = rvIsLanguage(s);
  if (!crude && !lang) return "";
  let txt;
  if (s.subtitle_text != null) txt = s.subtitle_text === "" ? "(removed)" : s.subtitle_text;
  else if (crude) txt = rvCrudeSub(s);
  else txt = "\u2026";
  return '<div class="rv-rsub"><span class="rv-rsub-k">Subtitle:</span> <b class="rv-subprev" data-id="' + esc(s.id || "") + '">' + esc(txt) + "</b></div>";
}

const rvSubPending = new Map();
function rvSubWord(text, style) {
  const key = style + "|" + text;
  if (rvSubCache.has(key)) return Promise.resolve(rvSubCache.get(key));
  if (!rvSubPending.has(key)) {
    rvSubPending.set(key, (async function() {
      let val = "*****";
      if (text && style !== "stars") {
        try {
          const d = await api("/api/subtitles/preview?style=" + encodeURIComponent(style) + "&text=" + encodeURIComponent(text));
          val = d.text === "" ? "(removed)" : d.text;
        } catch (e) { val = "*****"; }
      }
      rvSubCache.set(key, val);
      rvSubPending.delete(key);
      return val;
    })());
  }
  return rvSubPending.get(key);
}

// Fill the replacement words of the language rows on screen (one request per distinct word).
function rvFillRowSubs() {
  const style = rvSubStyle();
  rvEl("segmentsList").querySelectorAll(".rv-row .rv-subprev").forEach(function(el) {
    const s = rv.byId.get(el.dataset.id);
    if (!s || s.subtitle_text != null || s.category === RV_CRUDE || !rvIsLanguage(s)) return;
    // a line or run mute shows its whole line as the subtitles will read; a single word shows its replacement
    const text = s.line_text ? String(s.line_text).replace(/\s*\n\s*/g, " ").trim() : String(s.label || "").split(",")[0].trim();
    rvSubWord(text, style).then(function(v) { if (el.isConnected) el.textContent = v; });
  });
}

// Phones: the selected segment's panel sits right under its row instead of far above the list.
function rvPhone() { return window.matchMedia("(max-width: 760px)").matches; }
function rvPanelHome() {
  const p = rvEl("rvPanel"), home = document.querySelector("#reviewGrid .rv-left");
  if (p && home && p.parentNode !== home) home.appendChild(p);
  if (p) p.classList.remove("rv-inline");
}
function rvPlacePanel() {
  const p = rvEl("rvPanel");
  if (!p) return;
  const row = rvPhone() && rv.sel && rv.panelOpen ? rvEl("segmentsList").querySelector('.rv-row[data-id="' + CSS.escape(rv.sel) + '"]') : null;
  if (!row) { rvPanelHome(); p.style.display = rvPhone() ? "none" : ""; return; }
  p.style.display = "";
  p.classList.add("rv-inline");
  if (row.nextSibling !== p) row.parentNode.insertBefore(p, row.nextSibling);
}

function rvRowHtml(s) {
  const a = s.action;
  const thumb = rvThumbSrc(s);
  const weak = rvLessCertain(s);
  const label = rvLabel(s);
  const why = rvWhy(s);
  const score = rvScoreText(s);
  const btns = rvChoiceBtns(s);
  return '<div class="rv-row' + (thumb ? " has-thumb" : "") + (a === "keep" ? " is-keep" : "") + (weak ? " weak" : "") + (s.id === rv.sel ? " sel" : "") + '" data-id="' + esc(s.id) + '">' +
    (thumb ? '<div class="rv-thumb" data-act="zoom" role="button" tabindex="0" aria-label="Show this frame larger" title="Show larger"><img loading="lazy" decoding="async" alt="" src="' + esc(thumb) + '"></div>' : "") +
    '<div class="rv-info"><div class="rv-l1"><span class="rv-t">' + fmtTime(s.start) + '</span><span class="rv-lbl" title="' + esc(s.reason || "") + '">' + esc(label) + "</span></div>" +
      (s.line_text && String(s.line_text).replace(/\s+/g, " ").trim() !== String(label).trim() ? '<div class="rv-rline">' + esc(String(s.line_text).replace(/\n/g, " / ")) + "</div>" : "") +
      rvRowSubHtml(s) +
      rvSoundHtml(s) +
      '<div class="rv-l2">' +
      (weak ? '<span class="pill rv-weak" title="The detector is unsure. It suggests leaving this as it is (keep); glance at it if you like.">less certain</span>' : "") +
      rvTiers(s).map(function(t) { return '<span class="pill ' + rvTierCls(t) + '">' + esc(t) + "</span>"; }).join("") +
      rvMusicPill(s) +
      (!rvCatNow() && rvKindOf(s) !== "profanity" ? '<span class="pill ' + rvCatCls(rvKindOf(s)) + '">' + esc(rvKindPill(rvKindOf(s))) + "</span>" : "") +
      (score ? '<span class="rv-meta" title="How strongly the detector matched">' + score + "</span>" : "") +
      '<span class="rv-meta">' + Math.max(0, s.end - s.start).toFixed(2) + "s</span></div>" +
      (why ? '<div class="rv-why">Why it was flagged: ' + esc(why) + "</div>" : "") + "</div>" +
    '<button class="rv-chk' + (s.reviewed ? " on" : "") + '" data-act="rev" aria-pressed="' + (s.reviewed ? "true" : "false") + '" title="' + (s.reviewed ? "Reviewed (tap to undo)" : "Mark reviewed") + '" aria-label="Reviewed">' + RV_ICON_CHECK + "</button>" +
    '<div class="rv-acts' + (rvThreeWay(s) ? " three" : "") + '">' + btns + "</div></div>";
}

function rvRenderList() {
  rvPanelHome();
  rvRenderListInner();
  rvPlacePanel();
  rvFillRowSubs();
}

function rvRenderListInner() {
  const list = rvEl("segmentsList");
  rvNormFilters();
  const segs = rv.sorted.filter(rvPass);
  rvRenderSummary();
  const nWeak = segs.filter(rvLessCertain).length;
  const note = rvEl("rvListNote");
  if (nWeak && rv.fStr !== "less" && nWeak < segs.length) {
    note.innerHTML = "<b>Faded rows are less certain.</b> The detector is unsure about them and suggests leaving them as they are (keep). Glance at them if you like.";
  } else if (nWeak) {
    note.innerHTML = "<b>" + (nWeak === 1 ? "This is" : "These are all") + " less certain.</b> The detector suggests leaving " + (nWeak === 1 ? "it" : "them") + " as " + (nWeak === 1 ? "it is" : "they are") + " (keep). Glance at " + (nWeak === 1 ? "it" : "them") + " if you like.";
  } else note.innerHTML = "";
  note.style.display = nWeak ? "" : "none";
  if (!segs.length) {
    list.innerHTML = '<div class="empty">' + (!rvSegs().length ? "Nothing was flagged." : rv.unrev ? "Everything here is reviewed. Turn off \u201cUnreviewed only\u201d to see it." : "Nothing matches these filters.") + "</div>";
    return;
  }
  if (rvViewNow() === "word") {
    const groups = new Map(), other = [];
    for (const s of segs) {
      if (rvKindOf(s) === "profanity") {
        const w = rvWord(s);
        if (!groups.has(w)) groups.set(w, []);
        groups.get(w).push(s);
      } else other.push(s);
    }
    const keys = Array.from(groups.keys()).sort(function(a, b) { return groups.get(b).length - groups.get(a).length || a.localeCompare(b); });
    let html = keys.map(function(w) {
      const items = groups.get(w);
      const nm = items.filter(function(s) { return s.action === "mute"; }).length;
      const open = rv.expanded.has(w);
      return '<div class="rv-group' + (open ? " open" : "") + '" data-word="' + esc(w) + '">' +
        '<div class="rv-g-head"><span class="rv-g-caret">&#9656;</span><span class="rv-g-word">' + esc(w) + '</span>' +
        '<span class="rv-g-count">' + items.length + " &middot; " + nm + " muted</span>" +
        '<span class="rv-g-btns"><button class="sm" data-ga="mute">Mute</button><button class="sm" data-ga="keep">Keep</button></span></div>' +
        '<div class="rv-g-items">' + (open ? items.map(rvRowHtml).join("") : "") + "</div></div>";
    }).join("");
    if (other.length) html += '<div class="rv-g-other">Other items (' + other.length + ")</div>" + other.map(rvRowHtml).join("");
    list.innerHTML = html;
    rv._groups = groups;
  } else {
    list.innerHTML = segs.map(rvRowHtml).join("");
  }
}

function rvRefreshRow(id) {
  const s = rv.byId.get(id);
  if (!s) return;
  const list = rvEl("segmentsList");
  if (rvViewNow() === "word") {
    const y = window.scrollY;
    rvRenderList();
    window.scrollTo(0, y);
    return;
  }
  const row = list.querySelector('.rv-row[data-id="' + CSS.escape(id) + '"]');
  if (!row) return;
  // a row whose mute was just switched stays in the list until the filters are drawn again
  if (!rvMatch(s, rvFilt("sound")) && !rv.unrev) { rvPanelHome(); row.remove(); rvPlacePanel(); return; }
  row.outerHTML = rvRowHtml(s);
  rvPlacePanel();
  rvFillRowSubs();
}

// Bulk actions follow the filters: one line per kind of content (only the chosen kind when one is
// picked), word tiers under Language, and "likely" items only when a kind also has less certain ones.
function rvBulkTargets(kind, val, str) {
  const segs = rvSegs(), cur = rvCatNow();
  if (kind === "tier") return segs.filter(function(s) { return rvKindOf(s) === "profanity" && rvTiers(s).indexOf(val) !== -1; });
  if (kind === "cat") return segs.filter(function(s) { return rvKindOf(s) === val && (str !== "likely" || !rvLessCertain(s)); });
  const scoped = segs.filter(function(s) { return !cur || rvKindOf(s) === cur; });
  if (kind === "sound") return segs.filter(function(s) { return s.action === "mute" && rvThreeWay(s) && rvPass(s); });
  if (kind === "accept") return scoped.filter(function(s) { return !s.reviewed && (s.confidence == null ? 1 : Number(s.confidence)) >= 0.9; });
  if (kind === "reset") return scoped.filter(function(s) { return s.suggested_action && s.suggested_action !== s.action; });
  return [];
}

function rvRenderBulk() {
  const cur = rvCatNow();
  const body = [];
  const btn = function(label, n, attrs, cls, title) {
    return '<button class="sm ' + (cls || "") + '" ' + attrs + (title ? ' title="' + esc(title) + '"' : "") + (n === 0 ? " disabled" : "") + ">" + esc(label) + (n != null ? " (" + n + ")" : "") + "</button>";
  };
  for (const k of rvKindKeys(rvCounts("cat"))) {
    if (k === "manual" || (cur && k !== cur)) continue;
    const row = [];
    if (k === "profanity") {
      const tiers = rvCounts("tier", { cat: "profanity" });
      for (const t of rvTierKeys(tiers)) row.push(btn("Mute " + t + " words", tiers[t], 'data-b="tier" data-v="' + esc(t) + '" data-a="mute"'));
      if (!row.length) row.push(btn("Mute the language", rvBulkTargets("cat", k).length, 'data-b="cat" data-v="' + esc(k) + '" data-a="mute"'));
    } else {
      const all = rvBulkTargets("cat", k), likely = all.filter(function(s) { return !rvLessCertain(s); });
      const split = likely.length && likely.length < all.length;
      const acts = RV_VISUAL_CATS[k] ? ["blur", "cut"] : ["mute"];
      for (const a of acts) {
        row.push(btn(rvCap(a) + " all " + (split ? "likely " : "") + rvKindNoun(k), split ? likely.length : all.length,
          'data-b="cat" data-v="' + esc(k) + '" data-a="' + a + '"' + (split ? ' data-s="likely"' : ""), "",
          split ? "Leaves the " + (all.length - likely.length) + " less certain ones as they are" : ""));
      }
    }
    body.push('<div class="rv-bk-row">' + (cur ? "" : '<span class="rv-bk-k">' + esc(rvKindLabel(k)) + "</span>") + row.join("") + "</div>");
  }
  const snd = rvFilmMutesAll() ? 0 : rvBulkTargets("sound").length;
  if (snd) {
    body.push('<div class="rv-bk-row"><span class="rv-bk-k">Switch the ' + snd + " mutes in the list to</span>" +
      btn("Mute all", null, 'data-b="sound" data-a="all"', "", "Every speaker goes silent") +
      btn("Mute dialogue", null, 'data-b="sound" data-a="dlg"', "", "Only the dialogue channel goes silent; music and effects play on") +
      btn("Automatic", null, 'data-b="sound" data-a="auto"', "", "Back to what the app would choose for each") + "</div>");
  }
  body.push('<div class="rv-bk-row">' +
    btn("Reset to suggested", rvBulkTargets("reset").length, 'data-b="reset"', "", "Puts back the action the detector suggested for items you changed") + "</div>");
  rvEl("rvBulkTitle").textContent = cur && rvKindKeys(rvCounts("cat")).length > 1 ? "Bulk actions: " + rvKindLabel(cur) : "Bulk actions";
  rvEl("rvBulkBody").innerHTML = body.join("");
}

function rvBulkApply(kind, val, action, str) {
  const targets = rvBulkTargets(kind, val, str);
  let msg;
  if (kind === "tier") msg = rvCap(action) + " " + targets.length + " " + val + " words";
  else if (kind === "cat") msg = rvCap(action) + " " + targets.length + " " + (str === "likely" ? "likely " : "") + rvKindNoun(val);
  else if (kind === "accept") msg = "Accepted " + targets.length + " items scoring 90% or more";
  else if (kind === "sound") msg = "Switched " + targets.length + " mutes to " + ({ all: "Mute all", dlg: "Mute dialogue", auto: "automatic" })[action];
  else if (kind === "reset") msg = "Reset " + targets.length + " items to suggested";
  else return;
  if (!targets.length) return;
  rvSnapshot();
  for (const s of targets) {
    if (kind === "accept") s.reviewed = true;
    else if (kind === "reset") s.action = s.suggested_action;
    else if (kind === "sound") rvSetSound(s, action === "auto" ? null : action === "all");
    else s.action = action;
  }
  rvAfterBulk(msg);
}

function rvAfterBulk(msg) {
  rvMarkDirty();
  rvRenderAll();
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  RvPlayer.refreshClean();
  rvOfferUndo(msg);
}

/* ---- overview timeline ---- */

function rvRenderOverview() {
  const dur = rvDur() || 1;
  rv.ovEls = new Map();
  const html = rv.sorted.map(function(s) {
    return '<div class="rv-m a-' + esc(s.action) + (rvParked(s) ? " weak" : "") + (s.reviewed ? " reviewed" : "") + (s.id === rv.sel ? " sel" : "") + '" data-id="' + esc(s.id) + '" style="left:' +
      (s.start / dur * 100).toFixed(3) + "%;width:" + (Math.max(0, s.end - s.start) / dur * 100).toFixed(3) + '%"></div>';
  }).join("");
  const track = rvEl("rvOvTrack");
  track.innerHTML = html;
  track.querySelectorAll(".rv-m").forEach(function(el) { rv.ovEls.set(el.dataset.id, el); });
}

function rvUpdateMarker(s) {
  const el = rv.ovEls.get(s.id);
  if (!el) return;
  const dur = rvDur() || 1;
  el.className = "rv-m a-" + s.action + (rvParked(s) ? " weak" : "") + (s.reviewed ? " reviewed" : "") + (s.id === rv.sel ? " sel" : "");
  el.style.left = (s.start / dur * 100).toFixed(3) + "%";
  el.style.width = (Math.max(0, s.end - s.start) / dur * 100).toFixed(3) + "%";
}

/* ---- detail timeline ---- */

function rvSetWindow(s) {
  const dur = rvDur();
  const span = Math.min(Math.max(30, (s.end - s.start) + 10), Math.max(dur, 1));
  const mid = (s.start + s.end) / 2;
  rv.win = { start: rvClamp(mid - span / 2, 0, Math.max(0, dur - span)), span: span };
}

function rvTickStep(span) {
  const steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
  for (const st of steps) if (span / st <= 8) return st;
  return 600;
}

function rvRenderDetail() {
  const strip = rvEl("rvStrip");
  const s = rvSelSeg();
  rv.dEls = null;
  if (!s) { strip.innerHTML = '<div class="rv-strip-empty">Select a segment to adjust its start and end</div>'; return; }
  const w = rv.win;
  const pct = function(t) { return ((t - w.start) / w.span * 100).toFixed(3); };
  let html = "";
  const step = rvTickStep(w.span);
  for (let t = Math.ceil(w.start / step) * step; t < w.start + w.span; t += step) {
    html += '<div class="rv-tick" style="left:' + pct(t) + '%"><span>' + rvClock(t) + "</span></div>";
  }
  for (const o of rv.sorted) {
    if (o.id === s.id || o.end < w.start || o.start > w.start + w.span) continue;
    html += '<div class="rv-b a-' + esc(o.action) + '" style="left:' + pct(o.start) + "%;width:" + (Math.max(0, o.end - o.start) / w.span * 100).toFixed(3) + '%"></div>';
  }
  html += '<div class="rv-b sel a-' + esc(s.action) + '" id="dSel"></div>' +
    '<div class="rv-h start" data-h="start" id="dHs"></div><div class="rv-h end" data-h="end" id="dHe"></div>' +
    '<div class="rv-tip" id="dTip"></div><div class="rv-playhead" id="dHead" style="display:none"></div>';
  strip.innerHTML = html;
  rv.dEls = { sel: rvEl("dSel"), hs: rvEl("dHs"), he: rvEl("dHe"), tip: rvEl("dTip"), head: rvEl("dHead") };
  rvPositionDetail(s);
  rvMoveStripHead(RvPlayer.currentMovieTime);
}

function rvPositionDetail(s) {
  const e = rv.dEls, w = rv.win;
  if (!e) return;
  const l = (s.start - w.start) / w.span * 100, r = (s.end - w.start) / w.span * 100;
  e.sel.style.left = l + "%";
  e.sel.style.width = Math.max(0, r - l) + "%";
  e.hs.style.left = l + "%";
  e.he.style.left = r + "%";
}

function rvMoveStripHead(t) {
  const e = rv.dEls;
  if (!e) return;
  const f = (t - rv.win.start) / rv.win.span;
  if (f < 0 || f > 1) { e.head.style.display = "none"; return; }
  e.head.style.display = "";
  e.head.style.left = (f * 100).toFixed(2) + "%";
}

/* ---- selected segment panel ---- */

function rvRenderPanel() {
  const el = rvEl("rvPanel");
  const s = rvSelSeg();
  if (!s) { el.innerHTML = '<div class="subtext">No segment selected.</div>'; rvPlacePanel(); return; }
  rvPlacePanel();
  const score = rvScoreText(s), why = rvWhy(s);
  const btns = rvChoiceBtns(s);
  el.innerHTML =
    '<div class="rv-p-title"><b>' + esc(rvLabel(s) || "Segment") + "</b>" +
      rvTiers(s).map(function(t) { return '<span class="pill ' + rvTierCls(t) + '">' + esc(t) + "</span>"; }).join("") +
      '<span class="pill ' + rvCatCls(rvKindOf(s)) + '">' + esc(rvKindPill(rvKindOf(s))) + "</span>" + rvMusicPill(s) +
      '<span class="subtext" style="margin:0;">' + (score ? score + " &middot; " : "") + '<span id="pDur"></span></span></div>' +
    (rvLessCertain(s) ? '<div class="rv-why"><b>Less certain.</b> The detector suggests leaving this as it is (keep).' + (why ? " Why it was flagged: " + esc(why) + "." : "") + "</div>"
      : why ? '<div class="rv-why">Why it was flagged: ' + esc(why) + "</div>" : "") +
    (s.reason ? '<details class="rv-reason"><summary>Detector notes</summary><div class="subtext" style="margin:0;word-break:normal;">' + esc(s.reason) + "</div></details>" : "") +
    rvSourceHtml(s) +
    (rvThreeWay(s) ? rvSoundHtml(s) : rvMuteScopeHtml(s)) +
    rvSubNoteHtml(s, true) +
    '<div class="rv-p-row">' +
      '<div class="rv-nudge"><span class="rv-nl">Start</span><button class="sm" data-n="start:-0.1">-0.1</button><span class="rv-nv" id="pStart"></span><button class="sm" data-n="start:0.1">+0.1</button></div>' +
      '<div class="rv-nudge"><span class="rv-nl">End</span><button class="sm" data-n="end:-0.1">-0.1</button><span class="rv-nv" id="pEnd"></span><button class="sm" data-n="end:0.1">+0.1</button></div>' +
    "</div>" +
    '<div class="rv-p-row"><div class="rv-acts" style="flex:1 1 220px;">' + btns + "</div>" +
      '<button class="sm" data-p="replay">Replay</button>' +
      (s.parts && s.parts.length > 1 ? '<button class="sm" data-p="split" title="One segment per listed word, each with this action">Split into words (' + s.parts.length + ")</button>" : "") +
      '<button class="sm danger" data-p="del">Delete</button></div>' +
    (s.line_text ? '<div class="subtext" style="margin:0;word-break:normal;">Line: \u201c' + esc(String(s.line_text).replace(/\n/g, " / ")) + "\u201d</div>" : "") +
    (s.action === "cut" ? rvCardHtml(s) : "");
  rvPanelTimes(s);
  rvFillSubPreview(s);
}

const RV_SOURCES = {
  whisper: "Heard in the full soundtrack",
  centre: "Heard only in the centre channel (second pass)",
  subtitles: "From the subtitles; the audio did not confirm it",
  verify: "Added by the mute check: the word was still audible",
  check: "Added from the mute check",
};

// A mute added by hand (it can also be a blur or a cut, so it has no Mute all / Mute dialogue buttons): what
// goes silent on a surround track. Automatic = the dialogue channel, and every channel
// when the word is shouted or also carried by the other channels. Tapping a choice replays the segment.
function rvMuteScopeHtml(s) {
  if (s.action !== "mute" || rvNoCentre() || rvFilmMutesAll()) return "";
  const cur = s.mute_all === true ? "a" : s.mute_all === false ? "c" : "auto";
  const b = function(v, label, title) {
    return '<button class="sm' + (cur === v ? " sel-mute" : "") + '" data-p="scope:' + v + '" title="' + title + '">' + label + "</button>";
  };
  return '<div class="rv-p-row rv-scope"><span class="subtext" style="margin:0;">Silence during this mute (surround sound):</span>' +
    b("auto", "Automatic", "Dialogue channel; every channel when the word is shouted or heard in the other channels") +
    b("c", "Dialogue only", "Only the dialogue channel goes silent; music and effects play on") +
    b("a", "Everything", "Every channel goes silent") + "</div>";
}

function rvSetMuteScope(s, v) {
  if (v === "a") s.mute_all = true;
  else if (v === "c") s.mute_all = false;
  else delete s.mute_all;
  rvMarkDirty();
  rvRenderPanel();
  rvPlaySeg(s.id);
}

function rvSourceHtml(s) {
  const t = RV_SOURCES[s.source];
  if (!t || s.category !== "profanity" && s.category !== "manual") return "";
  return '<div class="subtext" style="margin:0;"><span class="pill ' + (s.source === "whisper" ? "" : "info") + '">' + esc(s.source) + "</span> " + esc(t) +
    (s.widened ? " &middot; widened by the check" : "") + "</div>";
}

/* ---- subtitle text of a muted segment ---- */

function rvSubNoteHtml(s, editable) {
  const manual = (s.category || "manual") === "manual";
  if (!rvIsLanguage(s) && !(manual && s.action === "mute")) return "";
  const custom = s.subtitle_text != null;
  const crude = s.category === RV_CRUDE;
  const auto = crude ? rvCrudeSub(s) : manual ? "words spoken here" : "";
  let html = '<div class="rv-subnote">Subtitle when muted: <b class="rv-subprev" data-id="' + esc(s.id || "") + '">' +
    esc(custom ? (s.subtitle_text === "" ? "(removed)" : s.subtitle_text) : auto) + "</b>" +
    (crude ? " (whole line)" : custom ? " (custom)" : ' <span class="rv-substy">' + esc(RV_SUB_STYLES[rvSubStyle()] || "") + "</span>") + "</div>";
  if (editable) {
    html += '<div class="rv-subedit"><label>Custom subtitle text <input type="text" id="rvSubText" maxlength="200" placeholder="automatic" value="' +
      esc(custom ? s.subtitle_text : "") + '"></label>' + (custom ? '<button class="sm" data-p="subauto">Automatic</button>' : "") + "</div>";
  }
  return html;
}

const rvSubCache = new Map();
async function rvFillSubPreview(s) {
  if (!s || s.subtitle_text != null || s.category === RV_CRUDE || !rvIsLanguage(s)) return;
  const text = String(s.label || "").split(",")[0].trim();
  const style = rvSubStyle();
  const key = style + "|" + text;
  let val = rvSubCache.get(key);
  if (val == null) {
    if (!text) val = "*****";
    else if (style === "stars") val = "*****";
    else {
      try {
        const d = await api("/api/subtitles/preview?style=" + encodeURIComponent(style) + "&text=" + encodeURIComponent(text));
        val = d.text === "" ? "(removed)" : d.text;
      } catch (e) { val = "*****"; }
    }
    rvSubCache.set(key, val);
  }
  document.querySelectorAll('.rv-subprev[data-id="' + CSS.escape(s.id || "") + '"]').forEach(function(el) { el.textContent = val; });
}

function rvSetSubText(s, val) {
  if (val == null) delete s.subtitle_text;
  else s.subtitle_text = val;
  rvMarkDirty();
  rvRefreshRow(s.id);
  rvRenderPanel();
  rvRenderQueue();
}

function rvSetSubStyle(v) {
  if (!currentReview) return;
  if (v) currentReview.subtitles = { style: v };
  else delete currentReview.subtitles;
  rvMarkDirty();
  rvFillRowSubs();
  rvRenderPanel();
  rvRenderQueue();
}

function rvSetMuteMode(v) {
  if (!currentReview) return;
  if (v) currentReview.audio = { mute_mode: v };
  else delete currentReview.audio;
  rvMarkDirty();
  rvRenderAll();
  RvPlayer.refreshClean();
}

function rvRenderMuteMode() {
  const sel = rvEl("rvMuteMode");
  if (sel) sel.value = (currentReview && currentReview.audio && currentReview.audio.mute_mode) || "";
  if (sel) sel.disabled = rvNoCentre();
  rvRenderSoundNote();
}

function rvRenderSubStyle() {
  const sel = rvEl("rvSubStyle");
  if (!sel) return;
  const dflt = (typeof sysInfo !== "undefined" && sysInfo && sysInfo.subtitle_style_default) || "stars";
  sel.options[0].textContent = "Default (" + (RV_SUB_STYLES[dflt] || dflt) + ")";
  sel.value = (currentReview && currentReview.subtitles && currentReview.subtitles.style) || "";
}

function rvCardHtml(s) {
  const t = rvTreatment(s), dflt = rvDefaultTreatment(s);
  const opt = function(v, label) { return '<option value="' + v + '"' + (t === v ? " selected" : "") + ">" + label + (v === dflt ? " (default)" : "") + "</option>"; };
  let h = '<div class="rv-card"><div class="rv-p-row"><label class="rv-cl" for="pTreat">In the clean edition</label>' +
    '<select id="pTreat">' + opt("blank", "Black screen and silence, same length") + opt("bridge", "Remove it: fade to a card") + opt("plain", "Remove it: gentle cut, no card") + "</select></div>";
  if (t !== "plain" && t !== "blank") {
    h += '<div class="rv-card-prev"><b>Skipped ' + rvSkipped(s.end - s.start) + "</b></div>" +
      '<textarea id="pCard" rows="2" maxlength="220" placeholder="Scene removed.">' + esc(s.card_text || "") + "</textarea>" +
      '<div class="rv-p-row"><span class="subtext" style="margin:0;flex:1 1 180px;" id="pCardNote">' +
      (s.card_source ? "Written by " + esc(String(s.card_source).replace(/^model:/, "")) + ". Check it before approving." : "What the story loses here, in a sentence or two. Empty = \u201cScene removed.\u201d") +
      '</span><button class="sm" data-p="summary" id="pSumBtn">Write summary</button></div>';
  }
  return h + "</div>";
}

async function rvWriteSummary(s) {
  const btn = rvEl("pSumBtn"), note = rvEl("pCardNote");
  if (btn) { btn.disabled = true; btn.textContent = "Writing\u2026"; }
  if (note) note.textContent = "Reading the dialogue and asking the local model (10\u201330 s on a CPU)\u2026";
  try {
    const r = await api("/api/review/" + encodeURIComponent(currentVideoId) + "/summary",
      { method: "POST", body: JSON.stringify({ segment_id: s.id, start: s.start, end: s.end }) });
    if (r.text) {
      s.card_text = r.text;
      s.card_source = "model:" + (r.model || "local");
      rvMarkDirty();
      if (s.id === rv.sel) rvRenderPanel();
    } else {
      if (note) note.textContent = (r.reason || "No summary") + (r.downloading ? "" : " \u2014 the card will say \u201c" + (r.fallback || "Scene removed.") + "\u201d");
    }
  } catch (e) {
    if (note) note.textContent = "Summary failed: " + e.message;
  } finally {
    const b2 = rvEl("pSumBtn");
    if (b2) { b2.disabled = false; b2.textContent = "Write summary"; }
  }
}

function rvPanelTimes(s) {
  const a = rvEl("pStart"), b = rvEl("pEnd"), d = rvEl("pDur");
  if (a) a.textContent = rvT2(s.start);
  if (b) b.textContent = rvT2(s.end);
  if (d) d.textContent = Math.max(0, s.end - s.start).toFixed(2) + " s";
}

/* ================= selection / editing ================= */

function rvSelect(id, opts) {
  opts = opts || {};
  const s = rv.byId.get(id);
  if (!s) return;
  const prev = rv.sel;
  rv.sel = id;
  if (prev && prev !== id) {
    const po = rv.byId.get(prev);
    if (po) rvUpdateMarker(po);
    const pr = rvEl("segmentsList").querySelector(".rv-row.sel");
    if (pr) pr.classList.remove("sel");
  }
  rvUpdateMarker(s);
  rvSetWindow(s);
  rvRenderDetail();
  rvRenderPanel();
  if (rvViewNow() === "word" && !rvEl("segmentsList").querySelector('.rv-row[data-id="' + CSS.escape(id) + '"]')) {
    rv.expanded.add(rvWord(s));
    rvRenderList();
  }
  const row = rvEl("segmentsList").querySelector('.rv-row[data-id="' + CSS.escape(id) + '"]');
  if (row) { row.classList.add("sel"); if (opts.reveal !== false && !window.matchMedia("(max-width: 980px)").matches) rvRevealRow(row); }
  rvRenderQueue();
  if (opts.play) rvPlaySeg(id); else RvPlayer.setTarget(Math.max(0, s.start - rv.lead));
}

function rvRevealRow(row) {
  const pin = document.querySelector(".rv-pin");
  const stacked = window.matchMedia("(max-width: 980px)").matches;
  const top = (stacked && pin ? pin.getBoundingClientRect().bottom : 68) + 6;
  const r = row.getBoundingClientRect();
  if (r.top < top) window.scrollBy({ top: r.top - top, behavior: "smooth" });
  else if (r.bottom > window.innerHeight - 8) window.scrollBy({ top: r.bottom - window.innerHeight + 12, behavior: "smooth" });
}

function rvPlaySeg(id) {
  const s = rv.byId.get(id);
  if (!s) return;
  rv.q.stopAt = rv.q.active ? s.end + 1 : null;
  RvPlayer.seek(Math.max(0, s.start - rv.lead), true);
  rvPrefetchAfter(s);
}

function rvRefreshSeg(s) {
  rvUpdateMarker(s);
  rvRefreshRow(s.id);
  if (s.id === rv.sel) { rvRenderDetail(); rvRenderPanel(); }
  rvRenderQueue();
  rvRenderFilters();
  rvRenderBulk();
}

function rvSetAction(id, a) {
  const s = rv.byId.get(id);
  if (!s) return;
  const p = String(a).split(":"), all = p[1] === "all" ? true : p[1] === "dlg" ? false : null;
  if (rvActionsFor(s).indexOf(p[0]) === -1) return;
  const before = s.action + "|" + s.mute_all, heard = s.action === "mute" ? rvSound(s).all : null;
  s.action = p[0];
  if (all !== null && !rvFilmMutesAll()) rvSetSound(s, all);
  if (s.action + "|" + s.mute_all === before) return;
  rvMarkDirty();
  rvRefreshSeg(s);
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  // switched between the two mutes: play it, so the difference can be heard
  if (heard !== null && s.action === "mute" && rvSound(s).all !== heard) rvSelect(s.id, { play: true, reveal: false });
}

function rvToggleReviewed(id, val) {
  const s = rv.byId.get(id);
  if (!s) return;
  s.reviewed = val == null ? !s.reviewed : val;
  rvMarkDirty();
  rvRefreshSeg(s);
}

function rvNudge(which, delta) {
  const s = rvSelSeg();
  if (!s) return;
  const dur = rvDur();
  if (which === "start") s.start = rvRound(rvClamp(s.start + delta, 0, s.end - RV_SNAP));
  else s.end = rvRound(rvClamp(s.end + delta, s.start + RV_SNAP, dur));
  rvAfterEdgeEdit(s, false);
}

function rvAfterEdgeEdit(s, replay) {
  rv.sorted.sort(function(a, b) { return a.start - b.start || a.end - b.end; });
  currentReview.segments.sort(function(a, b) { return a.start - b.start || a.end - b.end; });
  rvMarkDirty();
  rvUpdateMarker(s);
  rvPositionDetail(s);
  rvPanelTimes(s);
  rvRefreshRow(s.id);
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  if (replay) rvPlaySeg(s.id);
}

function rvDeleteSelected() {
  const s = rvSelSeg();
  if (!s) return;
  rvSnapshot();
  const i = rv.sorted.indexOf(s);
  const nxt = rv.sorted[i + 1] || rv.sorted[i - 1] || null;
  currentReview.segments = currentReview.segments.filter(function(x) { return x !== s; });
  rvIndex();
  rv.sel = nxt ? nxt.id : null;
  if (nxt) rvSetWindow(nxt);
  rvMarkDirty();
  rvRenderAll();
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  rvOfferUndo("Segment deleted");
}

// A joined language segment (a run of dense swearing, or overlapping word mutes) lists its words in
// "parts"; splitting replaces it by one segment per word with the same action (as review.split_run).
function rvSplitSelected() {
  const s = rvSelSeg();
  if (!s || !s.parts || s.parts.length < 2) return;
  rvSnapshot();
  let n = 0;
  for (const x of currentReview.segments) { const k = parseInt(String(x.id || "s0").slice(1), 10); if (k > n) n = k; }
  const add = s.parts.map(function(p) {
    n += 1;
    const d = { id: "s" + String(n).padStart(4, "0"), start: Number(p.start), end: Number(p.end), action: s.action,
      suggested_action: "mute", category: s.category || "profanity", confidence: p.confidence != null ? p.confidence : s.confidence,
      reason: (p.tier || "?") + ' language: "' + (p.label || "") + '"' + (p.timing_note ? "; " + p.timing_note : ""),
      label: p.label, tier: p.tier, source: p.source || s.source, split_from: s.id, reviewed: false };
    ["timing", "timing_note", "word_start", "word_end", "line_mute"].forEach(function(k) { if (p[k] != null) d[k] = p[k]; });
    if (s.line_text) d.line_text = s.line_text;
    return d;
  });
  currentReview.segments = currentReview.segments.filter(function(x) { return x !== s; }).concat(add);
  rvIndex();
  rv.sel = add[0].id;
  rvSetWindow(add[0]);
  rvMarkDirty();
  rvRenderAll();
  rvApplyPreview(RvPlayer.currentMovieTime, true);
  rvOfferUndo("Split into " + add.length + " words");
}

function toggleAddSegForm() {
  const f = rvEl("addSegForm");
  f.classList.toggle("open");
  if (f.classList.contains("open")) {
    const t = rvRound(rvSnapT(RvPlayer.currentMovieTime));
    rvEl("newStart").value = t.toFixed(2);
    rvEl("newEnd").value = Math.min(rvDur(), t + 2).toFixed(2);
  }
}

function addSegment() {
  const start = parseFloat(rvEl("newStart").value);
  const end = parseFloat(rvEl("newEnd").value);
  const action = rvEl("newAction").value;
  const reason = rvEl("newReason").value.trim() || "manual segment";
  if (isNaN(start) || isNaN(end) || start < 0 || end <= start) { toast("End time must be greater than start time"); return; }
  const seg = {
    id: rvNewId(), start: rvRound(start), end: rvRound(end), action: action, suggested_action: action,
    category: "manual", confidence: 1.0, reason: reason, reviewed: true,
  };
  currentReview.segments.push(seg);
  currentReview.segments.sort(function(a, b) { return a.start - b.start || a.end - b.end; });
  rvEl("newReason").value = "";
  rvEl("addSegForm").classList.remove("open");
  rvIndex();
  rvMarkDirty();
  rv.sel = seg.id;
  rvSetWindow(seg);
  rvRenderAll();
  rvSelect(seg.id, { play: true });
}

/* ================= filters / view ================= */

function rvSetView(v) {
  rv.view = v;
  rvRenderFilters();
  rvRenderList();
}
function rvToggleUnreviewed() { rv.unrev = !rv.unrev; rvRenderFilters(); rvRenderList(); rvRenderBulk(); }

/* ================= transport ================= */

function rvPlayState() {
  rvEl("tpPlay").innerHTML = RvPlayer.wantPlay ? RV_ICON_PAUSE : RV_ICON_PLAY;
  rvEl("tpPlay").setAttribute("aria-label", RvPlayer.wantPlay ? "Pause" : "Play");
}
function rvTogglePlay() {
  if (RvPlayer.wantPlay) RvPlayer.pause();
  else RvPlayer.play();
}
function rvSyncPreviewSwitch() {
  rvEl("tpOrig").classList.toggle("active", !rv.preview);
  rvEl("tpClean").classList.toggle("active", rv.preview);
  rvEl("tpOrig").setAttribute("aria-pressed", String(!rv.preview));
  rvEl("tpClean").setAttribute("aria-pressed", String(rv.preview));
}
function rvSetLead(v) { rv.lead = Number(v) || 3; rvStore("rv_lead", String(rv.lead)); }
function rvSetPreview(on) {
  rv.preview = !!on;
  rvStore("rv_preview", on ? "1" : "0");
  rvSyncPreviewSwitch();
  RvPlayer.setClean(rv.preview);
  rvApplyPreview(RvPlayer.currentMovieTime, true);
}
function rvStepSegment(dir) {
  const t = RvPlayer.currentMovieTime;
  let pick = null;
  if (dir > 0) pick = rv.sorted.find(function(s) { return s.start - rv.lead > t + 0.1; });
  else for (const s of rv.sorted) { if (s.start - rv.lead < t - 0.5) pick = s; else break; }
  if (pick) rvSelect(pick.id, { play: true });
}

function rvStageMsg(kind, text) {
  const el = rvEl("rvStageMsg");
  if (!kind) { el.style.display = "none"; return; }
  el.style.display = "flex";
  el.className = "rv-stage-msg " + kind;
  el.textContent = text || "";
}

/* ================= time update + live preview ================= */

function rvVideoRect() {
  const st = rvEl("rvStage"), v = RvPlayer.v;
  const W = st.clientWidth, H = st.clientHeight;
  const vw = v.videoWidth, vh = v.videoHeight;
  if (!vw || !vh) return [0, 0, W, H];
  const sc = Math.min(W / vw, H / vh);
  const w = vw * sc, h = vh * sc;
  return [Math.round((W - w) / 2), Math.round((H - h) / 2), Math.round(w), Math.round(h)];
}

function rvBoxesAt(s, t) {
  const samples = (s.samples || []).filter(function(x) { return x && x.boxes && x.boxes.length; });
  if (!samples.length) return null;
  let best = samples[0], bd = Infinity;
  for (const sm of samples) {
    const d = Math.abs((Number(sm.t) || 0) - t);
    if (d < bd) { bd = d; best = sm; }
  }
  return best.boxes;
}

function rvApplyPreview(t, force) {
  if (!currentReview) return;
  const v = RvPlayer.v;
  let muted = false, cut = null;
  const fxSegs = [];
  const segs = currentReview.segments;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (!(t >= s.start && t < s.end)) continue;
    if (rv.preview) {
      if (s.action === "mute") muted = true;
      else if (s.action === "cut") { if (!cut) cut = s; }
      else if (s.action === "blur") fxSegs.push(s);
    } else if (s.samples && s.samples.length) fxSegs.push(s);
  }
  if (cut && RvPlayer.wantPlay && RvPlayer.hasClip && !rv.drag && !rv.scrub) {
    rvFlashCut(cut.end - cut.start);
    RvPlayer.seek(cut.end + 0.01, true);
    return;
  }
  // the clean clip already has the mutes in its audio (made by the renderer's own mute graph);
  // the badge only shows that this moment is a muted one
  if (v.muted) v.muted = false;
  if (rv.preview) RvPlayer.refreshClean();
  const mb = rvEl("rvMuted");
  const md = muted ? "" : "none";
  if (mb.style.display !== md) mb.style.display = md;

  const rect = rvVideoRect();
  let key = (rv.preview ? "p" : "o") + rect.join(",");
  const items = [];
  for (const s of fxSegs) {
    let boxes = rvBoxesAt(s, t);
    if (!boxes) { if (!rv.preview) continue; boxes = [[0, 0, 1, 1]]; }
    for (const b of boxes) items.push([Number(b[0]), Number(b[1]), Number(b[2]), Number(b[3])]);
  }
  key += "|" + items.map(function(b) { return b.join(","); }).join(";");
  if (key === rv.fxKey && !force) return;
  rv.fxKey = key;
  const fx = rvEl("rvFx");
  fx.style.left = rect[0] + "px"; fx.style.top = rect[1] + "px"; fx.style.width = rect[2] + "px"; fx.style.height = rect[3] + "px";
  const pad = rv.preview ? 0.012 : 0;
  fx.innerHTML = items.map(function(b) {
    const x1 = rvClamp(b[0] - pad, 0, 1), y1 = rvClamp(b[1] - pad, 0, 1), x2 = rvClamp(b[2] + pad, 0, 1), y2 = rvClamp(b[3] + pad, 0, 1);
    return '<div class="rv-box ' + (rv.preview ? "blur" : "outline") + '" style="left:' + (x1 * 100).toFixed(2) + "%;top:" + (y1 * 100).toFixed(2) +
      "%;width:" + ((x2 - x1) * 100).toFixed(2) + "%;height:" + ((y2 - y1) * 100).toFixed(2) + '%"></div>';
  }).join("");
}

function rvFlashCut(len) {
  const el = rvEl("rvCut");
  el.textContent = "CUT \u00b7 skipped " + (len < 10 ? len.toFixed(1) + "s" : rvClock(len));
  el.style.display = "";
  clearTimeout(rv.cutFlashTimer);
  rv.cutFlashTimer = setTimeout(function() { el.style.display = "none"; }, 1400);
}

function rvTick(t) {
  if (!currentReview) return;
  rvSubsDraw(t);
  const dur = rvDur();
  const txt = fmtTime(t) + " / " + fmtTime(dur);
  if (txt !== rv.lastTimeText) { rv.lastTimeText = txt; rvEl("tpTime").textContent = txt; }
  if (!rv.scrub) rvMoveOvHead(t);
  rvMoveStripHead(t);
  if (rv.q.active && rv.q.stopAt != null && RvPlayer.wantPlay && RvPlayer.hasClip && t >= rv.q.stopAt) {
    rv.q.stopAt = null;
    RvPlayer.pause();
  }
  rvApplyPreview(t, false);
}

function rvMoveOvHead(t) {
  const dur = rvDur() || 1;
  rvEl("rvOvHead").style.left = rvClamp(t / dur * 100, 0, 100).toFixed(3) + "%";
}

/* ================= pointer interactions ================= */

function rvPointerT(ev, el, toT) {
  const r = el.getBoundingClientRect();
  return toT(rvClamp((ev.clientX - r.left) / Math.max(1, r.width), 0, 1));
}

function rvAttachScrub(el, toT, onTap) {
  el.addEventListener("pointerdown", function(ev) {
    if (ev.button > 0 || (ev.target.closest && ev.target.closest(".rv-h"))) return;
    ev.preventDefault();
    try { el.setPointerCapture(ev.pointerId); } catch (e) {}
    rv.scrub = { id: ev.pointerId, x0: ev.clientX, moved: false, wasPlaying: RvPlayer.wantPlay, t: rvPointerT(ev, el, toT), el: el };
    if (el.id === "rvOv") rvMoveOvHead(rv.scrub.t);
  });
  el.addEventListener("pointermove", function(ev) {
    const st = rv.scrub;
    if (!st || st.id !== ev.pointerId || st.el !== el) return;
    if (Math.abs(ev.clientX - st.x0) > 4) st.moved = true;
    st.t = rvPointerT(ev, el, toT);
    if (el.id === "rvOv") rvMoveOvHead(st.t);
    else rvMoveStripHead(st.t);
  });
  const end = function(ev) {
    const st = rv.scrub;
    if (!st || st.id !== ev.pointerId || st.el !== el) return;
    rv.scrub = null;
    if (ev.type === "pointercancel") return;
    if (!st.moved && onTap) onTap(st.t); else RvPlayer.seek(st.t);
  };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointercancel", end);
}

function rvOvTap(t) {
  const dur = rvDur() || 1;
  const tol = 9 * dur / Math.max(1, rvEl("rvOv").clientWidth);
  let best = null, bd = Infinity;
  for (const s of rv.sorted) {
    if (t >= s.start - tol && t <= s.end + tol) {
      const d = Math.abs(t - (s.start + s.end) / 2);
      if (d < bd) { bd = d; best = s; }
    }
  }
  if (best) rvSelect(best.id, { play: true });
  else RvPlayer.seek(t);
}

function rvStartDrag(ev) {
  const h = ev.target.closest(".rv-h");
  const s = rvSelSeg();
  if (!h || !s || (ev.button > 0)) return false;
  ev.preventDefault();
  try { h.setPointerCapture(ev.pointerId); } catch (e) {}
  rv.drag = { id: ev.pointerId, which: h.dataset.h, el: h, moved: false, seg: s, x0: ev.clientX };
  h.classList.add("drag");
  return true;
}

function rvMoveDrag(ev) {
  const d = rv.drag;
  if (!d || d.id !== ev.pointerId) return;
  const strip = rvEl("rvStrip");
  const dur = rvDur();
  if (Math.abs(ev.clientX - d.x0) > 2) d.moved = true;
  if (!d.moved) return;
  const r = strip.getBoundingClientRect();
  const raw = rv.win.start + (ev.clientX - r.left) / Math.max(1, r.width) * rv.win.span;
  const t = rvRound(rvSnapT(raw));
  const s = d.seg;
  if (d.which === "start") s.start = rvClamp(t, 0, s.end - RV_SNAP);
  else s.end = rvClamp(t, s.start + RV_SNAP, dur);
  s.start = rvRound(s.start); s.end = rvRound(s.end);
  rvPositionDetail(s);
  rvPanelTimes(s);
  rvUpdateMarker(s);
  const e = rv.dEls;
  e.tip.style.display = "block";
  const edge = d.which === "start" ? s.start : s.end;
  e.tip.style.left = rvClamp((edge - rv.win.start) / rv.win.span * 100, 8, 92) + "%";
  e.tip.textContent = (d.which === "start" ? "Start " : "End ") + rvT2(edge) + "  (" + (s.end - s.start).toFixed(2) + "s)";
}

function rvEndDrag(ev) {
  const d = rv.drag;
  if (!d || d.id !== ev.pointerId) return;
  rv.drag = null;
  d.el.classList.remove("drag");
  if (rv.dEls) rv.dEls.tip.style.display = "none";
  if (ev.type === "pointercancel" && !d.moved) return;
  if (d.moved) rvAfterEdgeEdit(d.seg, ev.type !== "pointercancel");
}

/* ================= queue mode ================= */

function startQueue() {
  if (!currentReview) return;
  const order = rv.sorted.filter(function(s) { return !s.reviewed && !rvParked(s); }).map(function(s) { return s.id; });
  rv.q = { active: true, order: order, pos: 0, stopAt: null, done: false };
  if (!order.length) { rv.q.done = true; rvRenderQueue(); return; }
  rvQGo(0);
}

function rvQCur() { return rv.q.active && !rv.q.done ? rv.byId.get(rv.q.order[rv.q.pos]) || null : null; }

function rvQGo(pos) {
  const q = rv.q;
  pos = Math.max(0, pos);
  while (pos < q.order.length && !rv.byId.has(q.order[pos])) pos++;
  if (pos >= q.order.length) {
    q.done = true; q.pos = q.order.length; q.stopAt = null;
    RvPlayer.pause();
    rvRenderQueue();
    return;
  }
  q.done = false; q.pos = pos;
  rvSelect(q.order[pos], { play: true });
}

function rvQAccept() {
  const s = rvQCur();
  if (!s) return;
  if (!s.reviewed) { s.reviewed = true; rvMarkDirty(); rvUpdateMarker(s); rvRefreshRow(s.id); rvRenderFilters(); rvRenderBulk(); }
  rvQGo(rv.q.pos + 1);
}
function rvQExit() {
  rv.q = { active: false, order: [], pos: 0, stopAt: null, done: false };
  rvRenderQueue();
}

function rvRenderQueue() {
  const el = rvEl("rvQueue");
  if (!currentReview) { el.innerHTML = ""; return; }
  const total = rvSegs().length, rc = rvReviewedCount();
  const prog = rc + " / " + total + " reviewed";
  const pct = total ? (rc / total * 100).toFixed(1) : 0;
  const q = rv.q;
  if (!q.active) {
    if (!total) { el.innerHTML = ""; return; }
    el.innerHTML = '<div class="rv-q-idle"><div class="rv-q-prog"><div class="rv-q-text">' + prog + '</div><div class="rv-q-bar"><div style="width:' + pct + '%"></div></div></div>' +
      '<button class="primary rv-q-start" data-q="start">' + (rc ? "Continue review queue" : "Start review queue") + "</button></div>";
    return;
  }
  if (q.done) {
    const left = rvSegs().length - rc;
    el.innerHTML = '<div class="rv-q-active"><div class="rv-q-done"><div><b>Queue finished.</b> ' + prog +
      (left ? " (" + left + " skipped or unreviewed)" : "") + '</div><div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center;">' +
      '<button class="primary" onclick="approveReview()">Approve</button><button data-q="exit">Close queue</button></div></div></div>';
    return;
  }
  const s = rvQCur();
  if (!s) { el.innerHTML = ""; return; }
  const acts = rvActionsFor(s);
  const btns = rvChoiceBtns(s, "rv-qa");
  el.innerHTML = '<div class="rv-q-active"><div class="rv-q-top"><span class="rv-q-cur"><b>' + fmtTime(s.start) + "</b> " + esc(rvLabel(s)) +
    (s.tier ? " &middot; " + esc(s.tier) : "") + (rvLessCertain(s) ? " &middot; less certain" : "") + '</span><span class="rv-q-count">' + prog + "</span></div>" +
    '<div class="rv-q-actions">' + btns + "</div>" +
    '<div class="rv-q-nav"><button class="primary" data-q="accept">Accept &amp; next</button><button data-q="prev">Back</button><button data-q="skip">Skip</button><button data-q="exit">Exit</button></div>' +
    rvSoundHtml(s) +
    rvSubNoteHtml(s, false) +
    '<div class="rv-legend">' + acts.map(function(a) { return "<kbd>" + a.charAt(0).toUpperCase() + "</kbd> " + a; }).join(" ") + ' &nbsp; <kbd>Enter</kbd> accept &amp; next &nbsp; <kbd>&larr;</kbd>/<kbd>Backspace</kbd> back <kbd>&rarr;</kbd> skip &nbsp; <kbd>Space</kbd> play/pause <kbd>R</kbd> replay <kbd>Esc</kbd> exit</div></div>';
  rvFillSubPreview(s);
}

/* ================= keyboard ================= */

function rvKey(ev) {
  if (!currentReview || !currentVideoId || !rvEl("view-review").classList.contains("active")) return;
  if (rvEl("reviewContent").style.display === "none") return;
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (document.querySelector(".modal-backdrop.open")) return;
  if (rvPopIsOpen()) { if (ev.key === "Escape") { ev.preventDefault(); rvPopClose(); } return; }
  const tg = ev.target;
  const tag = tg && tg.tagName ? tg.tagName.toLowerCase() : "";
  if (tag === "input" || tag === "select" || tag === "textarea" || (tg && tg.isContentEditable)) return;
  const onBtn = tag === "button" || !!(tg && tg.getAttribute && tg.getAttribute("role") === "button");
  const k = ev.key;
  const q = rv.q;
  let handled = true;
  if (k === " " || k === "Spacebar") { if (onBtn) return; rvTogglePlay(); }
  else if (k === "r" || k === "R") { const s = rvSelSeg(); if (s) rvPlaySeg(s.id); }
  else if (q.active) {
    const s = rvQCur();
    if (k === "Escape") rvQExit();
    else if (k === "Enter") { if (onBtn) return; if (q.done) return; rvQAccept(); }
    else if (k === "Backspace" || k === "ArrowLeft") { if (!q.done) rvQGo(q.pos - 1); else rvQGo(q.order.length - 1); }
    else if (k === "ArrowRight") { if (!q.done) rvQGo(q.pos + 1); }
    else if (s && /^[mbck]$/i.test(k)) rvSetAction(s.id, { m: "mute", b: "blur", c: "cut", k: "keep" }[k.toLowerCase()]);
    else handled = false;
  } else handled = false;
  if (handled) ev.preventDefault();
}

/* ================= wiring ================= */

(function rvWire() {
  RvPlayer.init(rvEl("previewPlayer"));
  RvPlayer.onTime = rvTick;
  RvPlayer.onState = rvPlayState;
  RvPlayer.onMsg = rvStageMsg;
  rvPlayState();

  rvEl("pendingList").addEventListener("click", function(ev) {
    const c = ev.target.closest(".rv-card");
    if (c) openReview(c.dataset.id);
  });
  rvEl("pendingList").addEventListener("keydown", function(ev) {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const c = ev.target.closest(".rv-card");
    if (c) { ev.preventDefault(); openReview(c.dataset.id); }
  });

  rvEl("rvStage").addEventListener("click", function() { rvTogglePlay(); });
  window.addEventListener("resize", function() { rvApplyPreview(RvPlayer.currentMovieTime, true); });
  document.addEventListener("keydown", rvKey);

  rvAttachScrub(rvEl("rvOv"), function(f) { return f * rvDur(); }, rvOvTap);
  rvAttachScrub(rvEl("rvStrip"), function(f) { return rv.win.start + f * rv.win.span; }, null);
  const strip = rvEl("rvStrip");
  strip.addEventListener("pointerdown", rvStartDrag);
  strip.addEventListener("pointermove", rvMoveDrag);
  strip.addEventListener("pointerup", rvEndDrag);
  strip.addEventListener("pointercancel", rvEndDrag);

  const list = rvEl("segmentsList");
  list.addEventListener("click", function(ev) {
    const gb = ev.target.closest("button[data-ga]");
    if (gb) {
      const grp = gb.closest(".rv-group");
      const items = (rv._groups && rv._groups.get(grp.dataset.word)) || [];
      const a = gb.dataset.ga;
      const todo = items.filter(function(s) { return s.action !== a; });
      if (!todo.length) { toast("Nothing to change"); return; }
      rvSnapshot();
      for (const s of todo) s.action = a;
      const y = window.scrollY;
      rvAfterBulk(rvCap(a) + " " + todo.length + ' "' + grp.dataset.word + '"');
      window.scrollTo(0, y);
      return;
    }
    const gh = ev.target.closest(".rv-g-head");
    if (gh) {
      const grp = gh.parentElement, w = grp.dataset.word;
      const open = !grp.classList.contains("open");
      grp.classList.toggle("open", open);
      if (open) {
        rv.expanded.add(w);
        const box = grp.querySelector(".rv-g-items");
        if (!box.firstChild && rv._groups && rv._groups.has(w)) { box.innerHTML = rv._groups.get(w).map(rvRowHtml).join(""); rvFillRowSubs(); }
      } else rv.expanded.delete(w);
      return;
    }
    const row = ev.target.closest(".rv-row");
    if (!row) return;
    const id = row.dataset.id;
    const ab = ev.target.closest("button[data-a]");
    if (ab) { rvSetAction(id, ab.dataset.a); return; }
    if (ev.target.closest("button[data-act='rev']")) { rvToggleReviewed(id); return; }
    if (ev.target.closest("[data-act='zoom']")) { rvPopOpen(id); return; }
    // phones: a tap opens the row's details under it and plays it; a second tap closes them
    if (rvPhone() && id === rv.sel && rv.panelOpen) { rv.panelOpen = false; rvPlacePanel(); return; }
    rv.panelOpen = true;
    rvSelect(id, { play: true, reveal: false });
  });
  list.addEventListener("keydown", function(ev) {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    const th = ev.target.closest && ev.target.closest("[data-act='zoom']");
    const row = th && th.closest(".rv-row");
    if (row) { ev.preventDefault(); rvPopOpen(row.dataset.id); }
  });
  list.addEventListener("error", function(ev) {
    if (ev.target && ev.target.tagName === "IMG") { const t = ev.target.closest(".rv-thumb"); if (t) t.style.visibility = "hidden"; }
  }, true);

  rvEl("rvPanel").addEventListener("click", function(ev) {
    const s = rvSelSeg();
    if (!s) return;
    const b = ev.target.closest("button");
    if (!b) return;
    if (b.dataset.a) rvSetAction(s.id, b.dataset.a);
    else if (b.dataset.n) { const p = b.dataset.n.split(":"); rvNudge(p[0], Number(p[1])); }
    else if (b.dataset.p === "replay") rvPlaySeg(s.id);
    else if (b.dataset.p === "del") rvDeleteSelected();
    else if (b.dataset.p === "split") rvSplitSelected();
    else if (b.dataset.p === "summary") rvWriteSummary(s);
    else if (b.dataset.p === "subauto") rvSetSubText(s, null);
    else if (b.dataset.p && b.dataset.p.indexOf("scope:") === 0) rvSetMuteScope(s, b.dataset.p.slice(6));
  });
  rvEl("rvPanel").addEventListener("change", function(ev) {
    const s = rvSelSeg();
    if (!s || !ev.target) return;
    if (ev.target.id === "pTreat") {
      const v = ev.target.value;
      if (v === rvDefaultTreatment(s)) delete s.treatment; else s.treatment = v;
      rvMarkDirty();
      rvRenderPanel();
    } else if (ev.target.id === "rvSubText") {
      const v = ev.target.value.trim();
      rvSetSubText(s, v ? v : null);
    }
  });
  rvEl("rvPanel").addEventListener("input", function(ev) {
    const s = rvSelSeg();
    if (!s || ev.target.id !== "pCard") return;
    s.card_text = ev.target.value;
    delete s.card_source;  // edited by a person
    rvMarkDirty();
  });

  rvEl("rvQueue").addEventListener("click", function(ev) {
    const b = ev.target.closest("button");
    if (!b) return;
    if (b.dataset.a) { const s = rvQCur(); if (s) rvSetAction(s.id, b.dataset.a); }
    else if (b.dataset.q === "start") startQueue();
    else if (b.dataset.q === "accept") rvQAccept();
    else if (b.dataset.q === "skip") rvQGo(rv.q.pos + 1);
    else if (b.dataset.q === "prev") rvQGo(rv.q.pos - 1);
    else if (b.dataset.q === "exit") rvQExit();
  });

  rvEl("rvBulkBody").addEventListener("click", function(ev) {
    const b = ev.target.closest("button[data-b]");
    if (b && !b.disabled) rvBulkApply(b.dataset.b, b.dataset.v, b.dataset.a, b.dataset.s);
  });

  const chipHandler = function(ev) {
    const c = ev.target.closest(".chip");
    if (!c) return;
    if (c.dataset.cat !== undefined) rv.fCat = c.dataset.cat;
    if (c.dataset.cat !== undefined) { rv.fTier = ""; rv.fStr = ""; rv.fSound = ""; }
    if (c.dataset.sound !== undefined) rv.fSound = c.dataset.sound;
    if (c.dataset.tier !== undefined) rv.fTier = c.dataset.tier;
    if (c.dataset.str !== undefined) rv.fStr = c.dataset.str;
    rvRenderFilters();
    rvRenderList();
    rvRenderBulk();
  };
  for (const id of ["rvChipsCat", "rvChipsTier", "rvChipsStr", "rvChipsSound"]) {
    rvEl(id).addEventListener("click", chipHandler);
    rvEl(id).addEventListener("keydown", function(ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); chipHandler(ev); } });
  }
  rvEl("rvUnrevChip").addEventListener("keydown", function(ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); rvToggleUnreviewed(); } });
})();

/* ================= frame popup =================
   Tapping a thumbnail shows just that frame, larger, with the detector's boxes drawn on it. It sits
   over the page without moving or locking it; tap anywhere, or press Esc, to close. Decisions stay
   on the row itself. */

const rvPop = { el: null, id: null };

function rvPopEnsure() {
  if (rvPop.el) return rvPop.el;
  const el = document.createElement("div");
  el.className = "rv-pop";
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", "Detected frame");
  el.innerHTML = '<figure class="rv-pop-box"><img id="rvPopImg" alt="Detected frame"><div class="rv-pop-load" id="rvPopLoad">Loading frame...</div>' +
    '<figcaption class="rv-pop-cap" id="rvPopCap"></figcaption><button class="rv-pop-x" aria-label="Close" title="Close (Esc)">&times;</button></figure>';
  document.body.appendChild(el);
  el.addEventListener("click", function(ev) { ev.stopPropagation(); rvPopClose(); });
  const img = el.querySelector("#rvPopImg");
  img.addEventListener("load", function() { rvEl("rvPopLoad").style.display = "none"; });
  img.addEventListener("error", function() { if (img.getAttribute("src")) rvEl("rvPopLoad").textContent = "Could not load this frame."; });
  rvPop.el = el;
  return el;
}

function rvPopOpen(id) {
  const s = rv.byId.get(id);
  const src = s ? rvThumbSrc(s, 1280) : "";
  if (!src) return;
  rvPopEnsure();
  rvPop.id = id;
  const why = rvWhy(s);
  rvEl("rvPopCap").innerHTML = "<b>" + esc(rvLabel(s)) + "</b> &middot; " + fmtTime(s.start) +
    (rvLessCertain(s) ? " &middot; less certain" : "") + (why ? '<span class="rv-pop-why">Why it was flagged: ' + esc(why) + "</span>" : "");
  const load = rvEl("rvPopLoad");
  load.textContent = "Loading frame...";
  load.style.display = "";
  rvEl("rvPopImg").src = src;
  rvPop.el.classList.add("open");
}

function rvPopIsOpen() { return !!(rvPop.el && rvPop.el.classList.contains("open")); }

function rvPopClose() {
  if (!rvPop.el) return;
  rvPop.el.classList.remove("open");
  rvPop.id = null;
  rvEl("rvPopImg").removeAttribute("src");
}

// Warm the clips for the segments the reviewer is most likely to open next: the following two in
// the review queue when it is running, otherwise the following two in time order.
function rvPrefetchAfter(s) {
  let next = [];
  if (rv.q && rv.q.active && !rv.q.done) {
    next = rv.q.order.slice(rv.q.pos + 1, rv.q.pos + 3).map(function(id) { return rv.byId.get(id); });
  } else {
    const segs = rvSegs(), i = segs.indexOf(s);
    if (i !== -1) next = segs.slice(i + 1, i + 3);
  }
  // queued behind the load that seek() starts ~220 ms from now, so it never delays it
  setTimeout(function() {
    RvPlayer.prefetch(next.filter(Boolean).map(function(n) { return Math.max(0, n.start - rv.lead); }));
  }, 400);
}


/* ================= check mutes (verification pass) ================= */

rv.check = { busy: false, res: null, done: {}, token: 0 };

function rvOpenCheck() {
  if (!currentReview || !currentVideoId) return;
  rvEl("rvCheck").classList.add("open");
  if (!rv.check.res && !rv.check.busy) rvCheckLoadLast();
  rvEl("rvCheck").scrollIntoView({ block: "nearest" });
}

function rvCloseCheck() { rvEl("rvCheck").classList.remove("open"); }

async function rvCheckLoadLast() {
  const vid = currentVideoId;
  try {
    const d = await api("/api/review/" + encodeURIComponent(vid) + "/verify");
    if (vid !== currentVideoId || rv.check.busy) return;
    if (d.result) { rv.check.res = d.result; rv.check.done = {}; rv.check.stale = true; }
    rvRenderCheck();
  } catch (e) { /* no earlier result */ }
}

async function rvRunCheck() {
  if (!currentReview || !currentVideoId || rv.check.busy) return;
  if (dirty) { await saveReview(); if (dirty) return; }
  const vid = currentVideoId, tok = ++rv.check.token;
  rv.check.busy = true; rv.check.stale = false;
  rvEl("rvCheckRun").disabled = true;
  try {
    let job = await api("/api/jobs/verify", { method: "POST", body: JSON.stringify({ video_id: vid, fix: false }) });
    while (job.status === "queued" || job.status === "running") {
      if (tok !== rv.check.token || vid !== currentVideoId) return;
      rvEl("rvCheckState").textContent = job.status === "queued" ? "Waiting for other jobs..." : "Checking, " + jobPercent(job) + "% (shown above)";
      await new Promise(function(r) { setTimeout(r, 1500); });
      job = await api("/api/jobs/" + encodeURIComponent(job.id));
    }
    if (job.status === "cancelled") {
      rv.check.busy = false;
      rvEl("rvCheckRun").disabled = false;
      rvRenderCheck();
      rvEl("rvCheckState").textContent = "Check cancelled";
      return;
    }
    if (job.status !== "done") throw new Error(job.error || "check failed");
    const d = await api("/api/review/" + encodeURIComponent(vid) + "/verify");
    rv.check.res = d.result; rv.check.done = {};
    rvLoadSound();   // the check also listened to the other speakers
  } catch (e) {
    rvEl("rvCheckState").textContent = "Check failed: " + (e.message || e);
    rv.check.busy = false;
    rvEl("rvCheckRun").disabled = false;
      return;
  }
  rv.check.busy = false;
  rvEl("rvCheckRun").disabled = false;
  rvRenderCheck();
}

function rvRenderCheck() {
  const r = rv.check.res, list = rvEl("rvCheckList");
  if (!r) { rvEl("rvCheckState").textContent = "Not run yet"; list.innerHTML = ""; return; }
  const items = r.items || [];
  rvEl("rvCheckState").textContent = (items.length ? items.length + (items.length === 1 ? " word from the word list can" : " words from the word list can") + " still be understood" : "No word from the word list can be understood") +
    " (" + (r.mute_mode === "centre" ? "dialogue-channel muting" : "all channels muted") + ", " + Math.round(r.elapsed_s || 0) + " s)" +
    (rv.check.stale ? " \u00b7 from an earlier check; run it again after changes" : "");
  list.innerHTML = items.map(function(it, i) {
    const seg = it.segment_id ? rv.byId.get(it.segment_id) : null;
    const done = rv.check.done[i];
    const where = it.kind === "leak" ? (seg ? "in the mute at " + fmtTime(seg.start) : "in a mute") + (it.side && it.side !== "inside" ? " (the word " + (it.side === "start" ? "starts before" : "runs past") + " it)" : "") : "not muted anywhere";
    const acts = done ? '<span class="pill ok">' + esc(done) + "</span>" :
      (it.kind === "leak" && seg ? '<button class="sm" data-ck="widen:' + i + '">Widen</button>' : '<button class="sm" data-ck="add:' + i + '">Add mute</button>');
    return '<div class="rv-check-row"><button class="sm rv-check-t" data-ck="go:' + i + '">' + fmtTime(it.start) + "</button>" +
      '<span class="rv-check-w">' + esc(it.word || "") + '</span><span class="subtext rv-check-n">' + esc(where) + "</span>" + acts + "</div>";
  }).join("");
}

function rvCheckAct(kind, i) {
  const r = rv.check.res, it = r && r.items[i];
  if (!it) return;
  if (kind === "go") {
    const seg = it.segment_id ? rv.byId.get(it.segment_id) : null;
    if (seg) {
      // the segment must be visible in the list: a filter that hides it (Nudity, a tier, "Unreviewed only") is cleared
      if (!rvPass(seg)) { rv.fCat = rvKindOf(seg); rv.fTier = ""; rv.fStr = ""; rv.fSound = ""; rv.unrev = false; rvRenderFilters(); }
      rv.sel = seg.id; rvSetWindow(seg); rvRenderAll();
    }
    RvPlayer.seek(Math.max(0, it.start - rv.lead), true);
    return;
  }
  rvSnapshot();
  const a = rvRound(Math.max(0, it.start - 0.08)), b = rvRound(it.end + 0.12);
  let seg = it.segment_id ? rv.byId.get(it.segment_id) : null;
  if (kind === "widen" && seg) {
    seg.start = rvRound(Math.min(seg.start, a)); seg.end = rvRound(Math.max(seg.end, b));
    seg.widened = (seg.widened || 0) + 1; seg.reviewed = false;
    rv.check.done[i] = "Widened";
  } else {
    seg = { id: rvNewId(), start: a, end: b, action: "mute", suggested_action: "mute", category: "profanity",
      confidence: 0.6, reason: 'listed word "' + (it.word || "") + '" still audible in the mute check', label: it.word, tier: it.tier,
      source: "check", reviewed: false };
    currentReview.segments.push(seg);
    rv.check.done[i] = "Added";
  }
  currentReview.segments.sort(function(x, y) { return x.start - y.start || x.end - y.end; });
  rvIndex();
  rv.sel = seg.id;
  rvSetWindow(seg);
  rvMarkDirty();
  rvRenderAll();
  rvRenderCheck();
  rvPlaySeg(seg.id);
}

document.addEventListener("click", function(ev) {
  const b = ev.target.closest && ev.target.closest("[data-ck]");
  if (!b) return;
  const p = b.getAttribute("data-ck").split(":");
  rvCheckAct(p[0], parseInt(p[1], 10));
});


/* ================= subtitles over the player ================= */
// The clean edition's subtitles (cleaned by the server with the film's subtitle style and the current keep /
// mute choices, on original film time) drawn over the video, driven by the player's film-time clock. The player
// plays short clips, so a native text track would not line up. "Original" shows the untouched text.
const rvSubs = { mode: rvLoad("rv_subs", "clean"), cues: [], ok: false, info: "", timer: null, token: 0, lastText: null, lastIdx: 0 };

function rvSubsReset() {
  clearTimeout(rvSubs.timer); rvSubs.token++;
  rvSubs.cues = []; rvSubs.ok = false; rvSubs.info = ""; rvSubs.lastText = null; rvSubs.lastIdx = 0;
  const el = rvEl("rvSubs"); if (el) { el.textContent = ""; el.style.display = "none"; }
}
function rvSubsInit() {
  const sel = rvEl("tpSubs");
  if (sel) sel.value = rvSubs.mode;
  rvSubsLoad();
}
function rvSubsMode(v) {
  rvSubs.mode = v === "orig" || v === "off" ? v : "clean";
  rvStore("rv_subs", rvSubs.mode);
  rvSubs.lastText = null;
  rvSubsDraw(RvPlayer.currentMovieTime);
}
// segments changed in the editor: rebuild the cleaned text (debounced; the server does the cleaning)
function rvSubsSchedule() {
  if (!rvSubs.ok || rvSubs.mode === "off") return;
  clearTimeout(rvSubs.timer);
  rvSubs.timer = setTimeout(rvSubsLoad, 700);
}
async function rvSubsLoad() {
  if (!currentVideoId || !currentReview) return;
  const tok = ++rvSubs.token, vid = currentVideoId;
  try {
    const d = await api("/api/media/" + encodeURIComponent(vid) + "/subtitles/clean", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ segments: rvSegs() }),
    });
    if (tok !== rvSubs.token || vid !== currentVideoId) return;
    rvSubs.ok = !!d.available;
    rvSubs.cues = (d.cues || []).slice().sort(function(a, b) { return a.start - b.start; });
    rvSubs.info = d.available ? "" : (d.reason || "no subtitles");
  } catch (e) {
    if (tok !== rvSubs.token) return;
    rvSubs.ok = false; rvSubs.cues = []; rvSubs.info = e.message || "could not load subtitles";
  }
  rvSubs.lastText = null;
  rvSubsDraw(RvPlayer.currentMovieTime);
}
function rvSubsDraw(t) {
  const el = rvEl("rvSubs");
  if (!el) return;
  let text = "";
  if (rvSubs.ok && rvSubs.mode !== "off") {
    const cs = rvSubs.cues, orig = rvSubs.mode === "orig";
    // cues are sorted by start; look back a little for long ones that began earlier
    let lo = 0, hi = cs.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cs[m].start <= t) lo = m + 1; else hi = m; }
    const parts = [];
    for (let i = lo - 1; i >= 0 && i > lo - 6; i--) {
      if (cs[i].end > t) parts.unshift(orig ? cs[i].orig : cs[i].text);
    }
    text = parts.filter(Boolean).join("\n");
  }
  if (text === rvSubs.lastText) return;
  rvSubs.lastText = text;
  el.textContent = text;
  el.style.display = text ? "" : "none";
}
