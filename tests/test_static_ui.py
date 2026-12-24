"""Checks that the single-page web UI is complete and its inline script parses."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "src" / "cleanfilter" / "static"
INDEX = STATIC / "index.html"
REVIEW_JS = STATIC / "review.js"
REVIEW_CSS = STATIC / "review.css"


class _Collector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == "script":
            self._in_script = True
            self.scripts.append("")

    def handle_endtag(self, tag):
        if tag == "script":
            self._in_script = False

    def handle_data(self, data):
        if self._in_script and self.scripts:
            self.scripts[-1] += data


class TestStaticUI(unittest.TestCase):
    def setUp(self) -> None:
        self.html = INDEX.read_text(encoding="utf-8")
        self.parser = _Collector()
        self.parser.feed(self.html)
        self.parser.close()

    def test_index_complete(self) -> None:
        self.assertTrue(self.html.rstrip().endswith("</html>"), "index.html is truncated (does not end with </html>)")
        for tag in ("html", "head", "body", "script"):
            self.assertIn(tag, self.parser.tags)
        self.assertEqual(len(re.findall(r"<script\b", self.html)), self.html.count("</script>"))

    def test_review_assets(self) -> None:
        self.assertIn('src="/static/review.js"', self.html)
        self.assertIn('href="/static/review.css"', self.html)
        self.assertTrue(REVIEW_JS.is_file(), "review.js is missing")
        self.assertTrue(REVIEW_CSS.is_file(), "review.css is missing")
        self.assertLess(self.html.index("<script>"), self.html.index("/static/review.js"), "review.js must load after the inline script")

    def test_review_js_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        r = subprocess.run([node, "--check", str(REVIEW_JS)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_inline_script_syntax(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        scripts = [s for s in self.parser.scripts if s.strip()]
        self.assertTrue(scripts, "no inline script found")
        with tempfile.TemporaryDirectory() as d:
            for i, src in enumerate(scripts):
                f = Path(d) / f"inline_{i}.js"
                f.write_text(src, encoding="utf-8")
                r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_required_handlers_defined(self) -> None:
        js = "\n".join(self.parser.scripts) + "\n" + REVIEW_JS.read_text(encoding="utf-8")
        called = set(re.findall(r'on(?:click|change|input)="([A-Za-z_]\w*)\(', self.html))
        for name in sorted(called):
            self.assertRegex(js, r"function\s+" + name + r"\s*\(", f"handler {name} is not defined")

    def test_mobile_layout(self) -> None:
        self.assertIn('name="viewport"', self.html)
        m = re.search(r"@media \(max-width: 760px\) \{(.*?)\n  \}\n</style>", self.html, re.S)
        self.assertTrue(m, "phone media query block is missing")
        css = m.group(1)
        # the wide layouts must each collapse on phones
        for needle in ("#view-library thead { display: none; }", ".jobs-grid { grid-template-columns: 1fr;",
                       ".modal-grid { grid-template-columns: 1fr; }"):
            self.assertIn(needle, css)
        # review screen: its own stylesheet stacks the layout and pins the player on phones
        rcss = REVIEW_CSS.read_text(encoding="utf-8")
        self.assertRegex(rcss, r"@media \(max-width: 980px\) \{[^@]*\.rv-grid \{ display: block; \}")
        m2 = re.search(r"@media \(max-width: 760px\) \{(.*)\n\}", rcss, re.S)
        self.assertTrue(m2, "review.css phone media query block is missing")
        pcss = m2.group(1)
        for needle in (".rv-pin { top: 0;", ".rv-cards { grid-template-columns: 1fr; }", "env(safe-area-inset-bottom)",
                       ".rv-head-actions { width: 100%;"):
            self.assertIn(needle, pcss)
        self.assertIn("touch-action: none", rcss, "timelines need touch-action: none for pointer-event dragging")
        self.assertNotIn('style="display:grid;grid-template-columns', self.html, "inline grid can't be overridden on phones")
        self.assertRegex(self.html, r"<video[^>]*\bplaysinline\b", "iOS needs playsinline to keep the player in the page")


    def test_review_no_detector_jargon_or_takeover(self) -> None:
        js = REVIEW_JS.read_text(encoding="utf-8")
        css = REVIEW_CSS.read_text(encoding="utf-8")
        # "confirmed / unconfirmed" is detector jargon; the stored field may be read, never shown
        shown = re.findall(r'"[^"\n]*"', js) + re.findall(r"'[^'\n]*'", js) + re.findall(r">[^<>\n]+<", self.html)
        self.assertFalse([s for s in shown if re.search(r"\bunconfirmed\b", s, re.I)], "UI text must not say 'unconfirmed'")
        self.assertNotIn("rvUnconfChip", self.html)
        # thumbnails open a popup over the page, not a full-screen mode that locks the page
        self.assertNotRegex(css, r"\.rv-lb(?![a-z])", "the full-screen detection viewer is gone")
        self.assertNotIn('document.body.style.overflow = "hidden"', js)
        self.assertIn(".rv-pop {", css)

    def test_review_filter_counts_match_rows(self) -> None:
        """Every chip's count equals the rows its filter shows, and tiers exist only for Language."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        js = REVIEW_JS.read_text(encoding="utf-8")

        def cut(a: str, b: str) -> str:
            return js[js.index(a):js.index(b)]

        helpers = "\n".join([
            'const RV_CRUDE = "crude sentence";',
            cut("function rvCap(", "function rvSnapT("),
            cut("/* ---- kinds, tiers and strength", "function rvSnapshotNow("),
            cut("function rvCounts(", "function rvRenderFilters("),
        ])
        harness = helpers + r"""
const segs = [
  {id: "a", category: "profanity", tier: "strong", action: "mute"},
  {id: "b", category: "profanity", tier: "blasphemy, strong", action: "mute", reviewed: true},
  {id: "c", category: "profanity", tier: "moderate", action: "keep"},
  {id: "d", category: "nudity", action: "blur", confirmed: true},
  {id: "e", category: "nudity", action: "keep", confirmed: false, confirm: {frames: 18, hit_frames: 2}},
  {id: "e2", category: "nudity", action: "blur", confirmed: false},
  {id: "f", category: "sex scene", action: "blur", confirmed: false},
  {id: "g", category: "sex scene", action: "keep", confirmed: false},
  {id: "h", category: "crude sentence", action: "keep", confirmed: false},
];
const rv = {fCat: "", fTier: "", fStr: "", unrev: false, view: "word"};
function rvSegs() { return segs; }
const rows = () => segs.filter(rvPass).length;
const bad = [];
for (const unrev of [false, true]) {
  rv.unrev = unrev; rv.fCat = ""; rv.fTier = ""; rv.fStr = "";
  const kinds = rvCounts("cat", {unrev: unrev});
  let all = 0; for (const k in kinds) all += kinds[k];
  if (all !== rows()) bad.push(["all", all, rows()]);
  if (rvTierChoices()) bad.push("tier chips with no kind picked");
  for (const k of Object.keys(kinds)) {
    rv.fCat = k; rv.fTier = ""; rv.fStr = "";
    if (kinds[k] !== rows()) bad.push([k, kinds[k], rows()]);
    const tiers = rvTierChoices(), str = rvStrChoices();
    if (k !== "profanity" && tiers) bad.push("tiers shown for " + k);
    if (k !== "profanity" && rvViewNow() !== "time") bad.push("by-word view for " + k);
    for (const t in (tiers || {})) { rv.fTier = t; if (tiers[t] !== rows()) bad.push([k, t, tiers[t], rows()]); }
    rv.fTier = "";
    for (const s in (str || {})) { rv.fStr = s; if (str[s] !== rows()) bad.push([k, s, str[s], rows()]); }
    rv.fStr = "";
    if (str && (!str.likely || !str.less)) bad.push("strength chips that cannot split " + k);
  }
}
rv.unrev = false; rv.fCat = "profanity";
if (rvTierChoices().strong !== 2) bad.push("a word in two tiers counts under both");
rv.fCat = "sex scene";
if (rows() !== 2) bad.push("sex scenes must show both rows, less certain ones included");
if (rvStrChoices()) bad.push("sex scenes are all less certain: no strength split");
if (rvWhy(segs[4]) !== "seen in 2 of 18 nearby frames") bad.push("why: " + rvWhy(segs[4]));
console.log(JSON.stringify(bad));
"""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "filters.js"
            f.write_text(harness, encoding="utf-8")
            r = subprocess.run([node, str(f)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "[]")

    def test_job_card_texts(self) -> None:
        """The card says what is known and nothing more; only jobs that can be stopped have a Cancel button."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        js = next(s for s in self.parser.scripts if "function jobBody(" in s)
        code = "\n".join([js[js.index("function esc("):js.index("function setHash(")],
                          js[js.index("const JOB_KINDS"):js.index("async function cancelJob(")],
                          "function verifyLine() { return ''; } function llmLine() { return ''; }", r"""
const j = {id: "a", kind: "render", video_name: "<b>", status: "running", progress: 41.9, stage: "S", steps: [
  {id: "x", label: "X", state: "done", result: "228 mutes", seconds: 240}, {id: "y", label: "Y", state: "skipped", seconds: null}]};
const at = (o) => Object.assign({}, j, o), card = (o) => jobBody(at(o), {film: true, steps: true}) + jobCancelBtn(at(o));
const bad = [];
const want = (what, ok) => { if (!ok) bad.push(what); };
want("no time without a basis", jobLeft(j) === "");
want("whole job", jobLeft(at({left_s: 4800, step_left_s: 60})) === "about 1 h 20 min left");
want("this step only", jobLeft(at({left_s: null, step_left_s: 720})) === "about 12 min left in this step");
want("nearly there", jobLeft(at({left_s: 0})) === "less than a minute left");
want("no time while stopping", jobLeft(at({left_s: 600, cancelling: true})) === "");
want("text", ["41%", "&lt;b&gt;", "228 mutes", "4 min", "not needed", ">Cancel<"].every((t) => card({}).includes(t)));
want("stopping", /disabled>Stopping/.test(card({cancelling: true})));
for (const s of ["done", "error", "cancelled"]) want(s, !card({status: s}).includes("data-cancel"));
want("cancelled is no error", !jobStatusClass("cancelled") && card({status: "cancelled"}).includes(">Cancelled<"));
console.log(JSON.stringify(bad));
"""])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "card.js"
            f.write_text(code, encoding="utf-8")
            r = subprocess.run([node, str(f)], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "[]"), r.stderr)


if __name__ == "__main__":
    unittest.main()
