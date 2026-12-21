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


if __name__ == "__main__":
    unittest.main()
