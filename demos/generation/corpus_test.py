"""Offline extraction and snapshot checks. Run python -m unittest corpus_test."""

from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.robotparser import RobotFileParser

import corpus


NODE = {"id": "Q42", "article": "Language_C%2B", "wikiRev": 99}
WHEN = "2026-01-01T12:00:00+00:00"
LEAD = '<p><b>Language C+</b> is a test language for <a>Microsoft .NET</a>.<sup class="reference">[15]</sup></p>'
SECOND = "<p>The compiler targets both 32-bit and 64-bit platforms.</p>"


def page(prose=LEAD, **overrides):
    fields = dict(
        wgWikibaseItemId="Q42",
        wgIsArticle=True,
        wgIsRedirect=False,
        wgRevisionId=100,
        wgCurRevisionId=100,
        wgArticleId=8,
        wgTitle="Language C+",
        wgPageName="Language_C+",
        wgNamespaceNumber=0,
        wgPageContentLanguage="en",
    )
    fields.update(overrides)
    return f"""<script>const RLCONF={json.dumps(fields)}</script>
    <link rel="canonical" href="https://en.wikipedia.org/wiki/Language_C%2B">
    <link rel="license" href="{corpus.LICENSE}deed.en">
    <div id="mw-content-text"><div class="mw-parser-output"><section>{prose}</section></div></div>"""


class Extract(unittest.TestCase):
    def test_body_and_attribution(self):
        text = f"""
        <div class="hatnote">{SECOND}</div><table><tr><td>{SECOND}</td></tr></table>
        <p class="mw-empty-elt"></p>{LEAD}
        <h2 id="Description">Description</h2>{SECOND}{SECOND}
        <h2 id="References">References</h2><p>This is a reference and must be omitted.</p>
        """
        row = corpus.extract(NODE, page(text), WHEN)
        self.assertEqual(
            row["paragraphs"],
            [
                "Language C+ is a test language for Microsoft .NET.",
                "The compiler targets both 32-bit and 64-bit platforms.",
            ],
        )
        self.assertEqual(row["revision"], 100)
        self.assertEqual(row["graph_revision"], 99)
        self.assertFalse(row["revision_match"])
        self.assertFalse(row["title_match"])
        self.assertTrue(row["url"].endswith("?oldid=100"))
        self.assertIn("title=Language_C%2B", row["history"])

    def test_no_first_paragraph_fallback(self):
        for lead in [
            "",
            "<p>Broken",
            "<p>This article stops abruptly in the middle of a sentence</p>",
            "<p>A heading:</p>",
            "<p>Read the following examples of the language here:</p>",
        ]:
            with self.subTest(lead=lead), self.assertRaises(ValueError):
                corpus.extract(
                    NODE, page(lead + '<h2 id="Body">Body</h2>' + SECOND), WHEN
                )

    def test_source_identity_checks(self):
        for key, value in [
            ("wgWikibaseItemId", "Q23"),
            ("wgPageName", "Other"),
            ("wgIsRedirect", True),
            ("wgIsArticle", False),
            ("wgArticleId", 0),
            ("wgRevisionId", -1),
            ("wgCurRevisionId", 101),
            ("wgNamespaceNumber", 1),
            ("wgPageContentLanguage", "de"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                corpus.extract(NODE, page(**{key: value}), WHEN)
        with self.assertRaisesRegex(ValueError, "license"):
            corpus.extract(
                NODE, page().replace(corpus.LICENSE, "https://invalid.example/"), WHEN
            )

    def test_text_integrity(self):
        self.assertEqual(
            corpus.clean("A#\u00a0is  a .NET language."), "A# is a .NET language."
        )
        for s in [
            "{{template}}",
            "[[syntax]]",
            "<tag>",
            "[12]",
            "[citation needed]",
            "(unclosed",
        ]:
            self.assertFalse(
                corpus.complete("This example has some invalid markup " + s + ".")
            )

    def test_cache_resume_and_exclusion(self):
        robots = RobotFileParser()
        robots.parse(["User-agent: *", "Disallow: /wiki/Blocked"])
        with (
            TemporaryDirectory() as tmp,
            patch.object(corpus, "download", return_value=page().encode()) as read,
        ):
            cache = Path(tmp)
            with self.assertRaisesRegex(ValueError, "robots"):
                corpus.cache_page(cache, robots, dict(NODE, article="Blocked"))
            read.assert_not_called()
            corpus.cache_page(cache, robots, NODE)
            corpus.cache_page(cache, robots, NODE)
            read.assert_called_once_with(corpus.address(NODE["article"]))
            self.assertEqual(
                gzip.decompress((cache / "Q42.html.gz").read_bytes()).decode(), page()
            )

    def test_retry_after_applies_to_all_workers(self):
        with (
            patch.object(corpus, "build_opener") as opener,
            patch.object(corpus, "wait_turn"),
            patch.object(corpus, "backoff") as wait,
            patch.object(corpus.time, "sleep"),
        ):
            response = opener.return_value.open.return_value.__enter__.return_value
            response.read.return_value = gzip.compress(b"ok")
            response.headers = {"Content-Encoding": "gzip"}
            opener.return_value.open.side_effect = [
                HTTPError("url", 429, "wait", {"Retry-After": "115"}, None),
                opener.return_value.open.return_value,
            ]
            self.assertEqual(corpus.download(corpus.BASE), b"ok")
            wait.assert_called_once_with(115)


class Snapshot(unittest.TestCase):
    def test_public_manifest(self):
        manifest = json.loads((corpus.HERE / "corpus-manifest.json").read_bytes())
        self.assertEqual(
            manifest["corpus_sha256"],
            hashlib.sha256(corpus.OUTPUT.read_bytes()).hexdigest(),
        )
        index = manifest["articles"]
        self.assertEqual(set(index), {n["id"] for n in corpus.articles()})
        rows = {
            r["id"]: r
            for r in map(
                json.loads, corpus.OUTPUT.read_text(encoding="utf-8").splitlines()
            )
        }
        self.assertEqual(manifest["included"], len(rows))
        self.assertEqual(manifest["excluded"], len(index) - len(rows))
        for ident, meta in index.items():
            with self.subTest(item=ident):
                self.assertEqual(
                    set(meta),
                    {
                        "title",
                        "url",
                        "history",
                        "revision",
                        "graph_revision",
                        "revision_match",
                        "paragraph_count",
                        "included",
                    },
                )
                self.assertEqual(meta["included"], ident in rows)
                self.assertEqual(
                    meta["paragraph_count"],
                    len(rows.get(ident, {}).get("paragraphs", [])),
                )
                self.assertEqual(
                    meta["revision_match"], meta["revision"] == meta["graph_revision"]
                )
                self.assertEqual(
                    meta["url"], f"{corpus.BASE}/w/index.php?oldid={meta['revision']}"
                )
                self.assertTrue(
                    meta["history"].startswith(corpus.BASE + "/w/index.php?title=")
                )
                if ident in rows:
                    for key in (
                        "title",
                        "url",
                        "history",
                        "revision",
                        "graph_revision",
                        "revision_match",
                    ):
                        self.assertEqual(meta[key], rows[ident][key])
                    for key in ("changes", "license", "license_url", "attribution"):
                        self.assertEqual(manifest[key], rows[ident][key])

    def test_every_article(self):
        index = {n["id"]: n for n in corpus.articles()}
        rows = [
            json.loads(line)
            for line in corpus.OUTPUT.read_text(encoding="utf-8").splitlines()
        ]
        self.assertGreaterEqual(len(rows), 0.95 * len(index))
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertEqual(len(rows), len({r["page_id"] for r in rows}))
        self.assertEqual(len(rows), len({r["revision"] for r in rows}))
        self.assertGreater(
            sum(len(r["paragraphs"]) > 1 for r in rows), 0.90 * len(rows)
        )
        for row in rows:
            with self.subTest(item=row["id"]):
                n = index[row["id"]]
                self.assertEqual(row["graph_revision"], n["wikiRev"])
                self.assertEqual(row["graph_article"], n["article"])
                self.assertEqual(row["revision_match"], row["revision"] == n["wikiRev"])
                slug = unquote(row["source"].removeprefix(corpus.BASE + "/wiki/"))
                self.assertEqual(row["title_match"], slug == n["article"])
                self.assertEqual(slug.replace("_", " "), row["title"])
                self.assertEqual(
                    row["url"], f"{corpus.BASE}/w/index.php?oldid={row['revision']}"
                )
                self.assertEqual(
                    parse_qs(urlsplit(row["history"]).query),
                    {"title": [slug], "action": ["history"]},
                )
                self.assertEqual(row["license"], "CC BY-SA 4.0")
                self.assertEqual(row["license_url"], corpus.LICENSE)
                self.assertTrue(row["changes"])
                self.assertIn("Wikipedia contributors", row["attribution"])
                self.assertRegex(row["html_sha256"], r"^[0-9a-f]{64}$")
                self.assertIsNotNone(datetime.fromisoformat(row["fetched_utc"]).tzinfo)
                paragraphs = row["paragraphs"]
                self.assertTrue(1 <= len(paragraphs) <= corpus.LIMIT)
                self.assertEqual(len(set(paragraphs)), len(paragraphs))
                for p in paragraphs:
                    self.assertTrue(corpus.complete(p))
                    self.assertEqual(p, " ".join(p.split()))


if __name__ == "__main__":
    unittest.main()
