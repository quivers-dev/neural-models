"""Assemble English Wikipedia prose for the neural-models generation demo.

Run from this directory with Python 3.11+ and graph.json.

    cache=$(mktemp -d /private/tmp/generation-corpus.XXXXXXXX)
    python corpus.py --cache "$cache" --fetch
    python corpus.py --cache "$cache"
    python -m unittest corpus_test

Fetch stores raw pages only under the external cache. Reuse it to resume or
reproduce the extraction offline. Keep this cache for exact replay. A new
fetch may return later revisions. Rebuilding reports changes against graph.json.
Use --fetch --limit 12 for a small initial batch in the cache directory. Partial
downloads also stay there, so a network failure preserves the full corpus.
No contents are uploaded. The data carry their own attribution and license,
independent of any accompanying software license.

Each row keeps up to eight complete prose paragraphs in document order,
starting with the lead. The source hash covers the decompressed HTML.
Preserve cache modification times when moving it, since they record receipt.
The revision and history links support attribution. The crawler itself
requests current articles by title. Filter on revision_match to require
the version in graph.json. When splitting by article for training, check
for text shared by two articles, e.g. ECMAScript and JavaScript.

Both commands regenerate corpus.jsonl and corpus-manifest.json. The manifest
contains no article prose. Its articles map uses graph IDs as keys. Use url
for the revision and history for contributors. Inclusion refers to the
corpus, independent of a model's train/test split. Verify corpus_sha256
before copying the manifest into a demo that uses this corpus.

Crawler policy https://wikitech.wikimedia.org/wiki/Robot_policy
Attribution https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import gzip
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys
import threading
import time
import unicodedata
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

HERE = Path(__file__).resolve().parent
GRAPH = HERE / "graph.json"
OUTPUT = HERE / "corpus.jsonl"
BASE = "https://en.wikipedia.org"
AGENT = "QuiversCorpusBot/0.1 (https://github.com/quivers-dev/quivers/issues; language model research)"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
LOCK = threading.Lock()
NEXT_START = 0.0


def articles():
    graph = json.loads(GRAPH.read_bytes())
    rows = [n for n in graph["nodes"] if n["indexed"] and n.get("article")]
    if len({n["id"] for n in rows}) != len(rows):
        raise ValueError("Duplicate graph identities")
    for n in rows:
        if not re.fullmatch("Q[1-9][0-9]*", n["id"]) or not n["wikiRev"]:
            raise ValueError(n)
    return rows


def address(slug):
    return f"{BASE}/wiki/{quote(slug, safe='(),/')}"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def backoff(delay):
    global NEXT_START
    with LOCK:
        NEXT_START = max(NEXT_START, time.monotonic() + delay)


def wait_turn():
    global NEXT_START
    while True:
        with LOCK:
            now = time.monotonic()
            if now >= NEXT_START:
                NEXT_START = now + 0.34
                return
            delay = NEXT_START - now
        time.sleep(delay)


def download(url):
    opener = build_opener(NoRedirect())
    request = Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(4):
        wait_turn()
        try:
            with opener.open(request, timeout=25) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            delay = float(2**attempt * (30 if exc.code == 429 else 4))
            hint = exc.headers.get("Retry-After")
            if hint:
                if hint.isdigit():
                    delay = max(delay, float(hint))
                else:
                    delay = max(
                        delay, parsedate_to_datetime(hint).timestamp() - time.time()
                    )
            if exc.code in (429, 503):
                backoff(delay)
            if attempt == 3:
                raise
            time.sleep(delay)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def cache_page(cache, robots, node):
    page = cache / (node["id"] + ".html.gz")
    if page.exists():
        return
    url = address(node["article"])
    if not robots.can_fetch(AGENT, url):
        raise ValueError("robots.txt exclusion")
    data = download(url)
    if b'"wgRevisionId"' not in data:
        raise ValueError("expected MediaWiki article configuration")
    temp = page.with_suffix(".part")
    temp.write_bytes(gzip.compress(data, compresslevel=3, mtime=0))
    temp.replace(page)


def fetch(cache, nodes):
    robots = RobotFileParser()
    robots.parse(download(BASE + "/robots.txt").decode().splitlines())
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [(n, pool.submit(cache_page, cache, robots, n)) for n in nodes]
        for i, (node, job) in enumerate(jobs, 1):
            try:
                job.result()
            except (OSError, ValueError) as error:
                print(node["id"], node["article"], error, file=sys.stderr, flush=True)
            if i % 50 == 0 or i in (1, 10, len(jobs)):
                print(f"Processed {i}/{len(jobs)}", flush=True)


VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
SKIP = {
    "style",
    "script",
    "noscript",
    "table",
    "ol",
    "ul",
    "dl",
    "figure",
    "aside",
    "blockquote",
    "pre",
    "audio",
    "video",
    "nav",
    "header",
    "footer",
    "form",
    "button",
    "rt",
}
NOISE = {
    "reference",
    "mw-ref",
    "mw-editsection",
    "mw-cite-backlink",
    "noprint",
    "mw-references-wrap",
    "hatnote",
    "infobox",
    "thumb",
    "sidebar",
    "navbox",
    "metadata",
    "mw-empty-elt",
    "shortdescription",
    "mw-file-element",
    "mw-reflink-text",
    "mw-indicators",
    "error",
    "haudio",
    "mw-tmh-player",
    "mw-file-description",
    "mw-ext-cite",
    "mw-kartographer-maplink",
}
END = {
    "references",
    "notes",
    "external links",
    "further reading",
    "sources",
    "bibliography",
    "see also",
    "citations",
    "footnotes",
}
LIMIT = 8


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u00ad\u200b\u200e\u200f\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.;:!?])(?=\s|$)", r"\1", text)
    text = re.sub(r"[,;]? +\)", ")", text)
    text = re.sub(r"\([,;]? +", "(", text)
    text = re.sub(r"[,;]\)", ")", text)
    return re.sub("  +", " ", text).strip()


def complete(text):
    return (
        len(text) >= 35
        and len(text.split()) >= 6
        and bool(re.search(r"""[.!?][)”’"']*$""", text))
        and not re.search(
            r"\[\d+\]|citation needed|\.mw-|\[edit\]|<\w+[^>]*>|\{\{|}}|\[\[|\]\]|\ufffd|\bdisambiguation\b|may refer to:|\\displaystyle",
            text,
            re.I,
        )
        and text.count("(") == text.count(")")
    )


class Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.paragraph = None
        self.paragraphs = []
        self.rejected = []
        self.root = False
        self.ended = False

    def handle_starttag(self, tag, attrs):
        if self.ended:
            return
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())
        if tag == "div" and "mw-parser-output" in classes and not self.root:
            self.root = True
        if not self.root:
            return
        if tag in VOID:
            if self.paragraph is not None and tag == "br":
                self.paragraph.append(" ")
            return
        hidden = (
            bool(self.stack and self.stack[-1][1])
            or tag in SKIP
            or bool(classes & NOISE)
            or "display:none" in (attrs.get("style") or "").replace(" ", "")
            or attrs.get("aria-hidden") == "true"
        )
        if (
            not hidden
            and tag in ("h2", "h3", "h4")
            and (
                not self.paragraphs
                or (attrs.get("id") or "").replace("_", " ").lower() in END
            )
        ):
            self.ended = True
            return
        if (
            not hidden
            and tag == "p"
            and self.paragraph is None
            and self.stack
            and self.stack[-1][0] in {"section", "div"}
        ):
            self.paragraph = []
        self.stack.append((tag, hidden))

    def handle_data(self, data):
        if self.paragraph is not None and self.stack and not self.stack[-1][1]:
            self.paragraph.append(data)

    def handle_endtag(self, tag):
        if self.ended or not self.stack or tag in VOID:
            return
        if self.stack[-1][0] != tag:
            return
        self.stack.pop()
        if tag == "p" and self.paragraph is not None:
            text = clean("".join(self.paragraph))
            self.paragraph = None
            if complete(text) and text not in self.paragraphs:
                self.paragraphs.append(text)
                if len(self.paragraphs) >= LIMIT:
                    self.ended = True
            elif text:
                self.rejected.append((len(self.paragraphs), text))
        if not self.stack:
            self.ended = True


def extract(node, html, fetched, *, allow_empty=False):
    """Read only MediaWiki's article configuration and verified rendered body."""
    head, separator, body = html.partition('id="mw-content-text"')
    if not separator:
        raise ValueError("missing article body")

    def field(key):
        match = re.search(r'"wg' + key + r'"\s*:\s*', head)
        if not match:
            raise ValueError("missing wg" + key)
        return json.JSONDecoder().raw_decode(head[match.end() :])[0]

    def link(rel):
        match = re.search(r'<link rel="' + rel + r'" href="([^"]+)"', head)
        if not match:
            raise ValueError("missing " + rel)
        return match[1]

    slug = field("PageName")
    canonical = link("canonical")
    if (
        field("WikibaseItemId") != node["id"]
        or not field("IsArticle")
        or field("IsRedirect")
    ):
        raise ValueError(f"article identity mismatch at {canonical}")
    if (
        unquote(canonical) != unquote(address(slug))
        or not slug
        or field("NamespaceNumber") != 0
        or field("PageContentLanguage") != "en"
    ):
        raise ValueError(f"unexpected canonical URL {canonical}")
    rev = field("RevisionId")
    if (
        type(rev) is not int
        or rev <= 0
        or field("CurRevisionId") != rev
        or field("ArticleId") <= 0
    ):
        raise ValueError("invalid article or revision")
    if link("license") not in {LICENSE, LICENSE + "deed.en"}:
        raise ValueError("unexpected article license")
    parser = Paragraphs()
    parser.feed(body)
    if not parser.paragraphs or any(pos == 0 for pos, _ in parser.rejected):
        if not allow_empty:
            raise ValueError("no complete lead")
        parser.paragraphs.clear()
    return dict(
        id=node["id"],
        title=field("Title"),
        revision=rev,
        url=f"{BASE}/w/index.php?oldid={rev}",
        paragraphs=parser.paragraphs,
        license="CC BY-SA 4.0",
        license_url=LICENSE,
        attribution="English Wikipedia contributors",
        history=f"{BASE}/w/index.php?" + urlencode(dict(title=slug, action="history")),
        changes="Selected prose paragraphs. Removed markup, citation markers and non-prose content. Normalized whitespace.",
        source=canonical,
        page_id=field("ArticleId"),
        fetched_utc=fetched,
        html_sha256=hashlib.sha256(html.encode()).hexdigest(),
        graph_article=node["article"],
        graph_revision=node["wikiRev"],
        revision_match=node["wikiRev"] == rev,
        title_match=slug == node["article"],
    )


def write_manifest(output, sources, included):
    """Whitelist fields so rejected text and diagnostics never reach the demo."""
    fields = ("title", "url", "history", "revision", "graph_revision", "revision_match")
    index = {}
    for row in sources:
        count = len(row["paragraphs"])
        index[row["id"]] = dict(
            **{k: row[k] for k in fields}, paragraph_count=count, included=count > 0
        )
    report = {
        k: sources[0][k] for k in ("license", "license_url", "attribution", "changes")
    }
    report.update(
        graph_index_revision=json.loads(GRAPH.read_bytes())["listRevision"],
        corpus_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        included=included,
        excluded=len(sources) - included,
        articles=index,
    )
    target = output.with_name(output.stem + "-manifest.json")
    temp = target.with_suffix(".part")
    temp.write_text(
        json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temp.replace(target)


def assemble(cache, nodes, output=OUTPUT):
    sources = []
    records = []
    errors = []
    for node in nodes:
        page = cache / (node["id"] + ".html.gz")
        if not page.exists():
            continue
        try:
            when = datetime.fromtimestamp(
                page.stat().st_mtime, timezone.utc
            ).isoformat()
            row = extract(
                node,
                gzip.decompress(page.read_bytes()).decode(),
                when,
                allow_empty=True,
            )
        except ValueError as exc:
            raise ValueError(f"Cannot verify {node['id']} {node['article']}") from exc
        sources.append(row)
        if row["paragraphs"]:
            records.append(row)
        else:
            errors.append((node["id"], node["article"], "no complete lead"))
    if not records:
        raise ValueError("No usable articles. Check the cache path.")
    temp = output.with_suffix(".part")
    temp.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    temp.replace(output)
    write_manifest(output, sources, len(records))
    print(
        len(records),
        "articles,",
        sum(len(r["paragraphs"]) for r in records),
        "paragraphs,",
        len(errors),
        "rejected,",
        len(nodes) - len(records) - len(errors),
        "not cached",
    )
    print(
        "Revision changes:",
        [(r["id"], r["revision"]) for r in records if not r["revision_match"]],
    )
    print(
        "Title changes:",
        [(r["graph_article"], r["title"]) for r in records if not r["title_match"]],
    )
    for error in errors:
        print(*error, file=sys.stderr)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cache = args.cache.resolve()
    if cache.is_relative_to(HERE.parents[2]):
        parser.error("Place the raw article cache outside the repository.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    nodes = articles()[: args.limit]
    if args.fetch:
        fetch(cache, nodes)
    missing = [
        node["id"] for node in nodes if not (cache / (node["id"] + ".html.gz")).exists()
    ]
    destination = cache / "corpus.jsonl" if missing or args.limit else OUTPUT
    assemble(cache, nodes, destination)
    print("Wrote", destination)
    if missing:
        raise SystemExit(
            f"{len(missing)} articles missing from cache, rerun --fetch to resume."
        )


if __name__ == "__main__":
    main()
