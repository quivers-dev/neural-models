"""Regenerate graph.json with Python 3.11+ and the standard library.

Run python collect.py --refresh to fetch the index and resume missing pages.
QVR_GRAPH_CACHE selects a cache directory. Use a fresh one for a new snapshot.
Without --refresh only assemble existing pages, resolving missing English
labels using Wikidata. Review the counts and any skipped pages before use.
Each indexed item represents one English article and its Wikidata item.
A link records a distinct destination in the index before References.
A property edge records one direct, nondeprecated statement by its GUID.
Dates contribute only their year. Ranks beyond deprecation, qualifiers and
references are not interpreted. A missing English label and sitelink exclude
the target. A language is identified by a direct P31 Q9143 statement or
by P3966 on an item matching the indexed title or name.
"""

import concurrent.futures
import html
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode
from urllib.request import Request, urlopen

here = Path(os.environ.get("QVR_GRAPH_CACHE", Path(__file__).parent / ".data-cache"))
if __name__ == "__main__" and sys.argv[1:] not in ([], ["--refresh"]):
    raise SystemExit(__doc__)
here.mkdir(exist_ok=True)


def fetch(url):
    for i in range(3):
        try:
            req = Request(
                url,
                headers={
                    "User-Agent": "QuiversNeuralModels/0.1 (https://github.com/quivers-dev/quivers)"
                },
            )
            with urlopen(req, timeout=16) as f:
                return f.read().decode()
        except HTTPError as e:
            if e.code not in (502, 503, 429):
                raise
            time.sleep(max(3, int(e.headers.get("Retry-After", 10))))
        except Exception:
            if i == 2:
                raise
            time.sleep(2)
    raise Exception("unavailable")


def article(name):
    return fetch("https://en.wikipedia.org/wiki/" + quote(name, safe="(),"))


def links(s):
    return [
        (unquote(html.unescape(k)), html.unescape(re.sub("<[^>]+>", "", v)))
        for k, v in re.findall(
            r'<a [^>]*?href="(?:https://en.wikipedia.org/wiki/|/wiki/|\./)([^#":]+)"[^>]*>(.*?)</a>',
            s,
        )
    ]


def rev(s):
    return int(
        re.findall(r'(?:wgRevisionId":|Special:Revision/|oldid=|/revision/)(\d+)', s)[0]
    )


index = here / "index.json"
if not index.exists():
    if "--refresh" not in sys.argv:
        raise SystemExit("Missing index. Run python collect.py --refresh first.")
    s = article("List_of_programming_languages")
    body = s.split('id="mw-content-text"')[-1].split('id="See_also"')[0]
    selections = {}
    for li in re.findall(r"<li(?: [^>]*)?>(.*?)</li>", body, re.S):
        candidate = links(li)
        if not candidate:
            continue
        key, val = candidate[0]
        if not val or len(val) > 64:
            continue
        selections.setdefault(key, val)
    index.write_text(
        json.dumps({"rev": rev(s), "names": selections}, ensure_ascii=False)
    )
names = list(json.loads(index.read_text())["names"].items())
navigation = {
    "List_of_programming_languages",
    "List_of_programming_languages_by_type",
    "Timeline_of_programming_languages",
    "Generational_list_of_programming_languages",
}
names = [(slug, label) for slug, label in names if slug not in navigation]


def getwiki(item):
    name, val = item
    page = here / (quote(name, safe="") + ".wp")
    if page.exists():
        return
    try:
        s = article(name)
        q = re.search(r'"wgWikibaseItemId":"(Q[0-9]+)"', s)[1]
        body = s.split('id="mw-content-text"')[-1].split('id="References"')[0]
        targets = list(
            dict.fromkeys(k for k, v in links(body) if k in keys and k != name)
        )
        page.write_text(
            json.dumps(
                dict(q=q, name=name, label=val, rev=rev(s), links=targets),
                ensure_ascii=False,
            )
        )
    except Exception as e:
        print("wp", name, e, flush=True)
    time.sleep(0.65)


def getwd(q):
    path = here / (q + ".wd")
    if path.exists():
        return
    try:
        obj = json.loads(
            fetch("https://www.wikidata.org/wiki/Special:EntityData/" + q + ".json")
        )["entities"][q]
        claims = []
        for p, rows in obj["claims"].items():
            if p not in {
                "P31",
                "P737",
                "P287",
                "P178",
                "P277",
                "P3966",
                "P275",
                "P1195",
                "P571",
                "P61",
                "P144",
                "P155",
                "P156",
                "P279",
                "P943",
                "P170",
                "P366",
                "P123",
                "P577",
            }:
                continue
            for c in rows:
                if c["rank"] == "deprecated":
                    continue
                v = c["mainsnak"].get("datavalue", {}).get("value")
                if isinstance(v, dict):
                    v = v.get("id") or v.get("time")
                if v:
                    claims.append([p, v, c["id"]])
        path.write_text(
            json.dumps(
                dict(
                    id=q,
                    rev=obj["lastrevid"],
                    label=obj["labels"].get("en", {}).get("value", q),
                    claims=claims,
                    wiki=obj.get("sitelinks", {}).get("enwiki", {}).get("title", ""),
                ),
                ensure_ascii=False,
            )
        )
    except Exception as e:
        print("wd", q, e, flush=True)
    time.sleep(0.65)


keys = set(dict(names))
if "--refresh" in sys.argv:

    def scan():
        while True:
            batch = [json.loads(f.read_text())["q"] for f in sorted(here.glob("*.wp"))]
            for q in batch:
                getwd(q)
            if work.done():
                for f in here.glob("*.wp"):
                    getwd(json.loads(f.read_text())["q"])
                return
            time.sleep(2)

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        work = pool.submit(lambda: list(map(getwiki, names)))
        scan()
        work.result()


def labels(ids):
    path = here / "labels.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    missing = sorted(ids - set(result))
    for offset in range(0, len(missing), 45):
        batch = missing[offset : offset + 45]
        query = urlencode(
            dict(
                action="wbgetentities",
                ids="|".join(batch),
                languages="en",
                props="labels|sitelinks|info",
                sitefilter="enwiki",
                format="json",
            )
        )
        resp = json.loads(fetch("https://www.wikidata.org/w/api.php?" + query))
        for id_, item in resp["entities"].items():
            value = item.get("labels", {}).get("en", {}).get("value")
            wiki = item.get("sitelinks", {}).get("enwiki", {}).get("title")
            if value or wiki:
                result[id_] = dict(
                    label=value or wiki,
                    article=wiki.replace(" ", "_") if wiki else None,
                    dataRev=item.get("lastrevid"),
                )
        path.write_text(json.dumps(result, ensure_ascii=False))
        time.sleep(0.85)
    return result


def assemble():
    pages = {}
    items = {}
    aliases = {}
    seedlist = names
    for slug, label in seedlist:
        page = here / (quote(slug, safe="") + ".wp")
        if not page.exists() or not page.stat().st_size:
            continue
        doc = json.loads(page.read_text())
        q = doc["q"]
        aliases[slug] = q
        wd = here / (q + ".wd")
        if not wd.exists() or not wd.stat().st_size:
            continue
        item = json.loads(wd.read_text())
        canon = item["wiki"].replace(" ", "_")
        if not canon:
            continue
        aliases[canon] = q
        if q not in pages or slug == canon:
            pages[q] = doc
            items[q] = item
    if not items:
        raise SystemExit("No cached items. Run python collect.py --refresh first.")
    foreign = {
        target
        for obj in items.values()
        for p, target, guid in obj["claims"]
        if re.fullmatch(r"Q[1-9][0-9]*", target)
    } - set(items)
    lookup = labels(foreign)
    nodes = {}
    edges = []
    missing = 0
    for q, obj in items.items():
        page = pages[q]
        label = obj["label"] if obj["label"] != q else obj["wiki"]
        is_language = any(p == "P31" and t == "Q9143" for p, t, _ in obj["claims"]) or (
            any(p == "P3966" for p, t, _ in obj["claims"])
            and (
                page["name"] == obj["wiki"].replace(" ", "_")
                or label.casefold() == page["label"].casefold()
            )
        )
        nodes[q] = dict(
            id=q,
            label=label,
            article=obj["wiki"].replace(" ", "_"),
            wikiRev=page["rev"],
            dataRev=obj["rev"],
            language=is_language,
            indexed=True,
        )
    for q, obj in items.items():
        doc = pages[q]
        seen = set()
        for title in doc["links"]:
            other = aliases.get(title)
            if other not in pages or other == q or other in seen:
                continue
            seen.add(other)
            edges.append(
                dict(
                    id="wp-" + q + "-" + other,
                    source=q,
                    target=other,
                    type="link",
                    url="https://en.wikipedia.org/w/index.php?oldid=" + str(doc["rev"]),
                )
            )
        for p, v, guid in obj["claims"]:
            if p in ("P571", "P577"):
                if not re.match(r"\+\d{4}-", v):
                    continue
                target = "year:" + v[1:5]
                nodes[target] = dict(
                    id=target,
                    label=v[1:5],
                    article=None,
                    wikiRev=None,
                    dataRev=None,
                    language=False,
                    indexed=False,
                )
            elif p == "P1195":
                target = "extension:" + v
                nodes[target] = dict(
                    id=target,
                    label=v,
                    article=None,
                    wikiRev=None,
                    dataRev=None,
                    language=False,
                    indexed=False,
                )
            else:
                target = v
                if target not in nodes:
                    if target not in lookup:
                        missing += 1
                        continue
                    nodes[target] = dict(
                        id=target,
                        wikiRev=None,
                        language=False,
                        indexed=False,
                        **lookup[target],
                    )
            url = (
                f"https://www.wikidata.org/w/index.php?oldid={obj['rev']}#"
                + guid.replace("$", "-")
            )
            edges.append(dict(id=guid, source=q, target=target, type=p, url=url))
    if len({e["id"] for e in edges}) != len(edges):
        raise ValueError("Duplicate edge ID")
    if any(e["source"] not in nodes or e["target"] not in nodes for e in edges):
        raise ValueError("Missing endpoint")
    counts = dict(
        indexEntries=len(seedlist),
        fetchedPages=len(
            [s for s, v in seedlist if (here / (quote(s, safe="") + ".wp")).exists()]
        ),
        indexedItems=len(pages),
        languages=sum(n["language"] for n in nodes.values()),
        nodes=len(nodes),
        edges=len(edges),
        unresolvedClaims=missing,
        byType=dict(sorted(Counter(e["type"] for e in edges).items())),
    )
    output = dict(
        listRevision=json.loads(index.read_text())["rev"],
        nodes=list(nodes.values()),
        edges=edges,
        counts=counts,
    )
    path = Path(__file__).parent / "graph.json"
    path.with_suffix(".tmp").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    path.with_suffix(".tmp").replace(path)
    print(counts)


if __name__ == "__main__":
    assemble()
