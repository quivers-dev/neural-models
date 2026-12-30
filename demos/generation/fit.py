"""Train or resume the two objectives for the article and graph tabs.

    python fit.py --steps 3600
    python fit.py --steps 4200 --resume learned/preview.pt
    python fit.py --preset gpu --device cuda --steps 20000 --batch 96

CPU is the default. The GPU preset is an offline experiment. Every checkpoint
stores the data hashes and entity split. Resuming with changed data fails.
Use --evaluate to replay the fixed held-out examples without training.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from time import monotonic

import torch
from torch.nn import functional as F

from model import (
    BOS,
    CONTROL,
    EOS,
    GPU,
    Model,
    NAME,
    OBJECT,
    PAD,
    PLAN,
    PREVIEW,
    PROSE,
    SUBJECT,
    UNK,
    tokenize,
)

HERE = Path(__file__).resolve().parent
DEFAULT_GRAPH = HERE / "graph.json"
RESERVED = {"Q15777", "Q37227", "Q34010", "Q2005", "Q132874", "Q28865", "Q575650"}
# These are training utterances. No phrase table is used by the browser.
# Link statements name links in Wikipedia, never the semantic relation
# (e.g. influence) that one might infer from the linked article.
PHRASES = {
    "P287": ("was designed by", "owes its design to", "had its design developed by"),
    "P571": ("dates to", "originated in", "goes back to"),
    "P737": ("was influenced by", "drew on", "took inspiration from"),
    "P178": (
        "was developed by",
        "was worked on by",
        "had development contributions from",
    ),
    "P3966": ("supports", "allows", "supports the paradigm of"),
    "P277": (
        "is implemented in",
        "has an implementation in",
        "has been implemented in",
    ),
    "P144": ("is based on", "builds on", "takes as its basis"),
    "P170": ("was created by", "was the work of"),
    "P61": ("was invented by", "owes its invention to"),
    "P155": ("followed", "succeeded", "came after"),
    "P156": ("was followed by", "preceded", "came before"),
    "P943": ("was programmed by", "had code written by"),
    "P577": ("was published in", "appeared in", "was released in"),
    "P1195": ("uses the file extension", "has the file extension"),
    "P275": ("is licensed under", "is available under", "has been released under"),
    "P366": ("is used for", "has been used for"),
    "P123": ("was published by", "was released by"),
    "P31": ("is classified as", "falls under the category of", "belongs to the class"),
    "P279": ("is a subtype of", "is a subclass of"),
    "link": ("has a Wikipedia article that links to", "has an article linking to"),
}
PREFERENCE = {p: len(PHRASES) - i for i, p in enumerate(PHRASES)}
IGNORE = -100
PLAIN, SELECT, COPY, WORD = range(1, 5)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def heldout(entity):
    return entity in RESERVED or int(digest(entity.encode())[:8], 16) % 10 == 0


def training_bridges(pages, edges, labels):
    """Extract predicate spans adjacent to an edge target in training prose.

    Literal name matches alone are unreliable. Require a property-compatible
    head word and preposition. Use these spans as weak additional supervision.
    """
    matchers = {
        "P178": r"developed by",
        "P287": r"designed by",
        "P737": r"(?:influenced|inspired) by",
        "P277": r"(?:written|implemented) in",
        "P170": r"created by",
        "P571": r"(?:created|started|introduced) in",
        "P144": r"based on",
        "P275": r"licensed under",
        "P577": r"(?:published|released) in",
    }
    result = {}
    for entity, facts in edges.items():
        if heldout(entity) or entity not in pages:
            continue
        text = " ".join(pages[entity])
        for edge in facts:
            prop = edge["type"]
            label = " ".join(tokenize(labels[edge["target"]]))
            if prop not in matchers or len(label) < 2:
                continue
            pattern = (
                r"\b((?:was|is|has been) (?:originally |first )?"
                + matchers[prop]
                + r") "
                + re.escape(label)
                + r"(?!\w)"
            )
            match = re.search(pattern, text)
            if match:
                result[edge["id"]] = match.group(1)
    return result


def read_data(graph_path, corpus_path, config):
    graph_bytes = graph_path.read_bytes()
    corpus_bytes = corpus_path.read_bytes()
    graph = json.loads(graph_bytes)
    records = [json.loads(line) for line in corpus_bytes.splitlines() if line]
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected one article per entity")
    indexed = {x["id"]: x["label"] for x in graph["nodes"] if x["indexed"]}
    labels = {x["id"]: x["label"] for x in graph["nodes"]}
    if any(r["id"] not in indexed for r in records):
        raise ValueError("Unexpected corpus entity")
    if len({e["id"] for e in graph["edges"]}) != len(graph["edges"]):
        raise ValueError("Graph statement ids must be distinct")
    edges = defaultdict(list)
    for edge in graph["edges"]:
        if edge["source"] in indexed:
            if edge["type"] not in PHRASES:
                raise ValueError(edge)
            edges[edge["source"]].append(edge)
    blocked = {
        tuple(tokenize(p)) for r in records if heldout(r["id"]) for p in r["paragraphs"]
    }
    pages = {}
    removed = 0
    for r in records:
        tokens = []
        for p in r["paragraphs"]:
            row = tokenize(p)
            if not heldout(r["id"]) and tuple(row) in blocked:
                removed += 1
                continue
            tokens.extend(row)
        pages[r["id"]] = tokens
    attested = training_bridges(pages, edges, labels)
    counts = Counter(t for k, words in pages.items() if not heldout(k) for t in words)
    bridge = sorted(
        {"and", "it", ".", ","}
        | {t for options in PHRASES.values() for s in options for t in tokenize(s)}
        | {t for s in attested.values() for t in tokenize(s)}
    )
    vocab = CONTROL + [f"<{rel}>" for rel in PHRASES] + bridge
    seen = set(vocab)
    vocab.extend(t for t, _ in counts.most_common() if t not in seen)
    vocab = vocab[: config["v"]]
    while len(vocab) < config["v"]:
        vocab.append(f"<unused{len(vocab)}>")
    lookup = {t: i for i, t in enumerate(vocab)}
    splits = []
    manifest = {
        "matched_phrases": len(attested),
        "duplicate_train_paragraphs_removed": removed,
        "graph_sha256": digest(graph_bytes),
        "corpus_sha256": digest(corpus_bytes),
    }
    for split, flag in (("train", False), ("heldout", True)):
        pool = {k: es for k, es in edges.items() if heldout(k) == flag}
        docs = {
            k: words
            for k, words in pages.items()
            if heldout(k) == flag and len(words) > 8
        }
        if not docs or not pool:
            raise ValueError(f"No usable {split} articles or graph entities")
        manifest[split] = dict(
            entities=sorted(set(pool) | set(docs)),
            pages=len(docs),
            edges=sum(map(len, pool.values())),
            tokens=sum(map(len, docs.values())),
            coverage=sum(t in lookup for words in docs.values() for t in words)
            / sum(map(len, docs.values())),
        )
        split_samples = Samples(pool, docs, labels, lookup, config)
        split_samples.attested = attested if not flag else {}
        splits.append(split_samples)
    return splits, dict(
        data=manifest,
        vocab=vocab,
        bridge=[lookup[t] for t in bridge],
        types=list(PHRASES),
    )


class Samples:
    def __init__(self, pool, docs, labels, vocab, config):
        self.vocab = vocab
        self.width = config["v"]
        self.n = config["n"]
        self.pool = pool
        self.docs = [[vocab.get(t, UNK) for t in words] for words in docs.values()]
        self.groups = defaultdict(list)
        self.priority = {}
        # The lead may mention just one of several properties. Its first
        # exact label match provides noisy, source-specific planning targets.
        for src, edges in pool.items():
            lead = " " + " ".join(docs.get(src, [])[:128]) + " "
            for edge in edges:
                prop = edge["type"]
                self.groups[prop].append(edge)
                target = " ".join(tokenize(labels[edge["target"]]))
                pos = lead.find(" " + target + " ") if len(target) > 1 else -1
                mention = (2 - pos / len(lead)) if pos >= 0 and prop != "link" else 0
                self.priority[edge["id"]] = mention + PREFERENCE[prop] / len(PHRASES)
        self.types = list(self.groups)

    def graph(self, rng):
        # Mix uniform entity sampling with property balancing. A shuffled
        # prefix prevents position from identifying a particular relation.
        anchor = rng.choice(self.groups[rng.choice(self.types)])
        source = anchor["source"]
        others = [e for e in self.pool[source] if e["id"] != anchor["id"]]
        full = [anchor] + rng.sample(others, min(len(others), rng.randint(0, 7)))
        rng.shuffle(full)
        rel = [self.vocab["<" + e["type"] + ">"] for e in full]
        seq = [SUBJECT] + rel + [PAD] * (8 - len(rel)) + [BOS]
        targets = [IGNORE] * len(seq)
        kinds = [0] * len(seq)

        def emit(y, new, kind):
            targets[-1] = y
            kinds[-1] = kind
            seq.append(new)
            targets.append(IGNORE)
            kinds.append(0)

        emit(self.width, NAME, COPY)
        # A plan target is the highest scoring available statement. Some
        # teacher-forced phrases use an override, covering rare edge types.
        left = list(range(len(full)))
        for clause in range(2):
            emit(IGNORE, PLAN, 0)
            best = max(left, key=lambda i: self.priority[full[i]["id"]])
            slot = full.index(anchor) if clause == 0 and rng.random() < 0.56 else best
            # Equivalent slots carry identical relation tokens. In a tie
            # the first occurrence remains addressable by statement ID.
            slot = next(i for i in left if rel[i] == rel[slot])
            emit(self.width + 1 + best, rel[slot], SELECT)
            options = PHRASES[full[slot]["type"]]
            phrase = options[0] if rng.random() < 0.58 else rng.choice(options)
            if full[slot]["id"] in self.attested and rng.random() < 0.7:
                phrase = self.attested[full[slot]["id"]]
            for t in tokenize(phrase):
                word = self.vocab[t]
                emit(word, word, WORD)
            emit(self.width + 1 + slot, OBJECT, COPY)
            left = [i for i in left if rel[i] != rel[slot]]
            stop = not left or clause == 1
            join = self.vocab["." if stop else "and"]
            emit(join, join, WORD)
            if stop:
                break
        return seq, targets, kinds

    def plain(self, rng):
        doc = rng.choice(self.docs)
        start = (
            0 if rng.random() < 0.4 else rng.randint(0, max(0, len(doc) - self.n + 10))
        )
        words = (doc[start : start + self.n - 9] + [EOS])[: self.n - 9]
        seq = [PROSE] + [PAD] * 8 + [BOS] + words[:-1]
        return seq, [IGNORE] * 9 + words, [0] * 9 + [PLAIN] * len(words)

    def batch(self, rng, size, device, graph_rate):
        rows = [
            self.graph(rng) if rng.random() < graph_rate else self.plain(rng)
            for _ in range(size)
        ]
        n = max(len(row[0]) for row in rows)
        values = [
            [x + [pad] * (n - len(x)) for x, pad in zip(row, (PAD, IGNORE, 0))]
            for row in rows
        ]
        return torch.tensor(values, dtype=torch.long, device=device).unbind(1)


def objective(model, batch):
    ids, targets, kinds = batch
    logits = model.logits(ids)
    loss = F.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), reduction="none"
    ).reshape_as(targets)
    # Upweight the two learned decisions competing for evidence slots.
    weights = torch.where((kinds == SELECT) | (kinds == COPY), 1.5, 1.0)
    return (loss * weights).sum() / (weights * (kinds != 0)).sum()


def token_nll(logits, targets):
    """Compute validation losses before rounding away low-probability classes."""
    # Promote before log-softmax. Summing rounded token losses in double
    # cannot recover probability mass lost in the class reduction.
    device = logits.device if logits.device.type in ("cpu", "cuda") else "cpu"
    return F.cross_entropy(
        logits.flatten(0, 1).to(device=device, dtype=torch.float64),
        targets.flatten().to(device),
        reduction="none",
    ).reshape_as(targets)


@torch.no_grad()
def evaluate(model, samples, device):
    model.eval()
    rng = random.Random(196)
    stats = defaultdict(Counter)
    for rate in (0.0, 1.0):
        for _ in range(10):
            ids, targets, kinds = samples.batch(rng, 24, device, rate)
            logits = model.logits(ids)
            losses = token_nll(logits, targets)
            predicted = logits.argmax(-1)
            for k, name in (
                (PLAIN, "prose"),
                (COPY, "copy"),
                (SELECT, "plan"),
                (WORD, "bridge"),
            ):
                mask = kinds == k
                if k == PLAIN:
                    mask = mask & (targets != UNK)
                acc = stats[name]
                acc["tokens"] += int(mask.sum())
                acc["correct"] += int(((predicted == targets) & mask).sum())
                acc["nll"] += float(losses[mask.to(losses.device)].sum())
            objects = (kinds == COPY) & (targets > samples.width)
            stats["object"]["tokens"] += int(objects.sum())
            stats["object"]["correct"] += int(((predicted == targets) & objects).sum())
            valid = kinds == SELECT
            picks = logits[:, :, samples.width + 1 :].argmax(-1) + samples.width + 1
            stats["plan_slot"]["tokens"] += int(valid.sum())
            stats["plan_slot"]["correct"] += int((valid & (picks == targets)).sum())
    model.train()
    result = {}
    for name, s in stats.items():
        count = s["tokens"]
        result[name] = dict(tokens=count, accuracy=s["correct"] / count)
        if "nll" in s:
            result[name]["nll"] = s["nll"] / count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--corpus", type=Path, default=HERE / "corpus.jsonl")
    parser.add_argument("--preset", choices=["preview", "gpu"], default="preview")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2701)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = (
        torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.resume
        else None
    )
    if args.evaluate and state is None:
        parser.error("--evaluate needs --resume")
    if args.steps < 1 or args.batch < 1:
        parser.error("Use positive steps and batch size")
    cfg = state["config"] if state else (PREVIEW if args.preset == "preview" else GPU)
    device = args.device
    preset = "preview" if cfg == PREVIEW else "gpu"
    ckpt = args.save or args.resume or HERE / "learned" / f"{preset}.pt"
    seed = state["seed"] if state else args.seed
    batch_size = state["batch"] if state else args.batch
    torch.manual_seed(seed)
    (train, test), metadata = read_data(args.graph, args.corpus, cfg)
    model = Model(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    start = 0
    if state:
        if metadata["data"] != state["data"] or metadata["vocab"] != state["vocab"]:
            raise ValueError("Data or training vocabulary changed after checkpoint")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        start = state["step"]
        if args.evaluate:
            print(json.dumps(evaluate(model, test, device), indent=2))
            return
        if start >= args.steps:
            parser.error("--steps must exceed completed steps when resuming")
    print(
        {
            k: {n: i for n, i in v.items() if n != "entities"}
            for k, v in metadata["data"].items()
            if isinstance(v, dict)
        },
        flush=True,
    )
    ckpt.parent.mkdir(exist_ok=True, parents=True)
    now = monotonic()
    avg = 0
    base = 0.0045 if preset == "preview" else 0.001
    warmup = 40 if preset == "preview" else 300
    pretrain = 600 if preset == "preview" else 5000
    for step in range(start + 1, args.steps + 1):
        rng = random.Random(seed * 10000000 + step)
        # Alternate complete batches so graph-only batches can stop early.
        is_graph = step > pretrain and rng.random() < (
            0.65 if preset == "preview" else 0.52
        )
        batch = train.batch(rng, batch_size, device, float(is_graph))
        optim.param_groups[0]["lr"] = base * min(
            step / warmup, 1.0, math.sqrt((warmup * 10) / step)
        )
        optim.zero_grad(set_to_none=True)
        loss = objective(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        avg += float(loss.detach())
        if step % 200 == 0 or step == args.steps:
            print(
                f"step {step} loss {avg / ((step - start - 1) % 200 + 1):.3f} {monotonic() - now:.1f}s",
                flush=True,
            )
            avg = 0
        if step % 600 == 0 or step == args.steps:
            metrics = evaluate(model, test, device)
            print(metrics, flush=True)
            snapshot = dict(
                config=cfg,
                prose_pretrain_steps=pretrain,
                step=step,
                seed=seed,
                batch=batch_size,
                model=model.state_dict(),
                optimizer=optim.state_dict(),
                metrics=metrics,
                **metadata,
            )
            tmp = ckpt.with_suffix(".partial")
            torch.save(snapshot, tmp)
            tmp.replace(ckpt)


if __name__ == "__main__":
    main()
