"""Export the CPU preview with tested weight layouts and a deterministic fixture.

    python export.py --checkpoint learned/preview.pt
    python model_test.py
    python export.py --large --checkpoint learned/gpu.pt --out learned/large

After offline training, point loadModel() and verifyParity() at the exported
model.json and parity.json. Both configurations use CPU-only JavaScript.
"""

import argparse
import hashlib
import json
from pathlib import Path
import torch

from model import Model, PREVIEW, GPU, BOS, SUBJECT, NAME, PLAN, PAD, OBJECT

HERE = Path(__file__).resolve().parent
WEIGHT_BUDGET = 50000
JSON_BUDGET = 900000


def compact(values):
    return [float(format(x, ".9g")) for x in values.flatten().tolist()]


def save(path, data, limit):
    payload = (json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if len(payload) > limit:
        raise ValueError(f"{path.name} would be {len(payload)} bytes")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(payload)
    tmp.replace(path)
    print(path.name, len(payload), "bytes", hashlib.sha256(payload).hexdigest())
    return hashlib.sha256(payload).hexdigest()


@torch.no_grad()
def export(path, folder, *, large=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg != (GPU if large else PREVIEW):
        raise ValueError("The checkpoint must match the selected export size")
    model = Model(cfg).eval()
    model.load_state_dict(state["model"])
    weights = model.state_dict()
    count = sum(t.numel() for t in weights.values())
    if count > (2_000_000 if large else WEIGHT_BUDGET):
        raise ValueError("Weight budget exceeded")
    folder.mkdir(exist_ok=True, parents=True)
    vocab = state["vocab"]
    manifest = dict(
        format="qvr-graph-lm/1",
        config=cfg,
        parameters=count,
        weights={k: compact(t) for k, t in weights.items()},
        shapes={k: list(t.shape) for k, t in weights.items()},
        training={
            k: state[k]
            for k in (
                "data",
                "seed",
                "step",
                "batch",
                "metrics",
                "prose_pretrain_steps",
            )
        },
        vocab=vocab,
        bridge=state["bridge"],
        types=state["types"],
    )
    model_sha = save(
        folder / "model.json", manifest, 32_000_000 if large else JSON_BUDGET
    )
    ids = [
        SUBJECT,
        vocab.index("<P287>"),
        vocab.index("<P178>"),
        PAD,
        vocab.index("<P737>"),
        vocab.index("<P571>"),
        PAD,
        vocab.index("<P737>"),
        PAD,
        BOS,
        NAME,
        PLAN,
        vocab.index("<P287>"),
        vocab.index("was"),
        vocab.index("designed"),
        vocab.index("by"),
        OBJECT,
        vocab.index("and"),
        PLAN,
        vocab.index("<P737>"),
        vocab.index("was"),
        vocab.index("influenced"),
        vocab.index("by"),
        OBJECT,
    ]
    # Evaluate a full fixed-width stream, then retain its causal prefix.
    # This uses the same matrix sizes as the QVR fixture.
    padded = ids + [PAD] * (cfg["n"] - len(ids))
    word, copy = model(torch.tensor([padded], dtype=torch.long))

    def rows(t):
        return [compact(row) for row in t[0, : len(ids)]]

    save(
        folder / "parity.json",
        dict(
            ids=ids,
            loops=cfg["loops"],
            model_sha256=model_sha,
            word=rows(word),
            copy=rows(copy),
        ),
        2_000_000 if large else 240000,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HERE / "learned/preview.pt")
    parser.add_argument("--out", type=Path, default=HERE / "learned")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.large and args.out.resolve() == (HERE / "learned").resolve():
        parser.error("Give --large its own --out directory")
    export(args.checkpoint, args.out, large=args.large)
