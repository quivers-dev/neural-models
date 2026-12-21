"""Replay the C planning decision through the actual workspace libraries.

Run OMP_NUM_THREADS=1 python execution.py beside decoder.qvr. Set
QVR_NEURAL_SOURCE to the neural-models workspace if running outside it.
Verified against 0.95.0 at 322cf75b1, with upstream 4512c8c25 (0.94.0).

The JSON contains single interventions on a fixed checkpoint. Every
prediction has logits [slot 1, slot 2], design and developer (the softmax
restricted to those slots), word [best vocabulary index, raw score] and
delta (max absolute change across all 521 unmasked scores from grouped).
Groups list projected bank owners in source and map heads to these banks
in assignment. Their kv_bytes count float32 keys and values at one valid
position across both passes. Positions change the input table and/or
rotate post-projection query and key pairs. All runs keep the raw memory
available to the pointer. Depth steps hold fixed-pass predictions, while
policies record the result of Depth.adaptive for a whole prefix.

The cache trace keeps one immutable history per pass. Physical slots
contain absolute positions or null for free space. Since pad keys are
always masked, we skip their insertions entirely. An inactive insertion
would still occupy a slot. The eviction branch uses five slots instead of
six, preserving the same question and checkpoint for direct comparison.
"""

from pathlib import Path
import hashlib
import json

from quivers.dsl import load
import torch

from native import BLOCK, CPU, MODEL, read_weights, roots

HERE = Path(__file__).resolve().parent
TRACE = HERE / "execution.json"
IDS = [3, 9, 12, 0, 0, 0, 0, 0, 0, 1, 4, 5]
ACTIVE = [i for i, token in enumerate(IDS) if token]
GQA = [0, 0, 1, 1]
REVISION = 1


class Interventions:
    """Only the conditioning tokens and evaluation policy vary across calls."""

    def __init__(self, program=None):
        self.program = program or load(HERE / "execution.qvr", roots=roots())
        self.config, self.w = read_weights(MODEL)
        self.block = {k: self.w[k] for k in BLOCK}
        self.head = {k: self.w[k] for k in ("gain", "word", "pointer")}
        self.position = self.w["position"][: len(IDS)]
        self.x, self.graph, self.mask = self.prefix(self.position)
        self.states = [self.x]
        for _ in range(4):
            self.states.append(self.block_pass(self.states[-1]))
        self.baseline = self.project(self.states[2][-1:], self.graph)

    def run(self, name, *args, static=()):
        return self.program.run(name, *args, static_arguments=static, numbers=CPU).value

    def prefix(self, table):
        prefix = self.run("prefix", torch.tensor(IDS), self.w["token"], table)
        return tuple(prefix.field(name) for name in ("x", "graph", "mask"))

    def block_pass(self, x, source=(0, 1), assignment=GQA, mask=None):
        return self.run(
            "regroup",
            x,
            self.mask if mask is None else mask,
            self.block,
            torch.tensor(source),
            torch.tensor(assignment),
            static=(f"g={len(source)}",),
        )

    def project(self, row, graph):
        y = self.run("project", row, graph, self.head)
        return torch.cat([y.field("word"), y.field("copy")])

    def prediction(self, scores):
        logits = scores[513:515]
        design, developer = logits.softmax(0).tolist()
        word = int(scores[:512].argmax())
        return dict(
            logits=logits.tolist(),
            design=design,
            developer=developer,
            word=[word, float(scores[word])],
            delta=float((self.baseline - scores).abs().max()),
        )

    def groups(self):
        cases = [
            ("grouped", "Grouped", [0, 1], GQA),
            ("uneven", "Uneven groups", [0, 1], [0, 0, 0, 1]),
            ("multi", "One bank per head", [0, 0, 1, 1], [0, 1, 2, 3]),
            ("single0", "Share bank 0", [0], [0, 0, 0, 0]),
            ("single1", "Share bank 1", [1], [0, 0, 0, 0]),
        ]
        rows = []
        for name, label, source, assignment in cases:
            x = self.x
            for _ in range(2):
                x = self.block_pass(x, source, assignment)
            scores = self.project(x[-1:], self.graph)
            rows.append(
                dict(
                    id=name,
                    label=label,
                    source=source,
                    assignment=assignment,
                    banks=len(source),
                    kv_bytes=2 * 2 * len(source) * 8 * 4,
                    prediction=self.prediction(scores),
                )
            )
        return rows

    def positions(self):
        raw, graph, _ = self.prefix(torch.zeros_like(self.position))
        rows = []
        for name, label, offset in (
            ("learned", "Learned positions", None),
            ("none", "No position table", None),
            ("rotary", "Rotary", 0),
            ("shifted", "Rotary, origin +7", 7),
        ):
            x, memory = (self.x, self.graph) if name == "learned" else (raw, graph)
            for _ in range(2):
                if offset is None:
                    x = self.block_pass(x)
                else:
                    x = self.run(
                        "rotary",
                        x,
                        self.mask,
                        self.block,
                        torch.arange(len(IDS)) + offset,
                    )
            rows.append(
                dict(
                    id=name,
                    label=label,
                    offset=offset,
                    prediction=self.prediction(self.project(x[-1:], memory)),
                )
            )
        return rows

    def depth(self):
        steps = [
            dict(passes=i, prediction=self.prediction(self.project(x[-1:], self.graph)))
            for i, x in enumerate(self.states)
        ]
        policies = []
        for threshold in (0.5, 0.7, 0.8, 0.9, 0.92, 0.95):
            result = self.run(
                "adaptive",
                self.x,
                self.mask,
                self.block,
                self.graph,
                self.head,
                threshold,
                4,
            )
            count = int(result.field("steps"))
            state = result.field("state")
            torch.testing.assert_close(state, self.states[count])
            policies.append(
                dict(
                    threshold=threshold,
                    cap=4,
                    steps=count,
                    finished=bool(result.field("finished")),
                    prediction=self.prediction(self.project(state[-1:], self.graph)),
                )
            )
        return dict(steps=steps, policies=policies)

    def empty(self, size):
        return tuple(
            self.run("start", REVISION, static=(f"size={size}",)) for _ in range(2)
        )

    def append(self, states, pos, *, evict=False, revision=REVISION):
        row = self.x[pos : pos + 1]
        updated = []
        for history in states:
            size = len(history.field("valid"))
            result = self.run(
                "append",
                history,
                revision,
                row,
                self.block,
                pos,
                evict,
                static=(f"size={size}",),
            )
            current = result.field("state")
            if not result.field("accepted"):
                for old, new in zip(history.values, current.values, strict=True):
                    torch.testing.assert_close(new, old, rtol=0, atol=0)
                return states, None
            updated.append(current)
            row = result.field("output")
        return tuple(updated), row

    @staticmethod
    def describe(states):
        state = states[0]
        for key in ("positions", "valid", "cursor", "used", "revision"):
            torch.testing.assert_close(state.field(key), states[1].field(key))
        return dict(
            slots=[
                int(pos) if valid else None
                for pos, valid in zip(
                    state.field("positions"), state.field("valid"), strict=True
                )
            ],
            cursor=int(state.field("cursor")),
            used=int(state.field("used")),
        )

    def cache(self):
        steps = []
        histories = self.empty(6)
        short = self.empty(5)
        for i in ACTIVE[:-1]:
            histories, row = self.append(histories, i)
            short, _ = self.append(short, i)
            steps.append(dict(position=i, token=IDS[i], **self.describe(histories)))
            torch.testing.assert_close(
                row, self.states[2][i : i + 1], rtol=1e-5, atol=1e-5
            )
        last = ACTIVE[-1]
        saved = tuple(tuple(t.clone() for t in state.values) for state in histories)
        full, row = self.append(histories, last)
        steps.append(dict(position=last, token=IDS[last], **self.describe(full)))
        actual = self.project(row, self.graph)
        torch.testing.assert_close(actual, self.baseline, rtol=1e-5, atol=1e-5)
        again, replay = self.append(histories, last)
        replay_scores = self.project(replay, self.graph)
        torch.testing.assert_close(replay_scores, actual, rtol=0, atol=0)
        for left, right in zip(full, again, strict=True):
            torch.testing.assert_close(left.values, right.values, rtol=0, atol=0)
        stale, refused = self.append(histories, last, revision=2)
        blocked, overflow = self.append(short, last)
        evicted, after = self.append(short, last, evict=True)
        if refused is not None or overflow is not None or after is None:
            raise AssertionError("Invalid revision or eviction decision")
        for history, snapshot in zip(histories, saved, strict=True):
            torch.testing.assert_close(history.values, snapshot, rtol=0, atol=0)
        # Only the last query loses position zero. Earlier states already
        # encode the information they attended to before the eviction.
        restricted = self.mask.clone()
        restricted[last, ACTIVE[0]] = False
        oracle = self.x
        for _ in range(2):
            oracle = self.block_pass(oracle, mask=restricted)
        window = self.project(after, self.graph)
        dense = self.project(oracle[-1:], self.graph)
        torch.testing.assert_close(window, dense, rtol=1e-5, atol=1e-5)
        return dict(
            capacity=6,
            passes=2,
            steps=steps,
            prediction=self.prediction(actual),
            key_difference=float(
                (full[0].field("keys") - full[1].field("keys")).abs().max()
            ),
            replay=dict(
                prediction=self.prediction(replay_scores),
                same=torch.equal(replay_scores, actual),
                **self.describe(again),
            ),
            revision=dict(
                stored=int(stale[0].field("revision")),
                requested=2,
                accepted=refused is not None,
                **self.describe(stale),
            ),
            full=dict(
                capacity=5, accepted=overflow is not None, **self.describe(blocked)
            ),
            eviction=dict(
                capacity=5,
                accepted=after is not None,
                removed=int(short[0].field("positions")[int(short[0].field("cursor"))]),
                added=last,
                prediction=self.prediction(window),
                dense_error=float((window - dense).abs().max()),
                **self.describe(evicted),
            ),
        )

    def export(self):
        return dict(
            ids=IDS,
            model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
            groups=self.groups(),
            positions=self.positions(),
            depth=self.depth(),
            cache=self.cache(),
        )


def write(experiment):
    data = experiment.export()
    TRACE.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    return data


if __name__ == "__main__":
    with torch.no_grad():
        write(Interventions())
