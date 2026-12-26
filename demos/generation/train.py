"""Fit a small, two-pass conditional word model from graph.json.

Run python train.py in this directory. The graph determines the frequencies
of the relation prompts. Supervision is synthetic, with two descriptions
per property. Entity labels are copied separately and never used as targets
of the word-level loss. See model.js for the decoding constraints.
"""

from collections import Counter
import json
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
# Each property has a coarse grammatical slot and two possible word sequences.
# A slot limits, but need not uniquely identify, the property a clause expresses.
# Order is also the default retrieval order. A reader can put any edge first.
LEXICON = {
    "P287": ("agent", "was designed by", "owes its design to"),
    "P571": ("date", "dates to", "originated in"),
    "P737": ("language", "was influenced by", "drew on"),
    "P178": ("agent", "was developed by", "counts among its developers"),
    "P3966": ("paradigm", "supports", "allows"),
    "P277": ("language", "is implemented in", "has an implementation in"),
    "P144": ("language", "is based on", "takes as its basis"),
    "P170": ("agent", "was created by", "counts among its creators"),
    "P61": ("agent", "was invented by", "owes its invention to"),
    "P155": ("language", "followed", "succeeded"),
    "P156": ("language", "preceded", "was followed by"),
    "P943": ("agent", "was programmed by", "counts among its programmers"),
    "P577": ("date", "was published in", "appeared in"),
    "P1195": ("extension", "uses the file extension", "has a file extension of"),
    "P275": ("license", "is licensed under", "is available under"),
    "P366": ("use", "is used for", "has been used for"),
    "P123": ("agent", "was published by", "counts among its publishers"),
    "P31": ("class", "is an instance of", "belongs to the class"),
    "P279": ("class", "is a subclass of", "is a subtype of"),
    "link": ("article", "links to", "includes a link to"),
}
VOCABULARY = ["<bos>", "<subject>"] + sorted(
    {
        word
        for _, *phrases in LEXICON.values()
        for phrase in phrases
        for word in phrase.split()
    }
)
V, D = 64, 16
assert len(VOCABULARY) <= V
TYPES = list(LEXICON)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.E1 = nn.Parameter(torch.randn(V, D) * 0.1)
        self.E2 = nn.Parameter(torch.randn(V, D) * 0.1)
        self.E3 = nn.Parameter(torch.randn(V, D) * 0.1)
        self.scores = nn.Parameter(torch.zeros(len(TYPES)))
        self.projection = nn.Parameter(torch.randn(len(TYPES), D) * 0.25)
        self.W = nn.Parameter(torch.randn(D, D) * 0.2)
        self.output = nn.Parameter(torch.randn(D, V) * 0.2)

    def forward(self, history, relation, conditioned, passes=2):
        x, y, z = history.unbind(-1)
        rows = torch.stack((self.E1[x], self.E2[y], self.E3[z]), dim=-2)
        scores = (rows[..., :1, :] @ rows.transpose(-1, -2)) / D**0.5
        h = (scores.softmax(-1) @ rows).squeeze(-2)
        gate = self.scores[relation].sigmoid() * conditioned
        h = h + gate[..., None] * self.projection[relation]
        for _ in range(passes):
            h = h + (h @ self.W).relu()
        return h @ self.output


def examples(counts):
    """Collapse repeated prompts. Each row carries its training mass."""
    for k, (kind, (_, first, second)) in enumerate(LEXICON.items()):
        # Add one example of each property, including any missing in this snapshot.
        # Temper frequencies so high-degree relations do not dominate the loss.
        frequency = (1 + counts.get(kind, 0)) ** 0.5
        for phrase, prior in ((first, 0.72), (second, 0.28)):
            history = [1, 0, 0]
            for word in phrase.split():
                target = VOCABULARY.index(word)
                # Exact expectation under relation dropout.
                for active, prob in ((True, 0.8), (False, 0.2)):
                    yield history, k, active, target, prob * prior * frequency
                history = [target, *history[:2]]


def train(graph):
    torch.set_num_threads(1)
    torch.manual_seed(103)
    model = Decoder().double()
    counts = Counter(e["type"] for e in graph["edges"])
    history, k, active, target, mass = (
        torch.tensor(t) for t in zip(*examples(counts), strict=True)
    )
    mass = mass.double() / mass.double().sum()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    steps = 24
    for step in range(steps + 1):
        optimizer.zero_grad()
        logits = model(history, k, active)
        loss = (
            nn.functional.cross_entropy(logits, target, reduction="none") * mass
        ).sum()
        if step in (0, steps):
            print(f"Step {step}: {loss.item():.5f} nats/word")
        if step < steps:
            loss.backward()
            optimizer.step()

    return dict(
        types=TYPES,
        vocabulary=VOCABULARY + [f"<unused{i}>" for i in range(len(VOCABULARY), V)],
        lexicon=LEXICON,
        counts=dict(sorted(counts.items())),
        **{name: value.tolist() for name, value in model.state_dict().items()},
    )


if __name__ == "__main__":
    params = train(json.loads((HERE / "graph.json").read_text()))
    (HERE / "weights.json").write_text(json.dumps(params, separators=(",", ":")) + "\n")
