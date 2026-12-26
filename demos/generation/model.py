"""Shared grouped-query prefix LM for the QVR decoder walkthrough.

Quivers main b71c19935c2b13e07bb6e97d338525b5a340afc9 (0.94.0).
Weights are in the argument order and layout used by transformers.block.decode.
The graph prefix contains one subject and eight typed directed statements.
Each pointer index identifies an occurrence, including for parallel edges.
"""

import re
import torch
from torch import nn
from torch.nn import functional as F

PREVIEW = dict(d=32, h=4, g=2, k=8, f=64, n=48, v=512, slots=9, loops=2)
GPU = dict(d=192, h=6, g=2, k=32, f=512, n=96, v=4096, slots=9, loops=3)
PAD, BOS, UNK, SUBJECT, NAME, PLAN, OBJECT, PROSE, EOS = range(9)
CONTROL = [
    "<pad>",
    "<bos>",
    "<unk>",
    "<subject>",
    "<name>",
    "<plan>",
    "<object>",
    "<prose>",
    "<eos>",
]


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*|[.,!?()\-]", text.lower())


class Model(nn.Module):
    """Bias-free recurrent decoder, learned position vectors and pointer head."""

    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        d, h, g, k, f, n, v = (
            config[key] for key in ("d", "h", "g", "k", "f", "n", "v")
        )
        if h % g or d != h * k or config["slots"] != 9:
            raise ValueError(
                "The decoder requires equal head groups and nine copy slots"
            )

        def weight(*shape, scale):
            return nn.Parameter(torch.randn(*shape) * scale)

        self.token = weight(v, d, scale=0.25)
        self.position = weight(n, d, scale=0.08)
        self.q = weight(h, d, k, scale=d**-0.5)
        self.key = weight(g, d, k, scale=d**-0.5)
        self.val = weight(g, d, k, scale=d**-0.5)
        self.out = weight(h, k, d, scale=0.28 * d**-0.5)
        self.a = nn.Parameter(torch.ones(d))
        self.b = nn.Parameter(torch.ones(d))
        self.up = weight(d, f, scale=d**-0.5)
        self.down = weight(f, d, scale=0.28 * f**-0.5)
        self.gain = nn.Parameter(torch.ones(d))
        self.word = weight(d, v, scale=0.14)
        self.pointer = weight(d, d, scale=0.12)
        self.register_buffer("ix", torch.arange(h) // (h // g), persistent=False)
        self.register_buffer(
            "visible", torch.ones(n, n, dtype=torch.bool).tril(), persistent=False
        )

    def forward(self, ids, loops=None):
        """Return unmasked word and copy logits at every position of a batch."""
        n = ids.shape[1]
        if n < 9 or n > self.config["n"]:
            raise ValueError("Expected a complete graph prefix and at most n positions")
        x = self.token[ids] + self.position[:n]
        evidence = x[:, :9]
        mask = self.visible[:n, :n] & (ids != PAD)[:, None, None, :]
        d = (self.config["d"],)
        for _ in range(self.config["loops"] if loops is None else loops):
            z = F.rms_norm(x, d, self.a, 1e-6).unsqueeze(1)
            q = z @ self.q
            key = (z @ self.key).index_select(1, self.ix)
            val = (z @ self.val).index_select(1, self.ix)
            heads = F.scaled_dot_product_attention(q, key, val, attn_mask=mask)
            y = x + (heads @ self.out).sum(1)
            x = y + F.relu(F.rms_norm(y, d, self.b, 1e-6) @ self.up) @ self.down
        z = F.rms_norm(x, d, self.gain, 1e-6)
        return z @ self.word, (z @ self.pointer) @ evidence.transpose(1, 2)

    def logits(self, ids, loops=None):
        """Concatenate to a single categorical distribution over words and pointers."""
        word, copy = self(ids, loops)
        copy = copy.masked_fill((ids[:, :9] == PAD).unsqueeze(1), -torch.inf)
        return torch.cat([word, copy], dim=-1)
