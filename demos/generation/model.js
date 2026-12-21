// MIT License. Copyright (c) Aaron Steven White.
// The browser runs the word model directly. The same parameters and inputs
// can be sent to the native QVR client to compare a decoder step.
export const relations = {
  P287: "designed by", P571: "inception", P737: "influenced by",
  P178: "developed by", P3966: "programming paradigm", P277: "implemented in",
  P144: "based on", P170: "created by", P61: "invented by", P155: "follows",
  P156: "followed by", P943: "programmed by", P577: "published in",
  P1195: "file extension", P275: "license", P366: "use", P123: "published by",
  P31: "instance of", P279: "subclass of", link: "Wikipedia article links to",
};

const priority = Object.keys(relations);
export function neighborhood(graph, id) {
  return graph.edges
    .filter(e => e.source === id && Object.hasOwn(relations, e.type))
    .sort((a, b) => priority.indexOf(a.type) - priority.indexOf(b.type));
}

function retrieve(available, focus) {
  // Use at most one statement per property. Prefer distinct targets so
  // switching from designer to developer can leave later sentences intact.
  const first = available.find(e => e.id === focus);
  const ordered = first ? [first, ...available] : available;
  const selected = [];
  for (const distinct of [true, false]) {
    for (const edge of ordered) {
      if (distinct && selected.some(e => e.target === edge.target)) continue;
      if (!selected.some(e => e.type === edge.type)) selected.push(edge);
      if (selected.length === 3) return selected;
    }
  }
  return selected;
}

function dot(x, y) {
  return x.reduce((total, v, i) => total + v * y[i], 0);
}

function product(x, matrix) {
  return matrix[0].map((_, j) => x.reduce((sum, v, i) => sum + v * matrix[i][j], 0));
}

function softmax(scores) {
  const max = Math.max(...scores);
  const mass = scores.map(x => Math.exp(x - max));
  const total = mass.reduce((a, b) => a + b, 0);
  return mass.map(x => x / total);
}

export function step(weights, input) {
  const { E1, E2, E3, W, output, projection, scores, vocabulary } = weights;
  const { history: [x, y, z], relation, conditioned, allowed } = input;
  const rows = [E1[x], E2[y], E3[z]];
  const attention = softmax(rows.map(row => dot(rows[0], row) / Math.sqrt(row.length)));
  const gate = conditioned ? 1 / (1 + Math.exp(-scores[relation])) : 0;
  const initial = product(attention, rows).map((v, i) => v + gate * projection[relation][i]);
  let h = initial;
  const passes = [];
  for (let pass = 0; pass < 2; pass++) {
    const update = product(h, W);
    h = h.map((v, i) => v + Math.max(0, update[i]));
    const logits = product(h, output);
    const ps = softmax(allowed.map(id => logits[id]));
    const top = allowed.map((id, i) => ({word: vocabulary[id], p: ps[i]}))
      .sort((a, b) => b.p - a.p);
    passes.push({h, logits, top});
  }
  return {rows, attention, initial, gate, passes, top: passes[input.passes - 1].top};
}

function randomStream(seed) {
  // Mulberry32. Replaying a seed holds the source of sampling noise fixed.
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let x = Math.imul(seed ^ seed >>> 15, 1 | seed);
    x ^= x + Math.imul(x ^ x >>> 7, x | 61);
    return ((x ^ x >>> 14) >>> 0) / 4294967296;
  };
}

function sample(top, random) {
  let draw = random();
  for (const item of top) {
    draw -= item.p;
    if (draw < 0) return item;
  }
  return top.at(-1);
}

function phrase(weights, requested, depth, conditioned, random) {
  const {lexicon, types, vocabulary} = weights;
  const slot = lexicon[requested][0];
  let options = types.filter(type => lexicon[type][0] === slot)
    .flatMap(type => lexicon[type].slice(1).map(text => ({type, words: text.split(" ")})));
  // All realizations for a slot are prefix-free. The mask depends on the
  // slot and sampled words. It cannot see whether a statement will pass.
  let history = [1, 0, 0];  // <subject>, <bos>, <bos> in most-recent-first order
  const tokens = [];
  while (options[0].words.length > tokens.length) {
    const i = tokens.length;
    const allowed = [...new Set(options.map(o => vocabulary.indexOf(o.words[i])))];
    const input = {history, relation: types.indexOf(requested), conditioned, allowed, passes: depth};
    const trace = step(weights, input);
    const {word, p} = sample(trace.top, random);
    tokens.push({word, p, input, ...trace});
    options = options.filter(o => o.words[i] === word);
    history = [vocabulary.indexOf(word), ...history.slice(0, 2)];
  }
  return {type: options[0].type, tokens};
}

export function verify(claim, available) {
  const matches = e => e.source === claim.source && e.type === claim.type && e.target === claim.target;
  // Preserve the selected statement's provenance if two IDs assert the same triple.
  return available.find(e => e.id === claim.expected && matches(e)) ?? available.find(matches);
}

function render(generated, labels, checked = false) {
  let text = "", logp = 0;
  const claims = [], tokens = [], supported = new Set();
  for (const {claim, words} of generated) {
    const {source, target, type} = claim;
    const key = JSON.stringify([source, type, target]);
    if (checked && (!claim.supported || supported.has(key))) continue;
    if (claim.supported) supported.add(key);
    if (text) text += " ";
    const start = text.length;
    // Copy the arguments. The model generates only the intervening words.
    const subject = labels.get(source);
    if (type === "link") text += "The Wikipedia article on " + subject;
    else text += claims.length && claims.at(-1).type !== "link" ? "It" : subject;
    for (const token of words) {
      text += " ";
      const pos = text.length;
      text += token.word;
      tokens.push({...token, claim: claims.length, start: pos, end: text.length});
      logp += Math.log(token.p);
    }
    text += " ";
    const quoted = ["P31", "P279", "P1195"].includes(type);
    if (quoted) text += "“";
    const targetStart = text.length;
    text += labels.get(target);
    const targetEnd = text.length;
    if (quoted) text += "”";
    if (!text.endsWith(".")) text += ".";
    claims.push({...claim, start, end: text.length, text: text.slice(start), targetStart, targetEnd});
  }
  return {text, claims, tokens, logp, score: supported.size};
}

export function generate(graph, weights, {
  id, seed = 1, depth = 2, mode = "checked", masked = [], focus = null,
}) {
  if (![1, 2].includes(depth) || !["plain", "graph", "checked"].includes(mode)) {
    throw new RangeError("Choose one or two passes and plain, graph, or checked mode.");
  }
  const hidden = new Set(masked);
  const available = neighborhood(graph, id).filter(e => !hidden.has(e.id));
  const edges = retrieve(available, focus);
  const labels = new Map(graph.nodes.map(n => [n.id, n.label]));
  const random = randomStream(seed);
  const checked = mode === "checked";
  const trials = Array.from({length: checked ? 5 : 1}, () =>
    edges.map(({source, target, type: requested, id: expected}) => {
      const {type, tokens} = phrase(weights, requested, depth, mode !== "plain", random);
      const claim = {source, target, type, expected};
      const match = verify(claim, available);
      claim.edge = match?.id ?? null;
      claim.supported = Boolean(match);
      return {claim, words: tokens};
    }));
  const candidates = trials.map(trial => render(trial, labels));
  // Rank by the number of distinct supported facts. Sample order
  // breaks ties. Keep original candidates for inspection before filtering.
  let winner = 0;
  candidates.forEach(({score}, i) => {
    if (score > candidates[winner].score) winner = i;
  });
  return {...render(trials[winner], labels, checked), candidates, edges, winner};
}
