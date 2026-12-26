// CPU inference for the tied decoder in decoder.qvr and model.py.
// All weights use row-major order. No phrase table or training data is loaded.
const PAD = 0,
  BOS = 1,
  UNK = 2,
  SUBJECT = 3,
  NAME = 4,
  PLAN = 5,
  OBJECT = 6,
  PROSE = 7,
  EOS = 8;

async function readJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not fetch ${url} (HTTP ${r.status})`);
  return r.json();
}

export async function loadModel(url = new URL("./learned/model.json", import.meta.url)) {
  return validateModel(await readJSON(url));
}

export function validateModel(m) {
  const { n, d, h, g, k, f, v, slots } = m.config;
  const key = [n, d, h, g, k, f, v, slots].join(",");
  const large = key === "96,192,6,2,32,512,4096,9";
  if (
    m.format !== "qvr-graph-lm/1" ||
    m.vocab.length !== v ||
    m.parameters > (large ? 2e6 : 50000) ||
    (!large && key !== "48,32,4,2,8,64,512,9")
  )
    throw new Error("Unsupported decoder");
  const expected = {
    token: [v, d],
    position: [n, d],
    q: [h, d, k],
    key: [g, d, k],
    val: [g, d, k],
    out: [h, k, d],
    a: [d],
    b: [d],
    gain: [d],
    up: [d, f],
    down: [f, d],
    pointer: [d, d],
    word: [d, v],
  };
  for (const [name, shape] of Object.entries(expected)) {
    const w = m.weights[name];
    if (
      m.shapes[name]?.join(",") !== shape.join(",") ||
      !Array.isArray(w) ||
      w.length !== shape.reduce((a, b) => a * b, 1) ||
      !w.every(Number.isFinite)
    )
      throw new Error(`Invalid parameter ${name}`);
    m.weights[name] = Float32Array.from(w);
  }
  if (
    m.config.loops !== (large ? 3 : 2) ||
    !Array.isArray(m.vocab) ||
    m.vocab.some((t) => typeof t !== "string" || t.length > 256) ||
    !Array.isArray(m.bridge) ||
    m.bridge.length > v ||
    !m.bridge.length ||
    m.bridge.some((i) => !Number.isInteger(i) || i < 0 || i >= v) ||
    m.vocab.slice(0, 9).join(" ") !==
      "<pad> <bos> <unk> <subject> <name> <plan> <object> <prose> <eos>" ||
    !["and", "."].every((t) => m.vocab.includes(t)) ||
    !Array.isArray(m.types) ||
    !m.types.every((t) => typeof t === "string" && m.vocab.includes("<" + t + ">")) ||
    m.parameters !==
      Object.values(expected).reduce((s, shape) => s + shape.reduce((a, b) => a * b, 1), 0)
  )
    throw new Error("Check vocabulary and decoder shapes");
  return m;
}

function dot(x, y) {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += x[i] * y[i];
  return s;
}

function product(x, w, n, offset = 0, out = new Float64Array(n)) {
  for (let j = 0; j < x.length; j++) {
    const a = x[j];
    for (let i = 0; i < n; i++) out[i] += a * w[offset++];
  }
  return out;
}

function rms(x, gain) {
  const scale = 1 / Math.sqrt(dot(x, x) / x.length + 1e-6);
  return x.map((v, i) => v * scale * gain[i]);
}

function softmax(scores, temp = 1) {
  const max = Math.max(...scores);
  if (!Number.isFinite(max)) throw new Error("No available decoder action");
  const p = scores.map((t) => Math.exp((t - max) / temp));
  const sum = p.reduce((a, b) => a + b, 0);
  return p.map((t) => t / sum);
}

export function forward(model, ids, loops = model.config.loops, blend) {
  const { d, h, g, k, f, n, v, slots } = model.config;
  const w = model.weights;
  if (
    ids.length < slots ||
    ids.length > n ||
    !Number.isInteger(loops) ||
    loops < 0 ||
    loops > 8 ||
    ids[0] === PAD ||
    ids.some((id) => !Number.isInteger(id) || id < 0 || id >= v)
  )
    throw new RangeError("Invalid prefix or decoder pass count");
  const input = Array.from(ids, (id, j) =>
    Float64Array.from({ length: d }, (_, i) => w.token[id * d + i] + w.position[j * d + i]),
  );
  function rotate(row, position) {
    if (model.rotation === undefined) return row;
    for (let i = 0; i < k; i += 2) {
      const angle = (position + model.rotation) * 10 ** (-i / 2);
      const a = row[i],
        b = row[i + 1];
      row[i] = Math.cos(angle) * a - Math.sin(angle) * b;
      row[i + 1] = Math.sin(angle) * a + Math.cos(angle) * b;
    }
    return row;
  }
  let x = input;
  const attention = [];
  for (let pass = 0; pass < loops; pass++) {
    const finalWeights = [];
    const z = x.map((row) => rms(row, w.a));
    const banks = Array.from({ length: g }, (_, i) => ({
      keys: z.map((a, s) => rotate(product(a, w.key, k, i * d * k), s)),
      values: z.map((a) => product(a, w.val, k, i * d * k)),
    }));
    x = z.map((a, t) => {
      const y = x[t].slice();
      for (let j = 0; j < h; j++) {
        const { keys, values } = banks[model.assignment?.[j] ?? Math.floor((j * g) / h)];
        const q = rotate(product(a, w.q, k, j * d * k), t);
        const scores = [];
        for (let s = 0; s <= t; s++)
          scores.push(ids[s] === PAD ? -Infinity : dot(q, keys[s]) / Math.sqrt(k));
        const p = softmax(scores);
        if (t === z.length - 1) finalWeights.push(p);
        const head = new Float64Array(k);
        for (let s = 0; s <= t; s++) {
          for (let i = 0; i < k; i++) head[i] += p[s] * values[s][i];
        }
        product(head, w.out, d, j * k * d, y);
      }
      const hidden = product(rms(y, w.b), w.up, f);
      for (let i = 0; i < f; i++) hidden[i] = Math.max(0, hidden[i]);
      return product(hidden, w.down, d, 0, y);
    });
    attention.push(finalWeights);
    if (pass === 0 && blend !== undefined)
      x = x.map((row, t) => row.map((a, i) => (1 - blend) * input[t][i] + blend * a));
  }
  const u = rms(x[x.length - 1], w.gain);
  const pointer = product(u, w.pointer, d);
  return {
    word: Array.from(product(u, w.word, v)),
    copy: input.slice(0, slots).map((e) => dot(pointer, e)),
    state: u,
    graph: input.slice(0, slots),
    attention,
  };
}

// For the two-way loss in decoder.qvr the gradient of the pointer
// matrix is an outer product. Leave all checkpoint arrays untouched.
export function teach(model, target, rate) {
  const ids = [
    SUBJECT,
    model.vocab.indexOf("<P287>"),
    model.vocab.indexOf("<P178>"),
    0,
    0,
    0,
    0,
    0,
    0,
    BOS,
    NAME,
    PLAN,
  ];
  const flipped = [SUBJECT, ids[2], ids[1], ...ids.slice(3)];
  const { state, graph, copy } = forward(model, ids);
  const before = softmax(copy.slice(1, 3));
  const pointer = model.weights.pointer.slice(),
    d = model.config.d;
  const residual = before[0] - (target === 0 ? 1 : 0);
  for (let i = 0; i < d; i++)
    for (let j = 0; j < d; j++) {
      pointer[i * d + j] -= rate * state[i] * residual * (graph[1][j] - graph[2][j]);
    }
  const updated = { ...model, weights: { ...model.weights, pointer } };
  return {
    loss: -Math.log(before[target]),
    before,
    after: softmax(forward(updated, ids).copy.slice(1, 3)),
    reverseBefore: softmax(forward(model, flipped).copy.slice(1, 3).reverse()),
    reverse: softmax(forward(updated, flipped).copy.slice(1, 3).reverse()),
  };
}

function maskScores(raw, ids) {
  return raw.word.concat(raw.copy.map((x, i) => (ids[i] === PAD ? -Infinity : x)));
}

export function predict(model, ids, loops = model.config.loops) {
  return softmax(maskScores(forward(model, ids, loops), ids));
}

export async function verifyParity(
  model,
  fixtureUrl = new URL("./learned/parity.json", import.meta.url),
) {
  const f = fixtureUrl?.ids ? fixtureUrl : await readJSON(fixtureUrl);
  let maxError = 0,
    checked = 0;
  for (let i = model.config.slots - 1; i < f.ids.length; i++) {
    const raw = forward(model, f.ids.slice(0, i + 1), f.loops);
    for (const key of ["word", "copy"]) {
      if (raw[key].length !== f[key][i].length) throw new Error("Incompatible parity fixture");
      for (let j = 0; j < raw[key].length; j++) {
        maxError = Math.max(maxError, Math.abs(raw[key][j] - f[key][i][j]));
        checked++;
      }
    }
  }
  if (!(maxError <= 1e-4) || !checked) throw new Error(`Logit mismatch ${maxError}`);
  return { ok: true, maxError, checked };
}

function randomFrom(seed) {
  let state = Number(seed) >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

// Keep pre-constraint scores so the inspector can separate an intervention
// from the model's own preference. A zero temperature uses greedy decoding
// and displays the untempered probabilities over the allowed set.
function session(model, options, slots) {
  const {
    vocab,
    config: { v },
  } = model;
  const { loops = model.config.loops, temperature = 0, seed = 1, onStep } = options;
  if (!Number.isFinite(temperature) || temperature < 0) throw new RangeError("Invalid temperature");
  const random = randomFrom(seed);
  const steps = [],
    tokens = [],
    claims = [];
  let text = "";
  const display = (id) => (id < v ? vocab[id] : slots[id - v].label);
  const { route = "fixed", mass = 0.5 } = options;
  if (
    !["fixed", "answers", "hidden"].includes(route) ||
    !Number.isFinite(mass) ||
    mass < 0 ||
    mass > 1
  )
    throw new RangeError("Invalid handler or branch weight");
  function draw(ids, allowed, kind) {
    const raw = forward(
      model,
      ids,
      route === "fixed" ? loops : 2,
      route === "hidden" ? mass : undefined,
    );
    const scores = maskScores(raw, ids);
    const short = route === "answers" ? maskScores(forward(model, ids, 1), ids) : undefined;
    // The continuation includes the action mask. Normalize on each
    // branch before combining, including when tempering a distribution.
    function marginal(indices, temp = 1) {
      const deep = softmax(
        indices.map((i) => scores[i]),
        temp,
      );
      if (!short) return deep;
      const shallow = softmax(
        indices.map((i) => short[i]),
        temp,
      );
      return deep.map((x, i) => (1 - mass) * shallow[i] + mass * x);
    }
    const probs = marginal(allowed, temperature || 1);
    const base = marginal(scores.map((_, i) => i));
    const top = allowed.map((id, i) => ({
      id,
      token: display(id),
      probability: probs[i],
      rawProbability: base[id],
    }));
    top.sort((a, b) => b.probability - a.probability);
    let chosen = top[0];
    if (temperature > 0) {
      let u = random();
      for (const c of top) {
        u -= c.probability;
        if (u < 0) {
          chosen = c;
          break;
        }
      }
    }
    const pointers = slots.map((s, i) => ({
      slot: i,
      edgeId: s.id ?? null,
      label: s.label,
      type: s.type ?? null,
      probability: base[v + i],
      allowedProbability: probs[allowed.indexOf(v + i)] ?? 0,
      logit: raw.copy[i],
    }));
    const step = {
      ...chosen,
      kind: kind === "word" && chosen.id >= v ? "copy" : kind,
      slot: chosen.id >= v ? chosen.id - v : null,
      top: top.slice(0, 5),
      pointers,
      loops,
      temperature,
      ids: [...ids],
      allowed: [...allowed],
      history: ids.map((i) => vocab[i]),
      attention: raw.attention,
    };
    if (kind !== "plan" && chosen.id !== EOS) {
      const token = chosen.token === "wikipedia" ? "Wikipedia" : chosen.token;
      if (text && !/^[.,!?)]+$/.test(token) && !text.endsWith("(")) text += " ";
      step.start = text.length;
      text += token;
      step.end = text.length;
      tokens.push(token);
    }
    steps.push(step);
    onStep?.(step);
    return step;
  }
  return { draw, claims, result: () => ({ text, tokens, claims, steps }) };
}

export function generate(model, subject, edges, options = {}) {
  const {
    config: { v },
    vocab,
  } = model;
  const { clauses = 2, firstEdgeId } = options;
  if (!subject?.id || !subject.label || !Number.isInteger(clauses) || clauses < 1 || clauses > 2)
    throw new Error("Expected a labelled subject and one or two clauses");
  const active = edges.slice(0, 8);
  if (
    new Set(active.map((e) => e.id)).size !== active.length ||
    active.some(
      (e) =>
        !e.id || !e.target || !e.label || e.source !== subject.id || !model.types.includes(e.type),
    )
  )
    throw new Error(
      "Every active statement needs its own ID, direction, type, target and target label",
    );
  const slots = [{ label: subject.label }, ...active];
  const s = session(model, options, slots);
  if (!active.length) return { ...s.result(), reason: "no-evidence" };
  const tags = active.map((e) => vocab.indexOf(`<${e.type}>`));
  const ids = [SUBJECT, ...tags, ...Array(8 - tags.length).fill(PAD), BOS];
  s.draw(ids, [v], "copy");
  ids.push(NAME);
  let available = active.map((_, i) => i + 1);
  const words = model.bridge.filter((i) => ![".", ",", "and", "it"].includes(vocab[i]));
  for (let c = 0; c < clauses && available.length; c++) {
    ids.push(PLAN);
    let allowed = available;
    if (c === 0 && firstEdgeId != null) {
      allowed = available.filter((i) => slots[i].id === firstEdgeId);
      if (!allowed.length) throw new Error("Selected statement is outside the active prefix");
    }
    const plan = s.draw(
      ids,
      allowed.map((i) => v + i),
      "plan",
    );
    const i = plan.slot,
      edge = slots[i];
    ids.push(tags[i - 1]);
    const phrase = [];
    let last;
    for (let n = 0; n <= 8; n++) {
      const permitted = n === 0 ? words : n === 8 ? [v + i] : [...words, v + i];
      last = s.draw(ids, permitted, "word");
      if (last.kind === "copy") break;
      phrase.push(last.token);
      ids.push(last.id);
    }
    s.claims.push({
      edgeId: edge.id,
      source: subject.id,
      type: edge.type,
      target: edge.target,
      label: edge.label,
      url: edge.url,
      start: last.start,
      end: last.end,
      slot: i,
      phrase: phrase.join(" "),
      probability: plan.probability,
    });
    // Prefer a distinct predicate for the next clause. A parallel edge can
    // still be selected first by ID. The prefix retains every occurrence.
    available = available.filter((j) => slots[j].type !== edge.type);
    ids.push(OBJECT);
    const join = vocab.indexOf(c + 1 < clauses && available.length ? "and" : ".");
    s.draw(ids, [join], "word");
    ids.push(join);
  }
  return s.result();
}

export function continueText(model, prompt = "", options = {}) {
  const { tokens = 24 } = options;
  const {
    config: { n },
    vocab,
  } = model;
  const source = prompt.toLowerCase().match(/[a-z0-9]+(?:['-][a-z0-9]+)*|[.,!?()\-]/g) ?? [];
  const history = source.map((t) => (vocab.indexOf(t) === -1 ? UNK : vocab.indexOf(t)));
  const allowed = vocab.flatMap((t, i) => (!t.startsWith("<") || i === EOS ? [i] : []));
  const s = session(model, options, []);
  for (let i = 0; i < Math.min(tokens, 64); i++) {
    const ids = [PROSE, ...Array(8).fill(PAD), BOS, ...history.slice(10 - n)];
    const next = s.draw(ids, allowed, "plain");
    if (next.id === EOS) break;
    history.push(next.id);
  }
  return { ...s.result(), prompt };
}
