const { traceAttention, policy } = require("./attention.js");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const text = fs.readFileSync(__dirname + "/model.js", "utf8");
const model = JSON.parse(
  text.slice("const trained = ".length).trim().slice(0, -1),
);
const { edges } = model.facts;
const source = fs.readFileSync(__dirname + "/../../examples/solver/src/solver/wikipedia.qvr.md", "utf8");
const code = source.split("```qvr\n").slice(1).map(s => s.split("```")[0].trim()).join("\n\n");
assert.equal(model.code, code);
assert.deepEqual(model.facts, require("./facts.json"));
// Keep this exhaustive reference independent of the model, including its masks.
function routes(edges, enabled, limit) {
  const found = [];
  let mass = 0;
  function visit(node, path, p) {
    if (node === 7) {
      found.push(path);
      mass += p;
      return;
    }
    if (path.length >= limit) return;
    const options = edges
      .map((_, i) => i)
      .filter((i) => enabled[i] && edges[i][0] === node);
    for (const i of options)
      visit(edges[i][1], [...path, i], p / options.length);
  }
  visit(0, [], 1);
  return { found, mass };
}

assert.equal(model.certificates.length, 1 << edges.length);
for (const [mask, proof] of model.certificates.entries()) {
  const enabled = edges.map((_, i) => Boolean(mask & (1 << i)));
  const expected = routes(edges, enabled, 6);
  assert.deepEqual(proof.found, expected.found);
  assert.ok(Math.abs(proof.mass - expected.mass) < 1e-10);
}
console.log(model.certificates.length, "sets of QVR paths checked");
const { probes, decisions } = require("./checks.json");
let worst = 0,
  total = 0;
for (const { disable, count, step, result, reachable, attention } of probes) {
  const visible = edges.map((_, i) => disable !== i);
  const { mass } = routes(edges, visible, count);
  assert.ok(Math.abs(mass - reachable) < 1e-10);
  for (const [i, expected] of result.entries()) {
    const last = traceAttention(
      model.frames[step],
      edges,
      visible,
      i,
      count,
    ).at(-1);
    assert.ok(Math.abs(last.weights.reduce((x, y) => x + y) - 1) < 1e-12);
    if (disable >= 0) assert.equal(last.weights[disable], 0);
    attention[i].forEach((x, j) => {
      worst = Math.max(worst, Math.abs(x - last.weights[j]));
    });
    expected.forEach((x, j) => {
      worst = Math.max(worst, Math.abs(x - last.state[j]));
    });
    total++;
  }
}
assert.ok(worst < 1e-9, "Maximum state difference " + worst);
console.log(
  total,
  "QVR states checked, maximum error",
  worst,
  probes.length,
  "path-mass checks",
);
for (const { mask, scores, mass } of decisions) {
  const enabled = edges.map((_, i) => Boolean(mask & (1 << i)));
  const actual = policy(model, enabled, 40);
  scores.forEach((x, i) => assert.ok(Math.abs(x - actual.scores[i]) < 1e-9));
  const expected = model.certificates[mask].found.reduce(
    (sum, path) => sum + path.reduce((p, i) => p * actual.probabilities[i], 1),
    0,
  );
  assert.ok(Math.abs(expected - mass) < 1e-9);
  console.log(mask, actual.probabilities.slice(0, 2), expected);
}
// Independent enumeration over action identities, including parallel arrows.
const { actions } = model.facts;
let objectives = 0;
assert.equal(model.experiments.length, 1 << actions.length);
for (const [mask, experiment] of model.experiments.entries()) {
  const active = actions.filter((a) => mask & (1 << a.id));
  const visible = edges.map((_, i) => active.some((a) => a.pair === i));
  const { traces } = policy(model, visible, 40);
  const initial = [...model.coefficients, 0, 0, 0];
  function evaluate(w) {
    const found = [],
      mass = [];
    function visit(node, path, p) {
      if (node === 7) {
        found.push(path);
        mass.push(p);
        return;
      }
      if (path.length === 6) return;
      const choices = active.filter((a) => edges[a.pair][0] === node);
      const scores = choices.map((a) => {
        const target = edges[a.pair][1];
        return traces[target].reduce(
          (s, x, i) => s + x.state[7] * w[i],
          w[{ Article: 5, Headquarters: 6, HasPart: 7 }[a.kind]],
        );
      });
      const norm = scores.reduce((s, x) => s + Math.exp(x), 0);
      choices.forEach((a, i) =>
        visit(
          edges[a.pair][1],
          [...path, a.id],
          (p * Math.exp(scores[i])) / norm,
        ),
      );
    }
    visit(0, [], 1);
    return { found, mass };
  }
  const baseline = evaluate(initial);
  assert.deepEqual(baseline.found, experiment.paths);
  const near = (x, y, tol = 1e-9) =>
    assert.ok(Math.abs(x - y) < tol, mask + " " + x + " != " + y);
  baseline.mass.forEach((p, i) => near(p, experiment.prior[i]));
  assert.equal(
    experiment.steps.length,
    baseline.mass.length ? baseline.mass.length + 1 : 0,
  );
  for (const [index, step] of experiment.steps.entries()) {
    const loss = (w) => {
      const { mass } = evaluate(w);
      return -Math.log(
        index ? mass[index - 1] : mass.reduce((x, y) => x + y, 0),
      );
    };
    near(loss(initial), step.loss);
    const updated = initial.map((x, i) => {
      const shift = (delta) => initial.map((v, j) => v + (j === i ? delta : 0));
      near((loss(shift(1e-5)) - loss(shift(-1e-5))) / 2e-5, step.grad[i], 1e-6);
      return x - step.grad[i];
    });
    evaluate(updated).mass.forEach((p, i) => near(p, step.after[i]));
    objectives++;
  }
}
console.log(
  model.experiments.length,
  "typed graphs,",
  objectives,
  "losses, gradients and updates",
);
