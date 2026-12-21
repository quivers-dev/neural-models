// Run with node tests/test_model.mjs from demos/generation.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {generate, neighborhood, relations, verify} from "../model.js";

const read = name => JSON.parse(readFileSync(new URL("../" + name, import.meta.url)));
const weights = read("weights.json");
const graph = read("graph.json");
assert.deepEqual(Object.keys(relations), weights.types);
assert.deepEqual(graph.counts.byType, weights.counts);

// The grammar has a unique property at every leaf. Sampling cannot stop
// early on the prefix of a longer phrase in the same slot.
for (const [slot] of Object.values(weights.lexicon)) {
  const phrases = Object.values(weights.lexicon).filter(row => row[0] === slot)
    .flatMap(row => row.slice(1));
  for (const phrase of phrases) {
    assert.equal(phrases.filter(p => (p + " ").startsWith(phrase + " ")).length, 1);
    for (const word of phrase.split(" ")) assert.ok(weights.vocabulary.includes(word));
  }
}

// Two different properties, a parallel statement of the same property, a
// reversed statement and an article link. Only exact, directed triples count.
const edge = (id, type, source = "a", target = "b") => ({id, source, target, type});
const tiny = {
  nodes: [{id: "a", label: "A"}, {id: "b", label: "B"}],
  edges: [edge("one", "P287"), edge("two", "P178"), edge("three", "P287"),
    edge("four", "P287", "b", "a"), edge("five", "link")],
};
const claim = {...tiny.edges[0], expected: "three"};
assert.equal(verify(claim, tiny.edges).id, "three");
assert.equal(verify(claim, tiny.edges.slice(0, 2)).id, "one");
assert.equal(verify(claim, [tiny.edges[1], ...tiny.edges.slice(3)]), undefined);
const small = masked => generate(tiny, weights, {id: "a", focus: "three", masked});
assert.equal(small([]).edges[0].id, "three");
assert.equal(small(["three"]).edges[0].id, "one");
const masked = small(["one", "three"]);
assert.equal(masked.edges[0].id, "two");
assert.ok(masked.claims.every(c => c.type !== "P287"));
const link = small(["one", "two", "three"]);
assert.equal(link.claims[0].edge, "five");
assert.match(link.text, /^The Wikipedia article on A /);
const empty = small(["one", "two", "three", "five"]);
assert.equal(empty.text, "");
assert.equal(empty.claims.length + empty.tokens.length + empty.edges.length, 0);

// Force the sequence "was developed by" even when only the designer
// statement survives. Five unsupported samples must yield an abstention.
const forced = structuredClone(weights);
for (const key of ["E1", "E2", "E3"]) {
  for (const row of forced[key]) row[0] = 1;
}
for (const row of forced.projection) row[0] = 0;
for (const row of forced.output) row.fill(0);
for (const word of ["was", "developed"]) forced.output[0][weights.vocabulary.indexOf(word)] = 1000;
const unsupported = generate(tiny, forced, {id: "a", masked: ["two", "five"]});
assert.ok(unsupported.candidates.every(c => c.text === "A was developed by B." && !c.score));
assert.equal(unsupported.text, "");
const duplicate = generate(tiny, forced, {id: "a", masked: ["five"]});
assert.equal(duplicate.candidates[0].claims.length, 2);
assert.equal(duplicate.text, "A was developed by B.");
assert.equal(duplicate.claims[0].edge, "two");

const names = new Map(graph.nodes.map(n => [n.id, n.label]));
const languages = graph.nodes.filter(n => n.language);
assert.equal(languages.length, graph.counts.languages);
assert.ok(languages.length > 0);
for (const [seed, {id}] of languages.entries()) {
  const available = neighborhood(graph, id);
  const depth = 1 + seed % 2;
  const result = generate(graph, weights, {id, seed, depth});
  const scores = result.candidates.map(c => c.score);
  assert.equal(scores.length, 5);
  assert.equal(result.winner, scores.indexOf(Math.max(...scores)));
  assert.equal(result.claims.length, result.score);
  assert.equal(result.score, scores[result.winner]);
  assert.ok(result.claims.every(c => c.supported));

  for (const {text, claims, tokens} of [...result.candidates, result]) {
    claims.forEach((c, i) => {
      assert.equal(text.slice(c.start, c.end), c.text);
      assert.equal(text.slice(c.targetStart, c.targetEnd), names.get(c.target));
      const exact = e => e.source === c.source && e.target === c.target && e.type === c.type;
      assert.equal(c.supported, available.some(exact));
      if (c.supported) assert.ok(available.some(e => e.id === c.edge && exact(e)));
      else assert.equal(c.edge, null);
      const words = tokens.filter(t => t.claim === i).map(t => t.word);
      assert.ok(weights.lexicon[c.type].slice(1).includes(words.join(" ")));
    });
    for (const t of tokens) {
      assert.equal(text.slice(t.start, t.end), t.word);
      assert.equal(t.p, t.top.find(x => x.word === t.word).p);
      assert.ok(Math.abs(t.top.reduce((sum, x) => sum + x.p, 0) - 1) < 1e-12);
    }
  }
}

// Changing the depth or gate can change an actual sampled continuation.
// Checking the same draw preserves its raw first candidate.
const subject = {id: "Q15777", mode: "graph"};
const designer = neighborhood(graph, subject.id).find(e => e.type === "P287");
const developer = neighborhood(graph, subject.id)
  .find(e => e.type === "P178" && e.target === designer.target);
assert.ok(developer);
const run = (seed, opts = {}) => generate(graph, weights, {...subject, seed, ...opts});
const baseline = run(1, {focus: designer.id});
const changed = run(1, {focus: developer.id});
assert.deepEqual(baseline.edges.slice(1), changed.edges.slice(1));
assert.deepEqual(baseline.tokens[0].input.allowed, changed.tokens[0].input.allowed);
assert.notDeepEqual(baseline.tokens[0].initial, changed.tokens[0].initial);
const seeds = Array.from({length: 64}, (_, i) => i);
assert.ok(seeds.some(i => run(i).text !== run(i, {depth: 1}).text));
assert.ok(seeds.some(i => run(i).text !== run(i, {mode: "plain"}).text));
assert.deepEqual(run(1).candidates[0], run(1, {mode: "checked"}).candidates[0]);
assert.deepEqual(run(1), run(1));
