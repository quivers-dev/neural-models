import { generate, step, neighborhood, relations } from "./model.js";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const esc = (text) =>
  String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const pct = (p) =>
  p === 1 ? "100%" : p > 0.999 ? ">99.9%" : p < 0.001 ? "<0.1%" : (p * 100).toFixed(1) + "%";
const native = document.documentElement.hasAttribute("data-native");
const C = "Q15777";
const seed = 52;
let graph, weights, source, nodes, edges;

const dataDialog = $("data-notes");
$("show-data").onclick = () => {
  dataDialog.showModal();
  dataDialog.scrollTop = 0;
};
dataDialog.addEventListener("close", () => $("show-data").focus({ preventScroll: true }));
let backdrop = false;
dataDialog.addEventListener("pointerdown", (e) => {
  backdrop = e.target === dataDialog;
});
dataDialog.addEventListener("click", (e) => {
  if (backdrop && e.target === dataDialog) dataDialog.close();
  backdrop = false;
});

async function load(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(path);
  return path.endsWith(".json") ? response.json() : response.text();
}

// Each excerpt comes directly from a fenced block of the checked client.
// At the call site, display the selected value of the argument 'passes'.
const snippets = {
  imports: [["import attention", "import reasoning.verification"]],
  types: [["family Table", "family Scores"]],
  predict: [["let logits <-", "return {attention="]],
  signature: [["family Prediction", "export define predict"]],
  gate: [["let score =", "let x = context"]],
  mask: [["define attend", "A.weights[1,3]"]],
  rows: [["let rows =", "let context = matmul"]],
  read: [["instance weights", "update(x, w)"]],
  repeat: [
    ["define loop", "D.fold_left["],
    ["let h <- loop", "let h <- loop"],
  ],
  testLoop: [["define repeated", "expect repeated(2)"]],
  unroll: [["export define two_pass", "L.readout[1,16,64]"]],
  normalized: [["export define distribution", "A.weights[1,64](logits, mask)"]],
  claim: [["family Claim", "V.verify[Claim]"]],
  check: [["where", "return V.Rejected"]],
  continuation: [["export program word", "continuation[1]"]],
  testClaim: [["define example", 'expect example("b"']],
};
function highlight(text) {
  return text
    .split(/(\b[\w.]+\b)/)
    .map((part) => {
      if (
        /^(let|family|define|export|return|if|then|else|with|handle|perform|instance|where|import|as|in|test|expect|case|view|theory|sorts|operations|equations|reduct|model|along|of|meta|functor|interface|judgment|rule|deduction|interpret|effect|resume|resumes|handler|syntax|axiom|program|observe|marginalize|object)$/.test(
          part,
        )
      )
        return `<span class="kw">${part}</span>`;
      if (/^[A-Z]/.test(part)) return `<span class="fn">${part}</span>`;
      if (/^(\d+(\.\d+)?|true|false)$/.test(part)) return `<span class="num">${part}</span>`;
      return esc(part);
    })
    .join("");
}
function renderSource() {
  const blocks = source.replaceAll("\r\n", "\n").split(/```qvr\n|```/);
  const lines = blocks
    .filter((_, i) => i % 2)
    .join("\n")
    .split("\n");
  for (const box of all("[data-code]")) {
    const text = snippets[box.dataset.code]
      .map(([start, end]) => {
        const after = box.dataset.code === "check"
          ? lines.findIndex((line) => line.trim().startsWith("V.verify[Claim]"))
          : -1;
        const first = lines.findIndex((line, i) => i > after && line.trim().startsWith(start));
        const last = lines.findIndex((line, i) => i >= first && line.trim().startsWith(end));
        if (first < 0 || last < 0) throw new Error("Missing source excerpt " + start);
        const indent = lines[first].search(/\S/);
        return lines
          .slice(first, last + 1)
          .map((line) => line.slice(indent))
          .join("\n");
      })
      .join("\n\n");
    box.innerHTML = highlight(text).replace(
      "loop(x, w, passes)",
      "loop(x, w, <span data-depth>passes</span>)",
    );
  }
}
const primary = {
  scene: "predict",
  seed,
  depth: 2,
  gate: "P287",
  relation: "P287",
  token: 1,
  draft: null,
};
const tour = primary;
const small = matchMedia("(max-width: 820px)");
function button(data, text, active) {
  return `<button ${data} aria-pressed="${active}">${esc(text)}</button>`;
}
function markSpans(sample, spans, attr, index) {
  let cursor = 0,
    result = "";
  spans.forEach((span, i) => {
    result += esc(sample.text.slice(cursor, span.start));
    const data = `data-${attr}="${i}"` + (span.supported === false ? ' class="unsupported"' : "");
    result += button(data, sample.text.slice(span.start, span.end), index === i);
    cursor = span.end;
  });
  return result + esc(sample.text.slice(cursor));
}

// Ribbon thickness encodes probability. The highlighted endpoint is the
// sampled word, even when another continuation was more probable.
function fan(prefix, token) {
  const total = token.top.length * 40,
    mass = Math.min(total * 0.64, 105);
  let y = (total - mass) / 2;
  const shapes = token.top
    .map(({ word, p }, i) => {
      const width = mass * p,
        end = 40 * i + 20,
        half = Math.min(13, width / 2);
      const path = `M0 ${y} C90 ${y} 94 ${end - half} 180 ${end - half} L180 ${end + half} C94 ${end + half} 90 ${y + width} 0 ${y + width}Z`;
      y += width;
      const color = word === token.word ? "#3157c8" : "#a6bce3";
      return `<path d="${path}" fill="${color}" stroke="${color}" stroke-width="0.8"/>`;
    })
    .join("");
  return `<div class="fan">
    <span class="stem" data-region="prefix">${esc(prefix)}</span>
    <div class="ribbons" data-region="logits"><svg aria-hidden="true" viewBox="0 0 180 ${total}" preserveAspectRatio="none">${shapes}</svg></div>
    <ol>${token.top.map(({ word, p }) => `<li class="${word === token.word ? "chosen" : ""}"><span>${esc(word)}</span><b ${word === token.word ? 'data-region="options"' : ""}>${esc(pct(p))}</b></li>`).join("")}</ol>
  </div>`;
}
function compare(left, right, a, b, selected) {
  const rows = left
    .map(({ word, p }) => [word, p, right.find((r) => r.word === word).p])
    .sort((x, y) => Math.max(y[1], y[2]) - Math.max(x[1], x[2]))
    .slice(0, 4);
  return `<ol class="comparison"><li>Word<span>${a}</span><span>${b}</span></li>${rows
    .map(
      ([word, ...values]) =>
        `<li>${esc(word)}${values.map((p, i) => `<span><i class="${selected === i ? "selected" : ""}" style="width:${100 * p}%"></i><b>${esc(pct(p))}</b></span>`).join("")}</li>`,
    )
    .join("")}</ol>`;
}
// The scale stays fixed within a comparison. Bars above the midline
// represent positive coordinates and bars below it negative coordinates.
function vector(row, max) {
  return `<svg viewBox="0 0 160 30" role="img" aria-label="16 coordinates, ${row.map((v) => v.toFixed(2)).join(", ")}">
    <path stroke="#b4c4dd" d="M0 15H160"/>
    ${row
      .map((v, i) => {
        const height = (Math.abs(v) * 14) / max;
        return `<rect x="${10 * i + 1}" y="${v > 0 ? 15 - height : 15}" width="8" height="${height}" fill="${v > 0 ? "#3157c8" : "#933a2a"}"><title>${i + 1}. ${v.toFixed(3)}</title></rect>`;
      })
      .join("")}</svg>`;
}
function magnitude(...rows) {
  return Math.max(0.001, ...rows.flat().map(Math.abs));
}
function attention(token) {
  return `<div class="attention">${token.input.history
    .map((id, i) => {
      const name = id === 0 ? "Start" : id === 1 ? "Subject" : weights.vocabulary[id];
      const p = token.attention[i];
      return `<div data-region="row${i}">${esc(name)}${vector(token.rows[i], magnitude(...token.rows))}<i style="opacity:${p}"></i><strong data-region="mass${i}">${esc(pct(p))}</strong></div>`;
    })
    .reverse()
    .join("")}</div>`;
}
function scoreTable(sample, index) {
  return `<table><thead><tr><th>Paragraph</th><th>Log probability</th><th data-region="score">Supported</th></tr></thead><tbody>${sample.candidates
    .map(
      ({ logp, score, claims }, i) =>
        `<tr aria-selected="${i === index}"><td>${button('data-draft="' + i + '"', i === sample.winner ? i + 1 + " · chosen" : i + 1, index === i)}</td><td>${logp.toFixed(2)}</td><td>${score} of ${claims.length}</td></tr>`,
    )
    .join("")}</tbody></table>`;
}
function showStory(tour = primary, card = document.getElementById("model")) {
  const $ = (key) =>
    card.querySelector('[data-zone="' + key + '"]') || document.getElementById(key);
  const { scene, depth, gate } = tour;
  const checked = scene === "check",
    conditioned = scene !== "predict" && (scene !== "attend" || gate !== "off");
  const passes = ["repeat", "check"].includes(scene) ? depth : 2;
  const focus =
    scene === "attend" && tour.relation === "P178"
      ? $("developer").dataset.edge
      : $("designer").dataset.edge;
  const out = generate(graph, weights, {
    id: C,
    seed: tour.seed,
    focus,
    depth: passes,
    mode: checked ? "checked" : conditioned ? "graph" : "plain",
  });
  const draft = tour.draft ?? out.winner;
  const sample = checked ? out.candidates[draft] : out;
  const index = Math.min(tour.token, sample.tokens.length - 1),
    token = sample.tokens[index];
  const prefix = sample.text.slice(sample.claims[token.claim].start, token.start).trim();
  const title = {
    predict: "Without the relation",
    attend: "A relation as input",
    history: "Attention to the prefix",
    repeat: "A shared layer",
    check: "Five samples",
  };
  $("condition").textContent = title[scene];
  $("sample").innerHTML = checked
    ? markSpans(sample, sample.claims, "claim", tour.claim ?? 0)
    : markSpans(sample, sample.tokens, "token", index);
  $("sample").dataset.region = checked ? "claim" : "sample";
  card.reading = {
    token,
    passes,
    scene,
    weights,
    conditioned,
    relation: weights.types[token.input.relation],
    claim: sample.claims[tour.claim ?? 0],
  };
  let diagram, caption;
  if (scene === "predict") {
    const h = token.passes[passes - 1].h;
    diagram =
      fan(prefix, token) +
      `<div class="state" data-region="state">Decoder state ${vector(h, magnitude(h))}</div>`;
    caption = `The model chose ${token.word} (${pct(token.p)}). ${token.top.length === 1 ? "The grammar requires this word." : "A wider band means a more probable continuation."}`;
  } else if (scene === "attend") {
    const ungated = step(weights, { ...token.input, conditioned: false });
    const gated = step(weights, { ...token.input, conditioned: true });
    const relation = weights.types[token.input.relation];
    diagram = `<div class="switch"><span data-region="relation">Relation</span> ${[
      ["off", "None"],
      ["P287", "Designer"],
      ["P178", "Developer"],
    ]
      .map(([key, label]) => button('data-gate="' + key + '"', label, gate === key))
      .join("")}</div>
      <div class="gate-flow">
        <div class="gate-logit"><span data-region="scores">scores</span>[<span data-region="lookup">${relation}</span>] = <span data-region="score">${weights.scores[token.input.relation].toFixed(3)}</span> · <span data-region="conditioned">${conditioned ? "enabled" : "disabled"}</span></div>
        <div class="equation">hint = <span data-region="gate">${token.gate.toFixed(3)}</span> × <em data-region="projection">${esc(relations[relation])} vector</em><br>
        <span data-region="x">x</span> = <span data-region="context">context</span> + <span data-region="hint">hint</span></div>
      </div>
      ${compare(ungated.top, gated.top, "Gate off", "Gate on", +conditioned)}`;
    caption = `Next word after “${prefix}”, with the same names and grammar in both conditions.`;
  } else if (scene === "history") {
    diagram =
      attention(token) +
      `<div class="equation"><span data-region="context">weighted average</span> + relation vector × ${token.gate.toFixed(3)}</div>`;
    caption = `Attention before “${token.word}”. The model sees a subject symbol for the name, and start symbols fill any empty positions.`;
  } else if (scene === "repeat") {
    const states = [token.initial, ...token.passes.map((p) => p.h)],
      max = magnitude(...states);
    diagram = `<div class="switch" data-region="passes">Passes ${[1, 2].map((n) => button('data-passes="' + n + '"', n, n === depth)).join("")}</div>
      <div class="steps">${states
        .slice(0, depth + 1)
        .map(
          (h, i) =>
            `<div data-region="${i === 0 ? "input" : i === depth ? "state" : "intermediate"}">${i ? "Pass " + i : "Input"}${vector(h, max)}</div>`,
        )
        .join('<span data-region="transition">→</span>')}</div>
      ${compare(...token.passes.map((p) => p.top), "One pass", "Two passes", depth - 1)}`;
    caption = `Next word after “${prefix}”. The sampled text uses ${depth === 1 ? "one pass" : "two passes"}.`;
  } else {
    const claim = sample.claims[tour.claim ?? 0];
    diagram = scoreTable(out, draft);
    caption = `${claim.supported ? "The graph supports" : "No statement supports"} “${relations[claim.type]} ${nodes.get(claim.target).label}”. Select a sentence to check it.`;
  }
  $("illustration").innerHTML = diagram;
  for (const item of $("illustration").querySelectorAll(".gate-flow [data-region]")) {
    item.tabIndex = 0;
    item.setAttribute("role", "button");
    item.setAttribute(
      "aria-label",
      "Inspect " +
        ({ lookup: "relation", conditioned: "conditioned" }[item.dataset.region] ||
          item.dataset.region),
    );
  }
  $("caption").textContent = caption;
  const call = document.querySelector("[data-code=repeat] [data-depth]");
  if (!small.matches || scene === "repeat") call.textContent = String(depth);
}
function scene(name) {
  if (name === tour.scene) return;
  Object.assign(tour, { scene: name, claim: 0, token: 1, draft: null });
  showStory();
}
function restoreFocus(el) {
  if (el) el.focus({ preventScroll: true });
}
function setupStory() {
  const c = neighborhood(graph, C);
  const designer = c.find((e) => e.type === "P287");
  const developer = c.find((e) => e.type === "P178" && e.target === designer.target);
  for (const [id, e] of Object.entries({ designer, developer })) {
    $(id).href = e.url;
    $(id).dataset.edge = e.id;
  }
  const prompt = generate(graph, weights, { id: C, seed, mode: "plain" }).tokens[1].input;
  for (const conditioned of [false, true]) {
    const { p } = step(weights, { ...prompt, conditioned }).top.find((t) => t.word === "designed");
    $(conditioned ? "gated-p" : "plain-p").textContent = pct(p);
  }
  const original = $("model");
  const compact = new Map();
  function controls(figure, state) {
    const again = figure.querySelector("[data-zone=again]");
    again.disabled = false;
    figure.addEventListener("click", (e) => {
      const el = e.target.closest("button");
      if (!el) return;
      if (el === again) {
        Object.assign(state, { seed: state.seed + 1, token: 1, draft: null, claim: 0 });
        showStory(state, figure);
        return;
      }
      const [key, value] = Object.entries(el.dataset)[0];
      if (key === "passes") state.depth = Number(value);
      else if (key === "gate")
        Object.assign(state, {
          gate: value,
          relation: value === "off" ? state.relation : value,
          token: 1,
        });
      else state[key] = Number(value);
      showStory(state, figure);
      restoreFocus(figure.querySelector("[data-" + key + '="' + value + '"]'));
    });
  }
  for (const el of original.querySelectorAll("[id]")) el.dataset.zone = el.id;
  controls(original, tour);
  // A narrow reader can see the relevant illustration and the prose that
  // describes it in either scroll direction. Keep each experiment independent.
  function layout() {
    if (!small.matches) {
      for (const { figure } of compact.values()) figure.remove();
      original.hidden = false;
      showStory();
      update();
      return;
    }
    for (const lesson of lessons) {
      const scene = lesson.dataset.step;
      if (!compact.has(scene)) {
        const figure = original.cloneNode(true);
        figure.removeAttribute("id");
        figure.className = "inline-figure";
        figure.hidden = false;
        figure.setAttribute("aria-label", lesson.querySelector("h2").textContent);
        figure.querySelectorAll("[id]").forEach((e) => e.removeAttribute("id"));
        const state = {
          ...primary,
          scene,
          seed,
          depth: 2,
          gate: "P287",
          relation: "P287",
          token: 1,
          claim: 0,
          draft: null,
        };
        controls(figure, state);
        compact.set(scene, { figure, state });
      }
      const { figure, state } = compact.get(scene);
      lesson.querySelector("p").after(figure);
      showStory(state, figure);
    }
    original.hidden = true;
    for (const zone of ["sample", "illustration"]) $(zone).replaceChildren();
  }
  const lessons = all("[data-step]");
  function update() {
    if (small.matches) return;
    const threshold = innerHeight * 0.44;
    scene(
      (lessons.filter((s) => s.getBoundingClientRect().top <= threshold).at(-1) || lessons[0])
        .dataset.step,
    );
  }
  addEventListener("scroll", update, { passive: true });
  addEventListener("resize", update);
  small.addEventListener("change", layout);
  layout();
}

// The lab has its own controls so that scrolling back through the explanation
// never changes a reader's edits to the evidence.
const lab = { seed, masked: new Set(), focus: null, claim: 0, generation: 0 };
function evidence() {
  const item = lab.out.claims[lab.claim];
  $("native").hidden = !native || !item;
  $("result").textContent = "";
  lab.generation++;
  $("verify").disabled = false;
  if (!item) {
    $("citation").textContent = "";
    return;
  }
  const match = edges.get(item.edge),
    expected = edges.get(item.expected);
  const subject = nodes.get(item.source),
    target = nodes.get(item.target);
  const words = lab.out.tokens.filter((t) => t.claim === lab.claim);
  const token = words.find((t) => t.top.length > 1 && t.word !== "was") ?? words[0];
  const triple = `${subject.label} · ${relations[item.type]} · ${target.label}`;
  const verdict = match
    ? `<a target="_blank" rel="noopener" href="${esc(match.url)}">${match.type === "link" ? "Wikipedia article" : "Wikidata statement " + match.type}</a>`
    : '<span class="miss">No matching statement in the available evidence</span>';
  $("citation").innerHTML = `<p><strong>${esc(triple)}</strong></p><p>${verdict}</p>
    <p>The model chose <em>${esc(token.word)}</em> with probability ${esc(pct(token.p))}.${expected.type === item.type ? "" : ` The requested relation was <em>${esc(relations[expected.type])}</em>.`}</p>`;
  if (native) {
    $("verify").textContent = `Check “${token.word}” and the claim in QVR`;
    $("verify").onclick = () => verify(token, item, lab.generation);
  }
}
async function post(name, body) {
  const response = await fetch("api/" + name, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-QVR-Demo": "1" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error("QVR " + name);
  return response.json();
}
async function verify(token, item, generation) {
  $("verify").disabled = true;
  $("result").textContent = "Running the local QVR program…";
  try {
    const { source, target, type, expected } = item;
    const [trace, verdict] = await Promise.all([
      post("step", token.input),
      post("check", { source, target, type, expected, masked: [...lab.masked] }),
    ]);
    if (generation !== lab.generation) return;
    const p = trace.probabilities[weights.vocabulary.indexOf(token.word)];
    const agreed =
      Math.abs(p - token.p) < 1e-8 &&
      verdict.edge === item.edge &&
      verdict.supported === item.supported;
    $("result").textContent =
      `QVR gives “${token.word}” ${pct(p)} and finds ${verdict.supported ? "a matching statement" : "no match"}. ${agreed ? "Both results agree with the browser." : "Results differ from the browser."}`;
  } catch {
    if (generation === lab.generation)
      $("result").textContent =
        "The local QVR check failed. Confirm that serve.py is running, then try again.";
  } finally {
    if (generation === lab.generation) $("verify").disabled = false;
  }
}
function renderOutput() {
  $("output").innerHTML = lab.out.claims.length
    ? markSpans(lab.out, lab.out.claims, "sentence", lab.claim)
    : lab.out.edges.length
      ? "None of the five samples contains a supported claim."
      : "No evidence is available. Enable a statement or choose another subject.";
  evidence();
  const selected = lab.out.claims[lab.claim];
  all("#edges div").forEach((row, i) => {
    row.classList.toggle(
      "selected",
      lab.available[i].id === (selected?.edge ?? selected?.expected),
    );
  });
}
function generateLab() {
  const mode = $("mode").value;
  lab.claim = 0;
  lab.out = generate(graph, weights, {
    id: $("subject").value,
    seed: lab.seed,
    mode,
    depth: +$("depth").value,
    focus: lab.focus,
    masked: [...lab.masked],
  });
  const count = lab.available.length - lab.masked.size;
  $("facts").textContent = `${count} of ${lab.available.length} statements available`;
  $("all").hidden = mode !== "checked" || !lab.out.edges.length;
  $("drafts").innerHTML = lab.out.candidates
    .map(
      (c, i) =>
        `<p><strong>${i + 1}. ${c.score} supported${lab.out.winner === i ? " · chosen" : ""}</strong><br>${c.claims.map((s) => (s.supported ? esc(s.text) : `<s class="miss">${esc(s.text)}</s>`)).join(" ")}</p>`,
    )
    .join("");
  all("#edges input").forEach((input, i) => {
    input.checked = !lab.masked.has(lab.available[i].id);
    const btn = input.nextElementSibling;
    btn.setAttribute("aria-pressed", String(lab.out.edges[0]?.id === lab.available[i].id));
  });
  renderOutput();
}
function resetSubject() {
  lab.available = neighborhood(graph, $("subject").value);
  // Put parallel statements beside the initial designer statement so an
  // edit to one of them leaves the other visible. Retrieval order is fixed
  // by model.js and stays independent of the display order.
  const target = lab.available[0]?.target;
  lab.available.sort((a, b) => Number(b.target === target) - Number(a.target === target));
  lab.masked.clear();
  lab.focus = null;
  $("edges").innerHTML = lab.available
    .map((e, i) => {
      const name = esc(relations[e.type] + " " + nodes.get(e.target).label);
      return `<div><input type="checkbox" aria-label="Allow ${name}" data-index="${i}">
      <button data-index="${i}">${name}</button>
      <a href="${esc(e.url)}" target="_blank" rel="noopener" aria-label="Source for ${name}">${e.type === "link" ? "Article" : esc(e.type)}</a></div>`;
    })
    .join("");
  $("edges").scrollTop = 0;
  generateLab();
}
function setupLab() {
  const subjects = graph.nodes
    .filter((n) => n.language)
    .sort((a, b) => a.label.localeCompare(b.label, "en"));
  const counts = new Map();
  for (const { label } of subjects) counts.set(label, (counts.get(label) ?? 0) + 1);
  $("subject").replaceChildren(
    ...subjects.map((n) => {
      const title =
        counts.get(n.label) > 1
          ? (n.article?.replaceAll("_", " ") ?? n.label + " (" + n.id + ")")
          : n.label;
      return new Option(title, n.id, false, n.id === C);
    }),
  );
  $("subject").onchange = resetSubject;
  $("mode").onchange = $("depth").onchange = generateLab;
  $("edges").onchange = (e) => {
    const id = lab.available[e.target.dataset.index].id;
    if (e.target.checked) lab.masked.delete(id);
    else {
      lab.masked.add(id);
      if (lab.focus === id) lab.focus = null;
    }
    generateLab();
  };
  $("edges").onclick = (e) => {
    if (!e.target.matches("button")) return;
    lab.focus = lab.available[e.target.dataset.index].id;
    lab.masked.delete(lab.focus);
    generateLab();
  };
  $("output").onclick = (e) => {
    if (!e.target.matches("button")) return;
    lab.claim = +e.target.dataset.sentence;
    renderOutput();
    restoreFocus(document.querySelector("#output [aria-pressed=true]"));
    const row = document.querySelector("#edges .selected");
    if (row)
      $("edges").scrollTop +=
        row.getBoundingClientRect().top - $("edges").getBoundingClientRect().top - 48;
  };
  $("none").onclick = () => {
    lab.focus = null;
    lab.masked = new Set(lab.available.map((e) => e.id));
    generateLab();
  };
  $("restore").onclick = resetSubject;
  $("resample").onclick = () => {
    lab.seed++;
    generateLab();
  };
  resetSubject();
  $("index").href = "https://en.wikipedia.org/w/index.php?oldid=" + graph.listRevision;
  const {
    indexEntries,
    indexedItems,
    languages,
    edges: total,
    unresolvedClaims,
    byType,
  } = graph.counts;
  $("coverage").textContent =
    `Of ${indexEntries} entries in the English Wikipedia list of programming languages, the collector matched ${indexedItems} items. ${languages} are available as subjects. The snapshot contains ${byType.link.toLocaleString("en")} directed Wikipedia links and ${(total - byType.link).toLocaleString("en")} Wikidata statements. The collector omitted ${unresolvedClaims} statements whose targets lacked an English label or article title. Dates retain only the year. The check ignores qualifiers and references.`;
  $("runtime").textContent =
    "Generation runs in JavaScript in your browser. " +
    (native
      ? "The QVR button evaluates a selected word and claim in the local program."
      : "This static page does not run the QVR compiler. Start the local server to check an individual prediction in QVR.");
}
try {
  [graph, weights, source] = await Promise.all([
    load("graph.json"),
    load("weights.json"),
    load(native ? "generation.qvr.md" : "generation.txt"),
  ]);
  nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  edges = new Map(graph.edges.map((e) => [e.id, e]));
  renderSource();

  setupStory();
  setupLab();
  import("./tour.js")
    .then((module) =>
      module.init({
        graph,
        weights,
        nodes,
        native,
        esc,
        pct,
        highlight,
        relations,
        neighborhood,
        scene,
        small,
      }),
    )
    .catch((error) => {
      console.error(error);
      $("advance-error").hidden = false;
    });
} catch (error) {
  $("error").hidden = false;
  $("error").textContent =
    "The model could not load. Serve this directory over HTTP with the graph, weights and QVR source in place.";
  $("sample").textContent = "Generation unavailable.";
  console.error(error);
}
