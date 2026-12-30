// MIT License. Copyright (c) Aaron Steven White.
import { loadModel, generate, continueText, forward, verifyParity, teach } from "./learned.js";
import { renderCode } from "./excerpts.js";
import { inspectCode } from "./inspect.js";
import { experiments } from "./experiments.js";
import { workbench } from "./workbench.js";

const $ = (id) => document.getElementById(id);
const range = (n) => Array.from({ length: n }, (_, i) => i);
const asText = (s) => s.replace(/^<|>$/g, "");
const option = (value, text) => new Option(text, value);
const pick = (step, edges) =>
  step.kind === "plan" ? "plan · " + edges[step.slot - 1].type : step.token;
const paper = (i, x, active) =>
  '<button data-pos="' + i + '" aria-pressed="' + active + '">' + x + "</button>";

function compare(m, step) {
  const raw = forward(m, step.ids, 1);
  const scores = [...raw.word, ...raw.copy];
  const max = Math.max(...step.allowed.map((i) => scores[i]));
  const exp = step.allowed.map((i) => Math.exp(scores[i] - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return new Map(step.allowed.map((id, i) => [id, exp[i] / sum]));
}

export async function init(ctx) {
  const { graph, nodes, esc, relations, neighborhood, highlight } = ctx;
  const pct = (value) => (value <= 0 ? "0%" : ctx.pct(value));
  const [m, owners, manifest] = await Promise.all([
    loadModel(),
    renderCode(highlight),
    fetch("corpus-manifest.json").then((r) => r.json()),
  ]);
  const { data, metrics, step, prose_pretrain_steps } = m.training;
  if (manifest.corpus_sha256 !== data.corpus_sha256) throw Error("Check training revisions");
  const c = nodes.get("Q15777");
  const label = (e) => ({ ...e, label: nodes.get(e.target).label });
  const pair = ["P287", "P178"].map((type) =>
    label(neighborhood(graph, c.id).find((e) => e.type === type && e.target === "Q45575")),
  );
  $("ritchie-id").textContent = pair[0].target;
  $("ritchie-id").href = "https://www.wikidata.org/wiki/" + pair[0].target;
  const toggles = [$("keep-designer"), $("keep-developer")];
  $("parallel-choice").innerHTML = pair
    .map(
      (e, i) =>
        '<label><input type="checkbox" id="plan-' +
        i +
        '" checked> ' +
        esc(relations[e.type]) +
        " · " +
        e.type +
        "</label>",
    )
    .join("");
  function plan() {
    const active = opening.filter((e, i) => toggles[i].checked);
    for (let i = 0; i < 2; i++) $("plan-" + i).checked = toggles[i].checked;
    const result = generate(m, c, active);
    $("edge-reading").textContent = [
      "Neither statement remains.",
      active[0]?.type === "P287"
        ? "The designer statement remains."
        : "The developer statement remains.",
      "Both statements identify the same person.",
    ][active.length];
    $("plan-output").textContent = result.text || "No statement remains to describe.";
    const first = result.steps.find((s) => s.kind === "plan");
    $("planning").textContent = first
      ? "Probability of choosing each edge first, given the available edges. " +
        first.top
          .map((t) => active[t.id - m.config.v - 1].type + " " + pct(t.probability))
          .join(" · ")
      : "With no outgoing edges, the procedure stops before generating a word.";
  }
  toggles.forEach((e, i) => {
    e.onchange = plan;
    $("plan-" + i).onchange = (event) => {
      e.checked = event.target.checked;
      plan();
    };
  });
  const opening = pair.slice();
  plan();

  // The explanatory figures use the same two edges regardless of interventions
  // in the opening. All tensors below are obtained from this exact prefix.
  let head = 0,
    slot = 1;
  function analyze() {
    const result = generate(m, c, pair);
    const target = result.steps.find((s) => s.kind === "copy" && s.slot > 0);
    const describe = (i) => esc(asText(target.history[i]));
    function showSlots() {
      $("slots").innerHTML = range(9)
        .map((i) => paper(i, "<small>" + i + "</small>" + describe(i), slot === i))
        .join("");
      $("slots")
        .querySelectorAll("button")
        .forEach(
          (b, i) =>
            (b.onclick = () => {
              slot = i;
              showSlots();
              $("slots").children[i].focus({ preventScroll: true });
            }),
        );
      const e = pair[slot - 1];
      $("slot-caption").innerHTML =
        "Position " +
        slot +
        " · " +
        (slot === 0
          ? "Copy the subject C."
          : e
            ? '<a href="' +
              esc(e.url) +
              '">' +
              esc(relations[e.type]) +
              " " +
              esc(e.label) +
              "</a>. The label is attached to this slot."
            : "Padding. Neither attention nor copying can select this key.");
    }
    showSlots();
    const n = target.ids.length;
    $("query").max = n - 1;
    function mask() {
      const q = Number($("query").value);
      $("query-id").textContent = q + " · " + asText(target.history[q]);
      $("matrix").style.setProperty("--n", n);
      $("matrix").innerHTML = range(n)
        .map((i) =>
          range(n)
            .map(
              (j) =>
                '<i class="' +
                (i === q ? "current " : "") +
                (target.ids[j] === 0 ? "pad" : j <= i ? "visible" : "future") +
                '"></i>',
            )
            .join(""),
        )
        .join("");
      const keys = range(q + 1).filter((j) => target.ids[j] !== 0);
      $("visible-keys").innerHTML =
        "Row " +
        q +
        " can attend to " +
        keys.length +
        " of " +
        n +
        " positions. In order, the blue cells in this row are " +
        keys.map(describe).join(", ") +
        ". The striped columns are padding.";
    }
    $("query").oninput = mask;
    mask();
    function attention() {
      const bank = Math.floor(head / 2);
      $("wiring").innerHTML =
        '<div class="banks">' +
        [0, 1]
          .map(
            (i) =>
              '<span class="' + (bank === i ? "chosen" : "") + '">Key and value ' + i + "</span>",
          )
          .join("") +
        "</div>" +
        '<svg aria-hidden="true" viewBox="0 0 400 40">' +
        range(4)
          .map((i) => {
            const from = 100 + Math.floor(i / 2) * 200,
              to = 50 + i * 100;
            return `<path d="M${from} 1 C ${from} 21 ${to} 20 ${to} 39" stroke="${i === head ? "#3157c8" : "#acb9cd"}" stroke-width="${i === head ? 4 : 1.5}" fill="none"/>`;
          })
          .join("") +
        "</svg>" +
        '<div class="queries">' +
        range(4)
          .map((i) => paper(i, "Head " + i, head === i))
          .join("") +
        "</div>";
      $("wiring")
        .querySelectorAll("button")
        .forEach(
          (b, i) =>
            (b.onclick = () => {
              head = i;
              attention();
              $("wiring").querySelectorAll("button")[head].focus({ preventScroll: true });
            }),
        );
      const weights = target.attention.at(-1)[head];
      const best = weights.indexOf(Math.max(...weights));
      $("weights").innerHTML = range(n)
        .filter((i) => target.ids[i] !== 0)
        .map(
          (i) =>
            "<div><span>" +
            i +
            " &nbsp;" +
            describe(i) +
            '</span><i style="width:' +
            weights[i] * 100 +
            '%"></i><span>' +
            esc(pct(weights[i])) +
            "</span></div>",
        )
        .join("");
      $("head-caption").innerHTML =
        "Just before copying " +
        esc(target.token) +
        ", head " +
        head +
        " on the second pass gives position " +
        best +
        " (" +
        describe(best) +
        ") the greatest weight. The chart omits padding.";
    }
    attention();
    const steps = result.steps;
    for (const id of ["prefix", "decision"]) {
      $(id).replaceChildren(...steps.map((s, i) => option(i, i + 1 + " · " + pick(s, pair))));
      $(id).value = steps.indexOf(id === "prefix" ? steps.find((s) => s.kind === "plan") : target);
    }
    const bar = (p) =>
      '<span><i style="width:' + 100 * p + '%"></i><b>' + esc(pct(p)) + "</b></span>";
    const name = (id) =>
      id < m.config.v
        ? m.vocab[id]
        : id === m.config.v
          ? "subject"
          : pair[id - m.config.v - 1].type;
    function depth() {
      const s = steps[Number($("prefix").value)],
        once = compare(m, s);
      $("depth-drawing").innerHTML =
        "<div>Input</div><span>→</span><strong>Block <i>w</i></strong><span>→</span><strong>Block <i>w</i></strong>";
      $("compare-depth").innerHTML =
        '<ol class="comparison"><li>Action<span>One pass</span><span>Two passes</span></li>' +
        s.top
          .map((t) => "<li>" + esc(name(t.id)) + bar(once.get(t.id)) + bar(t.probability) + "</li>")
          .join("") +
        "</ol>";
    }
    $("prefix").onchange = depth;
    depth();
    function joint() {
      const s = steps[Number($("decision").value)];
      const words = 1 - s.pointers.reduce((a, b) => a + b.probability, 0);
      const masked = s.pointers.reduce((a, b) => a + b.allowedProbability, 0);
      $("joint-bars").innerHTML =
        '<ol class="comparison"><li>Action<span>Available</span><span>Legal now</span></li><li>All words' +
        bar(Math.max(0, words)) +
        bar(Math.max(0, 1 - masked)) +
        "</li>" +
        s.pointers
          .map(
            (p, i) =>
              "<li>" +
              esc(i ? p.type : "Subject") +
              bar(p.probability) +
              bar(p.allowedProbability) +
              "</li>",
          )
          .join("") +
        "</ol>";
      $("joint-caption").textContent =
        "The action is “" +
        pick(s, pair) +
        "”. Its probability goes from " +
        pct(s.rawProbability) +
        " across all words and occupied positions to " +
        pct(s.probability) +
        " across " +
        s.allowed.length +
        " legal action" +
        (s.allowed.length === 1 ? "." : "s.");
    }
    $("decision").onchange = joint;
    joint();
  }
  $("exchange").onclick = () => {
    pair.reverse();
    analyze();
  };
  analyze();
  const fields = Array.from(owners.matchAll(/^instance (\w+) : R.Reader\[(.+)\]$/gm));
  if (fields.length !== 8) throw Error("Unexpected parameter record");
  $("fields").replaceChildren(
    ...fields.map(([, field, type]) => {
      const b = document.createElement("button");
      b.textContent = field;
      b.onclick = () => {
        for (const item of $("fields").children) item.setAttribute("aria-pressed", item === b);
        const shape = m.shapes[field];
        $("shape-info").textContent =
          field +
          " · " +
          type +
          " · " +
          shape.join(" × ") +
          " = " +
          shape.reduce((a, b) => a * b, 1).toLocaleString("en") +
          " parameters.";
      };
      return b;
    }),
  );
  $("fields").children[1].click();
  let version = 0;
  function train() {
    const target = Number($("prefer").value),
      rate = Number($("rate").value);
    const current = ++version;
    const values = teach(m, target, rate);
    const cell = (p) =>
      '<span><i style="width:' + 100 * p + '%"></i><b>' + esc(pct(p)) + "</b></span>";
    $("amount").textContent = rate.toFixed(3);
    $("change").innerHTML =
      '<ol class="comparison"><li>Order<span>Before</span><span>After</span></li>' +
      "<li>Original" +
      cell(values.before[target]) +
      cell(values.after[target]) +
      "</li>" +
      "<li>Reversed" +
      cell(values.reverseBefore[target]) +
      cell(values.reverse[target]) +
      "</li></ol>";
    $("effect-size").textContent =
      "Probability of describing the " +
      (target ? "developed by" : "designed by") +
      " edge first. The loss in nats is " +
      values.loss.toFixed(3) +
      " before the update and " +
      (-Math.log(values.after[target])).toFixed(3) +
      " afterward.";
    $("autograd").hidden = !ctx.native;
    $("gradient-result").textContent = "";
    $("differentiate").disabled = false;
    $("differentiate").onclick = async () => {
      $("differentiate").disabled = true;
      $("gradient-result").textContent = "Loading the local program and differentiating…";
      try {
        const response = await fetch("api/teach", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-QVR-Demo": "1" },
          body: JSON.stringify({ target, rate }),
        });
        if (!response.ok) throw Error("Could not run the local model.");
        const result = await response.json();
        const delta = Math.max(
          Math.abs(values.loss - result.loss),
          ...["after", "reverse"].flatMap((k) =>
            values[k].map((p, i) => Math.abs(p - result[k][i])),
          ),
        );
        if (!(delta < 1e-4)) throw Error("The gradient step did not match.");
        if (version === current)
          $("gradient-result").textContent =
            "The updated predictions agree. Largest absolute difference across the loss and four probabilities " +
            delta.toExponential(2) +
            ".";
      } catch (error) {
        if (version === current) $("gradient-result").textContent = error.message;
      } finally {
        if (version === current) $("differentiate").disabled = false;
      }
    };
  }
  $("rate").oninput = $("prefer").onchange = train;
  train();
  function proof() {
    const [s, p, t] = [...$("checks").querySelectorAll("input")].map((e) => e.checked);
    $("calculation").textContent = "both(both(" + s + ", " + p + "), " + t + ") → " + (s && p && t);
    $("proof-result").textContent =
      s && p && t
        ? "Accepted. All three components agree."
        : "Rejected. " +
          (!s
            ? "The source differs."
            : !p
              ? "A statement about the developer cannot justify this claim about the designer."
              : "The target differs.");
  }
  $("checks").onchange = proof;
  proof();
  let seed = 0;
  function complete() {
    const prompt = $("prompt").value.trim();
    const completion = continueText(m, prompt, {
      tokens: 15,
      temperature: 0.75,
      seed: ++seed * 7829,
    });
    $("plain").innerHTML = esc(prompt) + " <span>" + esc(completion.text) + "</span>";
    const history = completion.steps[0].history.slice(10);
    const missing = history.filter((s) => s === "<unk>").length;
    $("unknown").textContent =
      "Of the " +
      history.length +
      " prompt tokens in context, " +
      missing +
      " were replaced with the unknown token. The continuation in blue uses no graph edges.";
  }
  $("continuation").onsubmit = (e) => {
    e.preventDefault();
    complete();
  };
  complete();
  $("training-report").textContent =
    "We fit " +
    m.parameters.toLocaleString("en") +
    " parameters using " +
    data.train.pages +
    " Wikipedia articles and " +
    data.train.edges.toLocaleString("en") +
    " outgoing edges. Of " +
    step.toLocaleString("en") +
    " updates, the first " +
    prose_pretrain_steps +
    " use prose alone. We then interleave the two tasks. We set aside " +
    data.heldout.pages +
    " articles and " +
    data.heldout.edges.toLocaleString("en") +
    " edges by subject.";
  const ratio = (metric) =>
    Math.round(metric.accuracy * metric.tokens).toLocaleString("en") +
    " of " +
    metric.tokens.toLocaleString("en");
  $("evaluation").innerHTML = [
    ["Copy the intended target", metrics.object],
    ["Choose the edge preferred by our rule", metrics.plan],
    ["Predict the next in-vocabulary article token", metrics.prose],
  ]
    .map(
      ([task, metric]) =>
        '<tr><th scope="row">' + task + "</th><td>" + ratio(metric) + "</td></tr>",
    )
    .join("");
  const choices = await experiments(m, highlight);
  workbench(ctx, m, manifest, opening, label, choices);
  $("parity").onclick = async () => {
    try {
      const result = await verifyParity(m);
      $("parity-result").textContent =
        result.checked.toLocaleString("en") +
        " scores compared. Largest absolute difference " +
        result.maxError.toExponential(2) +
        ".";
    } catch (error) {
      $("parity-result").textContent = error.message;
    }
  };
  await inspectCode(ctx);
  document.documentElement.dataset.tour = "ready";
  if (location.hash && window.scrollY === 0)
    document.getElementById(location.hash.slice(1))?.scrollIntoView();
}
