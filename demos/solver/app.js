"use strict";
const $ = (q) => document.querySelector(q);
const { nodes, edges } = trained.facts;
const label = (i) => nodes[i].name;
const pair = (i) => edges[i].map(label).join(" → ");
const narrow = matchMedia("(max-width: 760px)");
const percent = (x) =>
  x === 0
    ? "0%"
    : x === 1
      ? "100%"
      : x < 0.0001
        ? "<0.01%"
        : x > 0.9999
          ? ">99.99%"
          : (100 * x).toFixed(2) + "%";
const text = (s) =>
  s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
function graph(route) {
  const current = route.length ? 7 : -1;
  const small = narrow.matches;
  const xy = small
    ? [
        [175, 28],
        [46, 180],
        [223, 106],
        [223, 180],
        [223, 254],
        [175, 326],
        [175, 400],
        [175, 474],
      ]
    : [
        [65, 148],
        [320, 62],
        [202, 224],
        [345, 224],
        [477, 224],
        [589, 148],
        [748, 148],
        [891, 148],
      ];
  const defs = ["var(--rail)", "var(--blue)", "var(--amber)"]
    .map(
      (color, i) =>
        `<marker id="tip${i}" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" refX="9" refY="5" orient="auto"><path d="M1 1L9 5 1 9" fill="none" stroke="${color}" stroke-width="1.7"/></marker>`,
    )
    .join("");
  const arrows = actions
    .map(({ pair: idx, kind }, i) => {
      const [a, b] = edges[idx];
      const [x, y] = xy[a],
        [xx, yy] = xy[b],
        w = 0.45;
      const active = route.includes(i);
      const hidden = !on(i);
      const gone = hidden;
      const special = kind !== "Article";
      const color = hidden
        ? "var(--amber)"
        : active
          ? "var(--blue)"
          : "var(--rail)";
      const dx = xx - x,
        dy = yy - y;
      const path = special
        ? small
          ? `M${x} ${y + 9}Q${x - 68} ${(y + yy) / 2},${xx} ${yy - 12}`
          : `M${x + 11} ${y}Q${(x + xx) / 2 - 12} ${i === 9 ? y + 20 : Math.min(y, yy) - 64},${xx - 13} ${yy}`
        : small
          ? `M${x} ${y + 9}C${x} ${y + dy * 0.55},${xx} ${y + dy * 0.45},${xx} ${yy - 12}`
          : `M${x + 11} ${y}C${x + dx * 0.52} ${y},${x + dx * 0.48} ${yy},${xx - 13} ${yy}`;
      const tag = special ? (small ? actions[i].property : names[kind]) : "";
      const tx = small ? x - 48 : (x + xx) / 2 + (i === 9 ? 19 : -8);
      const anchor = small ? "end" : "middle";
      return `<g class="edge" data-i="${i}" tabindex="0" role="button" aria-label="Select ${describe(i)}, ${hidden ? "removed" : "available"}"><title>${describe(i)}</title>
      <path d="${path}" class="hit" stroke="transparent" stroke-width="27" fill="none"/>
      <path class="line" d="${path}" fill="none" stroke="${color}" stroke-width="${active ? 2 + 3 * w : 1.65}" stroke-dasharray="${gone ? "1 8" : special ? "6 4" : "none"}" marker-end="url(#tip${hidden ? 2 : active ? 1 : 0})"/>
      <text class="weight" x="${tx}" y="${(y + yy) / 2 + (small ? 4 : i === 9 ? 64 : -44)}" text-anchor="${anchor}" style="fill:${active || hidden ? color : "var(--muted)"};paint-order:stroke;stroke:var(--paper);stroke-width:5px">${text(tag)}</text></g>`;
    })
    .join("");

  const dots = xy
    .map(([x, y], i) => {
      const chosen = i === current;
      const anchor = small ? (i === 6 ? "end" : "start") : "middle";
      const off = small ? (anchor === "start" ? 13 : -13) : i === 6 ? -6 : 0;
      return `<g transform="translate(${x} ${y})" class="${chosen ? "chosen" : ""}">
    ${chosen ? '<circle r="15" fill="var(--pale)"/>' : ""}
    <circle r="${chosen ? 7 : 5}" fill="${chosen ? "var(--blue)" : "var(--paper)"}" stroke="${chosen ? "var(--blue)" : "var(--ink)"}" stroke-width="2"/>
    <text x="${off}" y="${small ? 5 : y > 150 ? 33 : -22}" text-anchor="${anchor}">${text(label(i))}</text></g>`;
    })
    .join("");
  const focus = document.activeElement?.dataset?.i;
  $("#graph").innerHTML =
    `<svg role="group" aria-label="Wikipedia links and typed routes" viewBox="0 0 ${small ? "350 502" : "960 291"}"><defs>${defs}</defs>${arrows}${dots}</svg>`;
  for (const el of document.querySelectorAll(".edge")) {
    el.onclick = () => {
      $("#fact").value = el.dataset.i;
      choose(Number(el.dataset.i));
      $("#fact").focus({ preventScroll: true });
    };
    el.onkeydown = (e) => {
      if (["Enter", " "].includes(e.key)) {
        e.preventDefault();
        el.onclick();
      }
    };
    if (el.dataset.i === focus) el.focus({ preventScroll: true });
  }
}

const { actions } = trained.facts;
const names = {
  Article: "link",
  Headquarters: "headquarters",
  HasPart: "has part",
};
const describe = (i) => pair(actions[i].pair) + " · " + names[actions[i].kind];
let mask = 1023,
  selected = 2,
  witness = -1;
const on = (i) => Boolean(mask & (1 << i));
const source = (i) => {
  const a = actions[i];
  return a.kind === "Article"
    ? "https://en.wikipedia.org/w/index.php?oldid=" +
        nodes[edges[a.pair][0]].rev +
        (a.section ? "#" + a.section : "")
    : "https://www.wikidata.org/w/index.php?oldid=" +
        a.rev +
        "#" +
        a.statement.replace("$", "-");
};
function choose(i) {
  selected = i;
  $("#fact").value = i;
  $("#toggle").textContent = on(i) ? "Remove" : "Restore";
  $("#effect").innerHTML =
    '<a href="' +
    source(i) +
    '">Source</a> · ' +
    (i === 2 && on(i)
      ? "Try removing ChatGPT → San Francisco."
      : (actions[i].kind === "Article"
          ? "Wikipedia link"
          : names[actions[i].kind] + " (" + actions[i].property + ")") +
        ". " +
        (on(i) ? "Available." : "Removed."));
}
let generation = 0;
const native = document.documentElement.hasAttribute("data-native");
function syntax(code) {
  return text(code).replace(
    /\b(import|as|family|constructor|define|let|in|instance|with|handle|perform|return|export|case|where)\b|\b([A-Z]\w*\.\w+|weights\.ask)\b/g,
    (match, kw) =>
      '<span class="' + (kw ? "keyword" : "call") + '">' + match + "</span>",
  );
}
function lines(...parts) {
  return parts
    .map((part) => {
      const line = trained.code.split("\n").find((x) => x.trim().startsWith(part));
      if (!line) throw new Error("Missing QVR excerpt starting with " + part);
      return line.trim();
    })
    .join("\n");
}
function listing() {
  const goal = $("[name=objective]:checked").value === "goal";
  const find = (a, b) =>
    trained.code
      .slice(
        trained.code.indexOf(a),
        trained.code.indexOf(b, trained.code.indexOf(a)),
      )
      .trim();
  $("#libraries").innerHTML = syntax(
    lines("import reasoning.control", "import reasoning.objectives"),
  );
  $("#imports").innerHTML = syntax(
    find("family Relation", "family Proof").replace(
      "{id : Int, source : Int, target : Int, relation : Relation}",
      "{\n    id : Int, source : Int, target : Int,\n    relation : Relation\n}",
    ),
  );
  $("#loop").innerHTML = syntax(
    lines("import std.data", "import parameterizations.readers") +
      "\n\n" +
      lines("instance weights", "let p <- perform") +
      "\n\n" +
      find("handle weights", "export define inspect"),
  );
  $("#enumerate").innerHTML = syntax(
    lines(
      "let task : C.Task[Int,Edge",
      "let limit : C.Budget",
      "let paths <- C.enumerate",
    )
      .replace(" = {offer", " =\n    {offer")
      .replace("](task, policy, 0, limit)", "](\n    task, policy, 0, limit)"),
  );
  $("#objective").innerHTML = syntax(
    lines(
      goal ? "let loss <- O.marginal[Edge" : "let loss <- O.supervised[Edge",
    ),
  );
  $("#meaning").textContent = goal
    ? "O.marginal sums the probability of every path accepted by the verifier before taking the negative log."
    : "O.supervised takes the negative log probability of just the selected trace. The edge identities matter.";
}
async function render() {
  const ticket = ++generation;
  listing();
  const fallback = trained.experiments[mask];
  if (witness < 0 || witness >= fallback.paths.length)
    witness = fallback.paths.length - 1;
  const goal = $("[name=objective]:checked").value === "goal";
  const index = goal ? 0 : witness + 1;
  let run = fallback;
  const status = $("#runtime");
  if (native) {
    $("#rerun").disabled = true;
    status.textContent = "Running solver.wikipedia in Quivers…";
    try {
      const res = await fetch("/run/" + mask + "/" + index, {
        headers: { "X-QVR-Demo": "1" },
      });
      if (!res.ok) throw Error("run failed");
      run = await res.json();
      if (ticket !== generation) return;
      status.textContent =
        "Quivers " + run.quivers + " · live QVR · " + run.ms + " ms";
    } catch {
      if (ticket !== generation) return;
      status.textContent = "QVR runtime unavailable. Showing the saved run.";
      run = fallback;
    }
  } else status.textContent = "Quivers " + trained.quivers + " · saved QVR run";
  $("#rerun").disabled = false;
  paint(run);
}
function paint(experiment) {
  const { paths, prior, steps } = experiment;
  const learnGoal = $("[name=objective]:checked").value === "goal";
  if (witness < 0 || witness >= paths.length) witness = paths.length - 1;
  const picked = paths[witness] || [];
  const step = steps[learnGoal ? 0 : witness + 1];
  const sequences = new Set(
    paths.map((p) => p.map((i) => actions[i].pair).join(",")),
  ).size;
  graph(picked);
  $("#outcome").textContent = paths.length
    ? (sequences === 1 ? "One page sequence" : "Two page sequences") +
      ", " +
      paths.length +
      (paths.length === 1 ? " route." : " routes.") +
      " " +
      (paths.length > sequences
        ? "Dashed arrows follow Wikidata statements. Solid arrows follow Wikipedia links."
        : "")
    : "No route reaches Whale watching.";
  const delta = step ? Math.hypot(...step.grad) : 0;
  const num = (x) => (x < 1e-10 ? "0" : x.toFixed(3));
  $("#lesson").textContent = !step
    ? "No correct answer remains. The log loss is undefined, so there is no update."
    : (learnGoal
        ? delta < 1e-10
          ? "Every available walk reaches the goal. Training on the answer leaves the model unchanged."
          : "The loss counts every successful route. It penalizes probability lost to dead ends."
        : "Only the selected route gets credit.") +
      " Loss " +
      num(step.loss) +
      ". Gradient norm " +
      num(delta) +
      ".";
  if (step)
    $("#lesson").textContent +=
      " Selected route probability changes from " +
      percent(prior[witness]) +
      " to " +
      percent(step.after[witness]) +
      ".";
  const via = (p) =>
    p[0] === 0
      ? "ChatGPT"
      : "Google · " +
        [p[1], p[3]].map((i) => names[actions[i].kind]).join(" / ");
  $("#proof").innerHTML = step
    ? "<table><thead><tr><th>Via</th><th>Before</th><th>After</th></tr></thead><tbody>" +
      paths
        .map(
          (p, i) =>
            '<tr class="' +
            (witness === i ? "inspected" : "") +
            '"><th><button data-path="' +
            i +
            '" aria-pressed="' +
            (witness === i) +
            '">' +
            via(p) +
            "</button></th><td>" +
            text(percent(prior[i])) +
            "</td><td>" +
            text(percent(step.after[i])) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>"
    : "";
  for (const btn of document.querySelectorAll("[data-path]"))
    btn.onclick = async () => {
      witness = Number(btn.dataset.path);
      render();
      document
        .querySelector('[data-path="' + witness + '"]')
        .focus({ preventScroll: true });
    };
  choose(selected);
  inspect();
}
function inspect() {
  const count = $("#passes").valueAsNumber;
  const update = $("#updates").valueAsNumber;
  const visible = edges.map((_, i) =>
    actions.some((a, j) => a.pair === i && on(j)),
  );
  const { traces } = policy(trained, visible, update);
  const start = Number($("#first").value);
  const first = start - 1;
  const trace = traces[start];
  const firstError = trace.findIndex((f, j) => {
    const from = j === 0 ? start : trace[j - 1].prediction;
    return (
      !trace.slice(0, j).some((x) => x.prediction === 7) &&
      !edges.some(([a, b], i) => visible[i] && a === from && b === f.prediction)
    );
  });
  const note = !visible[first]
    ? "This first link is unavailable. The table shows what the block would read starting on " +
      label(start) +
      "."
    : firstError < 0
      ? "The predicted pages follow visible links up to the goal."
      : "The first unsupported prediction comes on pass " +
        (firstError + 1) +
        ". There is no visible link from " +
        label(firstError ? trace[firstError - 1].prediction : start) +
        " to " +
        label(trace[firstError].prediction) +
        ".";
  $("#explanation").textContent =
    "Starting at " + label(start) + ", the model has five clicks left. " + note;
  $("#number").textContent = count;
  $("#iteration").textContent = update + " / 40";
  $("#next").textContent = count === 5 ? "Start over" : "Next pass";
  const frame = trace[count - 1];
  const most = frame.weights.indexOf(Math.max(...frame.weights));
  $("#comparison").textContent =
    "The decoder predicts " +
    label(frame.prediction) +
    ". " +
    (frame.weights[most]
      ? "The link " +
        pair(most) +
        " gets " +
        percent(frame.weights[most]) +
        " of its attention."
      : "All links are masked.");
  $("#matrix").innerHTML =
    "<table><thead><tr><th>Pass</th><th>Prediction</th><th>Goal score</th><th>Weight</th></tr></thead><tbody>" +
    trace
      .map(
        (f, i) =>
          '<tr class="' +
          (i === count - 1 ? "inspected" : "") +
          '"><th>' +
          (i + 1) +
          "</th><td>" +
          text(label(f.prediction)) +
          "</td><td>" +
          f.state[7].toFixed(3) +
          "</td><td>" +
          trained.coefficients[i].toFixed(3) +
          "</td></tr>",
      )
      .join("") +
    "</tbody></table>";
}
$("#fact").replaceChildren(
  ...actions.map((_, i) => new Option(describe(i), i)),
);
$("#fact").onchange = () => choose(Number($("#fact").value));
$("#toggle").onclick = () => {
  mask ^= 1 << selected;
  witness = -1;
  render();
};
$("#reset").onclick = () => {
  mask = 1023;
  witness = -1;
  selected = 2;
  $("#first").value = "1";
  $("#updates").value = 40;
  $("#passes").value = 1;
  $('[value="route"]').checked = true;
  render();
};
for (const btn of document.querySelectorAll("[name=objective]"))
  btn.onchange = render;
$("#first").onchange = inspect;
$("#updates").oninput = $("#passes").oninput = inspect;
$("#next").onclick = () => {
  $("#passes").value = ($("#passes").valueAsNumber % 5) + 1;
  inspect();
};
function showSource() {
  const start = trained.code.indexOf("instance weights");
  const observe = trained.code.indexOf("export define inspect");
  const check = trained.code.indexOf("export define rank");
  const excerpts = {
    loop: [
      trained.code.slice(start, observe),
      "Each step asks for weights. The parameterizations reader R.reading handles every request with the same record. D.repeat runs the transformers block B.decode five times on each candidate. The pass slider inspects the intermediate states.",
    ],
    observe: [
      trained.code.slice(observe, check),
      "N.rms from neural normalizes the incoming state. A.weights from attention gives the attention weights at each pass. After the block runs, L.readout from neural_lm projects the result onto eight language scores. The next pass receives the whole state, even when the scores tie.",
    ],
    check: [
      trained.code.slice(trained.code.indexOf("family Relation")),
      "Each action has an identity and a relation. C.enumerate scores every typed trace. O.marginal sums the probability of all correct traces before taking the negative log. O.supervised takes the negative log probability of one trace. Both losses use the same search.",
    ],
    all: [
      trained.code,
      "The solver.wikipedia module imports all six workspace packages. The decoder has one head and a zero feed-forward branch. Its value and output projections are fixed. Training fits 128 entries in the query and key matrices, then five coefficients for the search policy.",
    ],
  };
  const [source, note] = excerpts[$("#excerpt").value];
  $("#explain").textContent = note;
  $("#qvr").innerHTML = syntax(source.trim());
  $("#qvr").parentElement.scrollTo(0, 0);
}
$("#excerpt").onchange = showSource;
showSource();
$("#versions").textContent =
  "Quivers " + trained.quivers + " · PyTorch " + trained.torch + " · float64";
$("#refs").replaceChildren(
  ...actions.map((x, i) => {
    const a = document.createElement("a");
    a.href = source(i);
    a.textContent = describe(i) + (x.property ? " (" + x.property + ")" : "");
    return a;
  }),
);
$("#rerun").hidden = !native;
$("#rerun").onclick = render;
$("#full").onclick = $("#read").onclick = () => {
  $("#excerpt").value = "all";
  showSource();
  $("#source").open = true;
};
narrow.onchange = render;
render();

$("#download").href = URL.createObjectURL(
  new Blob([trained.code], { type: "text/plain" }),
);
