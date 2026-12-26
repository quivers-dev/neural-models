// Definitions of module symbols come from QVR's resolver. Local binders and
// figure targets are annotations for this tour, scoped to their own example.
const $ = (id) => document.getElementById(id);
const all = (root, selector) => Array.from(root.querySelectorAll(selector));
const owner = (file) => (file === "generation.txt" ? "generation.qvr.md" : file);
const blocks = "pre[data-code],pre[data-file]";
const notes = {
  gate: "The fraction of the relation vector to add to the context. Turning conditioning off makes this zero.",
  conditioned: "The switch that determines whether the relation can affect the next word.",
  relation:
    "The row index for the selected Wikidata property. Each property has its own score and its own vector.",
  projection:
    "One learned vector per relation. Indexing the matrix selects a row of 16 coordinates.",
  hint: "The selected vector after multiplication by the gate. This is what we add to the context.",
  x: "The input to the first residual update. The brackets around hint give it the same one-row shape as context.",
  scores:
    "One learned scalar for each of 20 relation types. We look up a single entry before applying the sigmoid.",
  score:
    "The scalar for this relation before applying the sigmoid. It can be negative or greater than one.",
  context:
    "The weighted average of the three history vectors. Attention determines their contributions.",
  rows: "The three embeddings in most-recent-first order. Each history position has its own table.",
  query: "The most recent history vector, kept as a single row.",
  visible: "All three positions are visible here, including start symbols.",
  dot: "The three dot products of the most recent vector with the history. We divide by four before normalizing.",
  attention: "The fraction of the context contributed by each history position, most recent first.",
  h: "The hidden state after the last pass. Its 16 entries determine all 64 vocabulary scores.",
  State: "A row of 16 real numbers. The same type occurs on both sides of the residual update.",
  Matrix: "The square weight matrix shared by the residual updates.",
  w: "The same matrix is used at each pass. Its shape lets the result be added to the input.",
  logits: "Unnormalized scores for the vocabulary. The order of entries is the vocabulary order.",
  p: "The probability of each word after applying the vocabulary mask. Excluded words have probability zero.",
  output: "The matrix mapping the hidden state to vocabulary scores.",
  Output: "The two dimensions index a hidden coordinate and a vocabulary entry, respectively.",
  allowed:
    "The grammar specifies which words can follow this prefix. We normalize over those words.",
  "L.readout":
    "Multiply the hidden state by the output matrix. The result has one column for each vocabulary entry.",
  "A.weights":
    "Normalize the scores over the visible alternatives. The first argument contains scores and the second specifies which alternatives to include.",
  "D.repeat": "Apply the same update to the evolving state for the requested number of passes.",
  "weights.ask": "Request the matrix provided by the enclosing reader.",
  "R.reading": "Answer every request with the matrix passed to this handler.",
  passes: "How many times to apply the update. The weights stay fixed while the state changes.",
  predicate:
    "The requested property. The direction and the property must both match the statement.",
  directed: "Compare the proposed source and target with the endpoints of the statement in order.",
  reward: "The verifier assigns one to a supported statement and zero to a rejected statement.",
};
const glossary = {
  Fin: "Fin n indexes n positions, starting at zero.",
  Real: "A real scalar, or a tensor when followed by index sets.",
  Int: "An integer.",
  Bool: "A truth value.",
  Nat: "A natural number used here to specify a size.",
  String: "A string of characters.",
  Unit: "The type with one value, unit.",
  select: "Choose the second argument when the first is true and the third otherwise.",
  sigmoid: "Map a real score s to 1 / (1 + exp(−s)).",
  softmax: "Exponentiate and normalize along the given axis.",
  log_softmax: "Compute normalized log probabilities along the given axis.",
  relu: "Replace each negative entry by zero.",
  matmul: "Multiply along the contracted dimensions of the two arrays.",
  transpose: "Interchange the last two axes.",
  traverse: "Apply a computation at each position, collecting the results in order.",
  observe: "Record the value of an event and add its log probability to the score.",
  marginalize: "Sum the probability of the observed verb over possible depth assignments, weighted by the prior.",
  "W.weigh": "Return the result of this program together with the sum of its log weights.",
  weight_value: "Extract the real number from a log weight.",
  from_int: "Check that a position belongs to the indicated finite axis.",
  continuation: "Score each observed ID against the distribution at its own prefix.",
  perform: "Request an operation from the handler for this effect instance.",
  handle: "Run the enclosed computation with an interpretation for the selected effect.",
  resume: "Continue the suspended computation with the given reply.",
  resumes: "The grade bounds how often the clause may use the continuation.",
  omega:
    "An unrestricted grade permits multiple resumptions when the captured context can be duplicated.",
  declared_payloads:
    "Recover the payload types for instances of the specified reader in the computation’s declared effect row.",
  TypeRecord: "Construct record type syntax from the field row.",
  DeclComputation: "Construct the syntax of a computation declaration.",
  reduct:
    "Interpret the source theory by translating its operations along a view into the given model.",
  family: "Name a type or a family of types.",
  instance: "Introduce a distinct name for requests to this effect.",
  handler: "Give an interpretation to the operations of an effect.",
  view: "Translate one theory into another, subject to its equations.",
  theory: "Declare sorts, operations and equations that admissible interpretations must respect.",
  judgment: "Define a relation by rules with designated input and output positions.",
  deduction: "Declare a system of proof rules.",
  parse_proofs: "Find proofs of the start symbol that span the entire input. The final argument limits how many to keep.",
  interpret: "Assign a computation to each rule of a deduction system.",
};
const targets = {
  predict: {
    State: "state",
    h: "state",
    hidden: "state",
    logits: "logits",
    "L.readout": "logits",
    p: "options",
    probabilities: "options",
    "A.weights": "options",
  },
  attend: {
    conditioned: "conditioned",
    relation: "lookup",
    gate: "gate",
    sigmoid: "gate",
    select: "conditioned",
    hint: "hint",
    projection: "projection",
    context: "context",
    x: "x",
    scores: "scores",
    score: "score",
  },
  history: { query: "row0", first: "row0", second: "row1", third: "row2", context: "context" },
  repeat: {
    passes: "passes",
    "D.repeat": "passes",
    h: "state",
    x: "input",
    update: "transition",
    step: "transition",
  },
  check: { claim: "claim", reward: "score" },
};
function current(card, name) {
  if (!card?.reading) return "";
  const { token, passes, weights: w, conditioned, relation, scene } = card.reading;
  const id = token.input.relation,
    a = w.projection[id],
    hint = a.map((x) => token.gate * x);
  const vector = (x) =>
    "[" +
    x
      .slice(0, 4)
      .map((t) => t.toFixed(3))
      .join(", ") +
    (x.length > 4 ? ", …" : "") +
    "]";
  const shown = token.passes[passes - 1];
  const values = {
    gate: token.gate.toFixed(4),
    conditioned: String(conditioned),
    relation: relation + " · row " + id,
    score: w.scores[id].toFixed(4),
    scores: "scores[" + id + "] = " + w.scores[id].toFixed(4),
    hint: vector(hint),
    projection: relation + " · " + vector(a),
    x: vector(token.initial),
    context: vector(token.initial.map((x, i) => x - hint[i])),
    h: vector(shown.h),
    p: shown.top
      .slice(0, 3)
      .map((t) => t.word + " " + (100 * t.p).toFixed(1) + "%")
      .join(" · "),
    logits: vector(shown.logits),
    query: vector(token.rows[0]),
    attention: vector(token.attention),
    passes: String(passes),
    allowed: token.input.allowed.map((i) => w.vocabulary[i]).join(", "),
  };
  if (scene === "check") return "";
  return values[name] || "";
}

function locate(lines, code) {
  // Some excerpts omit intervening declarations. Resolve each contiguous
  // stretch using its neighbours to disambiguate repeated source lines.
  let last = -1;
  return code.map((line, i) => {
    if (!line.trim()) return -1;
    if (lines[last + 1]?.trim() === line.trim()) return ++last;
    let best = -1,
      longest = 0;
    lines.forEach((s, j) => {
      if (s.trim() !== line.trim()) return;
      let n = 1;
      while (i + n < code.length && lines[j + n]?.trim() === code[i + n].trim()) n++;
      if (n > longest) {
        longest = n;
        best = j;
      }
    });
    if (best < 0) throw Error("Unknown excerpt line " + line);
    return (last = best);
  });
}

function lookup(index, file, lines, i, word) {
  const refs = index.refs[file][i + 1] || {};
  const key = refs[word] || refs[word.split(".")[0]];
  if (typeof key === "string") return { label: key, code: index.definitions[key] };
  if (Object.hasOwn(glossary, word)) return { label: "QVR", description: glossary[word] };
  if (!/^[a-zA-Z_]\w*$/.test(word)) return;
  // A local binding must be in the same declaration and precede the use.
  for (let j = i; j >= 0; j--) {
    const s = lines[j];
    if (new RegExp("^\\s*let " + word + "\\b").test(s))
      return { label: owner(file) + ":" + (j + 1), code: s.trim() };
    if (/^\s*(?:export |meta )?(?:define |handler )/.test(s)) {
      const decl = s.match(new RegExp("(?:[(,\\[])\\s*(" + word + "\\s*:\\s*)"));
      if (decl) {
        const start = decl.index + decl[0].indexOf(word);
        let end = start,
          depth = 0;
        for (; end < s.length; end++) {
          const c = s[end];
          if (!depth && ",)]}".includes(c)) break;
          if ("([{".includes(c)) depth++;
          if (")]}".includes(c)) depth--;
        }
        return {
          label: owner(file) + ":" + (j + 1),
          code: s.slice(start, end),
          description: "Parameter of " + s.match(/(?:define|handler) (\w+)/)[1] + ".",
        };
      }
    }
    if (/^\S/.test(s) && s !== "where") break;
  }
}

// Each supplementary passage belongs to a particular expression. Keep the
// expression above its context, even when viewing a different declaration.
const companions = [
  ["Which operations", "family Table", "Types", "Imports"],
  ["What can we inspect", "let logits <- L.readout", "Readout", "Signature"],
  ["How can we tell", "define loop(", "Loop", "Test"],
  ["What would we write", "define loop(", "Loop", "Unrolled"],
  ["What would count", "define compare(", "Verifier", "Test"],
  ["Which parts of the first", "family Tokens", "Shapes", "Imports"],
  ["Why is this a second", "instance q : R.Reader", "Requests", "Imports"],
  ["How do we isolate", "export define regroup", "Bank map", "Inputs"],
  ["Can we interpret", "view tie", "View", "Proof"],
  ["Which parts of the block", "define dense(", "Requests", "Types"],
  ["How do we hand", "define tied(", "Handlers", "Optimizer"],
  ["Can we obtain", "define tied(", "Handlers", "Parameter maps"],
  ["What changes in the other", "define toward_coupled", "From keys", "Tied queries"],
  ["How do the two workspaces", "define offer(", "Actions", "Interfaces"],
  ["How do we map", "family Losses", "Losses", "Verdicts"],
  ["What do we need to run", "define plan(", "Plan", "Block"],
  ["Where do we choose", "handler fork", "Branch", "Calls"],
];
function tabs(prepareContext) {
  const groups = new Map();
  for (const aside of all(document, "details.aside")) {
    if (!aside.querySelector(blocks)) continue;
    const title = aside.querySelector("summary").textContent.trim();
    const config = companions.find(([titleStart]) => title.startsWith(titleStart));
    if (!config) throw Error("Unpaired code " + title);
    const [, needle, first, second] = config;
    const primary = all(aside.closest("section"), blocks).find(
      (el) => !el.closest("details") && el.textContent.includes(needle),
    );
    if (!primary) throw Error("Missing companion for " + needle);
    const passage = document.createElement("div");
    passage.className = "context-note";
    const heading = document.createElement("h3");
    heading.textContent = title;
    aside.querySelector("summary").remove();
    passage.append(heading, ...aside.childNodes);
    aside.remove();
    if (!groups.has(primary)) groups.set(primary, [[first, primary]]);
    groups.get(primary).push([second, passage]);
  }
  let serial = 0;
  for (const [primary, panels] of groups) {
    const root = document.createElement("div"),
      bar = document.createElement("div");
    primary.before(root);
    root.className = "code-reader";
    bar.className = "code-tabs";
    bar.setAttribute("role", "tablist");
    bar.setAttribute("aria-label", "Related QVR code");
    root.append(bar);
    if (primary.dataset.code === "predict") panels.push(["Full predict", prepareContext(primary)]);
    function choose(index, focus = false) {
      panels.forEach(([, el], j) => {
        const tab = bar.children[j];
        tab.setAttribute("aria-selected", String(index === j));
        tab.tabIndex = index === j ? 0 : -1;
        el.hidden = j !== index;
      });
      if (focus) bar.children[index].focus();
    }
    panels.forEach(([label, el], i) => {
      const button = document.createElement("button");
      const id = "source-panel-" + ++serial;
      el.id = id;
      button.id = id + "-tab";
      el.setAttribute("role", "tabpanel");
      el.setAttribute("aria-labelledby", button.id);
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", id);
      button.textContent = label;
      button.onclick = () => choose(i);
      button.onkeydown = (e) => {
        const n = panels.length;
        const next = { ArrowRight: (i + 1) % n, ArrowLeft: (i + n - 1) % n, Home: 0, End: n - 1 }[
          e.key
        ];
        if (next !== undefined) {
          e.preventDefault();
          choose(next, true);
        }
      };
      bar.append(button);
      root.append(el);
    });
    choose(0);
  }
}

export async function inspectCode({ esc, highlight, small, scene }) {
  const response = await fetch("definitions.json");
  if (!response.ok) throw Error("Missing QVR definitions");
  const index = await response.json();
  const catalog = new WeakMap();
  function decorate(box, file, focusLines = []) {
    const raw = box.textContent;
    const text = raw.replace(/loop\(x, w, [12]\)/, "loop(x, w, passes)");
    const links = new Map(all(box, "a.ref").map((a) => [a.textContent, a.getAttribute("href")]));
    const lines = index.code[file].split("\n"),
      code = text.split("\n"),
      rows = locate(lines, code);
    const entry = [];
    const example = ["testLoop", "testClaim", "unroll", "normalized"].includes(box.dataset.code);
    const chapter = example ? undefined : box.closest("[data-step]")?.dataset.step;
    const markup = code
      .map((line, j) => {
        const row = rows[j];
        if (row < 0) return "";
        const html = line
          .split(/("(?:[^"\\]|\\.)*"|\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\b)/g)
          .map((word, k, parts) => {
            if (k % 2 === 0 || word.startsWith('"')) return highlight(word);
            const isDepth =
              box.dataset.code === "repeat" &&
              word === "passes" &&
              line.includes("loop(x, w, passes)");
            const display = isDepth ? raw.match(/loop\(x, w, (\d)\)/)?.[1] || word : word;
            const found = lookup(index, file, lines, row, word);
            const isField = /^\s*=(?!=)/.test(parts[k + 1]) && /[{,]\s*$/.test(parts[k - 1]);
            let ref = targets[chapter]?.[word];
            const description =
              file === "generation.txt" && !example && Object.hasOwn(notes, word)
                ? notes[word]
                : found?.description;
            const link = links.get(word);
            if (!found && !description && !link && !ref && !isDepth) return highlight(word);
            const origin = owner(file) + ":" + (row + 1);
            let binding = found;
            if (isField && file === "generation.txt" && line.includes("return {attention=")) {
              binding = lookup(
                index,
                file,
                lines,
                index.code[file].split("\n").findIndex((l) => l.startsWith("family Prediction")),
                "Prediction",
              );
              ref = undefined;
            }
            entry.push({
              word,
              origin,
              binding,
              link,
              description: isField ? "Field of the returned record." : description,
              ref,
              chapter,
              isField,
            });
            return (
              '<button type="button" class="symbol" aria-haspopup="dialog" data-name="' +
              esc(word) +
              '"' +
              (isDepth ? " data-depth" : "") +
              (ref ? ' data-ref="' + ref + '"' : "") +
              ">" +
              highlight(display) +
              "</button>"
            );
          })
          .join("");
        return focusLines.includes(line.trim())
          ? '<span class="source-range">' + html + "</span>"
          : html;
      })
      .join("\n");
    box.innerHTML = markup;
    all(box, "button.symbol").forEach((button, i) => catalog.set(button, entry[i]));
  }
  for (const box of all(document, blocks)) decorate(box, box.dataset.file || "generation.txt");
  tabs((primary) => {
    const view = document.createElement("pre");
    view.className = "enclosing";
    const [, body] = Object.entries(index.definitions).find(
      ([key, v]) => key.startsWith("generation.qvr.md:") && v.startsWith("export define predict("),
    );
    view.textContent = body;
    decorate(
      view,
      "generation.txt",
      primary.textContent.split("\n").map((s) => s.trim()),
    );
    return view;
  });

  const panel = document.createElement("div");
  panel.id = "definition";
  panel.popover = "auto";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-labelledby", "definition-name");
  document.body.append(panel);
  let selected, mark, openedAt;
  function cardFor(node) {
    const section = node.closest("[data-step]");
    if (!section) return;
    return small.matches ? section.querySelector(".inline-figure") : $("model");
  }
  function clear() {
    selected?.classList.remove("inspecting");
    mark?.classList.remove("active");
    selected = mark = null;
  }
  function point(node) {
    clear();
    const { ref, chapter } = catalog.get(node);
    selected = node;
    selected.classList.add("inspecting");
    const card = cardFor(node);
    if (!ref || card?.reading?.scene !== chapter) return;
    mark = card.querySelector('[data-region="' + ref + '"]');
    mark?.classList.add("active");
  }
  function show(node, trigger = node) {
    const { word, origin, binding, link, description, ref, chapter, isField } = catalog.get(node);
    if (chapter && !small.matches) scene(chapter);
    point(node);
    const value = isField || !chapter ? "" : current(cardFor(node), word);
    const label = binding?.label || origin;
    const definition = binding?.code;
    const anchor = link && document.querySelector(link);
    panel.innerHTML =
      '<div class="definition-head"><strong id="definition-name">' +
      esc(word) +
      '</strong><button type="button" aria-label="Close definition">Close</button></div>' +
      (description ? "<p>" + esc(description) + "</p>" : "") +
      (value ? "<output>" + esc(value) + "</output>" : "") +
      (definition ? "<pre>" + highlight(definition) + "</pre>" : "") +
      "<footer><span>" +
      esc(label) +
      "</span>" +
      (anchor ? '<a href="' + link + '">Show in figure</a>' : "") +
      "</footer>";
    panel.querySelector("button").onclick = () => {
      panel.hidePopover();
      trigger.focus({ preventScroll: true });
    };
    if (anchor)
      panel.querySelector("a").onclick = () => {
        if (link === "#resumption") {
          const i = all(document, "#control pre[data-file]")
            .filter((el) => el.textContent.startsWith("handler "))
            .indexOf(node.closest("pre"));
          if (i >= 0) {
            $("reply").value = i;
            $("reply").onchange();
          }
        }
        panel.hidePopover();
      };
    openedAt=window.scrollY;
    panel.showPopover();
    panel.scrollTop = 0;
    const box = (trigger.closest("pre,.gate-flow") || trigger).getBoundingClientRect();
    const r =
        box.height < innerHeight * 0.43 && Math.max(box.top, innerHeight - box.bottom) > 200
          ? box
          : trigger.getBoundingClientRect(),
      pad = 10;
    const topSpace = r.top - 2 * pad,
      bottomSpace = innerHeight - r.bottom - 2 * pad;
    const below = bottomSpace > Math.min(300, panel.scrollHeight) || bottomSpace > topSpace;
    panel.style.maxHeight = Math.max(96, Math.min(440, below ? bottomSpace : topSpace)) + "px";
    panel.style.top = (below ? r.bottom + 6 : Math.max(pad, r.top - panel.offsetHeight - 6)) + "px";
    panel.style.left =
      Math.max(pad, Math.min(innerWidth - panel.offsetWidth - pad, box.left)) + "px";
  }
  const hide = () => {
    if (panel.matches(":popover-open")) panel.hidePopover();
  };
  window.addEventListener("scroll", () => {if(Math.abs(window.scrollY-openedAt)>2)hide()}, { passive: true });
  panel.addEventListener("toggle", () => {
    if (!panel.matches(":popover-open")) clear();
  });
  function symbolFor(target) {
    const value = target.closest(".gate-flow [data-region]");
    if (value)
      return document.querySelector('[data-code=gate] [data-ref="' + value.dataset.region + '"]');
    return target.closest("button.symbol");
  }
  document.addEventListener("keydown", (e) => {
    const target = e.target.closest(".gate-flow [data-region]");
    if (target && ["Enter", " "].includes(e.key)) {
      e.preventDefault();
      target.click();
    }
  });
  for (const event of ["pointerover", "focusin"])
    document.addEventListener(event, (e) => {
      const node = symbolFor(e.target);
      if (node && catalog.has(node) && !panel.matches(":popover-open")) point(node);
    });
  for (const event of ["pointerout", "focusout"])
    document.addEventListener(event, (e) => {
      if (
        (selected?.contains(e.target) || mark?.contains(e.target)) &&
        !selected?.contains(e.relatedTarget) &&
        !panel.matches(":popover-open")
      )
        clear();
    });
  document.addEventListener("click", (e) => {
    const node = symbolFor(e.target);
    if (node && catalog.has(node)) show(node, e.target.closest(".gate-flow [data-region]") || node);
  });
  window.addEventListener("resize", () => {
    if (panel.matches(":popover-open")) panel.hidePopover();
  });
}
