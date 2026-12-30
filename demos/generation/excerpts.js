// The excerpt boundaries are checked against both source files on every load.
const sections = {
  imports: ["import parameterizations", "family Tokens", "slot-figure", []],
  banks: ["family Queries", "family Up", "head-figure", ["Queries", "Banks"]],
  block: ["family Up", "family Scores", "head-figure", ["Block"]],
  scores: ["family Projection", "family Queries", "actions-figure", ["Projection", "Matrix"]],
  scoreType: ["family Scores", "define visibility", "actions-figure", ["Scores"]],
  forward: [
    "export define forward",
    "export define distribution",
    "actions-figure",
    ["visibility", "loop", "readout"],
  ],
  ownerImports: ["import parameterizations", "instance q", "fields-figure", []],
  individual: ["family Stream", "meta define", "fields-figure", ["perform", "B.decode"]],
  meta: ["meta define", "$expose", "fields-figure", ["TypeRecord", "DeclComputation"]],
  evidence: ["export theory Evidence", "export view witness", "proof-figure", ["both", "absent"]],
  boolean: ["export define absent", "export model BooleanEvidence", "proof-figure", ["both"]],
  runtime: ["export define licensed", "export family Claim", "proof-figure", ["RuntimeEvidence"]],
  shape: ["family Tokens", "family Projection", "slot-figure", ["Graph", "Fin 9"]],
  embed: ["let embedded", "let mask", "slot-figure", ["LM.embed", "x[int(i)]"]],
  visibility: ["define visibility", "define gqa", "mask-figure", ["A.visibility", "ids[i] != 0"]],
  gqa: ["define gqa", "instance shared", "head-figure", ["assignment", "w.key", "w.val"]],
  loop: [
    "instance shared",
    "export define requests",
    "loop-figure",
    ["shared.ask", "R.reading", "Data.fold_left"],
  ],
  count: ["export define requests", "define readout", "loop-figure", ["R.counting"]],
  requests: ["instance q", "family Stream", "fields-figure", ["R.Reader"]],
  derive: ["$expose(", null, "fields-figure", ["declared_payloads"]],
  readout: ["define readout", "export define forward", "actions-figure", ["LM.readout", "slots"]],
  distribution: [
    "export define distribution",
    "export define plan_loss",
    "actions-figure",
    ["A.weights"],
  ],
  loss: ["export define plan_loss", "family Claim", "teach-figure", ["Score.symbol", "target"]],
  copy: ["export theory Copy", "export theory Evidence", "proof-figure", ["wrong_property"]],
  view: ["export view witness", "export define absent", "proof-figure", ["licensed", "both"]],
  model: ["export model BooleanEvidence", "export define licensed", "proof-figure", ["reduct"]],
  verify: ["family Claim", null, "proof-figure", ["V.matches"]],
};

async function read(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error(path);
  return (await response.text()).replaceAll("\r\n", "\n");
}

export async function renderCode(highlight) {
  const [decoder, owners, index] = await Promise.all([
    read("decoder.qvr"), read("owners.qvr"), read("definitions.json").then(JSON.parse),
  ]);
  const verification = "reasoning/verification.qvr.md";
  for (const el of document.querySelectorAll("[data-excerpt]")) {
    const name = el.dataset.excerpt;
    const source = ["requests", "derive", "ownerImports", "individual", "meta"].includes(name)
      ? owners
      : ["copy", "evidence", "view", "boolean", "model", "runtime"].includes(name)
        ? index.code[verification]
        : decoder;
    const [start, end, figure, links] = sections[name];
    const first = source.indexOf(start);
    el.dataset.file = source === owners ? "owners.qvr"
      : source === decoder ? "decoder.qvr" : verification;
    const last = end ? source.indexOf(end, first + 1) : source.length;
    if (first < 0 || last <= first) throw Error("Check excerpt " + name);
    const text = source.slice(first, last).trimEnd();
    // Strip the common indentation on consecutive lines from nested expressions.
    const indent = first - source.lastIndexOf("\n", first) - 1;
    const lines = text.split("\n").map((s, i) => (i ? s.slice(indent) : s));
    for (const link of links) if (!text.includes(link)) throw Error("Missing QVR name " + link);
    if (!links.length) {
      el.innerHTML = highlight(lines.join("\n"));
      continue;
    }
    const destination = (token) =>
      name === "forward" ? { visibility: "causal", loop: "tied", readout: "joint" }[token] : figure;
    const pattern = new RegExp(
      "(" + links.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")",
      "g",
    );
    el.innerHTML = lines
      .join("\n")
      .split(pattern)
      .map((s, i) =>
        i % 2
          ? '<a class="ref" href="#' + destination(s) + '">' + highlight(s) + "</a>"
          : highlight(s),
      )
      .join("");
  }
  return owners;
}
