// MIT License. Copyright (c) Aaron Steven White.
import { generate, forward } from "./learned.js";
import { comparison } from "./compare.js";
const $ = (id) => document.getElementById(id);

export function workbench(
  { nodes, graph, esc, pct, relations, neighborhood, native },
  model,
  manifest,
  opening,
  label,
  choices,
) {
  const baseline = model;
  let subject,
    edges,
    active,
    result,
    firstEdgeId,
    seed = 11,
    revision = 0;
  const withheld = new Set();
  const compare = comparison(model);
  const heldout = new Set(model.training.data.heldout.entities);
  const v = model.config.v;
  const button = (index, text, chosen) =>
    '<button data-index="' + index + '" aria-pressed="' + chosen + '">' + esc(text) + "</button>";
  const describe = (e) => relations[e.type] + " " + e.label;
  const href = (url, text) => '<a href="' + esc(url) + '">' + esc(text) + "</a>";
  const score = (p) => esc(p === 0 ? "0%" : pct(p));
  $("entity").replaceChildren(...[...$("subject").options].map((o) => new Option(o.text, o.value)));
  $("entity").value = opening[0].source;
  function reset() {
    subject = nodes.get($("entity").value);
    edges = neighborhood(graph, subject.id).map(label);
    withheld.clear();
    firstEdgeId = undefined;
    const a = manifest.articles[subject.id];
    $("article").innerHTML =
      (heldout.has(subject.id) ? "Held out by subject. " : "Training subject. ") +
      href("https://www.wikidata.org/wiki/" + subject.id, subject.id) +
      (a
        ? " · " +
          href(a.url, "Wikipedia revision") +
          " · " +
          href(a.history, "Contributors") +
          (a.included ? "" : " · Prose excluded") +
          (a.revision_match ? "" : " · Text and links use different revisions")
        : "");
    $("input-title").textContent = edges.length + " outgoing edges for " + subject.label;
    $("input-edges").replaceChildren(
      ...edges.map((e, i) => {
        const line = document.createElement("div");
        line.innerHTML =
          '<input type="checkbox" checked aria-label="Include ' +
          esc(describe(e)) +
          '">' +
          '<button aria-pressed="false"><small></small>' +
          esc(describe(e)) +
          "</button> " +
          href(e.url, e.type);
        line.querySelector("input").onchange = (event) => {
          if (event.target.checked) withheld.delete(e.id);
          else {
            withheld.add(e.id);
            if (firstEdgeId === e.id) firstEdgeId = undefined;
          }
          run();
        };
        line.querySelector("button").onclick = () => {
          firstEdgeId = firstEdgeId === e.id ? undefined : e.id;
          withheld.delete(e.id);
          run();
        };
        return line;
      }),
    );
    $("input-edges").scrollTop = 0;
    run();
  }

  function run() {
    revision++;
    const remaining = edges.filter((e) => !withheld.has(e.id));
    const first = remaining.find((e) => e.id === firstEdgeId);
    active = (first ? [first, ...remaining.filter((e) => e !== first)] : remaining).slice(0, 8);
    [...$("input-edges").children].forEach((row, i) => {
      const e = edges[i],
        slot = active.indexOf(e) + 1;
      row.querySelector("input").checked = !withheld.has(e.id);
      row.querySelector("button").setAttribute("aria-pressed", firstEdgeId === e.id);
      row.querySelector("small").textContent = slot ? slot + " · " : "";
      row.classList.toggle("in-prefix", slot > 0);
      row.classList.remove("inspected");
    });
    const temperature = Number($("temperature").value);
    $("rescore").hidden = !temperature;
    const options = { loops: Number($("loops").value), temperature, seed, firstEdgeId };
    model = choices.get($("variation").value);
    const route = $("schedule").value;
    const mass = Number($("branch-mass").value) / 20;
    $("loops").disabled = route !== "fixed";
    $("mix-weight").hidden = route === "fixed";
    $("mix-percent").textContent = (100 * mass).toFixed(0) + "%";
    result = generate(model, subject, active, { ...options, route, mass });
    compare(subject, active, options);
    $("sentence").textContent = "No evidence available. Restore an edge to generate a sentence.";
    $("mini-result").hidden = false;
    $("mini-result").innerHTML =
      esc(result.text || "No evidence available.") + ' <a href="#sentence">Inspect words</a>';
    $("trace").replaceChildren();
    $("decisions").replaceChildren();
    $("replay").hidden = true;
    if (result.steps.length) inspect(result.steps.findIndex((s) => s.kind === "plan"));
  }

  function inspect(index) {
    const current = ++revision;
    const step = result.steps[index];
    const pointer = step.pointers.find((p) => p.slot === step.slot);
    const plan = result.steps
      .slice(0, index + 1)
      .filter((s) => s.kind === "plan")
      .at(-1);
    const edge = plan && active[plan.slot - 1];
    const claim = edge && result.claims.find((c) => c.edgeId === edge.id);
    let start = 0,
      html = "",
      plans = [];
    result.steps.forEach((s, i) => {
      if (s.kind === "plan") {
        plans.push(
          button(i, "Plan " + (plans.length + 1) + " · " + active[s.slot - 1].type, index === i),
        );
        return;
      }
      html +=
        esc(result.text.slice(start, s.start)) +
        button(i, result.text.slice(s.start, s.end), index === i);
      start = s.end;
    });
    $("sentence").innerHTML = html;
    $("decisions").innerHTML = plans.join(" ");
    for (const b of document.querySelectorAll("#workbench [data-index]"))
      b.onclick = () => {
        inspect(Number(b.dataset.index));
        document
          .querySelector('#workbench [data-index="' + b.dataset.index + '"]')
          .focus({ preventScroll: true });
      };
    const displayed =
      step.kind === "plan"
        ? "Choose edge " + pointer.slot
        : step.kind === "copy"
          ? "Copy " + step.token
          : "Generate “" + step.token + "”";
    const name = (t) =>
      t.id >= v
        ? t.id === v
          ? "Subject"
          : "Edge " + (t.id - v) + " · " + active[t.id - v - 1].type
        : t.token;
    const verified =
      claim &&
      active.some(
        (e) =>
          e.id === claim.edgeId &&
          e.source === claim.source &&
          e.target === claim.target &&
          e.type === claim.type,
      );
    const citation = edge
      ? "<p>" +
        href(edge.url, subject.label + " · " + relations[edge.type] + " · " + edge.label) +
        "</p><p>" +
        (verified ? "Triple matches the selected edge." : "Triple rejected.") +
        " The wording is unchecked.</p>"
      : "";
    const prefix = step.history.map((t) => esc(t)).join(" ");
    const table = step.top
      .map(
        (t) =>
          "<tr><td>" +
          esc(name(t)) +
          "</td><td>" +
          score(t.rawProbability) +
          "</td><td>" +
          score(t.probability) +
          "</td></tr>",
      )
      .join("");
    $("trace").innerHTML =
      "<h3>" +
      esc(displayed) +
      "</h3>" +
      citation +
      "<table><thead><tr><th>Action</th><th>Before</th><th>After</th></tr></thead><tbody>" +
      table +
      "</tbody></table>" +
      "<p>Before masking and after restricting the choice to " +
      step.allowed.length +
      " action" +
      (step.allowed.length === 1 ? "" : "s") +
      (step.temperature
        ? " at temperature " + step.temperature
        : " at temperature 1, choosing the maximum") +
      ".</p>" +
      "<details><summary>Inspect the input</summary><code>" +
      prefix +
      "</code>" +
      (edge ? "<p>Edge ID <code>" + esc(edge.id) + "</code></p>" : "") +
      "</details>";
    [...$("input-edges").children].forEach((row, i) =>
      row.classList.toggle("inspected", edges[i].id === edge?.id),
    );
    $("replay").hidden =
      !native || model !== baseline || step.loops > 2 || $("schedule").value !== "fixed";
    $("comparison").textContent = "";
    $("run-qvr").disabled = false;
    $("run-qvr").onclick = async () => {
      $("run-qvr").disabled = true;
      $("comparison").textContent = "Evaluating the prefix. The first call loads the QVR program.";
      try {
        const { ids, allowed, loops } = step;
        const request = { ids, allowed, loops, temperature: step.temperature || 1 };
        if (claim) request.claim = [claim.source, claim.type, claim.target, claim.edgeId];
        const response = await fetch("api/decoder", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-QVR-Demo": "1" },
          body: JSON.stringify(request),
        });
        if (!response.ok) throw Error("QVR could not evaluate this prefix.");
        const actual = await response.json();
        if (revision !== current) return;
        const raw = forward(model, ids, loops);
        let delta = 0;
        for (const key of ["word", "copy"])
          raw[key].forEach((score, i) => {
            delta = Math.max(delta, Math.abs(score - actual[key][i]));
          });
        const diff = Math.abs(actual.probabilities[step.id] - step.probability);
        if (!(delta < 1e-4 && diff < 1e-4 && (!claim || actual.supported === verified)))
          throw Error("The browser and QVR disagree on this step.");
        $("comparison").textContent =
          "All 521 scores agree within " +
          delta.toExponential(2) +
          ". Selected probability difference " +
          diff.toExponential(2) +
          ". " +
          (claim ? "QVR verified the triple. " : "") +
          "The block requested its weights " +
          actual.requests +
          " time" +
          (actual.requests === 1 ? "." : "s.");
      } catch (error) {
        if (revision === current) $("comparison").textContent = error.message;
      } finally {
        if (revision === current) $("run-qvr").disabled = false;
      }
    };
  }
  $("entity").onchange = reset;
  $("branch-mass").oninput = run;
  $("schedule").onchange =
    $("variation").onchange =
    $("loops").onchange =
    $("temperature").onchange =
      run;
  $("clear-edges").onclick = () => {
    edges.forEach((e) => withheld.add(e.id));
    firstEdgeId = undefined;
    run();
  };
  $("reset-edges").onclick = reset;
  $("rescore").onclick = () => {
    seed++;
    run();
  };
  reset();
}
