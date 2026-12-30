// All numerical examples in this part of the tour come from the same
// QVR checkpoint. The browser exercises the interventions again below.
import { forward } from "./learned.js";

const $ = (id) => document.getElementById(id);
const p = (x) => (100 * x).toFixed(1) + "%";
const num = (x) => x.toLocaleString("en");
const small = (x) => (Math.abs(x) < 0.001 ? x.toExponential(2) : x.toFixed(3));
const plate = (id, body) =>
  '<figure class="plate" id="' +
  id +
  '">' +
  body +
  '<figcaption id="' +
  id +
  '-note"></figcaption></figure>';
const select = (id, label, options, chosen = 0) =>
  "<label>" +
  label +
  ' <select id="' +
  id +
  '">' +
  options
    .map(
      (o, i) =>
        '<option value="' + i + '" ' + (chosen === i ? "selected" : "") + ">" + o + "</option>",
    )
    .join("") +
  "</select></label>";
const slide = (id, title, max, value) =>
  '<label class="slider">' +
  title +
  ' <output id="' +
  id +
  '-out"></output><input id="' +
  id +
  '" type="range" min="0" max="' +
  max +
  '" value="' +
  value +
  '"></label>';
const para = (text) => "<p>" + text + "</p>";
const insert = (before, id, title, body) =>
  $(before).insertAdjacentHTML(
    "beforebegin",
    '<section id="' + id + '"><h2>' + title + "</h2>" + body + "</section>",
  );
const aside = (title, body) =>
  '<details class="aside"><summary>' + title + "</summary>" + body + "</details>";
const on = (ids, run) => {
  for (const id of ids.split(" ")) $(id).oninput = run;
  run();
};
const bars = (rows) =>
  '<div class="bars">' +
  rows
    .map(
      ([name, x]) =>
        "<div><span>" +
        name +
        '</span><span><i style="width:' +
        100 * x +
        '%"></i></span><b>' +
        p(x) +
        "</b></div>",
    )
    .join("") +
  "</div>";
async function load(path) {
  const r = await fetch(path);
  if (!r.ok) throw Error(path);
  return path.endsWith(".json") ? r.json() : r.text();
}

// Split at named declaration boundaries. Never append leftover code to the
// page. The browser test checks every line against its originating file.
function program(file, source, starts, highlight) {
  const lines = source.split(/\r?\n/).filter((s) => !s.trim().startsWith("#"));
  const bounds = Object.values(starts).map((prefix) =>
    lines.findIndex((line) => line.startsWith(prefix)),
  );
  if (bounds.some((x, i) => x < 0 || (i && x <= bounds[i - 1])))
    throw Error("Stale source boundaries in " + file);
  return (name, figure, words = "") => {
    const i = Object.keys(starts).indexOf(name);
    if (i < 0) throw Error(name);
    const chunk = lines
      .slice(bounds[i], bounds[i + 1])
      .join("\n")
      .trimEnd();
    const body = chunk
      .split(/(\b[\w.]+\b)/)
      .map((part, j) =>
        j % 2 && words.split(" ").includes(part)
          ? '<a class="ref" href="#' + figure + '">' + highlight(part) + "</a>"
          : highlight(part),
      )
      .join("");
    return '<pre class="qvr-fragment" data-file="' + file + '">' + body + "</pre>";
  };
}

function execution(source, data, highlight, m) {
  const q = program(
    "execution.qvr",
    source,
    {
      imports: "import attention as",
      types: "export family Rows",
      prefix: "export define prefix",
      project: "export define project",
      regroup: "export define regroup",
      rotation: "family Plane",
      rotary: "export define rotary",
      advance: "family PolicyInput",
      halt: "export define adaptive",
      cache: "export define start",
    },
    highlight,
  );
  insert(
    "tied",
    "grouping",
    "Can we change the number of banks without changing the answer?",
    para(
      "Return to the choice between the two statements about Ritchie. We’ll give the model just the prefix up to that choice. Our twelve positions include six padding positions. Only two targets are eligible, so in the figures that follow we’ll report the probability of describing the designer first.",
    ) +
      para(
        'The figures for this decision use saved QVR runs. At the <a href="#workbench">end of the tour</a>, the browser will recompute the predictions on inputs you choose.',
      ) +
      aside(
        "How do we isolate this particular decision?",
        para(
          "We specialize the stream to twelve positions. The weight shapes are unchanged. We also import operations for positions and the key and value cache, which we’ll use shortly.",
        ) +
          q("imports") +
          q("types") +
          para(
            "The following computation keeps the nine rows needed by the pointer and builds the causal mask. Every nonzero token ID identifies an occupied position.",
          ) +
          q("prefix") +
          para(
            "Read just the final row. We can check all 521 scores against the longer decoder, even though only two matter to this decision.",
          ) +
          q("project"),
      ) +
      para(
        "There are two maps here. <code>source</code> tells us which trained weights to use for each bank. <code>assignment</code> tells us which bank to use for each head. The number of banks, <code>g</code>, is a parameter of the computation’s type.",
      ) +
      q("regroup", "bank-chart", "source assignment B.decode") +
      plate(
        "bank-chart",
        select("layout", "Bank assignment", [
          "Two groups of two",
          "Three heads and one",
          "Four separate banks",
          "All use bank 0",
          "All use bank 1",
        ]) + '<div id="bank-links"></div><div id="bank-mass"></div>',
      ) +
      para(
        "Try four separate banks. We can copy a trained pair of projections into two locations. The scores agree initially, though an optimizer could subsequently change one copy without changing the other. The cost of keeping the projected keys and values already differs.",
      ),
  );
  on("layout", () => {
    const row = data.groups[+$("layout").value];
    const x = (i) => ((i + 0.5) * 400) / row.banks;
    $("bank-links").innerHTML =
      '<div class="banks">' +
      row.source
        .map((b, j) => "<span>Bank " + j + "<small>from " + b + "</small></span>")
        .join("") +
      "</div>" +
      '<svg viewBox="0 0 400 92" aria-hidden="true">' +
      row.assignment
        .map((b, i) => {
          const a = x(b),
            c = 50 + 100 * i;
          return (
            '<path d="M' +
            a +
            " 1 C" +
            a +
            " 46 " +
            c +
            " 46 " +
            c +
            ' 91" fill="none" stroke="' +
            (row.source[b] ? "#994913" : "#3157c8") +
            '" stroke-width="3"/>'
          );
        })
        .join("") +
      '</svg><div class="banks">' +
      [0, 1, 2, 3].map((i) => "<span>Head " + i + "</span>").join("") +
      "</div>";
    $("bank-mass").innerHTML = bars([
      ["Trained", data.groups[0].prediction.design],
      ["Selected", row.prediction.design],
    ]);
    $("bank-chart-note").textContent =
      "Assignment [" +
      row.assignment.join(", ") +
      "]. Keys and values require " +
      row.kv_bytes +
      " bytes per occupied position across both passes at 32 bits per coordinate. The largest change among the 521 scores is " +
      small(row.prediction.delta) +
      ".";
  });
  insert(
    "tied",
    "positions",
    "Does it matter where we start counting?",
    para(
      'We’ve been adding one learned vector per position. What if we instead rotate each adjacent pair of coordinates of a query or key by an angle proportional to its position? In the rotary position embedding of <a href="https://arxiv.org/pdf/2104.09864#page=5">Su et al. (§3.2)</a>, shifting both positions by the same amount leaves their dot product unchanged.',
    ) +
      q("rotation", "angles", "Pos.rotate pairs") +
      plate(
        "angles",
        select(
          "position-mode",
          "Position information",
          ["Learned vectors", "None", "Rotary", "Rotary, shifted by seven"],
          2,
        ) + '<div id="rotation"></div><div id="position-prob"></div>',
      ) +
      para(
        "The higher-order operation <code>traverse</code> maps the rotation over four query heads and two key banks. We leave the values alone.",
      ) +
      q("rotary", "angles", "traverse qs ks B.from_banks") +
      para(
        "The model was trained with learned position vectors. We’re asking how the trained model responds to these interventions. Comparing models trained with different position encodings would require separate runs.",
      ),
  );
  on("position-mode", () => {
    const i = +$("position-mode").value,
      r = data.positions[i];
    const v = (index, color) => {
      const theta = (index + (r.offset || 0)) * 0.1;
      return (
        '<line x1="100" y1="87" x2="' +
        (100 + 74 * Math.cos(theta)) +
        '" y2="' +
        (87 - 74 * Math.sin(theta)) +
        '" stroke="' +
        color +
        '" stroke-width="3"/>'
      );
    };
    $("rotation").innerHTML =
      i > 1
        ? '<svg viewBox="0 0 310 176" aria-hidden="true"><circle cx="100" cy="87" r="74" fill="none" stroke="#9badc6"/>' +
          v(11, "#3157c8") +
          v(1, "#994913") +
          '<text x="188" y="71" fill="#3157c8">Query ' +
          (11 + r.offset) +
          '</text><text x="188" y="103" fill="#994913">Key ' +
          (1 + r.offset) +
          "</text></svg>"
        : "";
    $("position-prob").innerHTML = bars([["Designer", r.prediction.design]]);
    $("angles-note").textContent =
      i > 1
        ? "Rotation of the same unit vector at 0.1 radians per position. The two angles differ by one radian in either coordinate system."
        : "The decoder " +
          (i ? "receives no position vectors." : "adds a learned vector at each position.");
  });
  insert(
    "derive",
    "halting",
    "How many passes do we need?",
    para(
      "We can also decide when to stop by inspecting the current state. We’ll stop as soon as either statement reaches a specified probability or we’ve made four passes, whichever comes first.",
    ) +
      q("advance", "halt-chart", "advance regroup") +
      q("halt", "halt-chart", "Depth.adaptive done threshold") +
      plate(
        "halt-chart",
        slide("threshold", "Threshold", data.depth.policies.length - 1, 2) +
          '<div id="halting-path"></div>',
      ) +
      para(
        'Try the two ends of the scale. At one end, we can stop before the first pass. At the other, the budget runs out. This rule stops the whole computation. The adaptive <a href="https://arxiv.org/pdf/1807.03819#page=14">Universal Transformer (§2.2 and Appendix C)</a> learns when to halt at individual positions.',
      ),
  );
  on("threshold", () => {
    const policy = data.depth.policies[+$("threshold").value];
    $("threshold-out").textContent = p(policy.threshold);
    $("halting-path").innerHTML =
      '<div class="depth-path">' +
      data.depth.steps
        .map(
          ({ passes, prediction }) =>
            '<div class="' +
            (passes > policy.steps ? "beyond" : passes === policy.steps ? "last" : "") +
            '"><i style="height:' +
            100 * Math.max(prediction.design, prediction.developer) +
            '%"></i><span>' +
            passes +
            "</span></div>",
        )
        .join("") +
      '<b style="bottom:' +
      100 * policy.threshold +
      '%"></b></div>';
    $("halt-chart-note").textContent =
      "After " +
      policy.steps +
      " passes, " +
      (policy.finished ? "the rule stops." : "we have exhausted the budget.") +
      " The higher probability is " +
      p(Math.max(policy.prediction.design, policy.prediction.developer)) +
      ". Faint columns show what another pass would have done.";
  });
  insert(
    "joint",
    "history-state",
    "Do two passes need two caches?",
    para(
      "We reuse exactly the same projections on each pass. But we apply them to different inputs. A key saved during the first pass may thus be the wrong key to use on the second.",
    ) +
      q("cache", "cache-chart", "Cache.empty_banks B.step revision evict") +
      plate(
        "cache-chart",
        slide("arrival", "Occupied positions", 6, 5) +
          select("write-mode", "On the sixth arrival", [
            "Append to six slots",
            "Replay from the same prefix",
            "Refuse a new revision",
            "Refuse a full cache",
            "Evict the oldest of five",
          ]) +
          '<div id="slots-used"></div>',
      ) +
      para(
        "The cache is immutable. We can extend the same prefix twice and compare the results. The stored revision tells us which weights produced the keys. After an update, we have to rebuild the prefix. A refusal leaves the old state available to its other users.",
      ),
  );
  $("arrival").min = 1;
  $("write-mode").onchange = () => {
    $("arrival").value = 6;
    cache();
  };
  $("arrival").oninput = cache;
  function cache() {
    const n = +$("arrival").value,
      c = data.cache,
      i = n === 6 ? +$("write-mode").value : 0;
    const state = [c.steps[n - 1], c.replay, c.revision, c.full, c.eviction][i];
    $("arrival-out").textContent = n;
    $("slots-used").innerHTML = [1, 2]
      .map(
        (pass) =>
          '<div class="cache-row"><span>Pass ' +
          pass +
          "</span>" +
          state.slots
            .map(
              (s) =>
                "<div><b>" +
                (s ?? "·") +
                "</b><small>" +
                (s === null ? "" : m.vocab[data.ids[s]].replace(/[<>]/g, "")) +
                "</small></div>",
            )
            .join("") +
          "</div>",
      )
      .join("");
    $("cache-chart-note").textContent =
      n < 6
        ? "Each cell gives an absolute position and its token. We omit padding, so position nine follows position two. The two rows store different vectors for the same position."
        : [
            "All 521 scores agree with a full pass to within " +
              small(c.prediction.delta) +
              ". The largest difference between first- and second-pass keys is " +
              small(c.key_difference) +
              ".",
            "Extending the saved five-token prefix again gives the same slots and scores.",
            "The cache has revision " +
              c.revision.stored +
              ". Revision " +
              c.revision.requested +
              " is refused.",
            "The five slots are full. Without permission to evict, the decoder refuses position eleven.",
            "Position eleven replaces position zero. The probability of describing the designer first changes from " +
              p(c.prediction.design) +
              " to " +
              p(c.eviction.prediction.design) +
              ".",
          ][i];
  }
  cache();
}

function architecture(source, data, highlight, depth, index) {
  const typing = "transformers/typing.qvr.md";
  const models = "parameterizations/models.qvr.md";
  const types = program(typing, index.code[typing], {
    syntax: "export syntax Networks",
    judge: "export judgment TypeOf",
  }, highlight);
  const theories = program(models, index.code[models], {
    theory: "export theory Looped",
    stack: "export theory Stacked",
    view: "export view tie",
    affine: "module BooleanAffine",
  }, highlight);
  const q = program(
    "architecture.qvr",
    source,
    {
      imports: "import std.weights",
      deduction: "object Step",
      interpret: "interpret depth",
      proof: "object Count",
      marginal: "object Candidate",
      joint: "program joint",
      posterior: "export define posterior",
    },
    highlight,
  );
  insert(
    "tied",
    "programs",
    "Which computations can we repeat?",
    para(
      "A block consumes a stream of hidden states and returns another such stream. A readout consumes hidden states and returns scores. This difference determines where a loop can go. Can we have QVR tell us which programs make sense before we run any of them?",
    ) +
      q("imports") +
      types("syntax", "judgment-chart", "Then Twice Block Readout") +
      para(
        "We introduce a judgment with two inputs and one output. Given a program and the shape of its input, infer the shape of its output. Look at the two occurrences of <code>a</code> in the premise of the last rule.",
      ) +
      types("judge", "judgment-chart", "TypeOf repeat") +
      plate(
        "judgment-chart",
        select(
          "network",
          "Start with hidden states",
          data.programs.map((d) => d.term),
          1,
        ) + '<div id="judged"></div>',
      ) +
      para(
        "Try the last three programs. One of them is well typed, though it still needs a readout to make a prediction. A failure to derive the judgment is different from deriving a result whose type we didn’t want.",
      ),
  );
  on("network", () => {
    const i = +$("network").value,
      r = data.programs[i];
    $("judged").textContent = "Hidden → " + (r.result || "no derivation");
    $("judgment-chart-note").textContent = r.passes
      ? r.passes +
        " block application" +
        (r.passes === 1 ? "" : "s") +
        " followed by one readout. Probability of choosing the designer first, " +
        p(depth.steps[r.passes].prediction.design) +
        "."
      : i === 5
        ? "The stream has the right shape for another block. We still need to score it."
        : i === 3
          ? "The repeat rule requires the same shape on both sides. Readout changes Hidden to Scores."
          : "The intermediate type would need to be both Scores and Hidden.";
  });
  insert(
    "halting",
    "interpretation",
    "When does a stack implement a loop?",
    para(
      "Let’s write down what it would mean for two programs to agree for every input. In the first theory, a two-pass loop has a single parameter argument. In the second, a stack takes two.",
    ) +
      theories("theory", "translation", "twice unfold") +
      theories("stack", "translation", "stack expand") +
      para(
        "A view translates the operations in the first theory to expressions in the second. Pay particular attention to the image of <code>twice</code>.",
      ) +
      theories("view", "translation", "twice stack") +
      plate(
        "translation",
        select(
          "unfold",
          "Translate the loop",
          ["Start with the loop", "Apply the view", "Expand the stack"],
          1,
        ) + '<div id="normal-form" class="proof-line"></div>',
      ) +
      para(
        "The two occurrences of <code>p</code> refer to the same parameter. The equation follows from the stack equation. What have we learned about a particular implementation? Only what follows if its operations satisfy the equations. We’ll separately test the numerical consequences.",
      ) +
      aside(
        "Can we interpret a derivation as an execution schedule?",
        para(
          "Here’s a separate deduction. We can compose two adjacent spans only if the right boundary of the first agrees with the left boundary of the second. The judgment above checked shapes. This deduction checks adjacency.",
        ) +
          q("deduction") +
          para(
            "An interpreter gives each leaf the value one and each composition the sum of the values of its premises. A proof thus computes a depth.",
          ) +
          q("interpret") +
          para(
            "What happens if we ask QVR to parse <code>B</code>? There’s no proof of <code>Pair</code>, so <code>count</code> returns zero. For <code>B B</code>, QVR finds one proof. Interpreting it gives " +
              data.depth +
              ", which we use to select the two-pass prediction.",
          ) +
          q("proof"),
      ),
  );
  on("unfold", () => {
    const i = +$("unfold").value;
    $("normal-form").textContent = ["twice(p, x)", "stack(p, p, x)", "step(p, step(p, x))"][i];
    $("translation-note").textContent = [
      "The initial equation specifies what the loop must compute.",
      "The stack has two parameter positions. Both receive p.",
      "The translated equation is established by expansion.",
    ][i];
  });
  insert(
    "learn",
    "inference",
    "What can a choice of verb tell us about depth?",
    para(
      "Suppose someone runs one of our three complete programs, samples a relation and tells us only which relation they sampled. Which program did they run? We can treat the choice of program as a latent variable.",
    ) +
      q("marginal", "posterior-figure", "marginalize observe prior") +
      para("The first program sums over the possible depths. The second scores a particular depth together with the verb.") +
      q("joint", "posterior-figure", "observe prior") +
      para("Handling the score gives us the two log probabilities. Their difference is the log posterior probability of that depth.") +
      q("posterior", "posterior-figure", "prior total observed") +
      plate(
        "posterior-figure",
        select("prior", "Prior over programs", ["Uniform", "Halve the mass as depth doubles"]) +
          select("observed", "Observed choice", ["Designer", "Developer"]) +
          '<div id="posterior-plot"></div>',
      ) +
      para(
        "The three programs have the same weights. The posterior changes our uncertainty about the program that used those weights. In the next experiment we’ll hold the program fixed and change some of the weights.",
      ),
  );
  on("prior observed", () => {
    const { prior, posterior } = data.priors[+$("prior").value],
      post = posterior[+$("observed").value];
    $("posterior-plot").innerHTML = arrows(["One pass", "Two passes", "Four passes"], prior, post);
    $("posterior-figure-note").textContent =
      "The open circles mark prior probabilities. The filled circles mark posterior probabilities after a single observation. We normalize over just the three programs above.";
  });
}
function arrows(labels, a, b) {
  return (
    '<div class="moves">' +
    labels
      .map((label, i) => {
        const x = 100 * a[i],
          y = 100 * b[i];
        return (
          "<div><span>" +
          label +
          '</span><div><i style="left:' +
          Math.min(x, y) +
          "%;width:" +
          Math.abs(x - y) +
          '%"></i><b style="left:' +
          x +
          '%"></b><b style="left:' +
          y +
          '%"></b></div><span>' +
          p(a[i]) +
          " → " +
          p(b[i]) +
          "</span></div>"
        );
      })
      .join("") +
    "</div>"
  );
}
function coordinates(source, data, highlight) {
  const q = program(
    "coordinates.qvr",
    source,
    {
      imports: "import parameterizations.maps",
      types: "family Queries",
      pool: "define pool",
      project: "define project",
      dense: "instance query",
      tie: "handler tie",
      depend: "handler depend",
      apply: "define tied",
      blend: "define blend",
      path: "define toward_tied",
      second: "define toward_coupled",
      bind: "define bind_dense",
      bindPath: "define bind_toward_tied",
      arguments: "meta define arguments",
      close: "meta define close",
      splices: "$close(",
      maps: "module Tie :",
      couple: "module Couple :",
      frozen: "family Frozen",
      model: "module Planner",
      reindex: "module TiedPlan",
      calls: "define plan(",
      objective: "define objective",
    },
    highlight,
  );
  insert(
    "history-state",
    "coordinates",
    "How many parameters does a query need?",
    para(
      "A request for a query tells us what the block needs to compute. It leaves open how to compute it. We’ll hold " +
        num(data.frozen) +
        " coordinates fixed and change the interpretation of the requests for queries and keys.",
    ) +
      aside(
        "Which parts of the block are we allowed to vary?",
        para(
          "We import the decoder we’ve just built. We’ll vary two fields of its parameter record. The result must still be a pair of arrays with the original shapes.",
        ) +
          q("imports") +
          q("types"),
      ) +
      q("dense", "owner-chart", "query keys dense") +
      para(
        "The simplest interpretation gives each query head a matrix of its own. Here are two alternatives. First, give the two heads in each group the same query matrix. We initialize the shared matrix by averaging the two trained matrices.",
      ) +
      q("pool", "owner-chart", "pool repeat_bank") +
      q("tie", "owner-chart", "shared resume") +
      para(
        "Second, compute each query matrix from the key matrix for its bank. We fit an eight-by-eight coefficient matrix for each head by least squares. Changing a key now changes the query as well.",
      ) +
      q("project", "owner-chart", "matmul") +
      q("depend", "owner-chart", "keys coeff project") +
      para(
        "We apply the two handlers to the same computation, <code>dense()</code>. Compare the effect rows that remain.",
      ) +
      q("apply", "owner-chart", "tied coupled") +
      plate(
        "owner-chart",
        select(
          "parameterization",
          "Where does the query come from?",
          ["Four independent matrices", "One matrix per group", "The key and four factors"],
          2,
        ) +
          '<div class="flow" id="request-log"></div><table><thead><tr><th>Owner</th><th>Size</th><th>Reads</th><th>‖∇‖</th></tr></thead><tbody id="owner-table"></tbody></table><div id="owner-mass"></div>',
      ) +
      para(
        "With the last interpretation, the key is read once to construct the query and once as the key itself. We need one gradient that accounts for both uses. Counting the requests would overestimate how many parameters we have to fit.",
      ) +
      aside(
        "How do we hand the resulting computation to an optimizer?",
        para(
          "Bind each of the remaining requests with a reader. The key argument appears only once in the last binder.",
        ) +
          q("bind") +
          para(
            "The type of the optimizer’s argument follows from the remaining row. First, construct one projection for each field. Then construct the declaration that passes those projections to the appropriate binder. The path between models will take two additional arguments.",
          ) +
          q("arguments") +
          q("close") +
          para(
            "Each splice generates one entry point. Changing the field types in the row changes the record accepted by that entry point.",
          ) +
          q("splices"),
      ) +
      para(
        "We’ve changed which parameters determine the projections. We can also ask how much of the change in the prediction comes from the new initial values and how much comes from the way we update them.",
      ) +
      q("objective", "owner-chart", "D.plan_loss") +
      plate("learning-routes", '<div id="reindexed"></div>') +
      para(
        "In each row we take one step of size 0.05 toward the developer statement. The three starting points differ, and the gradients live in different spaces. This comparison alone cannot tell us which model we would prefer after training.",
      ) +
      aside(
        "Can we obtain the same predictions by composing parameter maps?",
        para(
          "Each module below implements the same interface. Its source is a choice of coordinates. Its target is the pair of arrays the original model expects.",
        ) +
          q("maps") +
          q("couple") +
          para(
            "Collect the inputs we’re holding fixed in one record. The planner plugs the two varying fields into the block and reads the scores at the planning position.",
          ) +
          q("frozen") +
          q("model") +
          para(
            "The functor <code>Models.Reindex</code> precomposes a parameter map with that planner. We check the scores and their derivatives against the handler implementation for each of the three entry points.",
          ) +
          q("reindex") +
          q("calls"),
      ),
  );
  const variants = ["dense", "tied", "coupled"].map((k) => data.variants[k]);
  on("parameterization", () => {
    const r = variants[+$("parameterization").value];
    $("owner-table").innerHTML = r.owners
      .map(
        (o) =>
          '<tr><th scope="row">' +
          o.name +
          "</th><td>" +
          num(o.size) +
          "</td><td>" +
          o.reads +
          "</td><td>" +
          small(o.gradNorm) +
          "</td></tr>",
      )
      .join("");
    $("request-log").textContent = r.events
      .map((e) => e.name + (e.handler.includes(":reading") ? "" : " (" + e.handler + ")"))
      .join(" → ");
    $("owner-mass").innerHTML = bars([["Designer", r.p[0]]]);
    $("owner-chart-note").textContent =
      num(r.coordinates) +
      " query and key coordinates, " +
      num(r.total) +
      " parameters in all. The last column gives the gradient norm for the loss on the developer statement.";
  });
  $("reindexed").innerHTML = arrows(
    ["Independent", "Tied", "From keys"],
    variants.map((r) => r.p[1]),
    variants.map((r) => r.after[1]),
  );
  $("learning-routes-note").textContent =
    "Probability of choosing the developer first, before (open circle) and after (filled circle) updating the query and key parameters.";
  insert(
    "history-state",
    "interpolate",
    "Is a zero coefficient the same as skipping a branch?",
    para(
      "Interpolate between the trained queries and the queries we’ve just constructed. Set the coefficient to zero. The output of the alternative branch now has no effect on the answer. Did we still read its parameters?",
    ) +
      q("blend", "path-figure", "alpha") +
      q("second", "path-figure", "enabled coupled") +
      plate(
        "path-figure",
        select("destination", "Interpolate toward", ["Queries derived from keys", "Tied queries"]) +
          slide("alpha", "Coefficient", 10, 0) +
          '<label class="tick"><input type="checkbox" id="bypass"> Skip the alternative branch</label><div id="path-plot"></div><div id="path-reads" class="flow"></div>',
      ) +
      para(
        "Now skip the branch. The declared row still includes the parameters the computation might request. Only the trace tells us which ones this run used.",
      ) +
      aside(
        "What changes in the other branch?",
        para(
          "We replace the coefficient matrices with the two shared projections. The two binders expose the same controls, though their parameter records have different fields.",
        ) +
          q("path") +
          q("bindPath"),
      ),
  );
  on("destination alpha bypass", () => {
    const k = +$("destination").value ? "tied" : "coupled",
      rows = data.paths[k],
      skip = $("bypass").checked;
    const i = +$("alpha").value,
      r = skip ? data.inactive[k] : rows[i];
    $("alpha").disabled = skip;
    $("alpha-out").textContent = skip ? "unused" : r.alpha.toFixed(1);
    const y = (a) => 146 - 130 * a.p[0];
    $("path-plot").innerHTML =
      '<svg viewBox="0 0 430 173" aria-hidden="true"><path d="M22 16V146H408" fill="none" stroke="#a4b4c9"/><polyline fill="none" stroke="#3157c8" stroke-width="2.5" points="' +
      rows.map((a, j) => 22 + 38 * j + "," + y(a)).join(" ") +
      '"/><circle r="5" fill="#994913" cx="' +
      (22 + 38 * (skip ? 0 : i)) +
      '" cy="' +
      y(r) +
      '"/><text x="22" y="165">0</text><text x="396" y="165">1</text><text x="29" y="130">P(designer)</text></svg>';
    $("path-reads").textContent = Object.entries(r.reads)
      .map(([label, n]) => label + " × " + n)
      .join("   ");
    $("path-figure-note").textContent =
      "Designer first, " +
      p(r.p[0]) +
      ". " +
      (skip
        ? "The coefficient no longer occurs in this computation."
        : "The derivative of the loss with respect to the coefficient is " + small(r.slope) + ".");
  });
}

function reasoning(source, data, highlight) {
  const q = program(
    "policy.qvr",
    source,
    {
      imports: "import std.data",
      types: "family Rows",
      offer: "define offer",
      search: "export define search",
      advance: "    define advance",
      inspect: "export define inspect",
      mass: "export define likelihood",
      transition: "    define transition",
      losses: "family Losses",
      matches: "    define matches",
      utility: "    define utility",
      trace: "export define trace_loss",
      dpo: "export define preference",
    },
    highlight,
  );
  const percent = (x) => (100 * x).toFixed(3) + "%";
  insert(
    "prose-model",
    "traces",
    "What if we only care who contributed to C?",
    para(
      "If we ask who designed C, only one of our two statements will do. But if we ask for someone who either designed or developed C, both will do. Can we teach the model to give us a name without telling it which of the two statements to use?",
    ) +
      para(
        "To isolate this question, we’ll fix the wording of each clause and let the model make two decisions. First, which edge should it use? Second, should it end the sentence or say <em>and</em>? We’ve been making this last decision for the model.",
      ) +
      aside(
        "How do the two workspaces communicate?",
        para(
          "The <code>lm</code> package provides a distribution over strings and an objective for preferences. The neural models workspace provides the decoder, the task and the verifier. Three rows of scores connect them. The first is for the two edges. The next two are for punctuation given each edge.",
        ) +
          q("imports") +
          q("types"),
      ) +
      para(
        "The task offers two actions at each decision. We pass it a policy that reads the row for the current state. The budget limits us to two decisions, so choosing to continue leaves us with an unfinished answer.",
      ) +
      q("offer", "tree-chart", "offer") +
      q("search", "tree-chart", "C.enumerate policy") +
      q("advance", "tree-chart", "C.Refine C.Emit C.Finish") +
      plate("tree-chart", '<div id="paths"></div><div id="route-text" class="passage"></div>') +
      para(
        "Select the period on each branch. The verifier allows either property, provided the statement has the right identifier, source and target. An unfinished path makes no claim for the verifier to accept.",
      ) +
      q("inspect", "tree-chart", "V.verify V.Accepted") +
      para(
        "A prefix of a string and a completed string have different probabilities. The two operations below come from <code>lm.autoregressive</code>. What event accounts for the difference?",
      ) +
      q("mass", "tree-chart", "AR.prefix_log_mass AR.log_mass") +
      para(
        "For an empty history, the only legal event is a choice of relation. After that choice, the transition delegates to <code>N.event</code>. The absence of another token now means stopping. We associate that event with column zero, the period.",
      ) +
      q("transition", "tree-chart", "N.event D.None") +
      para(
        "Adding the masses of the two completed paths gives " +
          percent(data.answerMass) +
          ". The remaining " +
          percent(data.unfinishedMass) +
          " goes to paths that request another clause. A likely first move can thus begin a very unlikely complete answer.",
      ),
  );
  function path(i) {
    const r = data.routes[Math.floor(i / 2)],
      stop = i % 2 === 0;
    $("paths").innerHTML = data.routes
      .map(
        (row, j) =>
          "<div><span>" +
          row.type +
          "<b>" +
          p(row.prefixMass) +
          "</b></span><div>" +
          [row.stopMass, row.continueMass]
            .map(
              (mass, k) =>
                '<button aria-pressed="' +
                (2 * j + k === i) +
                '" data-path="' +
                (2 * j + k) +
                '">' +
                (k ? "and" : "period") +
                "<b>" +
                percent(mass) +
                "</b></button>",
            )
            .join("") +
          "</div></div>",
      )
      .join("");
    for (const b of $("paths").querySelectorAll("button"))
      b.onclick = () => {
        path(+b.dataset.path);
        $("paths").querySelector("[aria-pressed=true]").focus({ preventScroll: true });
      };
    $("route-text").textContent = "C " + r.phrase + " Dennis M. Ritchie" + (stop ? "." : " and …");
    $("tree-chart-note").textContent =
      (stop ? r.verdict : r.continuationVerdict) +
      ". Multiply the probability of the prefix (" +
      p(r.prefixMass) +
      ") by the conditional probability of " +
      (stop ? "stopping" : "continuing") +
      " (" +
      percent((stop ? r.stopMass : r.continueMass) / r.prefixMass) +
      ") to get " +
      percent(stop ? r.stopMass : r.continueMass) +
      " for this path.";
  }
  path(0);
  insert(
    "prose-model",
    "objectives",
    "What should we reward?",
    para(
      "Consider four observations we might make about the same computation. We might see a particular answer with its derivation, just the answer, a reward, or a preference for one derivation over another.",
    ) +
      para(
        "Suppose first that we observe the complete sentence about the developer. We can score the sequence of actions that produced it.",
      ) +
      q("trace", "loss-chart", "R.supervised") +
      para(
        "Suppose instead that we know only that the answer must be Ritchie. We need to sum the probabilities of the two ways to get that answer before taking the negative logarithm. A third possibility is to maximize the expected reward for completing either path.",
      ) +
      q("losses", "loss-chart", "R.marginal R.expectation") +
      aside(
        "How do we map the same verdict to two training signals?",
        para(
          "The marginal needs a predicate on complete paths. The expectation needs a number. We reuse the verifier in both cases and assign zero reward to an unfinished answer.",
        ) +
          q("matches") +
          q("utility"),
      ) +
      para(
        'Finally, suppose we prefer the developer statement, even though both answers are acceptable. In <a href="https://arxiv.org/pdf/2305.18290v3#page=4">direct preference optimization (Rafailov et al., 2023, Eq. 7)</a>, we compare the relative log probabilities of the two completions under the current model and a fixed reference. We’ll use the original checkpoint as the reference and set β to 0.5.',
      ) +
      q("dpo", "loss-chart", "T.joint O.dpo") +
      plate(
        "loss-chart",
        select("loss-choice", "Observe", [
          "Developer trace",
          "Correct name",
          "Reward for completion",
          "Preference for the developer",
        ]) + '<div id="updates"></div><div class="gradient-field" id="gradient-field"></div>',
      ) +
      para(
        "The answer loss is −log <em>P</em> and the outcome loss here is −<em>P</em>, where <em>P</em> is the probability of a verified answer. Their gradients thus point in the same direction. At a completion probability of about half a percent, their magnitudes differ by a factor of nearly 200.",
      ) +
      para(
        'We chose the preference label for this experiment. We have no evidence that a reader would actually prefer either statement. <a href="#workbench">Try the resulting weights on another language</a>.',
      ),
  );
  const keys = ["trace", "answer", "outcome", "dpo"];
  on("loss-choice", () => {
    const i = +$("loss-choice").value,
      r = data.losses[keys[i]];
    $("updates").innerHTML = arrows(
      ["Developer first", "Answer complete"],
      [data.routes[1].prefixMass, data.answerMass],
      [r.after.prefix[1], r.after.answerMass],
    );
    $("gradient-field").innerHTML =
      "<table><thead><tr><th>Decision</th><th>First score</th><th>Second</th></tr></thead><tbody>" +
      r.scoreGradient
        .map(
          ([a, b], i) =>
            '<tr><th scope="row">' +
            ["Edge", "After P287", "After P178"][i] +
            "</th><td>" +
            small(a) +
            "</td><td>" +
            small(b) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>";
    $("loss-chart-note").textContent =
      "One step of size " +
      data.rate +
      " on the word and pointer matrices. The table gives derivatives of the loss for designer versus developer in row one and period versus continued text in rows two and three. Completion changes from " +
      percent(data.answerMass) +
      " to " +
      percent(r.after.answerMass) +
      ".";
  });
}

// Apply the actual QVR score cotangents to the two linear readouts. The
// remaining weights are frozen. These matrices are private to the new model.
function update(model, policy, name) {
  const d = policy.losses[name].scoreGradient,
    { prefix, rate } = policy;
  const { state, graph } = forward(model, prefix);
  const { v, d: width } = model.config;
  const pointer = model.weights.pointer.slice();
  const word = model.weights.word.slice();
  const index = (s) => model.vocab.indexOf(s);
  const states = policy.routes.map(
    (r) =>
      forward(model, [
        ...prefix,
        index("<" + r.type + ">"),
        ...r.phrase.split(" ").map(index),
        index("<object>"),
      ]).state,
  );
  for (let i = 0; i < width; i++) {
    for (let j = 0; j < width; j++)
      pointer[i * width + j] -= rate * state[i] * (d[0][0] * graph[1][j] + d[0][1] * graph[2][j]);
    [".", "and"].forEach(
      (t, j) =>
        (word[i * v + index(t)] -= rate * (states[0][i] * d[1][j] + states[1][i] * d[2][j])),
    );
  }
  return { ...model, weights: { ...model.weights, word, pointer } };
}

function variants(model, execution, coordinates, policy) {
  const result = new Map([["trained", model]]);
  for (const row of execution.groups) {
    const keys = {};
    for (const name of ["key", "val"]) {
      const w = model.weights[name],
        stride = w.length / 2;
      keys[name] = Float32Array.from(
        row.source.flatMap((j) => Array.from(w.slice(j * stride, (j + 1) * stride))),
      );
    }
    result.set(row.id, {
      ...model,
      config: { ...model.config, g: row.banks },
      assignment: row.assignment,
      weights: { ...model.weights, ...keys },
    });
  }
  const blank = {
    ...model,
    weights: { ...model.weights, position: new Float32Array(model.weights.position.length) },
  };
  result.set("none", blank);
  result.set("rotary", { ...blank, rotation: 0 });
  result.set("shifted", { ...blank, rotation: 7 });
  const { key, q } = model.weights;
  const shared = q.map((v, i) => (v + q[i ^ 256]) / 2);
  const factored = q.map((_, i) => {
    const h = Math.floor(i / 256),
      row = Math.floor(i / 8) % 32;
    let s = 0;
    for (let t = 0; t < 8; t++)
      s += key[((h >> 1) * 32 + row) * 8 + t] * coordinates.coefficients[(h * 8 + t) * 8 + (i % 8)];
    return s;
  });
  result.set("tied", { ...model, weights: { ...model.weights, q: shared } });
  result.set("coupled", { ...model, weights: { ...model.weights, q: factored } });
  for (const name of Object.keys(policy.losses)) result.set(name, update(model, policy, name));
  // Refuse stale exports before exposing the models to the reader.
  const prob = (scores) => 1 / (1 + Math.exp(scores[1] - scores[0]));
  for (const [name, expected] of [
    ...execution.groups.map((r) => [r.id, r.prediction.design]),
    ...execution.positions
      .filter((r) => r.id !== "learned")
      .map((r) => [r.id, r.prediction.design]),
    ["tied", coordinates.variants.tied.p[0]],
    ["coupled", coordinates.variants.coupled.p[0]],
    ...Object.entries(policy.losses).map(([name, r]) => [name, r.after.prefix[0]]),
  ]) {
    const check = forward(result.get(name), policy.prefix);
    if (!(Math.abs(prob(check.copy.slice(1, 3)) - expected) < 1e-4))
      throw Error("Inconsistent QVR replay for " + name);
  }
  for (const [name, r] of Object.entries(policy.losses)) {
    const m = result.get(name);
    policy.routes.forEach((route, i) => {
      const ids = [
        ...policy.prefix,
        ...["<" + route.type + ">", ...route.phrase.split(" "), "<object>"].map((s) =>
          m.vocab.indexOf(s),
        ),
      ];
      const w = forward(m, ids).word;
      const stop = prob([w[m.vocab.indexOf(".")], w[m.vocab.indexOf("and")]]);
      if (!(Math.abs(stop * r.after.prefix[i] - r.after.stop[i]) < 1e-4))
        throw Error("Updated word projection mismatch");
    });
  }
  return result;
}

export async function experiments(model, highlight) {
  const files = ["execution", "architecture", "coordinates", "policy", "control"];
  const [[es, e], [as, a], [cs, c], [ps, d], [rs, r]] = await Promise.all(
    files.map((name) => Promise.all([load(name + ".qvr"), load(name + ".json")])),
  );
  if (
    [r.model_sha256, e.model_sha256, a.model_sha256, d.model_sha256].some(
      (s) => s !== c.modelSha256,
    )
  )
    throw Error("Mixed model revisions");
  const choices = variants(model, e, c, d);
  execution(es, e, highlight, model);
  architecture(as, a, highlight, e.depth, await load("definitions.json"));
  control(rs, r, highlight, model);
  coordinates(cs, c, highlight);
  reasoning(ps, d, highlight);
  return choices;
}

function control(source, data, highlight, model) {
  const q = program(
    "control.qvr",
    source,
    {
      effect: "import execution",
      types: "family Answer",
      step: "define step",
      plan: "define plan",
      skip: "handler skip",
      again: "handler again",
      blend: "handler blend",
      fork: "handler fork",
      short: "export define short",
      looped: "export define looped",
      hidden: "export define hidden",
      answers: "export define answers",
    },
    highlight,
  );
  const predict = (n, weight) => {
    const { copy } = forward(model, data.prefix, n, weight);
    return 1 / (1 + Math.exp(copy[2] - copy[1]));
  };
  const a = predict(1),
    b = predict(2);
  if (
    !(
      Math.abs(a - data.short) < 1e-4 &&
      Math.abs(b - data.looped) < 1e-4 &&
      data.rows.every(
        (r) =>
          Math.abs(predict(2, r.p) - r.hidden) < 1e-4 &&
          Math.abs((1 - r.p) * a + r.p * b - r.answers) < 1e-4,
      )
    )
  )
    throw Error("Handler replay differs from QVR");
  const key = data.rows[2];
  insert(
    "interpretation",
    "control",
    "When is a loop a special case of a branching program?",
    para(
      "Suppose we’ve applied the transformer once. The probability of mentioning the designer first is " +
        p(a) +
        ". After a second pass, it’s " +
        p(b) +
        ". Can we use the two computations to get a probability <em>lower than either one</em>?",
    ) +
      para(
        "We’ve been using a handler to decide which parameters a block reads. What if we also use one to decide which parts of the program to run, and how often to run them?",
      ) +
      para(
        "We’ll have the program ask for a stream of hidden states. The handler can give it the state it already has or the result of applying the block to that state.",
      ) +
      q("effect", "resumption", "extra Route") +
      aside(
        "What do we need to run a block?",
        para(
          "We reuse the block, the mask and the two readouts from the bank experiment. Each pass asks for the same weights. We put the reader outside the handler for the extra step. Thus both branches can consult the same reader without having to copy a record of parameters.",
        ) +
          q("types") +
          q("step"),
      ) +
      para(
        "Consider what remains to be done at the point where the program makes its request. Given a reply <code>z</code>, we’ll apply the block to <code>z</code> and compute the probabilities of the two edges. We’ll refer to this part of the program as the <em>continuation</em>.",
      ) +
      q("plan", "resumption", "route.extra step E.project softmax weights.ask") +
      para(
        "Calling <code>resume</code> runs that continuation on its argument. With <code>skip</code>, the continuation does all the work. With <code>again</code>, the handler does one pass and the continuation does the second. This gives us our loop.",
      ) +
      q("skip", "resumption", "resume") +
      q("again", "resumption", "step resume") +
      plate(
        "resumption",
        select(
          "reply",
          "Handle the request",
          ["Skip the extra pass", "Take the extra pass", "Mix states", "Mix answers"],
          1,
        ) +
          '<pre id="active-clause" aria-label="Handler body"></pre><div id="resume-drawing"></div><div id="route-score" aria-live="polite"></div>',
      ) +
      para(
        "We can also take a weighted average of the two possible replies. The handler still calls <code>resume</code> once. We run the remainder of the program on the average.",
      ) +
      q("blend", "resumption", "resume p") +
      para(
        "Now move the averaging operation outside <code>resume</code>. The annotation <code>resumes omega</code> allows us to run the same continuation more than once. Here, we run it once for each reply. Each run gives a distribution over the two edges.",
      ) +
      q("fork", "resumption", "omega resume a b") +
      para(
        "If we choose the extra pass with probability <em>p</em>, the probability of describing the designer first is the weighted average of the two probabilities. What happens if we use <em>p</em> to mix the states instead?",
      ) +
      plate(
        "nonlinear",
        slide("mix", "Weight on the extra pass", 20, 2) +
          '<div id="mixture-chart"></div><div id="mixture-caption" aria-live="polite"></div>',
      ) +
      para(
        "At " +
          p(key.p) +
          ", mixing answers gives " +
          p(key.answers) +
          ". Mixing states gives " +
          p(key.hidden) +
          ", below both endpoints. To see why the two operations might disagree, consider what we put between them. Even if the block were linear, the softmax at the end of the continuation generally wouldn’t preserve averages.",
      ) +
      para(
        "Now suppose we observe the designer relation and want to learn <em>p</em>. Hold every tensor fixed. Which way should we move <em>p</em> to increase the probability of that observation?",
      ) +
      plate(
        "control-gradient",
        '<label class="slider">Initial weight <output id="initial-weight"></output><input type="range" min="0" max="20" value="2" id="initial"></label><div id="control-step"></div>',
      ) +
      para(
        "At 10%, the two derivatives have opposite signs. The same observation thus favors <em>less</em> weight on the extra pass when we mix states and <em>more</em> when we mix answers. We’ve held fixed even the code that asks for the extra pass. All we changed was how the handler used the continuation.",
      ) +
      para(
        'Each of these models is an interpretation of <code>plan</code>. We can thus ask what we’d learn about the interpretation from observing which relation the model chose. We’ll come back to <a href="#inference">a version of this question</a> once we’ve specified which programs to consider.',
      ) +
      aside(
        "Where do we choose the interpretation?",
        para(
          "Here are the four calls. Each handler discharges the same request. The empty effect row on the result tells us we can run the computation without providing another handler.",
        ) +
          q("short") +
          q("looped") +
          q("hidden") +
          q("answers"),
      ) +
      para(
        '<a id="try-handler" href="#workbench">Use this handler to generate a sentence</a>. We’ll make the decision afresh at each word. This differs from choosing a depth once for an entire sentence.',
      ),
  );
  const plot = (index) => {
    const row = data.rows[index],
      x = (i) => 43 + 15 * i,
      y = (v) => 174 - 360 * (v - 0.5);
    const curve = (field, color) =>
      '<polyline fill="none" stroke="' +
      color +
      '" stroke-width="2.7" points="' +
      data.rows.map((r, i) => x(i) + "," + y(r[field])).join(" ") +
      '"/><circle fill="' +
      color +
      '" cx="' +
      x(index) +
      '" cy="' +
      y(row[field]) +
      '" r="5"/>';
    $("mix-out").textContent = p(row.p);
    $("initial-weight").textContent = p(row.p);
    const next = (slope) => Math.max(0, Math.min(1, row.p - 0.01 * slope));
    $("control-step").innerHTML = arrows(
      ["Mix states", "Mix answers"],
      [row.p, row.p],
      [next(row.hiddenSlope), next(row.answersSlope)],
    );
    $("control-gradient-note").textContent =
      "One step of size 0.01 on the negative log probability of the designer edge, clipped to [0, 1]. The derivatives with respect to p are " +
      row.hiddenSlope.toFixed(3) +
      " for states and " +
      row.answersSlope.toFixed(3) +
      " for answers. Both sliders set the same initial weight.";
    $("mixture-chart").innerHTML =
      '<svg viewBox="0 0 358 207" aria-hidden="true">' +
      [0.5, 0.6, 0.7, 0.8, 0.9]
        .map(
          (v) =>
            '<path d="M43 ' +
            y(v) +
            ' h300" stroke="#d3def2"/><text x="2" y="' +
            (y(v) + 4) +
            '">' +
            Math.round(100 * v) +
            "%</text>",
        )
        .join("") +
      '<path d="M' +
      x(index) +
      ' 20V174" stroke="#54617a" stroke-dasharray="3 3"/>' +
      curve("hidden", "#994913") +
      curve("answers", "#3157c8") +
      '<text x="43" y="199">Skip</text><text x="343" y="199" text-anchor="end">Extra pass</text></svg>';
    $("mixture-caption").innerHTML =
      "<span>Mix states <b>" +
      p(row.hidden) +
      "</b></span><span>Mix answers <b>" +
      p(row.answers) +
      "</b></span>";
    $("nonlinear-note").textContent =
      "Probability of describing the designer first. Each point is a saved QVR run on the same input. The two predictions differ by " +
      (100 * Math.abs(row.hidden - row.answers)).toFixed(2) +
      " percentage points.";
  };
  function draw() {
    const i = +$("reply").value,
      r = data.rows[+$("mix").value];
    const diagram = (text, x, y, kind = "") =>
      '<text x="' +
      x +
      '" y="' +
      y +
      '" class="' +
      kind +
      '" text-anchor="middle">' +
      text +
      "</text>";
    const body = clauses[i].textContent.split("resumes ")[1].split("\n").slice(1);
    $("active-clause").innerHTML = highlight(body.map((l) => l.slice(8)).join("\n"));
    const two = i === 3,
      split = i >= 2;
    const main = split ? (two ? 134 : 82) : 61;
    const trace = (x, extra) =>
      diagram(extra ? "step(x)" : "x", x, 48, "incoming") +
      diagram("↓", x, 68) +
      (two
        ? diagram("step → score", x, 90, "tail") +
          diagram("↓", x, 109) +
          diagram(p(extra ? b : a), x, 129)
        : "");
    const wiring = split
      ? '<path d="M172 20L88 33M172 20L256 33M88 ' +
        main +
        "L172 " +
        (main + 14) +
        "L256 " +
        main +
        '" fill="none" stroke="#90a5cb"/>' +
        trace(88, false) +
        trace(256, true) +
        diagram("average", 172, main + 30)
      : diagram(i ? "step(x)" : "x", 172, 50, "incoming");
    const end = two ? main + 30 : split ? main + 73 : main + 42;
    $("resume-drawing").innerHTML =
      '<svg viewBox="0 0 344 ' +
      (end + 15) +
      '" aria-hidden="true">' +
      diagram("perform route.extra(x)", 172, 15) +
      wiring +
      (two ? "" : diagram("↓", 172, end - 24) + diagram("step → score", 172, end, "tail")) +
      "</svg>";
    $("route-score").textContent = "Designer first, " + p([a, b, r.hidden, r.answers][i]);
    $("resumption-note").textContent =
      [
        "One resumption, one block application.",
        "One resumption, two applications of the same block.",
        "One resumption on the averaged state. Two block applications.",
        "Two resumptions, three block applications in all. Each path has its own readout.",
      ][i] +
      (split ? " Weight on the extra pass, " + p(r.p) + "." : "") +
      " Blue marks the continuation.";
  }
  // Link the source of each clause to the corresponding branch diagram.
  const clauses = [...document.querySelectorAll('#control [data-file="control.qvr"]')].filter(
    (el) => el.textContent.startsWith("handler "),
  );
  $("reply").onchange = draw;
  $("initial").oninput = () => {
    $("mix").value = $("initial").value;
    $("mix").oninput();
  };
  $("mix").oninput = () => {
    $("initial").value = $("mix").value;
    plot(+$("mix").value);
    draw();
  };
  $("try-handler").onclick = () => {
    const i = +$("reply").value;
    $("schedule").value = ["fixed", "fixed", "hidden", "answers"][i];
    $("loops").value = i === 0 ? "1" : "2";
    $("branch-mass").value = $("mix").value;
    $("schedule").onchange();
  };
  $("mix").oninput();
}
