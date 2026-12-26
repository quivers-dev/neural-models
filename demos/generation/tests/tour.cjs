// Usage with Playwright installed: node tests/tour.cjs [http://127.0.0.1:8735/]
// Run against both the native server and an ordinary static HTTP server.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const demo = path.resolve(__dirname, "..");
const url = process.argv[2] || "http://127.0.0.1:8735/";
const workspace = process.env.QVR_NEURAL_SOURCE || path.join(demo, "../..");
const source = fs.readFileSync(
  path.resolve(workspace, "examples/generation/src/generation.qvr.md"),
  "utf8",
);
assert.equal(source, fs.readFileSync(path.join(demo, "generation.txt"), "utf8"));

async function review(browser, width, height) {
  const page = await browser.newPage({
    viewport: { width, height },
    reducedMotion: "reduce",
    hasTouch: width < 500,
  });
  const errors = [];
  const calls = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("request", (req) => calls.push(req.url()));
  page.setDefaultTimeout(10000);
  await page.goto(url);
  const native = await page.locator("html").evaluate((html) => html.hasAttribute("data-native"));
  await page.waitForSelector(".fan");
  assert.deepEqual(errors, []);
  const small = width <= 820;
  let scene = "predict";
  const figure = () => (small ? '[data-step="' + scene + '"] .inline-figure' : "#model");
  const text = (id) =>
    page.textContent(
      small && ["sample", "caption"].includes(id)
        ? figure() + ' [data-zone="' + id + '"]'
        : "#" + id,
    );
  await page.waitForSelector("html[data-tour=ready]");
  assert.equal(await page.locator(".inline-figure").count(), small ? 5 : 0);
  const opening = await text("sample");
  assert.match(opening, /C was developed by Dennis M\. Ritchie/);
  assert.equal(await text("plain-p"), "22.4%");
  assert.equal(await text("gated-p"), "81.6%");
  const moduleCode = async file => (await page.locator('[data-file="' + file + '"]').allTextContents()).join("\n");
  assert.match(await moduleCode("transformers/typing.qvr.md"), /export judgment TypeOf/);
  assert.match(await moduleCode("parameterizations/models.qvr.md"), /export view tie/);
  assert.match(await moduleCode("reasoning/verification.qvr.md"), /export view witness/);
  assert.match(await moduleCode("architecture.qvr"), /parse_proofs\(Schedule, sentence, 1\)/);
  assert.match(await moduleCode("architecture.qvr"), /marginalize z : Candidate/);
  const titles = await page.locator("#subject option").allTextContents();
  assert.equal(titles.length, 546);
  assert.equal(new Set(titles).size, titles.length);
  assert.equal(titles.filter((n) => n.startsWith("Swift (")).length, 2);
  assert.equal(await page.locator("#native").isVisible(), native);
  const fits = async () =>
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      `Overflow at ${width}×${height}`,
    );
  await fits();
  if (small) assert.ok(await page.locator("header nav").evaluate((nav) => nav.clientHeight < 50));
  const more = page.getByRole("button", { name: "Which data are we using?" });
  const notes = page.getByRole("dialog", { name: "Which data are we using?" });
  await more.evaluate((b) => b.scrollIntoView({ block: "center" }));
  const scroll = await page.evaluate(() => scrollY);
  for (const method of ["escape", "button", "backdrop"]) {
    if (small) await more.tap();
    else await more.click();
    assert.ok(await notes.isVisible());
    assert.ok(
      await notes.evaluate(
        (d) =>
          d.matches(":modal") &&
          d.scrollWidth <= d.clientWidth &&
          d.getBoundingClientRect().bottom <= innerHeight,
      ),
    );
    assert.ok((await text("coverage")).length > 20);
    if (method === "escape") await page.keyboard.press("Escape");
    if (method === "button") await notes.getByRole("button", { name: "Close data notes" }).click();
    if (method === "backdrop") await page.mouse.click(2, 2);
    await notes.waitFor({ state: "hidden" });
    await page.waitForFunction(
      () => document.activeElement === document.querySelector("#show-data"),
    );
    assert.equal(await page.evaluate(() => scrollY), scroll);
  }
  const excerpts = await page.locator("[data-code]").allTextContents();
  for (const line of excerpts
    .join("\n")
    .replace("loop(x, w, 2)", "loop(x, w, passes)")
    .split("\n")) {
    assert.ok(source.includes(line.trim()), line);
  }
  await page.locator(figure() + " [data-token='2']").press("Enter");
  assert.match(await text("caption"), /100%/);
  await page.locator(figure() + " [data-token='1']").press("Enter");
  const ref = page.locator("[data-code=predict] [data-name=p]").first();
  await ref.press("Enter");
  assert.equal(await page.locator(".fan .chosen .active").count(), 1);
  const popup = page.locator("#definition");
  assert.match(await popup.textContent(), /let p <- A.weights/);
  await page.keyboard.press("Escape");
  const sourceTabs = page
    .locator(".code-reader")
    .filter({ has: page.locator("[data-code=predict]") });
  await sourceTabs.getByRole("tab", { name: "Signature" }).click();
  assert.ok(await page.locator("[data-code=signature]").isVisible());
  await sourceTabs.getByRole("tab", { name: "Full predict" }).click();
  assert.equal(await sourceTabs.locator(".source-range").count(), 3);
  await sourceTabs.getByRole("tab", { name: "Readout" }).click();
  await page.locator('[data-code=predict] [data-name="L.readout"]').click();
  assert.match(await popup.textContent(), /export define readout/);
  const decoder = "transformers/decoder.qvr.md";
  const declaration = fs
    .readFileSync(path.resolve(workspace, "packages/transformers/src", decoder), "utf8")
    .split("\n")
    .findIndex((line) => line.startsWith("export define readout["));
  assert.ok(declaration >= 0);
  assert.ok((await popup.textContent()).endsWith(`${decoder}:${declaration + 1}`));
  await popup.getByRole("button", { name: "Close definition" }).click();
  assert.equal(
    await page.locator("details.aside pre[data-file],details.aside pre[data-code]").count(),
    0,
  );
  async function section(name, selector) {
    scene = name;
    await page
      .locator(`[data-step="${name}"]`)
      .evaluate((e) =>
        window.scrollBy(
          0,
          e.getBoundingClientRect().top - (innerWidth <= 820 ? innerHeight * 0.49 : 100),
        ),
      );
    await page.locator(selector).first().waitFor({ state: "visible" });
    await fits();
  }
  await section("attend", "[data-gate]");
  const designer = await text("sample");
  const gate = page.locator("[data-code=gate]");
  await gate.evaluate((el) => el.scrollIntoView({ block: "center" }));
  for (const [name, region] of Object.entries({
    scores: "scores",
    score: "score",
    relation: "lookup",
    conditioned: "conditioned",
    projection: "projection",
    gate: "gate",
    hint: "hint",
    x: "x",
    context: "context",
  })) {
    const occurrence = gate.locator('[data-name="' + name + '"]').first();
    if (!small) {
      await occurrence.hover();
      assert.equal(await page.locator("[data-region].active").count(), 1, name);
      assert.equal(await page.locator(".symbol.inspecting").count(), 1, name);
    }
    if (small) await occurrence.tap();
    else await occurrence.click();
    await popup.waitFor({ state: "visible" });
    assert.equal(await text("definition-name"), name);
    assert.equal(await page.locator("[data-region].active").getAttribute("data-region"), region);
    assert.equal(await page.locator("button.symbol.inspecting").count(), 1);
    assert.ok((await popup.locator("output").textContent()).length > 0);
    assert.ok((await popup.locator("pre").textContent()).includes(name));
    assert.ok(await popup.evaluate((d) => d.scrollWidth <= d.clientWidth + 1));
    await page.keyboard.press("Escape");
  }
  await page.getByRole("button", { name: "Inspect projection", exact: true }).press("Enter");
  assert.equal(await text("definition-name"), "projection");
  await page.keyboard.press("Escape");
  await page.click("[data-gate=off]");
  await gate.locator("[data-name=gate]").first().click();
  assert.equal(await popup.locator("output").textContent(), "0.0000");
  await page.keyboard.press("Escape");
  await page.click("[data-gate=P287]");
  assert.equal(opening.replace("developed", "designed"), designer);
  if (width < 500) await page.tap("[data-gate=P178]");
  else await page.click("[data-gate=P178]");
  assert.equal(await text("sample"), opening);
  await page.click("[data-gate=P287]");
  await section("history", ".attention");
  assert.equal(await page.locator(".attention strong").count(), 3);
  await section("repeat", "[data-passes]");
  await page.locator("[data-passes='1']").press("Enter");
  assert.match(await page.textContent("[data-code=repeat]"), /loop\(x, w, 1\)/);
  assert.equal(await page.locator(".steps svg").count(), 2);
  assert.notEqual(await text("sample"), designer);
  await page.click("[data-passes='2']");
  assert.equal(await text("sample"), designer);
  await section("check", "[data-draft]");
  assert.equal(await page.locator("[data-draft]").count(), 5);
  await page.click("[data-draft='4']");
  assert.ok(await page.locator(figure() + " .unsupported").count());
  await section("predict", ".fan");
  assert.equal(await text("sample"), opening);

  await page.locator("#lab").scrollIntoViewIfNeeded();
  const remove = page.getByRole("checkbox", { name: "Allow designed by Dennis M. Ritchie" });
  const developer = page.locator("#lab").getByRole("button", {
    name: "developed by Dennis M. Ritchie",
    exact: true,
  });
  assert.match(await text("citation"), /P287/);
  await remove.uncheck();
  assert.doesNotMatch(await text("output"), /designed by Dennis/);
  await developer.click();
  assert.equal(await remove.isChecked(), false);
  assert.match(await text("citation"), /P178/);
  assert.match(await text("output"), /developed by Dennis/);
  if (native) {
    await page.click("#verify");
    await page.waitForFunction(() =>
      document.querySelector("#result").textContent.includes("agree"),
    );
  }
  await page.click("[data-sentence='1']");
  assert.match(await text("citation"), /P571/);
  await page.click("#none");
  assert.match(await text("output"), /No evidence/);
  assert.equal(await text("citation"), "");
  await page.click("#restore");
  assert.equal(await remove.isChecked(), true);
  await page.selectOption("#subject", "Q28865");
  assert.match(await text("output"), /Python/);
  await page
    .locator("#lab")
    .getByRole("button", { name: "Wikipedia article links to C", exact: true })
    .click();
  assert.match(await text("citation"), /Wikipedia article/);
  const link = page.locator("#citation a");
  assert.match(await link.getAttribute("href"), /en\.wikipedia\.org.*oldid=/);
  await page.selectOption("#mode", "plain");
  await page.selectOption("#depth", "1");
  await page.click("#resample");
  await page.uncheck("#keep-designer");
  assert.match(await text("plan-output"), /was developed by/);
  await page.uncheck("#plan-1");
  assert.match(await text("plan-output"), /No statement/);
  await page.check("#plan-0");
  await page.check("#plan-1");
  const order = await text("slots");
  await page.click("#exchange");
  assert.notEqual(await text("slots"), order);
  await page.click("#exchange");
  await page.locator("#query").press("Home");
  assert.match(await text("visible-keys"), /1 of/);
  await page.locator("#query").press("End");
  assert.equal(await page.locator("#matrix .current.pad").count(), 6);
  await page.locator("#wiring button").nth(3).click();
  assert.match(await text("head-caption"), /head 3/);
  await page.selectOption("#prefix", "0");
  assert.match(await text("compare-depth"), /100%/);
  await page.locator("#fields button").nth(0).click();
  assert.match(await text("shape-info"), /1,024 parameters/);
  assert.match(await text("change"), /66\.0%/);
  await page.locator("#rate").press("Home");
  assert.doesNotMatch(await text("change"), /66\.0%/);
  await page.locator("#rate").press("End");
  await page.selectOption("#prefer", "0");
  assert.match(await text("effect-size"), /designed by/);
  await page.getByLabel("Same property").check();
  assert.match(await text("proof-result"), /Accepted/);
  await page.getByLabel("Same source").uncheck();
  assert.match(await text("proof-result"), /Rejected/);
  await page.selectOption("#network", "3");
  assert.match(await text("judged"), /no derivation/);
  await page.selectOption("#network", "5");
  assert.match(await text("judged"), /Hidden → Hidden/);
  await page.selectOption("#layout", "2");
  assert.match(await text("bank-chart-note"), /512 bytes/);
  await page.selectOption("#layout", "3");
  assert.match(await text("bank-chart-note"), /128 bytes/);
  await page.selectOption("#position-mode", "3");
  await page.locator("#threshold").press("End");
  assert.match(await text("halt-chart-note"), /exhausted/);
  await page.locator("#threshold").press("Home");
  assert.match(await text("halt-chart-note"), /After 0 passes/);
  await page.selectOption("#write-mode", "4");
  assert.match(await text("cache-chart-note"), /replaces/);
  await page.selectOption("#parameterization", "1");
  await page.selectOption("#destination", "1");
  await page.check("#bypass");
  assert.equal(await page.isDisabled("#alpha"), true);
  await page.uncheck("#bypass");
  await page.locator("#alpha").press("End");
  await page.selectOption("#prior", "1");
  await page.selectOption("#observed", "1");
  await page.click('[data-path="3"]');
  assert.match(await text("route-text"), /and …/);
  await page.selectOption("#loss-choice", "3");
  assert.match(await text("mixture-caption"), /59.3%.*74.6%/);
  for (const [i, word] of [
    "One resumption",
    "One resumption",
    "averaged",
    "Two resumptions",
  ].entries()) {
    await page.selectOption("#reply", String(i));
    assert.ok((await text("resumption-note")).includes(word));
  }
  assert.match(await text("control-gradient-note"), /4.180.*-0.160/);
  await page.locator("#initial").press("Home");
  assert.equal(await page.inputValue("#mix"), "0");
  await page.locator("#mix").press("ArrowRight");
  await page.locator("#mix").press("ArrowRight");
  assert.equal(await page.inputValue("#initial"), "2");
  assert.match(await text("active-clause"), /resume\(x\).*resume\(z\)/s);
  await page.click("#try-handler");
  assert.equal(await page.inputValue("#schedule"), "answers");
  assert.equal(await page.inputValue("#branch-mass"), "2");
  assert.equal(await page.isDisabled("#loops"), true);
  const mixture = await text("trace");
  await page.selectOption("#schedule", "hidden");
  assert.notEqual(await text("trace"), mixture);
  await page.locator("#branch-mass").press("End");
  const deep = await text("trace");
  await page.selectOption("#schedule", "fixed");
  assert.equal(await text("trace"), deep);
  for (const key of await page
    .locator("#variation option")
    .evaluateAll((rows) => rows.map((o) => o.value))) {
    await page.selectOption("#variation", key);
    assert.ok((await text("sentence")).includes("C"));
    await fits();
  }
  await page.selectOption("#variation", "trained");
  await page.fill("#prompt", "<script> who designed xyzzy");
  await page.click("#continuation button");
  assert.equal(await page.locator("#plain script").count(), 0);
  await page.locator("#workbench>details summary").first().click();
  await page.click("#parity");
  await page.waitForFunction(() =>
    document.getElementById("parity-result").textContent.includes("scores compared"),
  );
  assert.equal(await page.locator("#entity option").count(), 546);
  assert.match(await text("sentence"), /was designed by/);
  await page.locator("#sentence button").nth(2).click();
  assert.match(await text("trace"), /Generate/);
  if (native) {
    await page.click("#run-qvr");
    await page.waitForFunction(
      () => document.getElementById("comparison").textContent.includes("agree within"),
      null,
      { timeout: 300000 },
    );
    assert.match(await text("comparison"), /verified the triple/);
    await page.click("#differentiate");
    await page.waitForFunction(() =>
      document.getElementById("gradient-result").textContent.includes("predictions agree"),
    );
  }
  await page
    .locator("#input-edges")
    .getByRole("button", { name: /developed by Dennis/ })
    .click();
  assert.match(await text("sentence"), /was developed by Dennis/);
  await page.click("#clear-edges");
  assert.match(await text("sentence"), /No evidence/);
  await page.click("#reset-edges");
  await page.selectOption("#entity", "Q28865");
  assert.match(await text("sentence"), /Python/);
  await page.selectOption("#temperature", ".7");
  await page.selectOption("#loops", "1");
  await page.click("#rescore");
  await fits();
  await page.click("#local-model summary");
  await page.setInputFiles("#model-file", path.join(demo, "learned/model.json"));
  await page.waitForFunction(() =>
    document.getElementById("other-plan").textContent.includes("Edge "),
  );
  await page.selectOption("#other-depth", "1");
  await page.waitForFunction(
    () =>
      document.getElementById("other-sentence").textContent ===
      document.getElementById("sentence").textContent,
  );
  await page.click("#forget");
  assert.equal(await text("other-sentence"), "");
  await page.setInputFiles("#model-file", {
    name: "bad.json",
    mimeType: "application/json",
    buffer: Buffer.from("{}"),
  });
  await page.waitForFunction(() =>
    document.getElementById("import-status").textContent.includes("compatible"),
  );
  assert.equal(await page.locator("#listing,#source,#decoder-listing,#owners-listing").count(), 0);
  const files = [
    "generation.txt",
    "decoder.qvr",
    "owners.qvr",
    "control.qvr",
    "architecture.qvr",
    "policy.qvr",
    "coordinates.qvr",
    "execution.qvr",
  ];
  for (const file of files) {
    const expected =
      file === "generation.txt"
        ? source
            .split(/```qvr\n|```/)
            .filter((_, i) => i % 2)
            .join("\n")
        : fs.readFileSync(path.join(demo, file), "utf8");
    const selector = file === "generation.txt" ? "[data-code]" : '[data-file="' + file + '"]';
    const visible = (await page.locator(selector).allTextContents())
      .join("\n")
      .replace(/loop\(x, w, [12]\)/, "loop(x, w, passes)");
    const lines = visible
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean);
    for (const raw of expected.split("\n")) {
      const line = raw.trim();
      if (!line || line.startsWith("#")) continue;
      const i = lines.indexOf(line);
      assert.ok(i >= 0, "Not covered in the tour: " + file + " " + line);
      lines.splice(i, 1);
    }
  }
  await fits();
  assert.deepEqual(errors, []);
  assert.equal(
    calls.some((u) => u.includes("/api/")),
    native,
  );
  assert.ok(
    calls.every((u) => u.startsWith(url)),
    "No remote services",
  );
  console.log(`Passed ${width}×${height} ${native ? "live" : "static"}`);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL });
  try {
    for (const [width, height] of [
      [1360, 880],
      [390, 844],
      [320, 700],
    ])
      await review(browser, width, height);
  } finally {
    await browser.close();
  }
})();
