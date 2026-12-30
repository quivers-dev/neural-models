// Exercise the solver's two training objectives using saved and live QVR runs.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

// Replay exactly the objective and edge mask chosen on the page.
async function checkRun({ response, mask, objective }, saved) {
  const live = await response.json();
  assert.equal(live.quivers, "0.99.0");
  const reference = saved[mask];
  assert.deepEqual(live.paths, reference.paths);
  function close(actual, expected) {
    assert.equal(actual.length, expected.length);
    actual.forEach((value, i) => {
      assert.ok(Math.abs(value - expected[i]) <= 1e-9 + 1e-8 * Math.abs(expected[i]),
        "Mask " + mask + ", objective " + objective + ": " + value + " vs " + expected[i]);
    });
  }
  close(live.prior, reference.prior);
  if (!live.paths.length) return;
  const step = live.steps[objective], baseline = reference.steps[objective];
  close([step.loss], [baseline.loss]);
  close(step.grad, baseline.grad);
  close(step.after, baseline.after);
}

async function review(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 840 } });
  const errors = [], runs = [];
  page.on("response", response => {
    const match = new URL(response.url()).pathname.match(/^\/run\/(\d+)\/(\d+)$/);
    if (match) runs.push({response, mask: Number(match[1]), objective: Number(match[2])});
  });
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(process.argv[2]);
  const native = await page.locator("html").evaluate(el => el.hasAttribute("data-native"));
  const settled = async () => {
    await page.waitForFunction(() => !document.querySelector("#rerun").disabled);
    assert.deepEqual(errors, []);
    assert.match(await page.locator("#runtime").textContent(), native ? /live QVR/ : /saved QVR/);
  };
  await settled();
  const loop = await page.locator("#loop").textContent();
  assert.match(loop, /S\.replicate\[Unit\]/);
  assert.match(loop, /S\.fold_left\[Unit, States\]\(step, x, passes_list\)/);
  const toggle = page.locator("#toggle");
  assert.equal(await toggle.textContent(), "Remove");
  await toggle.click();
  await settled();
  assert.equal(await toggle.textContent(), "Restore");
  const route = await page.locator("#meaning").textContent();
  await page.locator('[name="objective"][value="goal"]').check();
  await settled();
  assert.notEqual(await page.locator("#meaning").textContent(), route);
  await page.locator("#reset").click();
  await settled();
  assert.equal(await toggle.textContent(), "Remove");
  await page.locator("#observations summary").click();
  await page.locator("#next").click();
  assert.equal(await page.locator("#number").textContent(), "2");
  assert.ok((await page.locator("#matrix").innerHTML()).length);
  if (native) {
    assert.ok(runs.some(r => r.objective === 0) && runs.some(r => r.objective > 0));
    const saved = await page.evaluate(() => trained.experiments);
    for (const run of runs) await checkRun(run, saved);
  } else assert.equal(runs.length, 0);
  assert.deepEqual(errors, []);
  await page.close();
}

(async () => {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL });
  try {
    for (const width of [1360, 390, 320]) await review(browser, width);
  } finally {
    await browser.close();
  }
})();
