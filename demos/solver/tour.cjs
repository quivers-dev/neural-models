// Exercise the solver's two training objectives using saved and live QVR runs.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function review(browser, width) {
  const page = await browser.newPage({ viewport: { width, height: 840 } });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto(process.argv[2]);
  const native = await page.locator("html").evaluate(el => el.hasAttribute("data-native"));
  const settled = async () => {
    await page.waitForFunction(() => !document.querySelector("#rerun").disabled);
    assert.match(await page.locator("#runtime").textContent(), native ? /live QVR/ : /saved QVR/);
  };
  await settled();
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
