// Optional end-to-end check for the complete, offline study. Requires Chrome and playwright-core.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");

async function checkReport(page, url) {
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.goto(url);
  await page.locator("#app").waitFor();
  const text = selector => page.locator(selector).innerText();
  const click = selector => page.locator(selector).click();
  assert.doesNotMatch(await text("#machine"), /PARTIAL/);
  await click("#cross summary");
  assert.equal(await page.locator("#crossTable table").count(), 2);
  assert.equal(await page.locator("#crossTable table").last().locator("tbody tr").count(), 2);
  await click("#cross summary");
  await click("#spacing summary");
  assert.equal(await page.locator("#spacingTable tbody tr").count(), 3);
  await click("#spacing summary");
  await click("#choices [data-choice=spacing]");
  assert.match(await text("#position"), /^1 of 193$/);
  assert.equal(await page.locator(".spacing-case[open] tbody tr").count(), 3);
  await click(".spacing-case .sources > summary");
  assert(await page.locator(".spacing-case .sources details summary").first().isVisible());
  await click("#choices [data-choice=all]");

  const tabs = await page.locator("#experiments button").all();
  assert.equal(tabs.length, 10);
  for (const tab of tabs) {
    await tab.click();
    const key = await tab.getAttribute("data-key");
    assert.equal(await page.locator("#experiment-select").inputValue(), key);
    assert((await text("#machine")).includes(key.startsWith("small") ? "Qwen3.5-4B" : "Qwen4"));
    if (key === "intervention") {
      await click('#stress [data-step="1"]');
      assert.match(await text("#probePosition"), /^2 of 80$/);
      continue;
    }
    if (key === "withheld") assert.match(await text("#headline"), /ABSTENTION RATE/);
    if (key === "hotpot" || key === "squad") {
      await click("#order summary");
      assert.equal(await page.locator("#orderTable tbody tr").count(), 2);
      await click("#order summary");
    }
    const options = await page.locator("#control option").evaluateAll(list => list.map(o => o.value));
    for (const option of options) {
      if (options.length > 1) await page.selectOption("#control", option);
      const filters = await page.locator("#choices button:not(:disabled)").all();
      for (const filter of filters) {
        await filter.click();
        assert(await page.locator("#example h3").isVisible());
        await page.locator("#example .sources summary").first().click();
        assert.doesNotMatch(await text("#regular"), /\b(?:undefined|NaN)\b/);
      }
      await click("#choices [data-choice=all]");
      await page.locator("#search").fill("a nonmatching value 802465785");
      assert.match(await text("#example"), /No matching/);
      await page.locator("#search").clear();
      await click('#regular [data-step="1"]');
      assert.match(await text("#position"), /^2 of /);
    }
  }
  const report = readFileSync(path.join(__dirname, "../results/REPORT.md"), "utf8");
  const refs = new Set([...report.matchAll(/index\.html#([^/)]+\/[^)]+)/g)].map(m => m[1]));
  assert(refs.size > 0);
  for (const ref of refs) {
    await page.goto(url + "#" + ref);
    await page.locator("#example a").filter({ hasText: ref.split("/")[1] }).waitFor();
  }
  await page.goto(url + "#hotpot");
  await click("#choices [data-choice=conflict]");
  assert(await page.locator(".drafts p.bad").first().isVisible());
  await click("#choices [data-choice=spacing]");
  await page.emulateMedia({ colorScheme: "dark" });
  for (const width of [320, 390, 680, 830, 1200]) {
    await page.setViewportSize({ width, height: 880 });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), String(width));
    if (width <= 830) {
      await page.selectOption("#experiment-select", "squad");
      assert.match(await text("#dataset"), /Single-passage/);
      await page.selectOption("#experiment-select", "hotpot");
    }
  }
  assert.deepEqual(errors, []);
  console.log("Offline report passed. Checked", tabs.length, "experiments and", refs.size, "linked cases.");
}

async function main() {
  const file = path.resolve(process.argv[2] || "results/index.html");
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({ offline: true, viewport: { width: 1280, height: 920 } });
    page.setDefaultTimeout(12000);
    await checkReport(page, pathToFileURL(file).href);
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
