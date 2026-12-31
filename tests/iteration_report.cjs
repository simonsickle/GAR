// Check the saved file in offline Chrome. No application server or model is required.
const assert = require("node:assert/strict");
const path = require("node:path");
const { existsSync, readFileSync } = require("node:fs");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");

const source = path.resolve(process.argv[2] || "results/iterations/index.html");
const url = pathToFileURL(source).href;
const preview = process.argv.includes("--fixture");
const primary = process.argv.includes("--primary");
const expected = primary ? {hotpot:1500} : {hotpot:1500, musique:600, squad:500, small:750, withheld:229};

async function inspect(page) {
  const errors = [], network = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("console", m => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("request", req => {
    if (!req.url().startsWith("file:")) network.push(req.url());
  });
  const loc = s => page.locator(s);
  const text = s => loc(s).innerText();
  const click = s => loc(s).click();
  const options = s => loc(s + " option").evaluateAll(nodes => nodes.map(n => n.value));
  const ready = () => loc("#app").waitFor({state:"visible", timeout:45000});
  await page.goto(url);
  await ready();
  assert.equal(await loc("#tabs button").count(), Object.keys(expected).length);
  assert.equal(await loc("#tabs").isHidden(), primary);
  assert.equal(await loc("#dataset").inputValue(),"hotpot");
  assert.equal(await loc("#case .proposal").count() >= 3,true);
  await click("#attribution > summary");
  assert.equal(await loc("#factor tbody tr").count(),3);
  assert.match(await text("#factor"), /Early stop/);
  await click("#attribution > summary");
  await click("#method-notes > summary");
  assert.match(await text("#notes"),/5,000/);
  await click("#method-notes > summary");
  await click("#methods [data-control=rag]");
  assert.equal(await loc("#compare").inputValue(),"rag");
  for (const [key,n] of Object.entries(expected)) {
    if (!primary) await click(`#tabs button[data-trial="${key}"]`);
    assert.equal(await loc("#dataset").inputValue(),key);
    if (!preview) assert.equal(await text("#position"),`1 of ${n.toLocaleString("en-US")}`);
    assert.equal(await loc("#caps button").count(),key==="hotpot"?4:3);
    await click("#caps [data-cap='4']");
    assert.match(await text("#effect"), /full run/);
    await click("#caps [data-cap='2']");
    assert.match(await text("#effect"), /rounds/);
    if (key === "withheld") {
      assert.equal(await loc("#measure").inputValue(),"abstain");
      assert.match(await text("#case .references"),/Original answer/);
    }
    const controls = await options("#control");
    if (key === "hotpot" && !preview) {
      assert(controls.includes("question-early") && controls.includes("question-once"));
    }
    for (const control of controls) {
      await loc("#compare").selectOption(control);
      assert.equal(await loc("#control").inputValue(),control);
      if (key !== "withheld") {
        await click("#coverage > summary");
        const rows = await loc("#coverage-body table").first().locator("tbody tr").evaluateAll(items =>
          items.map(tr => Array.from(tr.querySelectorAll("td"), td => Number(td.textContent.replaceAll(",", "")))));
        assert.equal(rows.reduce((sum, row) => sum + row[0], 0), preview ? 2 : n);
        for (const [count,wins,losses,net] of rows) {
          assert(wins + losses <= count);
          assert.equal(net, wins - losses);
        }
        assert.match(await text("#coverage-body"),/Exact if answered/);
        for (const [i, k] of ["gained","lost"].entries()) {
          assert.equal(rows[i][0], Number((await text(`#filters [data-filter="${k}"] span`)).replaceAll(",","")));
        }
        await click("#coverage > summary");
      } else {
        assert(await loc("#coverage").isHidden());
      }
      for (const metric of await options("#measure")) {
        if (key !== "withheld") await loc("#measure").selectOption(metric);
        const board=await text("#methods");
        assert.doesNotMatch(board,/\b(undefined|NaN|null)\b/);
        assert.match(await text("#headline"),/95% interval/);
        const totals = await loc("#filters [data-filter]").evaluateAll(nodes =>
          nodes.slice(0,3).map(n => Number(n.querySelector("span").textContent.replaceAll(",",""))));
        assert.ok(totals[1]+totals[2] <= totals[0]);
        assert.equal(totals[0],preview?2:n);
      }
      await click(".compare-trace > summary");
      assert(await loc(".compare-trace .step").first().isVisible());
      await click(".compare-trace > summary");
      for(const button of await loc("#filters button:enabled").all()) {
        await button.click();
        assert(await loc("article h3").isVisible());
      }
      await click("#filters [data-filter=all]");
    }
    await loc("#search").fill("gar-impossible-match-34466108");
    assert.match(await text("#case"),/No matching/);
    assert(await loc("#next").isDisabled());
    await loc("#search").clear();
    await click("#previous");
    assert.match(await text("#position"),/^([\d,]+) of \1$/);
    await click("#next");
    assert.match(await text("#position"),/^1 of /);
    if (await loc("#group-label").isVisible()) {
      const group = (await options("#group"))[1];
      await loc("#group").selectOption(group);
      assert((await text(".case-meta")).toLowerCase().includes(group.toLowerCase()));
      await loc("#group").selectOption("");
    }
    if (key === "hotpot") {
      await click("#filters [data-filter=new]");
      await loc(".trail .proposal summary").first().click();
      assert(await loc(".trail .proposal .query").first().isVisible());
      const details=loc(".trail .step:last-child .sources").first();
      await details.locator(":scope > summary").click();
      const cited=details.locator("details").filter({hasText:"Cited"}).first();
      await cited.locator("summary").click();
      assert(await cited.locator("mark").first().isVisible());
      await click("#filters [data-filter=all]");
    }
  }

  if (!primary) await loc("#tabs [data-trial=hotpot]").click();
  await loc("#control").selectOption("matched-rag");
  await loc("#measure").selectOption("em");
  await click("#next");
  const question=await text("article h3");
  await click("#permalink");
  const saved=page.url();
  await page.reload();
  await ready();
  assert.equal(await text("article h3"),question);
  assert.equal(await loc("#compare").inputValue(),"matched-rag");
  assert.equal(page.url(),saved);
  if (preview) {
    assert.match(question, /<\/script>/);
    assert.equal(await loc("article script").count(),0);
  }
  await page.emulateMedia({colorScheme:"dark"});
  for(const width of [820,760,430,390,350,320]) {
    await page.setViewportSize({width,height:860});
    for (const trial of primary ? ["hotpot"] : ["hotpot","musique","withheld"]) {
      if(!primary && width<=760) await loc("#dataset").selectOption(trial);
      else if(!primary) await click(`#tabs [data-trial=${trial}]`);
      const overflow=await page.evaluate(() => document.body.scrollWidth-innerWidth);
      assert.ok(overflow<=1,`Unexpected ${overflow}px overflow at ${width}px in ${trial}`);
    }
  }
  const report = path.join(__dirname,"../results/iterations/REPORT.md");
  if (!preview && existsSync(report)) {
    const anchors = [...readFileSync(report,"utf8").matchAll(/index\.html#([^\s)]+)/g)];
    for (const [,ref] of anchors) {
      if (primary && !ref.startsWith("hotpot/")) continue;
      await page.goto(url+"#"+ref);
      await ready();
      const [trial,id] = ref.split("/");
      assert.equal(await loc("#dataset").inputValue(),trial);
      assert((await text(".case-meta")).toLowerCase().includes(decodeURIComponent(id).toLowerCase()));
    }
  }
  await page.goto(pathToFileURL(path.join(path.dirname(source),"comparison.svg")).href);
  assert.equal(await loc("svg").count(),1);
  assert.equal(await loc("parsererror").count(),0);
  assert.deepEqual(errors,[]);
  assert.deepEqual(network,[]);
  console.log("Verified", Object.keys(expected).length, "datasets, paired controls, round limits, sources, bookmarks and mobile layouts offline");
}

(async()=>{
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1350,height:980}});
    page.setDefaultTimeout(6000);
    await inspect(page);
  } finally {
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
