// Run with Playwright and Chrome against the local site or its GitHub Pages URL.
import { chromium } from "playwright";
import assert from "node:assert/strict";
const root = new URL(process.argv[2] || "http://127.0.0.1:8000/");
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const [width, height] of [[1440, 940], [1024, 768], [768, 900], [390, 844], [320, 568]]) {
    const page = await browser.newPage({viewport: {width, height}, reducedMotion: "reduce"});
    const failures = [];
    page.on("pageerror", e => failures.push(e.message));
    page.on("response", r => {
      if (r.status() >= 400 || !r.url().startsWith(root.href)) failures.push(r.url());
    });
    await page.goto(root.href);
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.ok(await page.locator(".hero-art").evaluate(img => img.naturalWidth > 0));
    assert.equal(await page.locator(".hero .primary").evaluate(a => a.href),
      new URL("play.html", root).href);
    assert.equal(await page.locator(".mini").evaluate(a => a.href), new URL("play.html", root).href);
    assert.deepEqual(await page.locator("a[href^='#']").evaluateAll(links =>
      links.filter(a => !document.getElementById(a.hash.slice(1))).map(a => a.hash)), []);
    if (width < 761) {
      await page.locator(".menu-button").click();
      assert.ok(await page.locator("#menu").isVisible());
    }
    await page.locator("nav a[href='#how']").click();
    assert.equal(new URL(page.url()).hash, "#how");
    assert.equal(await page.locator("h1").innerText(), "RiverRat");
    assert.doesNotMatch(await page.locator("body").textContent(), /River Rat|Population|Balanced|Lynx|Parciver/);
    for (const [key, expected] of [["same", ["0%", "33.7%", "66.3%"]], ["different", ["90.7%", "0%", "9.3%"]]]) {
      await page.locator('[data-hand="' + key + '"]').click();
      assert.deepEqual(await page.locator(".prob b").allTextContents(), expected);
      assert.equal(await page.locator(".switch [aria-pressed=true]").count(), 1);
    }
    assert.deepEqual(await page.locator(".score-row :is(a,strong)").allTextContents(),
      ["RiverRat", "GTO Wizard Dynamic", "Supremus", "GTO Wizard Complex"]);
    const values = [21, 19.4, 17.6, 13.1];
    for (const [i, row] of (await page.locator(".score-row").all()).entries()) {
      const score = values[i];
      assert.equal(await row.locator(".value").innerText(), "+" + score.toFixed(1));
      const ratio = await row.locator(".track i").evaluate(el =>
        el.getBoundingClientRect().width / el.parentNode.getBoundingClientRect().width);
      assert.ok(Math.abs(ratio - score / 25) < .001);
    }
    await page.locator("#intervals").check();
    assert.deepEqual(await page.locator(".value small:visible").allTextContents(),
      ["+18.76 to +23.25", "+11.2 to +27.6", "+8.98 to +26.22", "+4.5 to +21.6"]);
    for (const row of await page.locator(".track").all()) {
      assert.ok(await row.evaluate(el => el.querySelector("i").getBoundingClientRect().right <= el.getBoundingClientRect().right));
    }
    await page.locator("summary").click();
    assert.ok(await page.locator("details .prose").isVisible());
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.deepEqual(failures, []);
    await page.close();
    console.log(width, "layout, artwork, links, menu, hand examples and benchmarks passed");
  }
} finally {
  await browser.close();
}
