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
    assert.doesNotMatch(await page.locator("body").textContent(), /River\s+Rat|RiverRat\s+(?:v?\d+|[A-Z]+\d+)\b/);
    for (const [key, expected] of [["same", ["0%", "33.7%", "66.3%"]], ["different", ["90.4%", "0.4%", "9.2%"]]]) {
      await page.locator('[data-hand="' + key + '"]').click();
      assert.deepEqual(await page.locator(".prob b").allTextContents(), expected);
      assert.equal(await page.locator(".switch [aria-pressed=true]").count(), 1);
    }
    const boards = {
  "adjusted": [
    {
      "name": "GTO Wizard Dynamic",
      "score": 19.4,
      "label": "+19.4",
      "ci": "+11.2 to +27.6"
    },
    {
      "name": "GTO Wizard Complex",
      "score": 13.1,
      "label": "+13.1",
      "ci": "+4.5 to +21.6"
    }
  ],
  "raw": [
    {
      "name": "Supremus",
      "score": 17.6,
      "label": "+17.6",
      "ci": "+8.98 to +26.22"
    }
  ]
};
    const pending = "Match in progress";
    for (const key of ["adjusted", "raw", "adjusted"]) {
      await page.locator('[data-measure="' + key + '"]').click();
      const panel = page.locator('[data-results="' + key + '"]');
      assert.equal(await page.locator(".measures [aria-pressed=true]").count(), 1);
      assert.equal(await page.locator(".scores:visible").count(), 1);
      assert.ok(await panel.isVisible());
      if (pending) assert.equal(await panel.locator(".pending span").innerText(), pending);
      else assert.equal(await panel.locator(".pending").count(), 0);
      assert.equal(await panel.locator(".score-row strong, .pending strong").count(), 1);
      assert.equal(await panel.locator(".score-row strong, .pending strong").innerText(), "RiverRat");
      assert.deepEqual(await panel.locator(".score-row :is(a,strong)").allTextContents(), boards[key].map(i => i.name));
      const interval = page.locator("#intervals");
      await interval.uncheck();
      for (const [i, row] of (await panel.locator(".score-row").all()).entries()) {
        assert.equal(await row.locator(".value").innerText(), boards[key][i].label);
        const { ratio, span } = await row.locator(".track i").evaluate(el => ({
          ratio: el.getBoundingClientRect().width / el.parentNode.getBoundingClientRect().width,
          span: +getComputedStyle(el).getPropertyValue("--max") - +getComputedStyle(el).getPropertyValue("--min")
        }));
        assert.ok(Math.abs(ratio - Math.abs(boards[key][i].score) / span) < .001);
      }
      await interval.check();
      assert.deepEqual(await panel.locator(".value small:visible").allTextContents(), boards[key].map(i => i.ci));
      for (const row of await panel.locator(".track").all()) {
        assert.ok(await row.evaluate(el => {
          const r = el.getBoundingClientRect(), v = el.querySelector("i").getBoundingClientRect();
          return v.width > 0 && v.left >= r.left - .1 && v.right <= r.right + .1;
        }));
      }
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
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
