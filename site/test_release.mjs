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
      new URL("play.html?model=population", root).href);
    assert.equal(await page.locator(".mini").evaluate(a => a.href), new URL("play.html", root).href);
    assert.deepEqual(await page.locator("a[href^='#']").evaluateAll(links =>
      links.filter(a => !document.getElementById(a.hash.slice(1))).map(a => a.hash)), []);
    if (width < 761) {
      await page.locator(".menu-button").click();
      assert.ok(await page.locator("#menu").isVisible());
    }
    await page.locator("nav a[href='#how']").click();
    assert.equal(new URL(page.url()).hash, "#how");
    for (const [name, answer] of [["limp","22.4%"], ["reraise","46.7%"], ["raise","31.1%"]]) {
      await page.locator('[data-line="' + name + '"]').click();
      assert.equal(await page.locator(".prob b").nth(1).innerText(), answer);
      assert.equal(await page.locator(".switch [aria-pressed=true]").count(), 1);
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
