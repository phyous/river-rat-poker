// Run with Playwright and Chrome available. Only local opponents take a seat.
// node test_guide.mjs http://127.0.0.1:8000/play.html
import { createRequire } from "node:module";
import assert from "node:assert/strict";
const { chromium } = createRequire(import.meta.url)("playwright");
const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html");
const browser = await chromium.launch({channel: "chrome", headless: true});
try {
  for (const [width, height] of [[1280, 900], [390, 844], [320, 568], [740, 390]]) {
    const page = await browser.newPage({viewport: {width, height}, reducedMotion: "reduce"});
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(new URL("#how-it-works", url).href, {waitUntil: "domcontentloaded"});
    const guide = page.locator("#guide");
    await page.waitForSelector("#guide[open]");
    await guide.locator(".dismiss").click();
    await page.waitForFunction(() => location.hash === "");
    await page.locator("#who").click();
    assert.deepEqual(await page.locator("#list b").allTextContents(), ["RiverRatHeads-up", "Tournament", "Practice"]);
    const link = page.locator("#pick .guide-open");
    const box = await link.boundingBox();
    assert(box && box.y >= 0 && box.y + box.height <= height);
    await page.locator('#count input[value="4"]').check();
    await link.click();
    assert.equal(await page.locator("#rate").innerText(), "33.3%");
    for (const [bet, rate, win] of [[500, "25%", "1,500"], [2000, "40%", "3,000"], [1000, "33.3%", "2,000"]]) {
      await page.locator(`#example-bet input[value="${bet}"]`).check();
      assert.equal(await page.locator("#rate").innerText(), rate);
      assert((await page.locator("#call-price").innerText()).includes(win));
    }
    for (const section of await guide.locator("details").all()) {
      await section.locator("summary").click();
      assert(await section.locator("p").first().isVisible());
    }
    assert(await guide.evaluate(e => e.clientWidth >= e.scrollWidth));
    await page.keyboard.press("Escape");
    assert(await page.locator('#count input[value="4"]').isChecked());
    await page.locator('#count input[value="2"]').check();
    // Check the guide over both types of multi-seat table.
    const name = width === 390 ? "Tournament" : "Practice";
    await page.locator("#list [data-player]").filter({hasText: name}).click();
    await page.waitForSelector("#acts button", {timeout: 45000});
    const actions = await page.locator("#acts").innerText();
    await page.locator("nav .guide-open").click();
    assert(await guide.evaluate(e => e.open && e.scrollTop === 0));
    await page.keyboard.press("f");
    await guide.locator(".dismiss").click();
    assert.equal(await page.locator("#acts").innerText(), actions);
    assert(await page.locator("header").evaluate(e => e.scrollWidth <= e.clientWidth));
    assert.deepEqual(errors, []);
    console.log(width, height, "ok");
    await page.close();
  }
} finally {
  await browser.close();
}
