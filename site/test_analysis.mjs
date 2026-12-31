// The round analysis and automatic dealing, on a staged hand. Run like test_play.mjs, with --webkit after the URL for WebKit.
import assert from "node:assert/strict";
import { chromium, webkit } from "playwright";
const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html"), safari = process.argv.includes("--webkit");
const browser = safari ? await webkit.launch() : await chromium.launch({ channel: "chrome" });
// Top pair in the big blind facing a bet on the flop.
const live = { next: 1, chairs: [0, 1], t: { stacks: [20000, 20000], sb: 50, bb: 100 }, cards: [["Kd", "9c"], ["Qs", "Ts"]], deck: ["Ks", "8d", "3c", "2h", "7s"], action: "b250c/kb400", thoughts: [] };
try {
  for (const [width, height, touch] of [[1200, 860, false], [390, 844, true], [320, 568, true], [844, 390, true]]) {
    const context = await browser.newContext({ viewport: { width, height }, hasTouch: touch }), page = await context.newPage(), errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.addInitScript(live => {
      if (sessionStorage.getItem("fixture")) return;
      sessionStorage.setItem("fixture", "1");
      localStorage.setItem("rr.game.riverrat.full", JSON.stringify({ version: "game", chips: [20000, 20000], dealer: 0, hands: 3, rising: true, out: [], live }));
    }, live);
    const hands = () => page.evaluate(() => JSON.parse(localStorage.getItem("rr.game.riverrat.full")).hands);
    const dealt = n => page.waitForFunction(n => { const g = JSON.parse(localStorage.getItem("rr.game.riverrat.full")); return g?.hands === n && g.live; }, n, { timeout: 30000 });
    const fold = () => page.locator("#acts button").filter({ hasText: "Fold" }).click({ timeout: 3000 });
    await page.goto(url.href, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#acts button", { timeout: 120000 });
    assert.equal(await page.locator("#last").isVisible(), false);
    await fold();
    // Reading the analysis holds the next hand.
    await page.getByRole("button", { name: "Round analysis" }).click();
    await page.waitForFunction(() => !document.querySelector("#lesson .wait"), null, { timeout: 90000 });
    assert.match(await page.locator("#lesson h2").innerText(), /Too good to fold/);
    assert.match(await page.locator(".swap").innerText(), /Folded\s*Call 400/);
    assert.match(await page.locator(".why").innerText(), /Top pair beats most of what RiverRat bets here/);
    assert.equal(await page.locator(".path button").count(), 3);
    assert.match(await page.locator(".net").innerText(), /You lost 250. The better play was worth about \d+ more/);
    await page.locator(".path button").first().click();
    assert.equal(await page.locator(".net").innerText(), "You lost 250."); // the cost belongs to the mistake
    assert.equal(await page.locator(".chart .grid span").count(), 169);
    assert.equal(await page.locator(".chart .me").innerText(), "K9o");
    assert.ok(await page.evaluate(() => { const d = document.querySelector("#lesson"); return d.scrollWidth <= d.clientWidth && document.documentElement.scrollWidth <= innerWidth; }));
    await page.waitForTimeout(4000);
    assert.equal(await hands(), 4);
    assert.ok(await page.locator("#lesson").isVisible());
    await page.locator("#lesson .dismiss").click();
    // Then it deals itself, and the last round stays within reach.
    await dealt(4);
    await page.waitForSelector("#acts button", { timeout: 60000 });
    assert.ok(await page.locator("#last").isVisible());
    await page.locator("#last").click();
    assert.equal(await page.locator("#round-no").innerText(), "Round 1");
    await page.keyboard.press("Escape");
    // Turning automatic dealing off counts at once, even during the countdown.
    for (let i = 0; i < 24 && !(await page.locator("#acts .auto").count()); i++) {
      if (await fold().then(() => 1, () => 0)) { await page.waitForTimeout(400); continue; }
    }
    if (await page.locator("#acts .auto").count()) {
      const n = await hands();
      await page.locator("#who").click();
      await page.locator("#auto").uncheck();
      await page.locator("#dismiss-pick").click();
      await page.waitForTimeout(4500);
      assert.equal(await hands(), n);
      assert.equal(await page.locator("#acts .auto").count(), 0);
    }
    // After a reload the analysis is still there.
    await page.evaluate(() => localStorage.setItem("rr.auto", "false"));
    await page.reload({ waitUntil: "domcontentloaded" });
    await page.waitForSelector("#acts button", { timeout: 120000 });
    assert.ok(await page.locator("#last").isVisible());
    assert.deepEqual(errors, []);
    console.log(width, height, "ok");
    await context.close();
  }
  // A page closed before the lessons arrive finishes them next time. No tap on the old buttons may play the new hand.
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" }), page = await context.newPage();
  await page.addInitScript(live => {
    if (sessionStorage.getItem("fixture")) return;
    sessionStorage.setItem("fixture", "1");
    localStorage.setItem("rr.game.riverrat.full", JSON.stringify({ version: "game", chips: [20000, 20000], dealer: 0, hands: 3, rising: true, out: [], live }));
  }, live);
  await page.goto(url.href, { waitUntil: "domcontentloaded" });
  await page.waitForSelector("#acts button", { timeout: 120000 });
  await page.locator("#acts button").filter({ hasText: "Fold" }).click();
  await page.waitForFunction(() => JSON.parse(localStorage.getItem("rr.book.riverrat.full") ?? "[]").length);
  await page.reload({ waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => { const r = JSON.parse(localStorage.getItem("rr.book.riverrat.full"))[0]; return r.moves.length === 3 && r.lessons.filter(Boolean).length === 3; }, null, { timeout: 90000 });
  const next = page.getByRole("button", { name: /Next hand/ });
  if (await next.count()) {
    const box = await next.boundingBox();
    await page.mouse.dblclick(box.x + box.width / 2, box.y + box.height / 2, { delay: 40 });
    await page.waitForTimeout(700);
  }
  await page.waitForSelector("#acts button", { timeout: 60000 });
  assert.doesNotMatch(JSON.parse(await page.evaluate(() => localStorage.getItem("rr.game.riverrat.full"))).live.action, /^b300/);
  console.log("lessons finish after a reload, and a double click plays nothing");
} finally { await browser.close(); }
