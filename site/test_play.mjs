// With Playwright and Chrome installed, run against the local or published playground.
// node test_play.mjs http://127.0.0.1:8000/play.html
import { chromium } from "playwright";
import assert from "node:assert/strict";
const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html");
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  const errors = [], files = new Set();
  page.on("pageerror", e => errors.push(e.message));
  page.on("response", r => {
    files.add(new URL(r.url()).pathname.split("/").pop());
    if (!r.ok() && r.status() !== 304) errors.push(`${r.status()} ${r.url()}`);
    if (r.url().startsWith("http") && !r.url().startsWith(new URL("./", url).href)) errors.push(`unexpected request ${r.url()}`);
  });
  // Choose the big blind to ensure a solver decision before the user's turn.
  // Leave the cryptographic shuffle and worker RNG untouched.
  await page.addInitScript(() => { Math.random = () => 0; });
  const state = async model => page.evaluate(id => JSON.parse(localStorage.getItem("rr.game." + id + ".2")), model);
  const wait = async () => {
    await page.waitForSelector("#acts button", { timeout: 120000 });
    assert.doesNotMatch(await page.locator("#acts").innerText(), /Try again/);
    assert.equal(await page.locator(".me .card.up").count(), 2, "Both cards face up when actions appear");
    assert.deepEqual(errors, []);
  };
  await page.goto(url.href, { waitUntil: "domcontentloaded" });
  await wait();
  assert.equal(await page.locator(".opp .plate b").innerText(), "RiverRat");
  assert.equal(await page.locator("#pick").isVisible(), false);
  const engine = await page.evaluate(async () => (await (await fetch("./engine/manifest.json")).json()).versions.riverrat);
  assert.ok(files.has(engine.wasm) || files.has(engine.wasmt));
  for (const key of ["pre", "flop", "turn"]) assert.ok(files.has(engine[key]));
  const first = await state("riverrat");
  assert.equal(first?.version, "riverrat");
  if (first?.live) {
    assert.deepEqual(first.live.t.stacks, [20000, 20000]);
    await page.reload({ waitUntil: "domcontentloaded" });
    await wait();
    assert.deepEqual(await state("riverrat"), first);
  }
  for (let i = 0; i < 16; i++) {
    if (await page.locator("#acts").getByText("Next hand", { exact: false }).count()) break;
    // Finish preflop even when RiverRat just calls the blind. This keeps
    // the browser smoke test independent of the time spent on a flop solve.
    const fold = page.locator("#acts button").filter({ hasText: "Fold" });
    if (await fold.count()) await fold.click();
    else {
      await page.locator("#presets button").filter({ hasText: "All in" }).click();
      await page.locator("#acts .main").click();
    }
    await wait();
  }
  await page.locator("#acts button").filter({ hasText: "What it was thinking" }).click();
  assert.ok(await page.locator("#think .did").count());
  await page.locator("#review button").click();
  assert.equal(await state("riverrat"), null);
  const stats = await page.evaluate(() => JSON.parse(localStorage.getItem("rr.rec.riverrat")));
  assert.equal(stats.n, 1);
  assert.ok(Number.isFinite(stats.w));
  const score = await page.locator("#score").innerText();
  assert.match(score, /big blinds? · 1 hand/);
  assert.equal(Number(score.split(" ")[0].replace("−", "-")), stats.w / 100);
  await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
  await wait();
  const second = await state("riverrat");
  assert.deepEqual(second.live.t.stacks, [20000, 20000]);
  assert.deepEqual(second.live.chairs, [1, 0]);
  assert.deepEqual(errors, []);
  await page.locator("#who").click();
  await page.locator('#count input[value="6"]').check();
  await page.locator('#list [data-player="station"]').click();
  await wait();
  assert.equal(await page.locator(".opp .plate").count(), 5);
  const practice = await page.evaluate(() => localStorage.getItem("rr.game.station.6"));
  assert.ok(practice);
  await page.goto(new URL("?model=riverrat", url).href, { waitUntil: "domcontentloaded" });
  await wait();
  assert.deepEqual(await state("riverrat"), second);
  assert.equal(await page.locator("#score").innerText(), score);
  assert.equal(await page.evaluate(() => localStorage.getItem("rr.game.station.6")), practice);
  assert.deepEqual(errors, []);
  console.log("RiverRat default, score, fresh stacks, alternating seats, hand review, separate saves and web assets verified.");
} finally {
  await browser.close();
}
