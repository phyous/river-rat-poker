// With Playwright and Chrome installed, run against the local or published playground.
// node test_play.mjs http://127.0.0.1:8000/play.html
import { chromium } from "playwright";
import assert from "node:assert/strict";
const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html");
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("response", r => {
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
  const start = async (model, name) => {
    url.searchParams.set("model", model);
    await page.goto(url.href, { waitUntil: "domcontentloaded" });
    await wait();
    assert.equal(await page.locator(".opp .plate b").innerText(), name);
    assert.equal(await page.locator(".me .card").count(), 2);
    console.log(model, await page.locator("#acts").innerText());
  };
  await start("rat", "River Rat");
  const g4 = await state("rat");
  assert.ok(g4.live || g4.hands === 1);
  await start("final1", "Specialist");
  await start("population", "Population");
  assert.deepEqual(await state("rat"), g4);
  const first = await state("population");
  if (first?.live) {
    assert.deepEqual(first.live.t.stacks, [20000, 20000]);
    await page.reload({ waitUntil: "domcontentloaded" });
    await wait();
    assert.deepEqual(await state("population"), first);
  }
  for (let i = 0; i < 16; i++) {
    if (await page.locator("#acts").getByText("Next hand", { exact: false }).count()) break;
    await page.locator("#acts button").filter({ hasText: /Fold|Check|Call/ }).first().click();
    await wait();
  }
  await page.locator("#acts button").filter({ hasText: "What it was thinking" }).click();
  assert.ok(await page.locator("#think .did").count());
  await page.locator("#review button").click();
  assert.equal(await state("population"), null);
  await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
  await wait();
  const second = await state("population");
  assert.deepEqual(second.live.t.stacks, [20000, 20000]);
  assert.deepEqual(second.live.chairs, [1, 0]);
  assert.deepEqual(errors, []);
  console.log("Fresh stacks, alternating seats, saved games, hand review and web assets verified.");
} finally {
  await browser.close();
}
