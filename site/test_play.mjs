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
  await page.addInitScript(() => { Math.random = () => 0; if (localStorage.getItem("rr.auto") === null) localStorage.setItem("rr.auto", "false"); });
  const state = async key => page.evaluate(id => JSON.parse(localStorage.getItem("rr.game.riverrat." + id)), key);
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
  // Finish a hand cheaply: fold when possible, otherwise make a small bet.
  const finish = async () => {
    for (let i = 0; i < 24; i++) {
      if (await page.locator("#acts").getByText("Next hand", { exact: false }).count()) return;
      const fold = page.locator("#acts button").filter({ hasText: "Fold" });
      if (await fold.count()) await fold.click();
      else {
        await page.locator("#presets button").first().click();
        await page.locator("#acts .main").click();
      }
      await wait();
    }
    assert.fail("The hand did not finish");
  };
  // RiverRat may fold its first hand at once. Move on to one that is still being played.
  let first = await state("full");
  while (!first.live) {
    await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
    await wait();
    first = await state("full");
  }
  const start = first.live.t.stacks, before = first.hands;
  assert.equal(first.version, "game");
  assert.ok(first.rising);
  if (!before) assert.deepEqual(first.live.t, { stacks: [20000, 20000], sb: 50, bb: 100 });
  assert.match(await page.locator("#score").innerText(), /Blinds 50\/100, up in \d+ hands?|Blinds 50\/100/);
  await page.reload({ waitUntil: "domcontentloaded" });
  await wait();
  assert.deepEqual(await state("full"), first);
  await finish();
  await page.locator("#acts button").filter({ hasText: "Round analysis" }).click();
  await page.waitForFunction(() => document.querySelector("#lesson[open] .why")?.textContent && !document.querySelector("#lesson .wait"), null, { timeout: 60000 });
  await page.locator("#lesson .dismiss").click();
  // The result stays on the table and the next hand starts from it.
  const between = await state("full");
  assert.equal(between.hands, before + 1);
  assert.equal(between.chips[0] + between.chips[1], 40000);
  assert.notDeepEqual([...between.chips].sort(), [...start].sort());
  await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
  await wait();
  let second = await state("full");
  if (second.live) {
    assert.deepEqual(second.live.chairs, [...first.live.chairs].reverse());
    assert.deepEqual(second.live.t.stacks, second.live.chairs.map(c => between.chips[c]));
  }
  while (!second.live) {
    await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
    await wait();
    second = await state("full");
  }
  // Fresh chips every hand is an option, with its own hand and running score.
  await page.locator("#who").click();
  const rat = page.locator('#list [data-player="riverrat"]');
  assert.match(await rat.innerText(), /until one of you has all the chips/);
  assert.ok((await rat.innerText()).includes(`Resume hand ${second.hands + 1}`));
  await page.locator("#fresh").check();
  assert.match(await rat.innerText(), /20,000 fresh chips each hand/);
  await rat.click();
  await wait();
  const dealt = await state("2");
  if (dealt) assert.deepEqual(dealt.live.t.stacks, [20000, 20000]);
  await finish();
  assert.equal(await state("2"), null);
  const stats = await page.evaluate(() => JSON.parse(localStorage.getItem("rr.rec.riverrat")));
  assert.equal(stats.n, 1);
  const score = await page.locator("#score").innerText();
  assert.match(score, /big blinds? · 1 hand/);
  assert.equal(Number(score.split(" ")[0].replace("−", "-")), stats.w / 100);
  await page.locator("#acts button").filter({ hasText: "Next hand" }).click();
  await wait();
  const again = await state("2");
  if (again) assert.deepEqual(again.live.t.stacks, [20000, 20000]);
  assert.deepEqual(await state("full"), second);
  await finish();
  await page.locator("#who").click();
  await page.locator("#fresh").uncheck();
  await rat.click();
  await wait();
  assert.deepEqual(await state("full"), second);
  assert.deepEqual(errors, []);
  await page.locator("#who").click();
  await page.locator('#count input[value="6"]').check();
  assert.equal(await page.locator("#fresh").isVisible(), false);
  await page.locator('#list [data-player="station"]').click();
  await wait();
  assert.equal(await page.locator(".opp .plate").count(), 5);
  const practice = await page.evaluate(() => localStorage.getItem("rr.game.station.6"));
  assert.ok(practice);
  await page.goto(new URL("?model=riverrat", url).href, { waitUntil: "domcontentloaded" });
  await wait();
  assert.deepEqual(await state("full"), second);
  assert.equal(await page.evaluate(() => localStorage.getItem("rr.game.station.6")), practice);
  assert.deepEqual(errors, []);
  console.log("Full game by default, chips carried over, fresh-chips option, alternating seats, hand review, separate saves and web assets verified.");
} finally {
  await browser.close();
}
