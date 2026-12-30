// Run in a clean browser profile with an invented pre-upgrade saved hand.
import { chromium } from "playwright";
import assert from "node:assert/strict";
const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html");
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({viewport: {width: 390, height: 844}, hasTouch: true, reducedMotion: "reduce"});
  const failures = [], files = new Set();
  page.on("pageerror", e => failures.push(e.message));
  page.on("response", r => {
    if (r.status() >= 400 || !r.url().startsWith(new URL("./",url).href)) failures.push(r.url());
    files.add(new URL(r.url()).pathname.split("/").pop());
  });
  await page.addInitScript(() => {
    Math.random = () => 0; // A new match would start in the big blind again.
    if (sessionStorage.getItem("fixture")) return;
    sessionStorage.setItem("fixture", "1");
    const live = {
      next: 1, chairs: [0,1], t: {stacks:[20000,20000], sb:50, bb:100},
      cards: [["2d","7c"],["As","Ah"]], deck: ["4h","8s","2c","Jd","Tc"],
      action: "b250", thoughts: []
    };
    localStorage.setItem("rr.game.old1.2", JSON.stringify({chips:[20000,20000], dealer:0, hands:0, rising:false, out:[], live}));
    localStorage.setItem("rr.rec.old1", JSON.stringify({n:3, w:950}));
  });
  const read = key => page.evaluate(k => JSON.parse(localStorage.getItem("rr."+k)), key);
  const turn = async () => {
    await page.waitForSelector("#acts button", {timeout:120000});
    assert.doesNotMatch(await page.locator("#acts").innerText(), /Try again/);
    assert.deepEqual(failures, []);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth),390);
  };
  await page.goto(url.href,{ waitUntil:"domcontentloaded" });
  await turn();
  const manifest = await page.evaluate(async () => (await (await fetch("./engine/manifest.json")).json()));

  assert.equal(manifest.latest, "riverrat");
  const loaded = id => ["wasm","wasmt"].some(k => files.has(manifest.versions[id][k]));
  assert.ok(loaded("resume") && !loaded("riverrat"));
  const checkName = async () => assert.equal(await page.locator(".opp .plate b").innerText(), "RiverRat");
  await checkName();
  assert.equal((await read("game.old1.2")).live.action, "b250");
  await page.reload({waitUntil:"domcontentloaded"});
  await turn();
  assert.equal((await read("game.old1.2")).live.action, "b250");
  await page.locator("#acts button").filter({ hasText:"Fold" }).click();
  await page.getByRole("button",{name:/Next hand/}).click();
  await turn();
  assert.deepEqual(await read("rec.old1"), {n:4,w:850});
  assert.equal(await read("game.old1.2"), null);
  assert.equal(await read("rec.riverrat"), null);
  assert.ok(loaded("riverrat"));
  await checkName();
  const next = await read("game.riverrat.2");
  assert.equal(next.version, "riverrat");
  assert.deepEqual(next.live.chairs, [1,0]);
  assert.match(await page.locator("#score").innerText(), /8[.]5 big blinds · 4 hands/);
  for (const query of ["?bot=old1", "?model=resume", "?bot=unknown"]) {
    await page.goto(new URL(query,url).href, {waitUntil:"domcontentloaded"});
    await turn();
    await checkName();
    assert.equal(new URL(page.url()).search, "");
    assert.deepEqual(await read("game.riverrat.2"), next);
    await page.locator("#who").click();
    assert.deepEqual(await page.locator("#list b").allTextContents(), ["RiverRatHeads-up","Tournament","Practice"]);
    await page.keyboard.press("Escape");
  }
  await page.locator("#acts button").filter({ hasText:"Fold" }).click();
  await page.getByRole("button",{name:/Next hand/}).waitFor();
  assert.deepEqual(await read("rec.riverrat"), {n:1,w:-50});
  assert.match(await page.locator("#score").innerText(), /8 big blinds · 5 hands/);
  assert.deepEqual(failures, []);
  console.log("Mobile saved hand, dealer rotation, unified score, old links and one heads-up opponent passed.");
} finally { await browser.close(); }
