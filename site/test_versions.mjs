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
    if (localStorage.getItem("rr.auto") === null) localStorage.setItem("rr.auto", "false"); // deal by hand here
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
  const next = await read("game.riverrat.full");
  assert.equal(next.version, "game");
  assert.deepEqual(next.chips, [20000, 20000]);
  assert.deepEqual(next.live.chairs, [1,0]);
  assert.match(await page.locator("#score").innerText(), /Blinds 50\/100/);
  for (const query of ["?bot=old1", "?model=resume", "?bot=unknown"]) {
    await page.goto(new URL(query,url).href, {waitUntil:"domcontentloaded"});
    await turn();
    await checkName();
    assert.equal(new URL(page.url()).search, "");
    assert.deepEqual(await read("game.riverrat.full"), next);
    await page.locator("#who").click();
    assert.deepEqual(await page.locator("#list b").allTextContents(), ["RiverRatHeads-up","Tournament","Practice"]);
    await page.keyboard.press("Escape");
  }
  await page.locator("#acts button").filter({ hasText:"Fold" }).click();
  await page.getByRole("button",{name:/Next hand/}).waitFor();
  assert.deepEqual((await read("game.riverrat.full")).chips, [19950, 20050]);
  assert.deepEqual(await read("rec.old1"), {n:4,w:850});
  // The earlier running score is still there for hands with fresh chips.
  await page.locator("#who").click();
  await page.locator("#fresh").check();
  assert.match(await page.locator('#list [data-player="riverrat"]').innerText(), /\+850 chips in 4 hands/);
  assert.deepEqual(failures, []);
  await page.close();

  // A hand from the previous release becomes the first hand of a full game.
  const back = await browser.newPage({viewport: {width: 390, height: 844}, reducedMotion: "reduce"});
  back.on("pageerror", e => failures.push(e.message));
  const live = {next:1, chairs:[0,1], t:{stacks:[20000,20000], sb:50, bb:100}, cards:[["2d","7c"],["As","Ah"]], deck:["4h","8s","2c","Jd","Tc"], action:"b250", thoughts:[]};
  await back.addInitScript(live => {
    if (sessionStorage.getItem("fixture")) return;
    sessionStorage.setItem("fixture", "1");
    localStorage.setItem("rr.auto", "false");
    localStorage.setItem("rr.game.riverrat.2", JSON.stringify({version:"riverrat", chips:[20000,20000], dealer:0, hands:0, rising:false, out:[], live}));
  }, live);
  const saved = key => back.evaluate(k => JSON.parse(localStorage.getItem("rr."+k)), key);
  await back.goto(url.href, {waitUntil:"domcontentloaded"});
  await back.waitForSelector("#acts button", {timeout:120000});
  const moved = await saved("game.riverrat.full");
  assert.equal(await saved("game.riverrat.2"), null);
  assert.equal(moved.live.action, "b250");
  assert.equal(moved.rising, true);
  await back.locator("#acts button").filter({ hasText:"Fold" }).click();
  await back.getByRole("button",{name:/Next hand/}).waitFor();
  assert.deepEqual((await saved("game.riverrat.full")).chips, [19900, 20100]);
  assert.deepEqual(failures, []);
  console.log("Saved hands from both earlier releases, dealer rotation, earlier score, old links and one heads-up opponent passed.");
} finally { await browser.close(); }
