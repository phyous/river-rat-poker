// Exercise the real worker at a limped flop, then show every face in the deck.
// The fixtures use only synthetic, local hands in a fresh browser context.
import assert from "node:assert/strict";
import { chromium, webkit } from "playwright";
import { R, S } from "./public/rules.js";

const url = new URL(process.argv[2] || "http://127.0.0.1:8000/play.html");
const browser = process.argv.includes("--webkit") ? await webkit.launch() : await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, reducedMotion: "reduce" });
const failures = [];
const sizes = [[1440, 1000], [1024, 768], [708, 900], [390, 844], [375, 667], [320, 568], [844, 390], [568, 320]];

async function checkTable(page, count) {
  const issues = await page.evaluate(count => {
    const bounds = e => e.getBoundingClientRect();
    const cards = [...document.querySelectorAll(".card")];
    const problems = [];
    if (cards.length !== count) return ["Unexpected card count " + cards.length];
    const near = (a, b) => Math.abs(a - b) < .1;
    const { width, height } = bounds(cards[0]);
    if (!near(height, width * 1.4)) problems.push("Aspect ratio");
    for (const c of cards) {
      const r = bounds(c);
      if (!near(width, r.width) || !near(height, r.height)) problems.push("Different card sizes");
      if (!c.getAttribute("aria-label")) problems.push("Missing card label");
      const faceUp = c.classList.contains("up");
      if (c.querySelectorAll("i").length !== 2 ||
          [...c.querySelectorAll("i")].some(side => (getComputedStyle(side).visibility === "visible") !== (faceUp === side.classList.contains("f")))) {
        problems.push("Wrong side visible");
      }
      if (!faceUp) {
        if (c.hasAttribute("data-c") || c.querySelector(".f").textContent) problems.push("Hole cards exposed");
        continue;
      }
      const rank = c.querySelector(".rank");
      const suit = c.querySelector("path");
      if (!rank || !suit) { problems.push("Missing rank or suit"); continue; }
      const b = rank.getBBox();
      if (b.x < 0 || b.x + b.width > 100 || rank.getAttribute("y") !== "59") problems.push("Rank placement");
      if (rank.textContent !== (c.dataset.c[0] === "T" ? "10" : c.dataset.c[0])) problems.push("Wrong rank");
    }
    const gaps = [...document.querySelectorAll(".cards, #board")].flatMap(row =>
      [...row.children].slice(1).map((c, i) => bounds(c).left - bounds(row.children[i]).right));
    if (Math.min(...gaps) < 3.9 || !near(Math.min(...gaps), Math.max(...gaps))) problems.push("Card spacing");
    const items = [...document.querySelectorAll(".card,.plate,#pot:not(:empty),#btn.on,.bet:not(:empty),#acts,#raise:not([hidden]),header")];
    for (const [i, item] of items.entries()) {
      const a = bounds(item);
      if (a.left < -.5 || a.top < -.5 || a.right > innerWidth + .5 || a.bottom > innerHeight + .5) problems.push("Clipped " + item.className);
      for (const other of items.slice(i + 1)) {
        const b = bounds(other);
        if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > .75 &&
            Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > .75) {
          problems.push((item.id || item.className) + " overlaps " + (other.id || other.className));
        }
      }
    }
    return problems;
  }, count);
  assert.deepEqual(issues, [], JSON.stringify(page.viewportSize()) + " " + issues.join(", "));
}

async function hand(action, deal, allViews) {
  const page = await context.newPage();
  page.on("pageerror", e => failures.push(e.message));
  page.on("response", r => { if (r.status() >= 400) failures.push(r.url()); });
  await page.addInitScript(({ action, deal }) => {
    const chips = [20000, 20000];
    const live = {
      next: 0, chairs: [1, 0], t: { stacks: chips, sb: 50, bb: 100 },
      cards: [deal.slice(0, 2), deal.slice(2, 4)], deck: deal.slice(4), action, thoughts: []
    };
    localStorage.removeItem("rr.rec.riverrat");
    localStorage.setItem("rr.auto", "false");
    localStorage.setItem("rr.game.riverrat.full", JSON.stringify({ version: "game", chips, dealer: 1, hands: 0, rising: false, out: [], live }));
    const send = Worker.prototype.postMessage;
    window.timings = [];
    Worker.prototype.postMessage = function (msg, ...args) {
      if (msg.op === "decide") {
        const receive = ({ data }) => {
          if (data.id !== msg.id) return;
          this.removeEventListener("message", receive);
          window.timings.push({ action: msg.action, ms: data.ms, move: data.move });
        };
        this.addEventListener("message", receive);
      }
      return send.call(this, msg, ...args);
    };
  }, { action, deal });
  try {
    await page.goto(url.href, { waitUntil: "domcontentloaded" });
    await page.waitForSelector("#acts button", { timeout: 60000 });
    assert.doesNotMatch(await page.locator("#acts").innerText(), /Try again/);
    await page.evaluate(() => document.fonts.ready);
    const flop = action === "ck/";
    if (flop) {
      const [result] = await page.evaluate(() => window.timings);
      assert.equal(result.action, action);
      assert.match(result.move, /^(k|b\d+)$/);
      console.log("Flop decision in the worker", Math.round(result.ms), "ms");
      assert.equal(await page.locator(".opp .card.up").count(), 0);
      assert.deepEqual(await page.locator("#board .card").evaluateAll(cs => cs.map(c => c.dataset.c)), deal.slice(4, 7));
    } else {
      assert.equal(await page.locator(".card.up").count(), 9);
      assert.deepEqual((await page.locator(".card").evaluateAll(cs => cs.map(c => c.dataset.c))).sort(), [...deal].sort());
    }
    for (const [width, height] of allViews ? sizes : [[390, 844]]) {
      await page.setViewportSize({ width, height });
      await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(done)))));
      await checkTable(page, flop ? 7 : 9);
    }
    assert.deepEqual(failures, []);
  } finally { await page.close(); }
}

try {
  await hand("ck/", ["Qc", "8d", "9d", "7d", "8c", "Qs", "9s", "2h", "Td"], true);
  const deck = [...R].flatMap(r => [...S].map(s => r + s));
  assert.equal(new Set(deck).size, 52);
  for (let i = 0; i < 52; i += 9) {
    await hand("ck/kk/kk/kk", [...deck, ...deck].slice(i, i + 9), i === 0);
  }
  console.log("All 52 card faces, backs, flop, showdown and eight viewport sizes passed.");
} finally { await browser.close(); }
