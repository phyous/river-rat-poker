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
    const list = page.locator(".score-list");
    const rows = list.locator("details");
    assert.equal(await rows.count(), 4);
    assert.equal(await list.locator(".ours").count(), 1);
    assert.equal(await page.locator(".ours summary strong").first().textContent(), "RiverRat");
    assert.doesNotMatch(await page.locator("#benchmarks").innerText(), /sample score|match in progress/i);
    assert.equal(await page.locator('a[href$="slumbot-plan-2.md"]').count(), 1);
    const data = {wizard: [19.4,11.2,27.6], supremus: [17.6,9,26.2], rebel: [4.5,0.5]};
    const values = await list.locator(".amount span").evaluateAll(xs => xs.map(x => +x.dataset.bb));
    assert.deepEqual([...values].sort((a,b) => b-a), values);
    const noScore = await list.locator(".no-score").count();
    assert.equal(values.length, 4-noScore);
    if (noScore) {
      assert.equal(await rows.last().getAttribute("data-player"), "our");
      assert.ok(await rows.last().locator(".result").innerText().then(x => ["No verified score","Score withheld"].includes(x)));
      assert.equal(await rows.last().locator(".amount,.track").count(), 0);
    } else {
      assert.ok(await page.locator(".score-gap").isVisible());
      assert.match(await page.locator(".ours .details-text").textContent(), /raw return/);
    }
    const extremes = await list.locator(".scale-labels span").evaluateAll(xs => xs.map(x => +x.dataset.bb));
    for (const key of ["chips","bb"]) {
      await page.locator('[data-unit="' + key + '"]').click();
      assert.equal(await page.locator(".units [aria-pressed=true]").count(), 1);
      for (const row of await rows.all()) {
        const id = await row.getAttribute("data-player");
        const nums = await row.locator(".result [data-bb]").evaluateAll(xs => xs.map(el => ({
          val: +el.dataset.bb, shown: Number(el.textContent.replaceAll(",","").replace("−","-"))
        })));
        if (data[id]) assert.deepEqual(nums.map(n => n.val), data[id]);
        for (const n of nums) {
          assert.ok(Math.abs(n.val * (key === "chips" ? 100 : 1)-n.shown) < (key === "chips" ? .501 : .051));
        }
        if (!nums.length) continue;
        const ratio = await row.locator(".track i").evaluate(el => {
          const a = el.getBoundingClientRect(), b = el.parentElement.getBoundingClientRect();
          if (b.width <= 0 || a.left < b.left-.1 || a.right > b.right+.1) throw Error("Score outside bar");
          return a.width / b.width;
        });
        assert.ok(Math.abs(ratio - Math.abs(nums[0].val)/(extremes[1]-extremes[0])) < .001);
      }
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
    for (const row of await rows.all()) {
      await row.locator("summary").click();
      assert.ok(await row.locator(".details-text").isVisible());
      assert.ok(await row.locator('a[href^="https://"]').count() >= 1);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
      await row.locator("summary").click();
    }
    await page.locator(".reading summary").click();
    assert.ok(await page.locator("details .prose").isVisible());
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    assert.deepEqual(failures, []);
    await page.close();
    console.log(width, "layout, artwork, links, menu, hand examples and benchmarks passed");
  }
} finally {
  await browser.close();
}
