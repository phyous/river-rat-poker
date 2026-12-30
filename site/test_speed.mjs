// Check actual decisions and work done while the player thinks. The hands
// below are invented. The timer excludes downloads and initial engine setup.
import assert from "node:assert/strict";
import { loadEngine } from "./test_engine.mjs";
import { cardNo, parse } from "./public/rules.js";
const [, , level = "1", ...versions] = process.argv;
const flop = ["8c", "Qs", "9s"];
for (const version of versions.length ? versions : ["riverrat"]) {
  const { x, put } = await loadEngine(version, +level, 123);
  x.warm();
  const begin = me => x.hand_new(me, cardNo("Qc"), cardNo("8d"), 20000, 50, 100);
  function run(op, action, cards) {
    const a = put(Buffer.from(action)), b = put(Uint8Array.from(cards.map(cardNo)));
    try {
      const start = performance.now();
      const n = x[op](a, action.length, b, cards.length);
      const ms = Math.round(performance.now() - start);
      if (op === "ponder") return { ms };
      const { options, move } = JSON.parse(Buffer.from(x.memory.buffer, x.out_ptr(), n).toString());
      const g = parse(action);
      assert.ok(options.some(o => o.a === move && o.p > 0));
      assert.ok(Math.abs(options.reduce((s, o) => s + o.p, 0) - 1) < .001);
      for (const { a, p } of options) {
        assert.ok(p >= 0 && p <= 1);
        if (a.startsWith("b")) assert.ok(g.canRaise && +a.slice(1) >= g.min && +a.slice(1) <= g.max);
        else assert.ok((g.toCall ? ["c", "f"] : ["k"]).includes(a));
      }
      return { ms, options };
    } finally {
      x.dealloc(a, action.length || 1);
      x.dealloc(b, cards.length || 1);
    }
  }

  console.log(version, "level", level, "in ms");
  for (const [action, board, label] of [
    ["", [], "Button"],
    ["b250", [], "Opening raise"],
    ["b280", [], "Custom raise"],
    ["ck/", flop, "Limped pot"],
    ["b250b750c/", flop, "Three-bet pot"],
    ["ck/kk/", [...flop, "2h"], "Resume on the turn"],
    ["ck/kb500c/kk/", [...flop, "2h", "4c"], "Resume on the river"]
  ]) {
    begin(action ? 0 : 1);
    console.log(label, run("decide", action, board).ms);
  }
  // Pot 500. Compare a check, four bet buttons and a custom slider amount.
  for (const move of ["k", "b170", "b330", "b500", "b750", "b280"]) {
    begin(1);
    const ahead = run("ponder", "b250c/", flop);
    const after = run("decide", "b250c/" + move, flop);
    begin(1);
    const direct = run("decide", "b250c/" + move, flop);
    assert.deepEqual(after.options, direct.options);
    console.log(move, "during deal", ahead.ms, "after input", after.ms, "from scratch", direct.ms);
  }
}
