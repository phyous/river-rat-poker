// Whole tournaments to the last chip. Run node test_game.mjs [games] [players...]
import assert from "node:assert/strict";
import { Local, Solver, Station, useEngine } from "./public/players.js";
import { loadEngine } from "./test_engine.mjs";
const [, , games = "1", ...ns] = process.argv;
assert(Number.isInteger(+games) && +games > 0, "Supply a positive number of games");
const { x, mem, put } = await loadEngine("tournament");
Station.pause = 0;
let slow, count, total;
useEngine("tournament", { call: async (op, m) => {
  if (op === "new") return x.hand_new(m.me, m.cards[0], m.cards[1], m.stack, m.sb, m.bb);
  if (op === "newTable") return x.table_new(put(new Uint8Array(new Int32Array(m.stacks).buffer)), m.stacks.length, m.sb, m.bb, 0);
  const a = new TextEncoder().encode(m.action || " "), al = m.action.length, b = Uint8Array.from(m.board), p = put(a), q = put(b), t = performance.now(); let n;
  try { n = m.seat == null ? x.decide(p, al, q, b.length) : x.table_decide(m.seat, m.cards[0], m.cards[1], p, al, q, b.length); } catch (e) { console.log("ENGINE CRASH", JSON.stringify(m)); throw e; }
  const dt = performance.now() - t; slow = Math.max(slow, dt); total += dt; count++; return JSON.parse(new TextDecoder().decode(mem().slice(x.out_ptr(), x.out_ptr() + n))); } });
for (const N of (ns.length ? ns : ["2", "3", "4", "6"]).map(Number)) {
  assert(Number.isInteger(N) && N >= 2 && N <= 6, "Choose between two and six players");
  slow = count = total = 0;
  let wins = 0, hands = 0;
  for (let i = 0; i < +games; i++) {
    const rat = new Solver("tournament"), dumb = new Station(), g = new Local(rat, N); // chair 0 is played by the calling station, the rest by the tournament bots
    for (;;) {
      assert.equal(g.chips.reduce((a, b) => a + b), 20000 * N, "chips"); let s = await g.deal();
      for (let k = 0; !s.over; k++) { assert(k < 300); const n = await g.step(); if (n) { s = n; continue; } const { parse } = await import("./public/rules.js"), G = parse(g.action, g.n, g.t); if (G.over) break; let m = (await dumb.move(g.action, g.board(G), G, g.cards[G.turn])).move; m = m[0] === "b" && !G.canRaise ? "c" : m; s = g.act(G.toCall > 0 ? (m === "k" ? "c" : m) : m === "f" || m === "c" ? "k" : m); }
      g.finish(); hands++; assert.equal(g.save().hands, g.hands);
      if (!g.chips[0] || g.winner() >= 0) break;
    }
    wins += g.chips[0] === 0;
  }
  console.log(`${N} players: ${games} games finished in ${hands} hands, the station went broke in ${wins}; engine ${(total / count).toFixed(0)} ms on average, slowest ${slow.toFixed(0)} ms`);
}
