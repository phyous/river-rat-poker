import assert from "assert"; import { parse, payout, tokens } from "./public/rules.js";
let g = parse("b200c/kb200"); assert(g.turn === 0 && g.toCall === 200 && g.min === 400 && g.pot === 400);
g = parse("b250ff", 4); assert(g.turn === 3 && g.toCall === 150 && g.live.length === 2);
g = parse("b250ffc/", 4); assert(g.turn === 3 && g.pot === 550 && g.street === 1);
g = parse("fcck/kkb300ff", 4); assert(g.over && g.live.join() === "1");
g = parse("ffffc", 6); assert(g.turn === 5 && !g.over && g.canRaise && g.toCall === 0);
g = parse("ffffck", 6); assert(g.ended && !g.over);
g = parse("b20000cc", 3); assert(g.over && g.allin && g.total === 60000);
g = parse("b250b800b2000", 3); assert(g.min === 3200 && g.turn === 0);
// uneven stacks, two players: a shove over a short stack; the extra comes back
const T = (stacks, sb = 50, bb = 100) => ({ stacks, sb, bb });
g = parse("b5000c", 2, T([1500, 20000])); assert(g.over && g.allin); let r = payout(g, [["As", "Ah"], ["2c", "7d"]], ["Kd", "Qd", "9s", "4h", "3c"]); assert.deepEqual(r.net, [1500, -1500]); assert.deepEqual(r.back, [1, 3500]);
// three players: short stack wins the main pot, side pot goes to the better of the others
g = parse("b1000cc/kb3000c", 3, T([10000, 1000, 10000])); assert(!g.over, "two players still have chips");
g = parse("b1000cc/b3000c/kk/kk", 3, T([10000, 1000, 10000])); assert(g.over);
r = payout(g, [["Ks", "Kh"], ["As", "Ah"], ["Qs", "Qh"]], ["2d", "3c", "8s", "9h", "4c"]); assert.deepEqual(r.net, [2000, 2000, -4000]); assert.deepEqual(r.pots.map((p) => [p.size, ...p.winners]), [[3000, 1], [6000, 0]]);
// a short all-in raise does not let someone who already acted raise again, but they must call
g = parse("b300cb450", 3, T([20000, 20000, 450])); assert(g.turn === 0 && g.toCall === 150 && !g.canRaise);
g = parse("b300b500", 3, T([20000, 500, 20000])); assert(g.turn === 2 && g.canRaise && g.min === 700);
// blinds that cannot be paid in full
g = parse("", 2, T([60, 5000])); assert(g.turn === 1 && g.toCall === 50, "small blind still pays up to the big blind");
g = parse("", 2, T([5000, 30])); assert(g.over && g.allin); r = payout(g, [["As", "Ah"], ["2c", "7d"]], ["Kd", "Qd", "9s", "4h", "3c"]); assert.deepEqual(r.net, [30, -30]);
g = parse("c", 3, T([5000, 5000, 40])); assert(g.turn === 1 && g.toCall === 50);
// chips are never created or destroyed, whatever happens
const R = "23456789TJQKA", S = "cdhs"; let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
for (let h = 0; h < 40000; h++) {
  const n = 2 + Math.floor(rnd() * 5), t = T(Array.from({ length: n }, () => 1 + Math.floor(rnd() ** 3 * 20000))), d = []; for (const a of R) for (const b of S) d.push(a + b); for (let i = 51; i; i--) { const j = Math.floor(rnd() * (i + 1)); [d[i], d[j]] = [d[j], d[i]]; }
  let a = "", k = 0; for (;;) { g = parse(a, n, t); if (g.over) break; assert(k++ < 200, "endless hand " + a); if (g.ended) { a += "/"; continue; } assert(g.stacks[g.turn] > 0 && !g.folded[g.turn], a + JSON.stringify(t)); const u = rnd(); a += g.toCall > 0 && u < .25 ? "f" : g.canRaise && u > .7 ? "b" + Math.max(g.min, Math.min(g.max, Math.round(g.top + g.total * rnd() * 2))) : g.toCall > 0 ? "c" : "k"; }
  r = payout(g, Array.from({ length: n }, (_, i) => [d[2 * i], d[2 * i + 1]]), d.slice(2 * n, 2 * n + 5)); assert(r.net.reduce((x, y) => x + y) === 0, a + JSON.stringify([t.stacks, r, g.put])); r.net.forEach((v, i) => assert(t.stacks[i] + v >= 0)); g.live.length > 1 || assert(r.net[g.live[0]] >= 0);
}
console.log("rules ok: 40,000 random hands with uneven stacks, every chip accounted for");
