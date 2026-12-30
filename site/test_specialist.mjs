// Exercise RiverRat with the same single-threaded assets as the website.
import { loadEngine } from "./test_engine.mjs";
import assert from "node:assert/strict";
import { cardNo } from "./public/rules.js";
const { x, put } = await loadEngine("riverrat", 1, 123);
assert.equal(x.river_rat(), 1);
for (const action of ["", "c", "b200", "b250", "b300", "b400"]) {
  x.hand_new(action ? 0 : 1, 48, 49, 20000, 50, 100);
  const p = put(Buffer.from(action)), n = x.decide(p, action.length, p, 0);
  const r = JSON.parse(Buffer.from(x.memory.buffer, x.out_ptr(), n).toString());
  assert.ok(r.options.some(o => o.a === r.move && o.p > 0));
  assert.ok(Math.abs(r.options.reduce((s, o) => s + o.p, 0) - 1) < .001);
  console.log(action || "button", r.move);
}

// Replay the interactive model-card example against the exact shipped player.
// RiverRat holds A5 in the big blind and faces a raise to 250.
for (const [five, expected] of [["5d", [0.9042, 0.0035, 0.0923]], ["5s", [0, 0.3373, 0.6627]]]) {
  x.hand_new(0, cardNo("As"), cardNo(five), 20000, 50, 100);
  const p = put(Buffer.from("b250")), n = x.decide(p, 4, p, 0);
  const { options } = JSON.parse(Buffer.from(x.memory.buffer, x.out_ptr(), n).toString());
  const choices = ["c", "b750", "b1000"].map(key => options.find(o => o.a === key).p);
  assert.deepEqual(choices, expected);
  console.log("As", five, "call, raise to 750, raise to 1000", choices);
}
