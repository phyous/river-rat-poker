// Exercise the Specialist with the same single-threaded assets as the website.
import { loadEngine } from "./test_engine.mjs";
import assert from "node:assert/strict";
const { x, put } = await loadEngine("final1", 1, 123);
for (const action of ["", "c", "b200", "b250", "b300", "b400"]) {
  x.hand_new(action ? 0 : 1, 48, 49, 20000, 50, 100);
  const p = put(Buffer.from(action)), n = x.decide(p, action.length, p, 0);
  const r = JSON.parse(Buffer.from(x.memory.buffer, x.out_ptr(), n).toString());
  assert.ok(r.options.some(o => o.a === r.move && o.p > 0));
  assert.ok(Math.abs(r.options.reduce((s, o) => s + o.p, 0) - 1) < .001);
  console.log(action || "button", r.move);
}
