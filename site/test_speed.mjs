// Time decisions with the bundled single-threaded solver. Run node test_speed.mjs 0 population g4
import { loadEngine } from "./test_engine.mjs";
const [, , level = "0", ...versions] = process.argv;
const spots = [
  ["", [], "preflop, first to act"],
  ["b250c/", [4, 21, 47], "flop, checked to"],
  ["b250c/b250c/", [4, 21, 47, 10], "turn, after a bet and call"],
  ["b250c/b250c/b700c/", [4, 21, 47, 10, 33], "river"],
  ["b200b700c/", [4, 21, 47], "flop, 3-bet pot"]
];
for (const version of versions.length ? versions : ["population"]) {
  const { x, put } = await loadEngine(version, +level);
  for (const [action, board, name] of spots) {
    const a = put(Buffer.from(action)), b = put(Uint8Array.from(board));
    function run() {
      x.hand_new(action ? 0 : 1, 50, 45, 20000, 50, 100);
      const start = process.cpuUsage();
      const n = x.decide(a, action.length, b, board.length);
      const dt = process.cpuUsage(start);
      if (!n) throw Error("No move returned for " + name);
      return ((dt.user + dt.system) / 1000).toFixed(0);
    }
    console.log(`${version} level ${level}  ${name.padEnd(30)} ${run()} / ${run()} ms`);
    x.dealloc(a, action.length || 1);
    x.dealloc(b, board.length || 1);
  }
}
