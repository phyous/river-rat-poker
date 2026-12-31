// Runs the solver off the main thread, with helper threads where the browser allows shared memory. Messages: {id, op, ...} -> {id, ...}
let x, memory, files, tables, level = 1, mem = () => new Uint8Array(memory.buffer);
const put = (b) => { const p = x.alloc(b.length); mem().set(b, p); return p; };
async function get(url, tick) {
  // Some static hosts need a moment to propagate new assets after a release.
  let r; for (let i = 0; ; i++) { r = await fetch(i ? url + "?try=" + i : url).catch(() => null); if (r?.ok) break; if (i === 7) throw Error(url + " " + (r?.status ?? "unreachable")); await new Promise((y) => setTimeout(y, 600 * (i + 1))); }
  const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; tick(value.length); }
  // A .gz file is typically served verbatim. Some servers
  // set Content-Encoding, so fetch has already decoded it.
  const blob = new Blob(parts);
  const prefix = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (prefix[0] !== 0x1f || prefix[1] !== 0x8b) return new Uint8Array(await blob.arrayBuffer());
  const decoded = blob.stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(decoded).arrayBuffer());
}
async function start(bytes, many, want) {
  const module = await WebAssembly.compile(bytes);
  if (!many) { x = (await WebAssembly.instantiate(module, {})).exports; memory = x.memory; return 1; }
  memory = new WebAssembly.Memory({ initial: 1024, maximum: 16384, shared: true });
  x = (await WebAssembly.instantiate(module, { env: { memory } })).exports;
  const extra = Math.min(want ? want - 1 : 5, navigator.hardwareConcurrency - 1), STACK = 1 << 20, tls = x.__tls_size.value, al = Math.max(16, x.__tls_align.value);
  await Promise.all(Array.from({ length: extra }, () => new Promise((ok) => {
    const t = new Worker("./engine-thread.js"), stack = x.alloc(STACK + 16), tp = x.alloc(tls + al);
    t.onmessage = ok; t.onerror = ok; t.postMessage({ module, memory, sp: (stack + STACK) & ~15, tls: Math.ceil(tp / al) * al });
  })));
  return extra + 1;
}
/** Preflop tables for 3 to 6 players, fetched the first time they are needed. */
const ringTables = () => (tables ||= Promise.all(files.tables.map((u) => get("./engine/" + u, () => {}))).then((bs) => { for (const b of bs) { const p = put(b); x.table_load(p, b.length); x.dealloc(p, b.length); } }));
async function load(m) {
  const man = await (await fetch("./engine/manifest.json?v=play-5", { cache: "no-cache" })).json(), v = man.versions[m.version === "latest" ? man.latest : m.version];
  if (!v) throw Error("Engine version unavailable");
  let got = 0; const tick = (n) => { got += n; postMessage({ progress: Math.min(1, got / v.bytes) }); };
  const many = v.wasmt && self.crossOriginIsolated && !m.single && navigator.hardwareConcurrency > 2;
  const [w, ...nets] = await Promise.all([many ? v.wasmt : v.wasm, v.pre, v.flop, v.turn].map((u) => get("./engine/" + u, tick)));
  const threads = await start(w, many, m.threads);
  if (v === man.versions.riverrat && x.river_rat?.() !== 1) throw Error("RiverRat engine unavailable");
  nets.forEach((b, k) => { const p = put(b); x.net_load(k, p, b.length); x.dealloc(p, b.length); });
  files = v; level = m.level ?? 1; x.ready(level, crypto.getRandomValues(new Uint32Array(1))[0]);
  const t = performance.now(); x.warm(); const warm = performance.now() - t;
  // the first solve takes well under a second on an ordinary computer; if it crawls, think less from here on
  if (level > 0 && warm > 2200 && x.set_level) { level = 0; x.set_level(0); }
  return { version: m.version === "latest" ? man.latest : m.version, warm, threads, level };
}
onmessage = async ({ data: m }) => {
  try {
    if (m.op === "load") postMessage({ id: m.id, ...(await load(m)) });
    else if (m.op === "new") { x.hand_new(m.me, m.cards[0], m.cards[1], m.stack, m.sb, m.bb); postMessage({ id: m.id }); }
    else if (m.op === "newTable") { await ringTables(); const p = put(new Uint8Array(new Int32Array(m.stacks).buffer)); x.table_new(p, m.stacks.length, m.sb, m.bb, level); x.dealloc(p, m.stacks.length * 4); postMessage({ id: m.id }); }
    else if (m.op === "coachNew") { x.coach_new(m.me, m.cards[0], m.cards[1], m.stack, m.sb, m.bb, m.level); postMessage({ id: m.id }); }
    else if (m.op === "coach") {
      const a = new TextEncoder().encode(m.action), b = new Uint8Array(m.board.length ? m.board : 1), p = put(a), q = put(b), n = x.coach(p, a.length, q, m.board.length);
      const s = new TextDecoder().decode(mem().slice(x.out_ptr(), x.out_ptr() + n)); x.dealloc(p, a.length); x.dealloc(q, b.length);
      postMessage({ id: m.id, lesson: JSON.parse(s) });
    }
    else if (m.op === "decide" || m.op === "ponder") { // two players: an action string; more: a list of events by seat
      const a = new TextEncoder().encode(m.action || " "), al = m.action.length, b = new Uint8Array(m.board.length ? m.board : 1), bl = m.board.length, p = put(a), q = put(b), t = performance.now();
      let n = 0;
      if (m.op === "ponder") m.seat == null ? x.ponder(p, al, q, bl) : x.table_ponder(m.seat, p, al, q, bl);
      else n = m.seat == null ? x.decide(p, al, q, bl) : x.table_decide(m.seat, m.cards[0], m.cards[1], p, al, q, bl);
      const s = new TextDecoder().decode(mem().slice(x.out_ptr(), x.out_ptr() + n)); x.dealloc(p, a.length); x.dealloc(q, b.length);
      postMessage({ id: m.id, ...(n ? JSON.parse(s) : {}), ms: performance.now() - t });
    }
  } catch (e) { postMessage({ id: m.id, error: String(e) }); }
};
