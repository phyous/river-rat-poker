// Opponents. Each game yields snapshots {n, seat, hole, action, board, over, cards, win}; seat is yours, cards are
// everyone's hands by seat once the hand is over.
import { parse, payout, tokens, rank, R, S, STACK, BB, cardNo } from "./rules.js";

class Engine {
  constructor(version) { this.w = new Worker(new URL("./engine-worker.js?v=play-5", import.meta.url)); this.n = 0; this.wait = new Map(); this.version = version;
    this.w.onmessage = ({ data }) => { if (data.progress != null) return this.onprogress?.(data.progress); const f = this.wait.get(data.id); this.wait.delete(data.id); data.error ? f[1](Error(data.error)) : f[0](data); };
    this.w.onerror = (e) => { for (const f of this.wait.values()) f[1](Error(e.message || "engine stopped")); this.wait.clear(); this.dead = true; }; }
  call(op, a = {}) { const id = ++this.n; return new Promise((y, n) => { this.wait.set(id, [y, n]); this.w.postMessage({ id, op, ...a }); }); }
  load(tick) { this.onprogress = tick; return (this.ready ||= this.call("load", { version: this.version, level: matchMedia("(pointer:coarse)").matches ? 0 : 1 }).catch((e) => { this.dead = true; this.w.terminate(); throw e; })); } // a failed start is not final: the next deal starts a fresh engine
}
const engines = {};
const engine = (v) => (engines[v] && !engines[v].dead ? engines[v] : (engines[v] = new Engine(v)));
/** Goes over your hands while you play, in an engine of its own so RiverRat never has to wait for it. */
export class Coach {
  constructor() { this.hands = []; }
  /** A new hand. The engine hears of it with its first decision. */
  start(me, hole, t) { this.hands.push({ open: { me, cards: hole.map(cardNo), stack: Math.min(...t.stacks), sb: t.sb, bb: t.bb, level: 1 }, jobs: [] }); }
  look(c) { return new Promise((yes, no) => { this.hands.at(-1).jobs.push({ c, yes, no }); this.run(); }); }
  /** One decision at a time, the latest hand first. A failure ends this engine and skips the rest of that hand. */
  async run() {
    if (this.busy) return; this.busy = true;
    for (let h; (h = [...this.hands].reverse().find((x) => x.jobs.length));) {
      const { c, yes, no } = h.jobs.shift();
      try {
        if (!this.e || this.e.dead) { this.e = new Engine("riverrat"); this.now = null; }
        const e = this.e; await e.load(() => {});
        if (this.now !== h) { await e.call("coachNew", h.open); this.now = h; }
        yes((await e.call("coach", { action: c.told, board: c.cards.map(cardNo) })).lesson);
      } catch (err) { if (this.e) { this.e.dead = true; this.e.w.terminate(); } no(err); for (const x of h.jobs.splice(0)) x.no(err); }
    }
    this.hands = this.hands.slice(-1); this.busy = false;
  }
}
export const useEngine = (v, e) => { engines[v] = e; }; // tests run the engine without a Web Worker

function shuffled() {
  const d = []; for (const r of R) for (const s of S) d.push(r + s);
  for (let i = 51; i > 0; i--) { let r; const lim = 2 ** 32 - (2 ** 32 % (i + 1)); do r = crypto.getRandomValues(new Uint32Array(1))[0]; while (r >= lim); const j = r % (i + 1); [d[i], d[j]] = [d[j], d[i]]; }
  return d;
}

/** Blinds go up every `HANDS_PER_LEVEL` hands when that is switched on. */
export const LEVELS = [[50, 100], [75, 150], [100, 200], [150, 300], [200, 400], [300, 600], [400, 800], [600, 1200], [800, 1600], [1200, 2400], [2000, 4000], [3000, 6000], [5000, 10000]], HANDS_PER_LEVEL = 10;

/** A game to the last chip. Cards are dealt here in the browser; a brain only sees the cards of the seat it plays.
 *  Chairs are fixed places at the table (yours is 0); seats are this hand's preflop order among chairs still in. */
export class Local {
  constructor(brain, n, saved) {
    this.brain = brain; this.players = n;
    Object.assign(this, saved ?? { chips: Array(n).fill(STACK), dealer: Math.floor(Math.random() * n), hands: 0, rising: true, out: [] }); this.live ??= null;
  }
  async load(t) { await this.brain.load?.(t); }
  /** What to keep between visits: the game as it stood before the hand being played. */
  save() {
    const { chips, dealer, hands, rising, out } = this, s = { chips: [...chips], dealer, hands, rising, out: [...out] };
    // a hand in progress is kept too, so reloading the page is no way out of a bad call
    if (this.cards && this.settled !== this.id) { const { next, chairs, t, cards, deck, action, thoughts } = this; s.live = { next, chairs, t, cards, deck, action, thoughts }; }
    return s;
  }
  /** Back to a hand that was being played when the page closed. */
  async resume() {
    Object.assign(this, { thoughts: [] }, this.live, { live: null, id: (this.id || 0) + 1 }); this.n = this.chairs.length; this.seat = this.chairs.indexOf(0);
    await this.brain.start?.(this.n, this.seat, this.cards, this.t); return this.snap();
  }
  level() { return this.rising ? LEVELS[Math.min(LEVELS.length - 1, Math.floor(this.hands / HANDS_PER_LEVEL))] : LEVELS[0]; }
  winner() { const left = this.chips.filter((c) => c > 0); return left.length === 1 ? this.chips.findIndex((c) => c > 0) : -1; }
  async deal() {
    const N = this.players, up = (c) => { do c = (c + 1) % N; while (!this.chips[c]); return c; };
    this.next = up(this.dealer); const inn = this.chips.filter((c) => c > 0).length, n = (this.n = inn);
    // seats in preflop order: with three or more the first to act sits after the big blind; heads-up seat 0 is the big blind
    const ring = [this.next]; while (ring.length < n) ring.push(up(ring.at(-1))); // from the button round
    this.chairs = n === 2 ? [ring[1], ring[0]] : [...ring.slice(3), ...ring.slice(0, 3)];
    const [sb, bb] = this.level(); this.t = { stacks: this.chairs.map((c) => this.chips[c]), sb, bb }; this.seat = this.chairs.indexOf(0);
    const d = shuffled(); this.cards = Array.from({ length: n }, (_, i) => [d[2 * i], d[2 * i + 1]]); this.deck = d.slice(2 * n, 2 * n + 5); this.action = ""; this.thoughts = []; this.id = (this.id || 0) + 1;
    await this.brain.start?.(n, this.seat, this.cards, this.t); return this.snap();
  }
  board(g) { return this.deck.slice(0, g.allin && g.live.length > 1 ? 5 : [0, 3, 4, 5][g.street]); }
  snap() {
    const g = parse(this.action, this.n, this.t), s = { n: this.n, t: this.t, chairs: this.chairs, seat: this.seat, hole: this.cards[this.seat], action: this.action, board: this.board(g), over: g.over, thoughts: this.thoughts };
    if (g.over) { const p = payout(g, this.cards, this.deck); Object.assign(s, { cards: this.cards, net: p.net, back: p.back, pots: p.pots, win: p.net[this.seat] ?? 0, winners: [...new Set(p.pots.flatMap((x) => x.winners))] }); }
    return s;
  }
  /** Settle a finished hand. Returns chairs knocked out by it. */
  finish() {
    const g = parse(this.action, this.n, this.t); if (!g.over || this.settled === this.id) return []; this.settled = this.id;
    const { net } = payout(g, this.cards, this.deck), gone = []; this.chairs.forEach((c, i) => { this.chips[c] = this.t.stacks[i] + net[i]; if (!this.chips[c]) gone.push(c); });
    this.out.push(...gone); this.dealer = this.next; this.hands++; return gone;
  }
  push(t) { this.action += t; const g = parse(this.action, this.n, this.t); if (g.ended && !g.over) this.action += "/"; }
  /** One opponent action, or null when it is your turn or the hand is over. */
  async step() {
    const g = parse(this.action, this.n, this.t), id = this.id; if (g.over || g.turn === this.seat) return null;
    const r = await this.brain.move(this.action, this.board(g), g, this.cards[g.turn], this.t); if (id !== this.id) return null;
    const m = legal(r.move, g); if (r.options) this.thoughts.push({ seat: g.turn, street: g.street, move: r.move, options: r.options }); this.push(m); return this.snap();
  }
  act(t) { this.push(t); return this.snap(); }
  /** Your turn: let the opponent use the time. */
  ponder() { const g = parse(this.action, this.n, this.t); if (!g.over && g.street > 0) this.brain.ponder?.(this.action, this.board(g), g, this.t); }
}
/** Whatever a brain says, only a legal move reaches the table. */
function legal(m, g) {
  if (m[0] === "b") { const v = Math.max(g.min, Math.min(g.max, +m.slice(1))); return g.canRaise ? "b" + v : g.toCall > 0 ? "c" : "k"; }
  return g.toCall > 0 ? (m === "k" ? "c" : m) : m === "f" || m === "c" ? "k" : m;
}
export class Solver {
  constructor(v) { this.v = v; }
  load(t) { return engine(this.v).load(t); }
  start(n, me, cards, t) {
    this.n = n; if (n > 2) return engine(this.v).call("newTable", t);
    // heads-up only the shorter stack is ever at risk
    this.eff = Math.min(...t.stacks); if (this.eff <= t.bb) return; const s = 1 - Math.max(0, me);
    return engine(this.v).call("new", { me: s, cards: cards[s].map(cardNo), stack: this.eff, sb: t.sb, bb: t.bb });
  }
  /** The hand as the engine reads it: heads-up an action string with bets capped at the shorter stack, otherwise "seat+action" events. */
  tell(action, t) {
    let cap = this.eff, out = "", ev = []; const all = tokens(action);
    all.forEach((k, i) => {
      if (this.n > 2) { if (k === "/") return ev.push("/"); const s = parse(all.slice(0, i).join(""), this.n, t).turn; return ev.push(s + (k === "k" ? "c" : k)); }
      if (k === "/") { cap = this.eff - parse(all.slice(0, i + 1).join(""), 2, t).put.reduce((a, b) => Math.min(a, b)); out += k; } else out += k[0] === "b" ? "b" + Math.min(cap, +k.slice(1)) : k;
    });
    return this.n > 2 ? ev.join(";") : out;
  }
  move(action, board, g, hole, t) {
    if (this.n === 2 && this.eff <= t.bb) return { move: "c" }; // less than a big blind behind: always worth a look
    return engine(this.v).call("decide", { action: this.tell(action, t), board: board.map(cardNo), seat: this.n === 2 ? null : g.turn, cards: hole.map(cardNo) });
  }
  ponder(action, board, g, t) { if (this.n === 2 && this.eff <= t.bb) return; engine(this.v).call("ponder", { action: this.tell(action, t), board: board.map(cardNo), seat: this.n === 2 ? null : g.turn }).catch(() => {}); }
}
/** A friendly calling station: rarely folds, rarely raises. */
export class Station {
  static pause = 500;
  async move(a, b, g, me) {
    await new Promise((r) => setTimeout(r, Station.pause));
    const k = b.length ? rank([...me, ...b]).s[0] - (b.length === 5 && rank(b).s[0] ? 1 : 0) : me[0][0] === me[1][0] ? 2 : me.some((c) => "AKQ".includes(c[0])) ? 1 : 0, u = Math.random(), big = g.toCall > g.total * 0.4;
    if (g.toCall > 0) { if (k <= 0 && big && u < 0.65) return { move: "f" }; if (k >= 3 && g.canRaise && u < 0.5) return { move: "b" + Math.max(g.min, Math.min(g.max, Math.round(g.top + g.total * 0.8))) }; return { move: "c" }; }
    if (g.canRaise && u < [0.05, 0.12, 0.45, 0.7][Math.max(0, Math.min(3, k))]) return { move: "b" + Math.max(g.min, Math.min(g.max, Math.round(g.top + g.total * 0.5))) };
    return { move: g.toCall ? "c" : "k" };
  }
}
/** RiverRat for all the chips: the default game. Your stack carries over until one of you has everything. */
class Game extends Local {
  constructor(saved) { super(new Solver("riverrat"), 2, saved); }
  save() { return { ...super.save(), version: "game" }; }
  // The search for a new street starts during its deal, so nothing is left to do once it is your turn.
  prepareStreet() { super.ponder(); }
  ponder() {}
}

// The other way to play RiverRat: each player gets 20,000 chips
// every hand and the dealer button alternates between them.
class Match {
  constructor(version, saved) {
    this.version = version;
    this.table = new Local(new Solver(version), 2, saved);
    this.table.rising = false;
  }
  get nextDealer() { return this.table.next; }
  load(tick) { return this.table.load(tick); }
  get live() { return this.table.live; }
  save() { return { ...this.table.save(), version: this.version }; }
  resume() { return this.table.resume(); }
  deal() {
    if (this.table.next != null) this.table.dealer = this.table.next;
    return this.table.deal();
  }
  act(t) { return this.table.act(t); }
  step() { return this.table.step(); }
  prepareStreet() { if (this.version === "riverrat") this.table.ponder(); }
}

// Only hands already in progress can use the previous asset bundle. No game mode
// selects it. The public opponent, links and lifetime score remain the same.
// Previously, heads-up games lived in a numbered slot. Only use a
// single unambiguous slot. Never inspect other games or remove old data.
function previousSlot() {
  try {
    const slots = new Set();
    for (let i = 0; i < localStorage.length; i++) {
      const m = /^rr\.(?:game\.([a-z]+\d+)\.2|rec\.([a-z]+\d+))$/.exec(localStorage.key(i));
      if (m) slots.add(m[1] || m[2]);
    }
    if (slots.size === 1) return [...slots][0];
  } catch { /* Storage is optional. */ }
  return null;
}
const prior = previousSlot();
export const PLAYERS = [
  {
    id: "riverrat", legacy: prior, name: "RiverRat", names: ["RiverRat"], max: 2, suit: "s",
    text: "Play one-on-one until one of you has all the chips.",
    freshText: "Play one-on-one with 20,000 fresh chips each hand.",
    make: (_, saved, fresh) => {
      if (saved?.live && (!saved.version || saved.version === "resume")) return new Match("resume", saved);
      return fresh ? new Match("riverrat", saved) : new Game(saved);
    }
  },
  {
    id: "rat", mode: "tournament", name: "Tournament", names: ["Alex", "Blair", "Sam", "Lee", "Quinn"], max: 6, suit: "h",
    text: "Take on a table of bots. Win all the chips to finish first.",
    make: (n, saved) => new Local(new Solver("tournament"), n, saved)
  },
  {
    id: "station", mode: "practice", name: "Practice", names: ["Jamie", "Casey", "Drew", "Taylor", "Max"], max: 6, suit: "c",
    text: "Learn the game against bots that call most bets.",
    make: (n, saved) => new Local(new Station(), n, saved)
  }
];
