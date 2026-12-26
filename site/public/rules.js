// No-limit rules for 2 to 6 players on Slumbot's notation: "b200c/kb300f". k check, c call, f fold, bN = N chips total this street.
// A call or bet can be all in for less than asked, so a hand is read together with the stacks it started with.
// Seats are numbered in preflop order, ending with the big blind; with two players seat 0 is the big blind and seat 1 the button.
export const STACK = 20000, SB = 50, BB = 100;
export const tokens = (s) => s.match(/b\d+|[kcf/]/g) || [];
export const bigBlind = (n) => (n === 2 ? 0 : n - 1), smallBlind = (n) => (n === 2 ? 1 : n - 2), button = (n) => (n === 2 ? 1 : n - 3);
const sum = (a) => a.reduce((x, y) => x + y, 0);

/** Read a hand. `t` = {stacks: chips each seat started the hand with, sb, bb}; without it everyone has 20,000 and blinds are 50/100. */
export function parse(action, n = 2, t = {}) {
  const sb = t.sb ?? SB, bb = t.bb ?? BB, start = t.stacks ?? Array(n).fill(STACK), first = n === 2 ? 0 : n - 2;
  const g = { n, sb, bb, start, street: 0, pot: 0, bets: Array(n).fill(0), stacks: [...start], folded: Array(n).fill(false), turn: 0, raise: bb, over: false, allin: false, ended: false };
  // owes: seats that must still act this round; closed: seats that acted since the last full raise, so may not raise again
  let owes, closed = new Set();
  const can = (s) => !g.folded[s] && g.stacks[s] > 0, seats = [...Array(n).keys()], put = (s, v) => { v = Math.min(v, g.bets[s] + g.stacks[s]); g.stacks[s] -= v - g.bets[s]; g.bets[s] = v; return v; };
  put(smallBlind(n), sb); put(bigBlind(n), bb);
  const settle = (from) => { // whose turn, or is the round (or the hand) finished?
    const live = seats.filter((s) => !g.folded[s]), top = Math.max(...g.bets); if (live.length === 1) { g.over = true; return; }
    for (const s of [...owes]) if (!can(s)) owes.delete(s);
    const act = live.filter(can); if (act.length === 1 && g.bets[act[0]] >= Math.max(...live.filter((s) => s !== act[0]).map((s) => g.bets[s]))) owes.clear(); // nobody left to bet against
    if (owes.size) { let s = from; do s = (s + 1) % n; while (!owes.has(s)); g.turn = s; return; }
    g.ended = true; if (act.length <= 1) { g.allin = true; g.over = true; } else if (g.street === 3) g.over = true;
  };
  owes = new Set(seats.filter(can)); settle(n === 2 ? 0 : n - 1);
  for (const k of tokens(action)) {
    if (k === "/") { if (g.over) continue; g.pot += sum(g.bets); g.bets.fill(0); g.street++; g.raise = bb; g.ended = false; closed = new Set(); owes = new Set(seats.filter(can)); settle(first - 1 + n); continue; }
    const p = g.turn, top = Math.max(...g.bets); owes.delete(p); closed.add(p);
    if (k === "f") g.folded[p] = true;
    else if (k === "k" || k === "c") put(p, Math.max(top, g.street ? 0 : bb));
    else { const v = put(p, +k.slice(1)), up = v - top; owes = new Set(seats.filter((s) => s !== p && can(s))); if (up >= g.raise) { g.raise = up; closed = new Set([p]); } }
    settle(p);
  }
  // before the flop the price is the big blind, even if the big blind was all in for less
  const p = g.turn, top = Math.max(...g.bets, !g.street && !g.over ? bb : 0);
  g.live = seats.filter((s) => !g.folded[s]); g.toCall = Math.max(0, top - g.bets[p]); g.max = g.bets[p] + g.stacks[p]; g.min = Math.min(g.max, top + g.raise);
  g.canRaise = !g.over && g.max > top && !closed.has(p) && g.live.some((s) => s !== p && g.stacks[s] > 0);
  g.top = top; g.total = g.pot + sum(g.bets); g.put = seats.map((s) => start[s] - g.stacks[s]);
  return g;
}

/** Share out a finished hand. cards: hole cards by seat; board: all five cards if it went to a showdown.
 *  Returns {net: chips won or lost by seat, back: [seat, uncalled chips returned], pots: [{size, winners}]}. */
export function payout(g, cards, board) {
  const put = [...g.put], order = [...put.keys()].sort((a, b) => put[b] - put[a]), net = put.map((v) => -v), pots = [];
  const extra = put[order[0]] - put[order[1]], back = extra > 0 && !g.folded[order[0]] ? [order[0], extra] : null; if (back) { put[order[0]] -= extra; net[order[0]] += extra; }
  const hands = g.live.length > 1 ? Object.fromEntries(g.live.map((s) => [s, rank([...cards[s], ...board])])) : {};
  let done = 0;
  for (const level of [...new Set(g.live.map((s) => put[s]))].sort((a, b) => a - b)) {
    const size = sum(put.map((v) => Math.max(0, Math.min(v, level) - done))), who = g.live.filter((s) => put[s] >= level); done = level; if (!size) continue;
    let win = who; if (who.length > 1) { let best = hands[who[0]]; for (const s of who) if (cmp(hands[s], best) > 0) best = hands[s]; win = who.filter((s) => cmp(hands[s], best) === 0); }
    const each = Math.floor(size / win.length); win.forEach((s, i) => (net[s] += each + (i < size - each * win.length ? 1 : 0))); // odd chips go to the earliest seat
    const last = pots.at(-1); if (last && last.winners.join() === win.join() && last.who === who.length) last.size += size; else pots.push({ size, winners: win, who: who.length });
  }
  const dead = sum(put.map((v) => Math.max(0, v - done))); if (dead) { net[pots.at(-1).winners[0]] += dead; pots.at(-1).size += dead; } // chips a folded player had in beyond everyone still live
  return { net, back, pots };
}

const NAMES = ["Twos", "Threes", "Fours", "Fives", "Sixes", "Sevens", "Eights", "Nines", "Tens", "Jacks", "Queens", "Kings", "Aces"];
const ONE = ["Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Jack", "Queen", "King", "Ace"];
export const R = "23456789TJQKA", S = "cdhs";
export const cardNo = (c) => R.indexOf(c[0]) * 4 + S.indexOf(c[1]);
/** Best five of up to seven cards: comparable score array and a name. */
export function rank(cards) {
  const c = cards.map(cardNo), by = Array(13).fill(0), su = [[], [], [], []];
  for (const x of c) { by[x >> 2]++; su[x & 3].push(x >> 2); }
  const run = (rs) => { const s = new Set(rs); if (s.has(12)) s.add(-1); for (let h = 12; h >= 3; h--) if ([0, 1, 2, 3, 4].every((k) => s.has(h - k))) return h; return -1; };
  const desc = [...by.keys()].filter((r) => by[r]).sort((a, b) => b - a), of = (n) => desc.filter((r) => by[r] >= n);
  const fl = su.find((x) => x.length >= 5)?.sort((a, b) => b - a), q = of(4)[0], t = of(3)[0], ps = of(2);
  const kick = (not, n) => desc.filter((r) => !not.includes(r)).slice(0, n);
  if (fl) { const h = run(fl); if (h >= 0) return { s: [8, h], n: h === 12 ? "a royal flush" : `a straight flush to the ${ONE[h]}` }; }
  if (q != null) return { s: [7, q, ...kick([q], 1)], n: `four ${NAMES[q]}` };
  const full = t != null && ps.find((r) => r !== t);
  if (t != null && full != null && full !== false) return { s: [6, t, full], n: `a full house, ${NAMES[t]} over ${NAMES[full]}` };
  if (fl) return { s: [5, ...fl.slice(0, 5)], n: `a flush, ${ONE[fl[0]]} high` };
  const st = run(desc); if (st >= 0) return { s: [4, st], n: `a straight to the ${ONE[st]}` };
  if (t != null) return { s: [3, t, ...kick([t], 2)], n: `three ${NAMES[t]}` };
  if (ps.length > 1) return { s: [2, ps[0], ps[1], ...kick(ps.slice(0, 2), 1)], n: `two pair, ${NAMES[ps[0]]} and ${NAMES[ps[1]]}` };
  if (ps.length) return { s: [1, ps[0], ...kick(ps, 3)], n: `a pair of ${NAMES[ps[0]]}` };
  return { s: [0, ...desc.slice(0, 5)], n: `${ONE[desc[0]]} high` };
}
export const cmp = (a, b) => { for (let i = 0; i < 6; i++) { const d = (a.s[i] ?? 0) - (b.s[i] ?? 0); if (d) return Math.sign(d); } return 0; };
