// Turns a finished heads-up hand into a short lesson for the person who played it. The engine replays the hand from their
// seat, seeing only what they could see, and says what every option was worth. Everything said here comes from those numbers.
import { parse, tokens, rank, cmp, R } from "./rules.js";

/** Your decisions in a finished hand: the action string up to and including each one, with bets capped at the shorter stack. */
export function choices({ action, board, me, t }) {
  const eff = Math.min(...t.stacks), all = tokens(action), out = []; let cap = eff, told = "", street = 0;
  all.forEach((k, i) => {
    const before = parse(all.slice(0, i).join(""), 2, t);
    if (k === "/") { if (before.over) return; street++; told += k; cap = eff - Math.min(...parse(all.slice(0, i + 1).join(""), 2, t).put); return; }
    const mine = before.turn === me, move = k[0] === "b" ? "b" + Math.min(cap, +k.slice(1)) : k;
    told += move;
    if (mine) {
      const facing = Math.min(before.toCall, before.stacks[me], Math.max(0, cap - before.bets[me]));
      out.push({ street, move: k, told, cards: board.slice(0, [0, 3, 4, 5][street]), me, pot: before.total - Math.max(0, before.toCall - facing), call: facing, bets: [...before.bets], cap, covers: before.max > cap, bb: t.bb });
    }
  });
  return out;
}


// Differences smaller than this are within the noise of a quick look, so they are not called mistakes. Checked against a much
// deeper look at 303 decisions nobody had tuned on: 46 warnings, and 45 times the advice was better than the move made.
const WORTH = { bb: 1.25, pot: .15, seldom: .1 };
const kindOf = (a, c) => (a[0] === "b" ? "bet" : a === "f" ? "fold" : c.call > 0 ? "call" : "check");
const risk = (o, c) => +o.a.slice(1) - c.bets[c.me];
/** Compare what you did with what else you could have done. `lost` is in chips. `wrong`: a clear mistake. `rare`: not how good
 *  players play it, but too small a difference to call a mistake. */
export function judge(c, r) {
  const did = r.options[r.did], pot = c.pot + c.call, base = Math.max(WORTH.bb * c.bb, WORTH.pot * pot);
  // a quick look prices huge bets poorly, so nobody is told to make one
  const huge = Math.max(2.5 * pot, 5 * c.bb) + c.call, fair = r.options.filter((o) => o === did || o.a[0] !== "b" || risk(o, c) <= huge);
  const high = fair.reduce((a, o) => (o.ev > a.ev ? o : a)), lost = Math.max(0, high.ev - did.ev);
  const kind = kindOf(did.a, c), top = kindOf(high.a, c), share = (k) => r.options.reduce((a, o) => a + (kindOf(o.a, c) === k ? o.p : 0), 0), more = (a, b) => (share(b) > share(a) ? b : a);
  // of options worth nearly the same: first the kind of move good players make most, then their usual size.
  // After the flop a wrong fold is answered by a call and a wrong call by a fold, when that is worth about the same.
  const near = fair.filter((o) => o !== did && o.ev > did.ev && o.ev >= high.ev - .5 * base), kinds = [...new Set(near.map((o) => kindOf(o.a, c)))], plain = c.street ? { fold: "call", call: "fold" }[kind] : null;
  const better = plain && kinds.includes(plain) ? plain : !kinds.length || (c.street && share(top) >= .35) ? top : kinds.reduce(more);
  const best = near.filter((o) => kindOf(o.a, c) === better).reduce((a, o) => (!a || o.p > a.p ? o : a), null) ?? high;
  const big = kind === "bet" && risk(did, c) > 3 * pot, guess = c.street && kind !== "bet" && best.a[0] === "b" && (best.called ?? 1) < .5;
  const never = share(kind) < .02 && top !== kind && lost > (c.street ? .55 : .45) * base && !guess;
  const wrong = never || (lost > base * (kind === better && !big ? 2 : 1) && did.p < WORTH.seldom);
  const usual = ["fold", "check", "call", "bet"].reduce(more), rare = !wrong && usual !== kind && share(kind) < .05 && (!c.street || lost > .1 * base);
  return { did, best: wrong ? best : did, lost, base, kind, better: wrong ? better : kind, wrong, rare, usual, big };
}

const num = (n) => Math.round(n).toLocaleString("en-US");
/** One figure is as exact as a quick look can be: 120 becomes 100, 590 becomes 600. */
export const about = (n) => { const k = 10 ** Math.floor(Math.log10(Math.max(1, n))), x = n / k; return num((x < 2.75 ? Math.round(x * 2) / 2 : Math.round(x)) * k); };
const amount = (a) => num(+a.slice(1)), tidy = (x) => { const k = x < 200 ? 5 : x < 1000 ? 10 : 50; return num(Math.round(x / k) * k); };
const LOW = ["twos", "threes", "fours", "fives", "sixes", "sevens", "eights", "nines", "tens", "jacks", "queens", "kings", "aces"];
const v = (c) => R.indexOf(c[0]);
/** Your starting hand, as players write it: 77, KQ suited, T9 offsuit. */
export const starting = (h) => { const [a, b] = [...h].sort((x, y) => v(y) - v(x)), n = (c) => (c[0] === "T" ? "10" : c[0]); return a[0] === b[0] ? `a pair of ${LOW[v(a)]}` : `${n(a)}-${n(b)} ${a[1] === b[1] ? "suited" : "offsuit"}`; };
/** What you hold on this board, in a few words. */
export function holding(hole, board) {
  const all = [...hole, ...board], me = rank(all), kind = me.s[0], ranks = board.map(v), top = Math.max(...ranks);
  let name = ["", "", "two pair", "three of a kind", "a straight", "a flush", "a full house", "four of a kind", "a straight flush"][kind] || me.n.replace(/\b([A-Z][a-z]+)\b/g, (w) => w.toLowerCase());
  const ONE = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "jack", "queen", "king", "ace"], tops = `${ONE[Math.max(...hole.map(v))]} high`, b = rank(board);
  if (board.length === 5 && cmp(me, b) === 0) return "only the board";
  if (!kind || ((kind < 4 || kind === 7) && !hole.some((c) => me.s.slice(1, kind === 2 ? 3 : 2).includes(v(c))))) name = tops; // the board made the pair, not you
  else if (kind < 3) { const mine = me.s.slice(1, kind + 1).filter((p) => hole.some((c) => v(c) === p) && ranks.filter((x) => x === p).length < 2); if (mine.length === 1) { const p = mine[0]; name = hole.every((c) => v(c) === p) ? (p > top ? "an overpair" : `a pair of ${LOW[p]}`) : p === top ? "top pair" : `a pair of ${LOW[p]}`; } }
  if (board.length === 5 || kind >= 4) return name;
  const suit = [..."cdhs"].some((s) => all.filter((c) => c[1] === s).length === 4 && hole.some((c) => c[1] === s));
  const straight = (cs) => { const s = new Set(cs.map(v)); if (s.has(12)) s.add(-1); for (let h = 12; h >= 3; h--) if ([0, 1, 2, 3, 4].every((k) => s.has(h - k))) return true; return false; };
  const fills = [...R].filter((r) => straight([...all, r + "x"]) && !straight([...board, r + "x"])).length;
  const draw = suit ? "a flush draw" : fills > 1 ? "an open straight draw" : fills ? "an inside straight draw" : "";
  return draw ? (kind && name !== tops ? `${name} and ${draw}` : draw) : name;
}

const STREET = ["Before the flop", "Flop", "Turn", "River"], PAST = { fold: "Folded", check: "Checked", call: "Called" };
/** A move in words, "Call 160" or "Called 160". */
export function say(a, c, past) {
  const k = kindOf(a, c), raise = c.bets.some(Boolean), full = +a.slice(1) >= c.cap;
  if (k === "bet") return full ? (c.covers ? "Put RiverRat all in" : past ? "Went all in" : "Go all in") : `${raise ? (past ? "Raised to" : "Raise to") : "Bet"} ${past ? amount(a) : tidy(+a.slice(1))}`;
  if (k === "call") return `${past ? "Called" : "Call"} ${num(c.call)}`;
  return past ? PAST[k] : k[0].toUpperCase() + k.slice(1);
}

const SUITS = { c: "clubs", d: "diamonds", h: "hearts", s: "spades" }, DOING = { fold: "Folding", check: "Checking", call: "Calling" };
/** The lesson for one decision: a title, one or two short sentences, and what to draw (a meter or the chart of starting hands).
 *  Every sentence is used only where the engine's numbers say it is true. */
export function lesson(c, r, hole, me) {
  const j = judge(c, r), { did, best, kind, better, wrong, big } = j, last = c.street === 3, need = c.call / (c.pot + c.call || 1), facing = c.call > 0;
  const mine = c.street ? holding(hole, c.cards) : starting(hole), My = mine === "only the board" ? "The board alone" : mine[0].toUpperCase() + mine.slice(1);
  const Best = wrong ? say(best.a, c) : "", pays = `${num(c.call)} to win ${num(c.pot)}`, risked = `You risked ${num(risk(did, c))} to win ${num(c.pot)}.`, raising = c.bets.some(Boolean) ? "Raising" : "Betting";
  const o = { street: STREET[c.street], wrong, rare: j.rare, cost: wrong ? j.lost : 0, did: say(did.a, c, true), better: Best, kind, type: "" };
  // a picture that argues against the verdict would only confuse
  const set = (type, title, why, picture) => Object.assign(o, { type, title, why, picture: !wrong && kind !== "fold" && picture?.have < picture?.need ? null : picture ?? null });
  const price = facing ? { have: r.win, need, haveText: "You win", needText: "Needed to call" } : null;
  const bluff = (b) => (b.folds == null ? null : { have: b.folds, need: risk(b, c) / (risk(b, c) + c.pot), haveText: "RiverRat folds", needText: "Needed for a bluff" });
  const called = (b) => (b.called == null ? null : { have: b.called, need: .5, haveText: "You win when called", needText: "Half" });
  const unusual = (pic) => set("", "Not the usual play", `${DOING[j.usual] ?? raising} is better here with ${mine}.`, pic);

  if (!c.street) {
    const chart = r.chart && { chart: r.chart, facing, hole }, open = me === 1 && Math.max(...c.bets) <= c.bb;
    if (wrong) {
      if (big) return set(better === "bet" ? "size" : "wild", "Too many chips at risk", `${risked} ${better === "fold" ? "RiverRat only calls that with hands that crush yours." : better === "bet" ? `${Best} and worse hands stay in.` : `Only better hands call that. Just ${better}.`}`, chart);
      if (better === "fold") return set("loose", "One to fold", open ? `${My} is one of the few hands to fold on the button.` : `${My} is too weak ${kind === "bet" ? "to raise back" : "to call a raise"}. Fold and wait.`, chart);
      if (kind === "fold") return set("tight", "Too good to fold", open ? `On the button, play most hands. ${My} is an easy one to ${better === "bet" ? "raise" : "play"}.` : `${My} is strong enough to ${better === "bet" ? "raise back" : "call"}.`, chart);
      if (kind === "bet" && better === "bet") return set("size", "Right idea, wrong size", `${Best} instead with ${mine}.`, chart);
      if (better === "bet") return set("passive", "You missed a raise", `${My} is a hand to raise. Build the pot while you’re likely ahead.`, chart);
      return set("wild", better === "check" ? "No need to raise" : "A call was enough", `${My} plays better as a ${better}. Raising mostly keeps in hands that beat it.`, chart);
    }
    if (big) { o.rare = true; return set("", "Not the usual play", "A smaller raise keeps worse hands in.", chart); }
    if (j.rare) return unusual(chart);
    if (kind === "fold") return set("", "Good fold", `${My} is easy to let go here.`, chart);
    if (kind === "check") return set("", "Fine check", "A free look at the flop is fine.", chart);
    if (kind === "bet") return set("", "Good raise", open ? `${My} is good enough to raise on the button.` : `${My} is a good hand to raise with here.`, chart);
    return set("", "Fine call", `${My} is good enough to ${open ? "play on the button" : "call here"}.`, chart);
  }

  if (wrong && kind === "fold") return set("tight", "Too good to fold", r.win > .5 ? `${My} beats most of what RiverRat bets here. ${Best}.` : `You don’t have to be ahead to call. ${pays} is a good price for ${mine}.`, price);
  if (wrong && better === "fold") {
    if (kind === "bet") return big ? set("wild", "Too many chips at risk", `${risked} Fold ${mine} instead.`, bluff(did)) : set("wild", "Not the hand to raise", `RiverRat won’t fold often enough, and ${mine} usually loses when it calls. Fold.`, bluff(did));
    const suit = Object.keys(SUITS).find((x) => c.cards.filter((q) => q[1] === x).length > 3 && !hole.some((q) => q[1] === x));
    return set("loose", "That call cost too much", suit ? `Four ${SUITS[suit]} on the board, and you have none. Fold.` : r.win >= need ? `The price looks fair, but more bets are coming and ${mine} rarely stands up to them.` :
      /draw$/.test(mine) ? `${pays} is too much for ${mine}. It won’t get there often enough.` : r.win < .12 ? `${My} beats almost nothing that bets here. Fold.` : `${pays} is too much to pay with ${mine}. RiverRat usually has better.`, price);
  }
  if (wrong && better === "bet" && kind !== "bet") {
    if (best.called >= .5) return set("passive", facing ? "You missed a raise" : "You missed a bet", `You’re usually ahead with ${mine}. ${Best} and get paid by worse hands.`, called(best));
    const b = bluff(best), start = r.win < .2 ? `${My} ${r.win < .05 ? "can’t win" : "rarely wins"} by ${facing ? "calling" : "checking"}. ` : "";
    return b && b.have >= b.need ? set("passive", "You missed a bluff", `${start}${Best}: RiverRat folds often enough to make it pay.`, b) : set("passive", facing ? "You missed a raise" : "You missed a bet", `${Best} with ${mine}. It earns more than ${facing ? "calling" : "checking"}.`, null);
  }
  if (wrong && kind === "bet" && better !== "bet") {
    if (big) return set("wild", "Too many chips at risk", `${risked} ${did.called < .5 ? "Only better hands call that." : "That scares off every hand you beat."}`, called(did));
    if (r.win >= .25 && did.called < .5) return set("wild", better === "call" ? "Just call" : "Just check", `${My} can win without ${facing ? "a raise" : "a bet"}. Worse hands fold, and better ones call.`, called(did));
    return set("wild", "This bluff doesn’t pay", `RiverRat won’t fold often enough, and ${mine} usually loses when it calls.`, bluff(did));
  }
  if (wrong) { // the right kind of bet, the wrong size
    if (+best.a.slice(1) > +did.a.slice(1)) return set("size", "Right idea, too small", best.called >= .5 ? `${Best}. Worse hands still call, so you win more.` : `${Best} instead. The bigger price makes more hands fold.`, best.called >= .5 ? called(best) : bluff(best));
    return did.called < best.called ? set("size", "Right idea, too big", `Only strong hands call that much. ${Best} and worse hands stay in.`, called(did)) : set("size", "Right idea, too big", `${Best} does the same job for fewer chips.`, bluff(did));
  }

  if (j.rare) return unusual(price);
  if (kind === "fold") return r.win < need ? set("", "Good fold", `${My} isn’t worth ${pays}.`, price) : set("", "Close decision", `Calling with ${mine} was about as good.`, null);
  if (kind === "call") return r.win >= need ? set("", "Good call", / high$/.test(mine) || mine === "only the board" ? `Good price: ${pays}.` : `${pays} is a good price for ${mine}.`, price) : set("", "Close decision", `Folding ${mine} was about as good.`, null);
  const other = r.options.filter((x) => kindOf(x.a, c) !== "bet").reduce((a, x) => (!a || x.ev > a.ev ? x : a), null), even = `${DOING[kindOf(other?.a ?? "c", c)]} was about as good.`;
  if (kind === "bet") {
    if (did.called >= .5) return set("", "Good bet", `You’re usually ahead with ${mine}, and worse hands call.`, called(did));
    if (r.win >= .5) {
      const small = r.options.filter((x) => x.a[0] === "b" && +x.a.slice(1) < +did.a.slice(1) && x.called >= .5 && x.ev > did.ev && x.p > .2).sort((a, b) => b.p - a.p)[0];
      if (small) { o.rare = true; return set("", "A smaller bet was better", `${say(small.a, c)} and worse hands stay in.`, null); }
      return set("", "Fine bet", even, null);
    }
    const b = bluff(did);
    if (b && b.have >= b.need) return set("", "Good bluff", "RiverRat folds often enough here to make this bet pay.", b);
    return set("", "Fine bet", /draw$/.test(mine) ? "Two ways to win: RiverRat folds, or your draw gets there." : even, null);
  }
  const bets = r.options.filter((x) => x.a[0] === "b" && risk(x, c) <= 2.5 * c.pot), some = bets.reduce((a, x) => a + (x.p > .1 ? x.p : 0), 0), top = bets.reduce((a, x) => (!a || x.ev > a.ev ? x : a), null);
  if (r.win >= .5) return set("", "Fine check", some > .4 ? "Betting is just as good here. Mix the two and you’re harder to read." : top?.called < .5 ? `${My} is good, but a bet mostly folds out worse hands.` : "Checking was fine.", null);
  return set("", "Fine check", some > .5 ? "This is also a good spot to bluff." : !last && me === 1 ? "Nothing worth betting. Take the free card." : "Nothing worth betting here.", null);
}

const HABIT = {
  tight: ["You fold too much", "Play most hands on the button, and don’t give up a decent pair to one bet."],
  loose: ["You call too much", "When RiverRat bets big and you have a weak pair or less, fold."],
  passive: ["You miss bets", "Bet your good hands. Checking lets RiverRat see cards for free."],
  wild: ["You bet with too little", "If only better hands would call, don’t bet."],
  size: ["Your bet sizes are off", "Bet about half to all of the pot. All in is rarely the right size."]
};
/** One habit worth fixing, once it has shown up at least twice in this game. */
export function habit(rounds) {
  const seen = {}; for (const r of rounds) for (const l of r.lessons) if (l?.wrong) { const h = (seen[l.type] ||= { n: 0, cost: 0 }); h.n++; h.cost += l.cost; }
  const [type, h] = Object.entries(seen).sort((a, b) => b[1].cost - a[1].cost)[0] ?? [];
  return h?.n >= 2 ? { title: HABIT[type][0], tip: HABIT[type][1], n: h.n, cost: h.cost } : null;
}
