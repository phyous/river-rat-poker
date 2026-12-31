import { parse as read, tokens, rank, button as btnSeat, smallBlind, STACK, BB } from "./rules.js";
import { PLAYERS, HANDS_PER_LEVEL, Coach } from "./players.js?v=play-5";
import { choices, lesson, say as inWords } from "./coach.js?v=play-5";
import { openAnalysis, refresh, mistakes } from "./analysis.js?v=play-5";
const $ = (s) => document.querySelector(s), sleep = (ms) => new Promise((r) => setTimeout(r, (still ? 0.3 : fast ? 0.35 : 1) * ms));
const still = matchMedia("(prefers-reduced-motion:reduce)").matches, num = (n) => Math.round(n).toLocaleString("en-US");
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem("rr." + k)) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem("rr." + k, JSON.stringify(v)); } catch {} } };
let who, game, snap, busy = false, shown, round = 0, sound = store.get("sound", false), ac, players = 2, want = players, // want: the count picked in the dialog
  fast = false, spots = [];
// players = chairs at the table (0 is yours); a hand has snap.n seats, only the chairs still in
const parse = (a) => read(a, snap?.n ?? 2, snap?.t);

/* ---- drawing ---- */
const SUIT = {
  s: "M16 2C13 8 3 13 3 20c0 4 3 6 6 6 2 0 4-1 5-3 0 3-1 5-3 7h10c-2-2-3-4-3-7 1 2 3 3 5 3 3 0 6-2 6-6C29 13 19 8 16 2Z",
  h: "M16 29C13 24 3 18 3 10c0-4 3-7 7-7 3 0 5 2 6 4 1-2 3-4 6-4 4 0 7 3 7 7 0 8-10 14-13 19Z",
  d: "M16 2 28 16 16 30 4 16Z",
  c: "M16 2a7 7 0 0 0-6 10.500A7 7 0 1 0 14 23c0 3-1 5-3 7h10c-2-2-3-4-3-7a7 7 0 1 0 4-10.500A7 7 0 0 0 16 2Z" };
const word = { c: "clubs", d: "diamonds", h: "hearts", s: "spades" };
function card(c, up = true) {
  const e = document.createElement("div"); e.className = "card" + (up && c ? " up" : ""); e.innerHTML = `<i class="b"></i><i class="f"></i>`; if (c) face(e, c);
  else { e.setAttribute("role", "img"); e.setAttribute("aria-label", "Face-down card"); }
  return e;
}
function face(e, c) {
  const r = c[0] === "T" ? "10" : c[0], s = c[1];
  e.dataset.c = c;
  e.setAttribute("role", "img");
  e.setAttribute("aria-label", `${r} of ${word[s]}`);
  const front = e.querySelector(".f");
  front.className = "f " + s;
  front.innerHTML = `<svg viewBox="0 0 100 140" aria-hidden="true">
    <text class="rank" x="50" y="59">${r}</text>
    <path transform="translate(21 73) scale(1.8125)" d="${SUIT[s]}"/>
  </svg>`;
}
function chips(n) {
  const den = [[5000, "#6b2fa0"], [1000, "#c98d28"], [500, "#7a3b1d"], [100, "#1b1b1f"], [25, "#157a45"], [5, "#b3261e"]]; let out = [], left = n;
  for (const [v, k] of den) while (left >= v && out.length < 6) { out.push(k); left -= v; }
  return `<span class="chips">${out.map((k, i) => `<i style="--k:${k};bottom:${i * 4}px"></i>`).join("")}</span>`;
}
const at = (el) => { const r = el.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; };
async function fly(html, from, to, ms = 380) {
  const e = document.createElement("div"); e.innerHTML = html; const [a, b] = at(from), [c, d] = at(to); Object.assign(e.style, { position: "fixed", left: a - 13 + "px", top: b - 13 + "px", zIndex: 9, pointerEvents: "none" }); document.body.append(e);
  await e.animate([{ transform: "none" }, { transform: `translate(${c - a}px,${d - b}px)` }], { duration: still ? 1 : ms, easing: "cubic-bezier(.3,.7,.3,1)" }).finished; e.remove();
}
function dealt(e, i) { const [a, b] = at(e), [c, d] = at($("#mid")); if (!still) e.animate([{ transform: `translate(${c - a}px,${d - b - 60}px) rotate(-40deg)`, opacity: 0 }, { transform: "none", opacity: 1 }], { duration: 340, delay: i * 90, easing: "cubic-bezier(.2,.8,.3,1)", fill: "backwards" }); noise(.05, 2600, i * .09); }
function noise(len, hz, when = 0, vol = .25) {
  if (!sound) return; ac ||= new AudioContext(); const n = ac.sampleRate * len, b = ac.createBuffer(1, n, ac.sampleRate), d = b.getChannelData(0); for (let i = 0; i < n; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / n) ** 3;
  const s = ac.createBufferSource(), f = ac.createBiquadFilter(), g = ac.createGain(); s.buffer = b; f.type = "bandpass"; f.frequency.value = hz; g.gain.value = vol; s.connect(f).connect(g).connect(ac.destination); s.start(ac.currentTime + when);
}
const click = () => { noise(.03, 5200, 0, .5); noise(.03, 4300, .05, .4); };

/* ---- seats ---- */
// where seats go round the table, clockwise from you: [x%, y%] wide, then tall screens
const RING = {
  2: [[[50, 0]], [[50, 0]]], 3: [[[17, 11], [83, 11]], [[17, 14], [83, 14]]], 4: [[[7, 40], [50, 0], [93, 40]], [[13, 25], [50, 0], [87, 25]]],
  5: [[[7, 58], [24, 4], [76, 4], [93, 58]], [[13, 61], [13, 22], [87, 22], [87, 61]]], 6: [[[8, 62], [16, 9], [50, 0], [84, 9], [92, 62]], [[13, 62], [13, 24], [50, 0], [87, 24], [87, 62]]] };
function layout() {
  const tall = $("#table").clientWidth < 600, ring = [[50, 100], ...RING[players][+tall]]; $("#table").dataset.n = players;
  spots.forEach((s, i) => {
    const [x, y] = ring[i], me = i === 0; s.root.style.left = x + "%"; s.root.style.top = me ? "" : y + "%"; s.root.classList.toggle("side", !me && x !== 50);
    // chips sit between the player and the middle
    const cy = 45, k = me ? .47 : x === 50 ? .56 : tall ? .5 : .42, bx = x + (50 - x) * (tall && x !== 50 ? .62 : k), by = me ? (tall ? 72 : 70) : (y + 9) + (cy - y - 9) * (x === 50 ? .5 : tall ? .1 : .34);
    s.bet.style.left = bx + "%"; s.bet.style.top = (tall && x !== 50 && !me ? (y < 45 ? y + 10 : y + 2) : by) + "%";
    s.say.style.left = me ? "" : x + "%"; s.say.style.top = me ? "" : y + "%"; s.say.classList.toggle("left", x < 50); s.say.classList.toggle("right", x > 50);
  });
  // bets of the two seats facing each other go in the real gap next to the board, or beside the cards if there is none
  const T = $("#table").getBoundingClientRect(), mid = $("#mid").getBoundingClientRect(), put = (e, x, y) => { e.style.left = x - T.left + "px"; e.style.top = y - T.top + "px"; };
  const mine = spots[0].cards.getBoundingClientRect(), cx = T.left + T.width / 2, wide = mine.width;
  if (mine.top - mid.bottom >= 44) put(spots[0].bet, cx, mine.top - 24); else put(spots[0].bet, Math.min(T.right - 40, cx + wide / 2 + 48), mine.top + mine.height * .42);
  // short phones: the two upper players bet beside their name, the two lower ones above their cards
  if (tall && T.height < 520) spots.forEach((s, i) => { const [x, y] = ring[i]; if (!i || x === 50) return; const p = s.plate.getBoundingClientRect(), c = s.cards.getBoundingClientRect(); if (y < 45) put(s.bet, x < 50 ? p.right + 34 : p.left - 34, p.top + 6); else put(s.bet, (p.left + p.right) / 2, c.top - 13); });
  if (!tall) spots.forEach((s, i) => { const x = ring[i][0]; if (!i || x === 50) return; const p = s.plate.getBoundingClientRect(); put(s.bet, x < 50 ? p.right + 54 : p.left - 54, p.top + p.height / 2); });
  const top = spots.find((s, i) => i && ring[i][0] === 50); if (top) { const p = top.plate.getBoundingClientRect(); if (mid.top - p.bottom >= 44) put(top.bet, cx, (mid.top + p.bottom) / 2); else put(top.bet, Math.min(T.right - 39, p.right + 47), p.top + p.height / 2); }
  if (snap) placeDealer();
}
function placeDealer() {
  const table = $("#table").getBoundingClientRect(), button = $("#btn");
  const seat = spot(btnSeat(snap.n)), side = seat.root.classList.contains("side");
  const p = (side ? seat.cards : seat.plate).getBoundingClientRect();
  const left = (p.left + p.right) / 2 < table.left + table.width / 2;
  const x = side && left ? p.right + 18 : p.left - 18;
  button.style.left = Math.max(16, Math.min(table.width - 16, x - table.left)) + "px";
  button.style.top = p.top + p.height / 2 - table.top + "px";
  button.classList.add("on");
}
function seats() {
  $("#seats").innerHTML = ""; spots = Array.from({ length: players }, (_, i) => {
    const root = document.createElement("section"), bet = document.createElement("div"), say = document.createElement("div"), nm = i ? who?.names[i - 1] ?? "Empty seat" : "You";
    root.className = "seat " + (i ? "opp" : "me"); bet.className = "bet"; say.className = "say " + (i ? "opp" : "me"); root.innerHTML = `<div class="cards"></div><div class="plate"><b>${nm}</b><span>${num(STACK)}</span></div>`;
    $("#seats").append(root, bet, say); return { root, bet, say, name: nm, cards: root.querySelector(".cards"), plate: root.querySelector(".plate"), stack: root.querySelector("span") };
  }); layout();
}
/** screen spot of a seat in this hand */
const spot = (s) => spots[snap.chairs[s]];
function money(g) {
  for (let s = 0; s < snap.n; s++) { const e = spot(s); e.stack.textContent = g.stacks[s] ? num(g.stacks[s]) : g.over && snap.net ? "0" : "All in"; e.bet.innerHTML = g.bets[s] ? chips(g.bets[s]) + num(g.bets[s]) : ""; }
  $("#pot").innerHTML = g.pot ? chips(g.pot) + "Pot " + num(g.pot) : "";
}
function say(e, t) { e.say.textContent = t; e.say.classList.add("on"); clearTimeout(e.t); e.t = setTimeout(() => e.say.classList.remove("on"), fast ? 900 : 2200); }
const msg = (h) => ($("#msg").innerHTML = h);
function turn(e, think) { for (const s of spots) { s.root.classList.toggle("turn", s === e); s.root.classList.toggle("thinking", s === e && !!think); } }
/** Top line: the game so far, or your running score in a heads-up match. */
function score() {
  if (game?.level) { const [sb, bb] = game.level(), left = HANDS_PER_LEVEL - (game.hands % HANDS_PER_LEVEL); $("#score").innerHTML = `Blinds <b>${num(sb)}/${num(bb)}</b><span class="wide">, ${game.rising ? `up in ${left} hand${left > 1 ? "s" : ""}` : `hand ${game.hands + 1}`}</span>`; return; }
  const r = totalScore(who), bb = r.w / BB;
  $("#score").innerHTML = r.n ? `<b>${bb > 0 ? "+" : bb < 0 ? "−" : ""}${Math.abs(bb).toLocaleString("en-US")}</b> big blind${Math.abs(bb) === 1 ? "" : "s"} · ${num(r.n)} hand${r.n > 1 ? "s" : ""}` : "Blinds <b>50/100</b> · Fresh chips each hand";
}
// Keep the existing local history. Store fresh games separately so old and
// new tabs cannot resume the other release's hands.
function totalScore(p) {
  const a = store.get("rec." + p.id, { n: 0, w: 0 });
  const b = p.legacy && store.get("rec." + p.legacy, null);
  return b ? { n: a.n + b.n, w: a.w + b.w } : a;
}
// RiverRat is played for all the chips unless this option is on.
const freshHands = (p) => p.max === 2 && store.get("fresh", false);
const ownSlot = (p, k) => `game.${p.id}.${p.max === 2 && !freshHands(p) ? "full" : k}`;
const slot = (p = who, k = players) => {
  const own = ownSlot(p, k), current = `game.${p.id}.${k}`;
  if (store.get(own, null)) return own;
  // A hand saved before games carried over becomes the first hand of one.
  if (store.get(current, null)?.live) return current;
  if (!p.legacy) return own;
  const previous = `game.${p.legacy}.${k}`;
  return store.get(previous, null)?.live ? previous : own;
};
let activeSlot;
const keep = () => game?.save && store.set(activeSlot, game.save());
/** Show who is still in, and with how much, between hands. */
function standings() { if (!game?.chips) return; spots.forEach((e, c) => { const out = !game.chips[c]; e.root.classList.toggle("out", out); e.stack.textContent = out ? "Out" : num(game.chips[c]); }); }

/* ---- playing out a snapshot token by token ---- */
async function reveal(k) {
  const b = $("#board"); let i = 0;
  while (b.children.length < k) { const e = card(snap.board[b.children.length], false); b.append(e); dealt(e, i); setTimeout(() => e.classList.add("up"), still ? 0 : 260 + i * 110); i++; }
  if (i) await sleep(420 + i * 100);
}
async function play(s) {
  const my = round; snap = s; const all = tokens(s.action);
  for (let i = shown.length; i < all.length; i++) {
    if (my !== round) return;
    const t = all[i], g0 = parse(all.slice(0, i).join("")), g = parse(all.slice(0, i + 1).join(""));
    shown.push(t);
    if (t === "/") { if (g0.allin) continue; await sweep(g0); if (my !== round) return; money(g); await reveal([0, 3, 4, 5][g.street]); continue; }
    const e = spot(g0.turn), me = g0.turn === s.seat;
    if (!me) say(e, t === "f" ? "Folds" : t === "k" ? "Checks" : t === "c" ? "Calls" : g.stacks[g0.turn] === 0 ? "All in" : `${g0.top ? "Raises to" : "Bets"} ${num(+t.slice(1))}`);
    if (t === "f") { e.root.classList.add("folded"); noise(.09, 1500); } else if (t !== "k") { click(); await fly(chips(300), e.plate, e.bet, 260); } else noise(.04, 420, 0, .6);
    if (my !== round) return;
    money(g); if (!me) await sleep(snap.n > 2 && t === "f" ? 160 : 320);
  }
}
async function sweep(g) {
  if (!g.bets.some(Boolean)) return; await sleep(260); click();
  await Promise.all(g.bets.map((v, s) => { if (!v) return; const e = spot(s), f = fly(chips(v), e.bet, $("#pot")); e.bet.innerHTML = ""; return f; }));
}

async function hand() {
  if (!busy && snap?.over && game.version === "resume") return sit(who, false, 2, game.nextDealer);
  if (busy) return; busy = true; const my = ++round; fast = false; shown = []; controls(null); msg(""); $("#board").innerHTML = ""; $("#pot").innerHTML = ""; standings(); score(); for (const e of spots) { e.root.classList.remove("folded"); e.bet.innerHTML = e.cards.innerHTML = ""; e.say.classList.remove("on"); }
  turn(null);
  try {
    const back = !!game.live, s = await (back ? game.resume() : game.deal()); if (my !== round) return; layout(); snap = s; keep(); newPage(s); fast = back; const first = upNext(s); first?.catch(() => {});
    const n = s.n;
    placeDealer();
    money(parse("")); let i = 0;
    // A resumed or reduced-motion hand skips the deal. The player must
    // see both cards by the time the betting controls become available.
    const instant = still || back;
    let readyAt = 0;
    for (let k = 0; k < 2; k++) for (let j = 0; j < n; j++) {
      const seat = spot((smallBlind(n) + j) % n), mine = seat === spots[0];
      const c = card(mine ? s.hole[k] : null, instant);
      seat.cards.append(c);
      if (instant) continue;
      const order = i++ * (n > 3 ? .6 : 1);
      dealt(c, order);
      const landed = 340 + order * 90;
      if (mine) setTimeout(() => c.classList.add("up"), landed);
      readyAt = Math.max(readyAt, landed + (mine ? 420 : 0));
    }
    // A late tap or a double click on the last hand's buttons must not land on this hand's.
    if (!instant) await sleep(readyAt); else if (!back) await new Promise((r) => setTimeout(r, 600));
    if (my !== round) return; await play(s); fast = false; if (my === round) await flow(my, first);
  } catch (e) { fail(e, my); } finally { if (my === round) busy = false; }
}
/** Let opponents act until it is your turn or the hand ends. The next opponent starts thinking while the
    last move is still being shown; `next` is a move already under way. */
const upNext = (s) => {
  const g = read(s.action, s.n, s.t);
  if (g.over) return null;
  if (g.turn !== s.seat) return game.step?.() ?? null;
  // Start the next street's search during the deal. Only the visible board
  // and betting history go to the worker. A raise can still cause a re-solve.
  if (s.action.endsWith("/")) game.prepareStreet?.();
  return null;
};
async function flow(my, next) {
  while (next && my === round) { turn(spot(parse(snap.action).turn), true);
    const started = performance.now();
    let clock;
    function clearClock() { if (clock) clearInterval(clock); }
    const delay = who.max === 2 && setTimeout(() => {
      if (my !== round) return;
      msg('RiverRat is thinking… <small aria-hidden="true"></small>');
      const time = $("#msg small");
      const update = () => {
        if (my !== round || !time.isConnected) return clearClock();
        const elapsed = Math.floor((performance.now() - started) / 1000);
        time.textContent = Math.floor(elapsed / 60) + ":" + String(elapsed % 60).padStart(2, "0");
      };
      update();
      clock = setInterval(update, 1000);
    }, 1600);
    let s;
    try { s = await next; } finally { if (delay) clearTimeout(delay); clearClock(); }
    if (my === round && delay) msg("");
    if (my !== round || !s) break;
    next = upNext(s); next?.catch(() => {}); keep(); await play(s);
  }
  if (my === round) await after(my);
}
async function act(t) {
  if (busy) return; busy = true; const my = round; controls(null); msg("");
  const opt = { ...snap, action: snap.action + t }; study(opt);
  try {
    const pend = Promise.resolve(game.act(t)), next = pend.then((s) => my === round ? (keep(), upNext(s)) : null); next.catch(() => {}); await play(opt); if (my !== round) return;
    if (t === "f" && !parse(opt.action).over) { fast = true; msg("You're out of this one. The others play on."); button("Skip to the next hand", () => skip(next), "main"); }
    else if (!parse(opt.action).over) turn(snap.n === 2 ? spot(1 - snap.seat) : null, true);
    const s = await pend; if (my !== round) return; await play(s); await flow(my, game.step ? next : null);
  } catch (e) { fail(e, my); } finally { if (my === round) busy = false; }
}
/** You folded and don't want to watch: the others finish the hand off screen, because their chips still count. */
async function skip(next) {
  const my = ++round; busy = true; controls(null); msg("Finishing the hand"); turn(null);
  try { await next; while (my === round && await game.step()); if (my !== round) return; const s = game.snap(); snap = s; close(s); busy = false; ended() || hand(); } catch (e) { busy = false; fail(e, my); }
}
function record(w) { const key = "rec." + (game.version === "resume" ? who.legacy : who.id); const r = store.get(key, { n: 0, w: 0 }); store.set(key, { n: r.n + 1, w: r.w + w }); }
/** Bank the result. Returns the names of anyone it knocked out. */
function close(s) { if (!game.finish) { record(s.win); store.set(activeSlot, null); score(); return []; } const gone = game.finish().map((c) => spots[c].name); keep(); score(); return gone; }
const place = (k) => k + (["th", "st", "nd", "rd"][k % 100 > 10 && k % 100 < 14 ? 0 : k % 10] ?? "th");
/** Is the whole game over, for you or for everyone? */
function ended() {
  if (!game.chips) return false; const w = game.winner(), won = w === 0; if (!won && game.chips[0]) return false;
  const t = store.get("wins." + who.id, { n: 0, w: 0 }); store.set("wins." + who.id, { n: t.n + 1, w: t.w + won }); store.set(activeSlot, null);
  standings(); turn(won ? spots[0] : null); controls(null); if (won) $("#table").classList.add("won");
  msg(won ? `You win the game. All ${num(players * STACK)} chips are yours, after ${game.hands} hands.` : players === 2 ? `${spots[1].name} has all the chips. You lasted ${game.hands} hands.` : `You're out of chips and finish ${place(game.chips.filter(Boolean).length + 1)} of ${players}.`);
  button("Game modes", choose, ""); if (coached() && page?.moves.length) analysisButton(); button("New game", () => sit(who, true), "main"); mark(); return true;
}
const show = (c) => c.map((c) => (c[0] === "T" ? "10" : c[0]) + { c: "♣", d: "♦", h: "♥", s: "♠" }[c[1]]).join(" ");
const names = (l) => l.length < 2 ? l.join("") : l.slice(0, -1).join(", ") + " and " + l.at(-1);
async function after(my) {
  const s = snap, g = parse(s.action);
  if (!s.over) { game.ponder?.(); turn(spots[0]); controls(g); msg(s.board.length ? `<small>You have ${rank([...s.hole, ...s.board]).n}</small>` : ""); return; }
  turn(null); $("#acts").innerHTML = ""; await sweep(g); if (my !== round) return; $("#pot").innerHTML = chips(g.total) + "Pot " + num(g.total);
  const me = s.seat, mine = s.winners.includes(me), won = s.net[me]; let line;
  if (g.live.length > 1) {
    for (const p of g.live) if (p !== me) spot(p).cards.querySelectorAll(".card").forEach((e, i) => { face(e, s.cards[p][i]); e.classList.add("up"); }); noise(.06, 2400); await sleep(420);
    for (const k of [3, 4, 5]) if (s.board.length >= k && $("#board").children.length < k) { await sleep(500); if (my !== round) return; await reveal(k); } if (my !== round) return; await sleep(250); if (my !== round) return;
    for (const p of g.live) spot(p).cards.querySelectorAll(".card").forEach((e) => e.classList.add(s.winners.includes(p) ? "win" : "lose"));
    const pots = s.pots ?? [{ size: g.total, winners: s.winners }], top = pots.at(-1).winners, h = (p) => rank([...s.cards[p], ...s.board]).n;
    const say1 = (w) => w.length > 1 ? `${w.includes(me) ? "You and " + names(w.filter((x) => x !== me).map((x) => spot(x).name)) : names(w.map((x) => spot(x).name))} split` : w[0] === me ? "You win" : `${spot(w[0]).name} wins`;
    line = pots.length > 1 ? pots.map((p, i) => `${say1(p.winners)} the ${i ? "side pot" : "main pot"} of ${num(p.size)} with ${h(p.winners[0])}`).join(". ") + "." : `${say1(top)}${top.length > 1 ? " the pot" : mine ? " " + num(won) : ""} with ${h(top[0])}.`;
  } else line = mine ? `${s.n > 2 ? "Everyone" : spot(1 - me).name} folds. You win ${num(won)}.` : s.n > 2 ? `${spot(s.winners[0]).name} takes the pot.` : `You fold and lose ${num(-won)}.`;
  if (won < 0 && (s.n > 2 || g.live.length > 1)) line += ` You lose ${num(-won)}.`;
  const pays = s.net.map((v, p) => [p, v + g.put?.[p]]).filter(([p, v]) => s.winners.includes(p) && v > 0);
  await Promise.all(pays.map(([p, v]) => { click(); return fly(chips(v), $("#pot"), spot(p).plate, 480); })); if (my !== round) return; $("#pot").innerHTML = "";
  if (g.live.length === 1 && s.n === 2 && s.cards?.[1 - me]) line += ` <small>${spot(1 - me).name} had ${show(s.cards[1 - me])}.</small>`;
  finishPage(s);
  const gone = close(s).filter((x) => x !== "You"); if (gone.length) line += ` ${names(gone)} ${gone.length > 1 ? "are" : "is"} out.`;
  standings(); if (ended()) { msg(line + " " + $("#msg").innerHTML); return; }
  msg(line); $("#raise").hidden = true; $("#acts").innerHTML = "";
  if (coached() && page?.moves.length) analysisButton();
  dealNext(button("Next hand", hand, "main", "Space"), g.live.length > 1 ? 5500 : 3000);
}
function fail(e, my, loading = false) {
  if (my !== round) return; console.error(e); turn(null); controls(null);
  msg(loading ? "Couldn’t load the model. Check your connection and retry." : "The engine stopped. This hand doesn’t count.");
  button("Game modes", choose);
  button("Try again", () => sit(who, false, players), "main");
}

/* ---- round analysis ---- */
// Every decision of yours goes to the coach as soon as you make it, so the analysis is ready when the round ends.
const coach = new Coach();
let page = null, book = [], isFresh = false;
const books = {}; // the rounds of each game, so a late lesson lands in the right one
const coached = () => who?.id === "riverrat" && snap?.n === 2;
function newPage(s) { page = s.n === 2 ? { no: 0, me: s.seat, hole: s.hole, t: s.t, moves: [], lessons: [], pending: 0, short: Math.min(...s.t.stacks) <= 2 * s.t.bb } : null; mark(); if (s.action) study(s); }
function study(s) {
  const p = page; if (!p || !coached()) return;
  const list = choices({ action: s.action, board: s.board, me: p.me, t: p.t }), from = p.moves.length;
  if (list.length === from) return;
  p.moves.push(...list.slice(from).map((c) => ({ street: ["Before the flop", "Flop", "Turn", "River"][c.street], did: inWords(c.move, c, true) })));
  if (p.short) return;
  if (!from) coach.start(p.me, p.hole, p.t);
  look(p, list, from);
}
function look(p, list, from) {
  list.slice(from).forEach((c, k) => {
    p.pending++;
    coach.look(c).then((r) => { if (r) p.lessons[from + k] = lesson(c, r, p.hole, p.me); }).catch(() => {}).finally(() => {
      p.pending--; if (p.opp) { mark(); refresh(p); saveBooks(); }
    });
  });
}
/** Lessons that were still on their way when the page was closed. */
function catchUp() {
  for (const p of book.slice(-3)) {
    const from = p.moves.findIndex((_, i) => !p.lessons[i]);
    if (p.pending || p.short || p.tried || !p.action || from < 0) continue;
    p.tried = true; coach.start(p.me, p.hole, p.t); look(p, choices({ action: p.action, board: p.board, me: p.me, t: p.t }), from);
  }
}
function finishPage(s) {
  if (!page?.moves.length || !coached()) return;
  Object.assign(page, { action: s.action, board: s.board, opp: s.cards[1 - s.seat], net: s.win, no: (book.at(-1)?.no ?? 0) + 1 });
  book.push(page); if (book.length > 30) book.shift(); saveBooks(); mark();
}
const saveBooks = () => { for (const k in books) store.set(k, books[k].map(({ pending, tried, ...r }) => ({ ...r, pending: 0 }))); };
/** The button that opens the last round, and a dot when it holds a tip. */
const analyse = () => book.length && openAnalysis(book), tip = (r) => r && mistakes(r).length > 0;
function analysisButton() { const b = button("Round analysis", analyse, "ana"); b.classList.toggle("tip", tip(book.at(-1))); return b; }
function mark() {
  const last = book.at(-1), b = $("#last"); b.hidden = !last || !coached() || !!(snap?.over && $("#acts .ana"));
  b.classList.toggle("tip", tip(last)); $("#acts .ana")?.classList.toggle("tip", tip(last));
}
$("#last").onclick = analyse;
$("#lesson").addEventListener("close", () => { const next = $("#acts .main kbd")?.parentNode; if (snap?.over && next) next.focus(); });
/** The next hand deals itself. Opening any dialog or leaving the tab holds it. */
let clock;
function dealNext(b, ms) {
  mark(); clearInterval(clock); if (!store.get("auto", true)) return;
  const my = round; let left = ms, then = performance.now(); b.classList.add("auto");
  clock = setInterval(() => {
    const now = performance.now(); let dt = now - then; then = now;
    if (dt > 400) { left = Math.max(left, 1500); dt = 0; } // the phone was locked, or the tab asleep
    if (my !== round || !b.isConnected) return clearInterval(clock);
    if (document.hidden || document.querySelector("dialog[open]")) { left = Math.max(left, 1500); return; }
    if (!store.get("auto", true)) { b.classList.remove("auto"); return clearInterval(clock); }
    left -= dt; b.style.setProperty("--left", Math.max(0, Math.min(1, left / ms)));
    if (left <= 0) { clearInterval(clock); hand(); }
  }, 60);
}
$("#room").addEventListener("click", (e) => { if (!busy && snap?.over && $("#acts .auto") && !e.target.closest("button")) hand(); });

/* ---- controls ---- */
function button(t, f, c = "", key) { const b = document.createElement("button"); b.className = "act " + c; b.innerHTML = t + (key ? `<kbd>${key}</kbd>` : ""); b.onclick = f; $("#acts").append(b); return b; }
let bet = 0, B = null;
function controls(g) {
  if ($("#acts").contains(document.activeElement)) $("#acts").focus();
  $("#acts").innerHTML = ""; $("#raise").hidden = true; B = null; if (!g) return;
  if (g.toCall > 0) button("Fold", () => act("f"), "", "F");
  const all = g.toCall >= g.stacks[g.turn]; button(g.toCall > 0 ? `${all ? "Call all in" : "Call"} ${num(Math.min(g.toCall, g.stacks[g.turn]))}` : "Check", () => act(g.toCall > 0 ? "c" : "k"), g.canRaise ? "" : "main", "C");
  if (!g.canRaise) return;
  const opp = g.top, pot = g.total + g.toCall, size = (f) => Math.max(g.min, Math.min(g.max, Math.round((opp + f * pot) / 10) * 10)), bb = g.bb, verb = opp ? "Raise to" : "Bet";
  const go = button("", () => act("b" + bet), "main", "R"); B = { g, go, verb };
  const opts = g.street === 0 && opp === bb ? [["2.5×", 2.5 * bb], ["3×", 3 * bb], ["4×", 4 * bb]].filter(([, v]) => v >= g.min) : [["⅓ pot", size(1 / 3)], ["⅔ pot", size(2 / 3)], ["Pot", size(1)], ["1½ pot", size(1.5)]];
  const list = [...new Map(opts.filter(([, v]) => v < g.max).map((o) => [o[1], o])).values(), ["All in", g.max]];
  $("#presets").innerHTML = ""; for (const [t, v] of list) { const b = document.createElement("button"); b.textContent = t; b.dataset.v = v; b.onclick = () => set(v); $("#presets").append(b); }
  $("#raise").hidden = false; set(list[Math.min(1, list.length - 1)][1]);
}
// the slider is logarithmic: small bets need finer control than huge ones
const toS = (v) => { const { min, max } = B.g; return max > min ? Math.log(v / min) / Math.log(max / min) : 1; }, fromS = (x) => { const { min, max } = B.g; const v = min * (max / min) ** x; return x >= .995 ? max : Math.max(min, Math.round(v / (v < 2000 ? 10 : 50)) * (v < 2000 ? 10 : 50)); };
function set(v) {
  if (!B) return; bet = Math.max(B.g.min, Math.min(B.g.max, v)); const a = $("#amt"); a.min = 0; a.max = 1; a.step = .002; a.value = toS(bet); a.style.setProperty("--p", toS(bet) * 100 + "%"); a.setAttribute("aria-valuetext", num(bet));
  B.go.innerHTML = (bet === B.g.max ? `All in ${num(bet)}` : `${B.verb} ${num(bet)}`) + "<kbd>R</kbd>"; document.querySelectorAll("#presets button").forEach((b) => b.classList.toggle("on", +b.dataset.v === bet));
}
$("#amt").oninput = (e) => set(fromS(+e.target.value)); const nudge = (d) => B && set(Math.round((bet + d * Math.max(B.g.sb, B.g.total * .1)) / 10) * 10); $("#less").onclick = () => nudge(-1); $("#more").onclick = () => nudge(1);
addEventListener("keydown", (e) => { if (document.querySelector("dialog[open]") || e.metaKey || e.ctrlKey || busy || !snap) return; const k = e.key.toLowerCase(), g = snap && !snap.over && parse(snap.action);
  if (g && k === "f" && g.toCall > 0) act("f"); else if (g && (k === "c" || k === "k")) act(g.toCall > 0 ? "c" : "k"); else if (g && k === "r" && B) act("b" + bet); else if (g && (k === "arrowup" || k === "arrowdown")) { e.preventDefault(); nudge(k === "arrowup" ? 1 : -1); } else if (snap?.over && $("#acts .main kbd") && (k === " " || k === "enter") && e.target.tagName !== "BUTTON") { e.preventDefault(); hand(); } });

/* ---- dialogs ---- */
function choose() {
  want = players;
  $("#dismiss-pick").hidden = !who;
  list();
  if (!$("#pick").open) $("#pick").showModal();
  $("#pick").scrollTop = 0;
}
function list() {
  const count = $("#count");
  count.querySelectorAll("label").forEach((e) => e.remove());
  for (let k = 2; k <= 6; k++) {
    const label = document.createElement("label");
    label.innerHTML = `<input type="radio" name="count" value="${k}" ${k === want ? "checked" : ""}><span>${k}</span>`;
    label.firstChild.onchange = () => {
      want = k;
      list();
      count.querySelector(":checked").focus();
    };
    count.append(label);
  }
  const up = $("#rise");
  up.checked = store.get("rise", true);
  up.onchange = () => {
    store.set("rise", up.checked);
    if (game?.chips && game.chips[0] && game.winner() < 0) { game.rising = up.checked; keep(); score(); }
  };
  const fresh = $("#fresh");
  fresh.checked = store.get("fresh", false);
  fresh.parentElement.hidden = want > 2;
  fresh.onchange = () => { store.set("fresh", fresh.checked); list(); };
  const auto = $("#auto"); auto.checked = store.get("auto", true); auto.onchange = () => store.set("auto", auto.checked);
  $("#list").replaceChildren();
  for (const p of PLAYERS) {
    if (want > p.max) continue;
    const saved = store.get(slot(p, want), null);
    const whole = p.max > 2 || !freshHands(p); // chips carry over between hands
    const row = document.createElement("div");
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.player = p.id;
    const badge = p.max === 2 ? "<small>Heads-up</small>" : "";
    b.innerHTML = `<svg class="suit ${p.suit}" viewBox="0 0 32 32" aria-hidden="true"><path d="${SUIT[p.suit]}"/></svg>
      <b>${p.name}${badge}</b><span>${whole ? p.text : p.freshText}</span>
      <svg class="arrow" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 10h14m-6-6 6 6-6 6"/></svg>`;
    let state;
    if (saved) {
      state = p.max > 2 || saved.version === "game" ? `Resume hand ${saved.hands + 1} · ${num(saved.chips[0])} chips` : "Resume hand";
    } else if (whole) {
      const w = store.get("wins." + p.id, null);
      if (w?.n) state = `${w.w} of ${w.n} game${w.n > 1 ? "s" : ""} won`;
    } else {
      const r = totalScore(p);
      if (r?.n) state = `Your score · ${r.w > 0 ? "+" : ""}${num(r.w)} chips in ${r.n} hand${r.n > 1 ? "s" : ""}`;
    }
    if (state) {
      const em = document.createElement("em");
      em.textContent = state;
      b.append(em);
    }
    b.onclick = () => { $("#pick").close(); sit(p, false, want); };
    row.append(b);
    if (saved) {
      const fresh = document.createElement("button");
      fresh.type = "button";
      fresh.className = "fresh";
      fresh.textContent = "Start over";
      fresh.onclick = () => {
        if (confirm(whole ? "Discard your saved game and start over?" : "Discard your saved hand and start over?")) {
          $("#pick").close();
          sit(p, true, want);
        }
      };
      row.append(fresh);
    }
    $("#list").append(row);
  }
}
async function sit(p, fresh = false, count = players, dealer) {
  const my = ++round;
  const url = new URL(location.href);
  // Keep old model links working, and preserve the table size on reload.
  for (const key of ["model", "bot", "mode", "players"]) url.searchParams.delete(key);
  if (p.mode) url.searchParams.set("mode", p.mode);
  if (count > 2) url.searchParams.set("players", count);
  if (url.href !== location.href) history.replaceState(history.state, "", url);
  busy = true;
  who = p;
  isFresh = freshHands(p);
  players = want = count;
  snap = null;
  $("#table").classList.remove("won");
  activeSlot = slot();
  if (fresh) {
    store.set(activeSlot, null);
    activeSlot = ownSlot(p, players);
  }
  const saved = store.get(activeSlot, null);
  const carried = saved?.version === "riverrat" && !freshHands(p);
  if (carried) { store.set(activeSlot, null); activeSlot = ownSlot(p, players); store.set(activeSlot, saved); }
  $("#btn").classList.remove("on");
  seats();
  controls(null);
  $("#board").innerHTML = $("#pot").innerHTML = "";
  game = p.make(players, saved, freshHands(p));
  const kept = `book.${p.id}.${isFresh ? "fresh" : "full"}`;
  if (fresh || (!saved && !isFresh && dealer == null)) books[kept] = [];
  page = null; book = books[kept] ??= store.get(kept, []); mark(); if (p.id === "riverrat") catchUp();
  if (!saved && dealer != null) (game.table ?? game).dealer = dealer;
  if (game.chips && (!saved || carried)) game.rising = store.get("rise", true);
  standings();
  score();
  turn(players === 2 ? spots[1] : null, true);
  msg(saved ? "Resuming your game…" : p.mode ? "Shuffling…" : "Loading RiverRat…");
  try {
    await game.load?.((x) => {
      if (my === round) msg(`Loading ${p.name} · ${Math.round(x * 100)}%`);
    });
    if (my === round) {
      busy = false;
      hand();
    }
  } catch (e) {
    if (my === round) busy = false;
    fail(e, my, true);
  }
}
$("#pick").addEventListener("close", () => { if (who?.max === 2 && freshHands(who) !== isFresh) sit(who); }); // the option counts even when you just close the menu
$("#who").onclick = choose; $("#snd").onclick = () => { sound = !sound; store.set("sound", sound); snd(); click(); };
const snd = () => { $("#snd").title = sound ? "Sound is on" : "Sound is off"; $("#snd").setAttribute("aria-pressed", sound); }; snd();
const query = new URLSearchParams(location.search);
const legacy = query.get("model") || query.get("bot");
const requested = PLAYERS.find(p => p.id === legacy || p.mode === query.get("mode")) ?? PLAYERS[0];
const count = Number(query.get("players"));
sit(requested, false, Number.isInteger(count) && count >= 2 && count <= requested.max ? count : 2);
// Grid, safe-area and header changes can settle after a viewport resize.
new ResizeObserver(layout).observe($("#table"));
document.fonts.ready.then(layout);

// Keep both the seat selection and the current hand intact while reading.
const guide = $("#guide");
function openGuide() {
  if (!guide.open) guide.showModal();
  guide.scrollTop = 0;
}
for (const button of document.querySelectorAll(".guide-open")) button.onclick = openGuide;
function linkedGuide() {
  if (location.hash === "#how-it-works") openGuide();
}
guide.addEventListener("close", () => {
  if (location.hash === "#how-it-works") history.replaceState(history.state, "", location.pathname + location.search);
});
addEventListener("hashchange", linkedGuide);
linkedGuide();
function explainCall() {
  const wager = Number($("#example-bet :checked").value);
  const pot = 1000, risk = wager, reward = pot + wager;
  const percent = 100 * risk / (risk + reward);
  const frequency = { 500: "one in four bets is a bluff", 1000: "one in three bets is a bluff", 2000: "two in five bets are bluffs" };
  $("#rate").textContent = Number(percent.toFixed(1)) + "%";
  $("#price .meter i").style.width = percent + "%";
  $("#call-price").textContent = `You risk ${num(risk)} to win ${num(reward)}. Calling breaks even if ${frequency[wager]}.`;
}
$("#example-bet").onchange = explainCall;
explainCall();
