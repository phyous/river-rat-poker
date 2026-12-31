// The round analysis: draws one finished round and its lessons. The words come from coach.js, the numbers from the engine.
import { R } from "./rules.js";
import { about, habit } from "./coach.js?v=play-5";

const $ = (s) => document.querySelector(s), num = (n) => Math.round(n).toLocaleString("en-US"), pct = (x) => Math.round(x * 100) + "%";
const PIP = { c: "♣", d: "♦", h: "♥", s: "♠" }, SUIT = { c: "clubs", d: "diamonds", h: "hearts", s: "spades" };
const ICON = {
  yes: '<svg class="ic yes" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9"/><path d="m6 10.300 2.700 2.700L14 7.500"/></svg>',
  no: '<svg class="ic no" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9"/><path d="m7 7 6 6m0-6-6 6"/></svg>',
  odd: '<svg class="ic odd" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="9"/><path d="M6.500 10h7"/></svg>',
  wait: '<svg class="ic wait" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8"/></svg>',
  to: '<svg class="to" viewBox="0 0 24 20" aria-hidden="true"><path d="M2 10h19m-6-6 6 6-6 6"/></svg>'
};
const mini = (c, dim) => `<span class="mini ${c ? c[1] : "gap"}${dim ? " dim" : ""}"${c ? ` role="img" aria-label="${c[0] === "T" ? 10 : c[0]} of ${SUIT[c[1]]}"` : ' aria-hidden="true"'}>${c ? `${c[0] === "T" ? 10 : c[0]}<i>${PIP[c[1]]}</i>` : ""}</span>`;
export const mistakes = (r) => r.lessons.filter((l) => l?.wrong);

/** Two chances side by side: what you had, and the line it had to clear. */
function meter({ have, need, haveText, needText }) {
  const ok = have >= need;
  return `<figure class="gauge ${ok ? "enough" : "short"}"><figcaption><span><b>${pct(have)}</b> ${haveText}</span><span class="need"><b>${pct(need)}</b> ${needText}</span></figcaption>
    <div class="bar" aria-hidden="true"><i style="width:${Math.max(1, have * 100)}%"></i><s style="left:${Math.min(99, need * 100)}%"></s></div></figure>`;
}
/** Every starting hand at this point, with yours marked. */
function chart({ chart, facing, hole }) {
  const rs = [...R].reverse(), at = (c) => rs.indexOf(c[0]), [a, b] = [...hole].sort((x, y) => at(x) - at(y)), suited = a[1] === b[1];
  const mine = suited || a[0] === b[0] ? at(a) * 13 + at(b) : at(b) * 13 + at(a), word = { r: "raise", c: facing ? "call" : "check", f: "fold" };
  const cells = [...chart].map((m, i) => { const x = Math.floor(i / 13), y = i % 13, n = x === y ? rs[x] + rs[x] : x < y ? rs[x] + rs[y] + "s" : rs[y] + rs[x] + "o"; return `<span class="${m}${i === mine ? " me" : ""}" title="${n}: ${word[m]}">${n}</span>`; }).join("");
  const used = "rcf".split("").filter((m) => chart.includes(m));
  return `<figure class="chart"><div class="grid" role="img" aria-label="Your hand is marked. The usual play with it is to ${word[chart[mine]]}.">${cells}</div>
    <figcaption>${used.map((m) => `<span><i class="${m}"></i>${word[m][0].toUpperCase() + word[m].slice(1)}</span>`).join("")}<span class="note">s = same suit, o = different suits</span></figcaption></figure>`;
}

let book = [], at = 0, pick = 0, chosen = false;
/** Which decision to open on: the costliest mistake, or else the last one. */
const main = (r) => { let k = Math.max(0, r.lessons.length - 1), c = 0; r.lessons.forEach((l, i) => { if (l?.wrong && l.cost > c) { c = l.cost; k = i; } }); return k; };

/** Decisions the engine could not judge. */
const gaps = (r) => !r.short && !r.pending && r.moves.some((_, i) => !r.lessons[i]);
const icon = (r, x) => (x ? (x.wrong ? ICON.no : x.rare ? ICON.odd : ICON.yes) : r.pending ? ICON.wait : ""), told = (r, x) => (x ? (x.wrong ? "mistake" : x.rare ? "not the usual play" : "fine") : r.pending ? "not ready" : "not judged");
function result(r, l) {
  const won = r.net > 0 ? `You won ${num(r.net)}` : r.net < 0 ? `You lost ${num(-r.net)}` : "You split the pot";
  if (l?.wrong) return `${won}${r.net > 0 ? ", but the" : ". The"} better play was worth about ${about(l.cost)} more.`;
  if (r.short || r.pending || gaps(r) || mistakes(r).length) return `${won}.`;
  const clean = r.lessons.every((x) => !x.rare && x.title !== "Close decision"), folded = r.lessons.at(-1)?.kind === "fold";
  return !clean ? `${won}. No big mistakes.` : folded ? `${won}.` : r.net < 0 ? `${won}, but you played it well.` : `${won}. Well played.`;
}
function draw() {
  const r = book[at], box = $("#lesson-body"); if (!r) return;
  const l = r.lessons[pick], seen = l ? { "Before the flop": 0, Flop: 3, Turn: 4, River: 5 }[l.street] : r.board.length;
  $("#round-no").textContent = `Round ${r.no}`; $("#round-prev").disabled = at === 0; $("#round-next").disabled = at === book.length - 1;
  const title = l ? l.title : r.short ? "Too few chips for a lesson" : r.pending ? "Working it out…" : "No lesson here";
  const text = l ? "" : r.short ? "With two big blinds or less in play, go all in with nearly every hand." : r.pending ? "" : "The engine couldn’t judge this decision.";
  box.innerHTML = `<h2 id="lesson-title" tabindex="-1">${title}</h2><p class="net">${result(r, l)}</p>
  <div class="cols"><div class="side">
    <div class="duel"><div><small>You</small><p>${r.hole.map((c) => mini(c)).join("")}</p></div><div class="mid"><small>Board</small><p>${[0, 1, 2, 3, 4].map((i) => mini(r.board[i], i >= seen)).join("")}</p></div><div><small>RiverRat</small><p>${r.opp.map((c) => mini(c)).join("")}</p></div></div>
    ${r.moves.length ? `<div class="path" role="group" aria-label="Your decisions">${r.moves.map((m, i) => { const x = r.lessons[i]; return `<button type="button" data-i="${i}" aria-pressed="${i === pick}">${icon(r, x)}<span><small>${m.street}</small>${m.did}</span><em class="sr">${told(r, x)}</em></button>`; }).join("")}</div>` : ""}
  </div>
  <section class="point" aria-live="polite">${l ? `<p class="swap"><span class="was">${icon(r, l)}${l.did}</span>${l.wrong ? `${ICON.to}<span class="now">${ICON.yes}${l.better}</span>` : ""}</p>
    <p class="why">${l.why}</p>${!l.picture ? "" : l.picture.chart ? chart(l.picture) : meter(l.picture)}` : `<p class="why">${text}</p>`}</section></div>`;
  const h = habit(book.slice(0, at + 1)); if (h) box.insertAdjacentHTML("beforeend", `<aside class="habit"><b>${h.title}.</b> ${h.n} times this game, for about ${about(h.cost)} chips. ${h.tip}</aside>`);
  box.querySelectorAll(".path button").forEach((b) => (b.onclick = () => { chosen = true; pick = +b.dataset.i; draw(); box.querySelector(`[data-i="${pick}"]`).focus({ preventScroll: true }); $("#lesson").scrollTop = 0; }));
}
function turn(i) { at = Math.max(0, Math.min(book.length - 1, i)); pick = main(book[at]); chosen = false; draw(); $("#lesson").scrollTop = 0; }
$("#round-prev").onclick = () => turn(at - 1);
$("#round-next").onclick = () => turn(at + 1);
addEventListener("keydown", (e) => { if (!$("#lesson").open) return; if (e.key === "ArrowLeft") turn(at - 1); else if (e.key === "ArrowRight") turn(at + 1); });

/** Open the analysis on the latest round. */
export function openAnalysis(rounds) { book = rounds; turn(book.length - 1); if (!$("#lesson").open) $("#lesson").showModal(); $("#lesson").scrollTop = 0; }
/** A lesson arrived: show it if its round is on screen. */
export function refresh(r) { if ($("#lesson").open && book[at] === r) {
  const had = document.activeElement?.closest?.(".path button"); if (!r.pending && !chosen) pick = main(r); draw();
  if (had) $(`#lesson [data-i="${had.dataset.i}"]`)?.focus({ preventScroll: true });
} }
