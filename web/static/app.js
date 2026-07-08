"use strict";

const SUIT = { c: "♣", d: "♦", h: "♥", s: "♠" };
const RED = new Set(["d", "h"]);
let state = null;
let pickSel = [];

// ------------------------------------------------------------------ API
async function api(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}
async function apiGet(path) { return (await fetch(path)).json(); }

function apply(newState) { state = newState; render(); }

// ------------------------------------------------------------------ helpers
function cardEl(code, opts = {}) {
  const d = document.createElement("div");
  d.className = "card" + (opts.small ? " small" : "");
  if (opts.back) { d.classList.add("back"); return d; }
  if (opts.placeholder) { d.classList.add("placeholder"); return d; }
  const rank = code[0], suit = code[1];
  if (RED.has(suit)) d.classList.add("red");
  const r = document.createElement("span"); r.className = "r"; r.textContent = rank;
  const s = document.createElement("span"); s.className = "s"; s.textContent = SUIT[suit];
  d.appendChild(r); d.appendChild(s);
  return d;
}

function el(id) { return document.getElementById(id); }

// ------------------------------------------------------------------ render
function render() {
  if (!state) return;
  renderBoard();
  renderSeats();
  renderHole();
  renderSuspicion();
  renderControls();
  renderTazza();
  renderLog();
  renderResult();
}

function renderBoard() {
  el("pot").textContent = "POT " + state.pot;
  el("street").textContent = state.hand_no ? state.street.toUpperCase() : "";
  const b = el("board"); b.innerHTML = "";
  for (let i = 0; i < 5; i++) {
    b.appendChild(i < state.board.length
      ? cardEl(state.board[i])
      : cardEl(null, { placeholder: true }));
  }
}

function renderSeats() {
  const wrap = el("seats"); wrap.innerHTML = "";
  for (const s of state.seats) {
    const seat = document.createElement("div");
    seat.className = `seat pos-${s.seat}` + (s.is_turn ? " turn" : "") +
      (s.folded ? " folded" : "") + (s.is_human ? " human" : "");
    const plate = document.createElement("div"); plate.className = "plate";

    const name = document.createElement("div"); name.className = "name"; name.textContent = s.name;
    plate.appendChild(name);
    if (s.style) { const st = document.createElement("div"); st.className = "style"; st.textContent = s.style; plate.appendChild(st); }
    const stack = document.createElement("div"); stack.className = "stack"; stack.textContent = "💰 " + s.stack;
    plate.appendChild(stack);

    const cards = document.createElement("div"); cards.className = "cards";
    if (s.cards && s.cards.length) {
      s.cards.forEach(c => cards.appendChild(cardEl(c, { small: true })));
    } else if (s.card_count && !s.folded) {
      for (let i = 0; i < s.card_count; i++) cards.appendChild(cardEl(null, { small: true, back: true }));
    }
    plate.appendChild(cards);

    if (s.is_button) { const t = document.createElement("div"); t.className = "tag"; t.textContent = "D"; plate.appendChild(t); }
    if (s.allin) { const a = document.createElement("div"); a.className = "allin-badge"; a.textContent = "ALL-IN"; plate.appendChild(a); }
    if (s.bet > 0) { const bet = document.createElement("div"); bet.className = "bet"; bet.textContent = "🔵 " + s.bet; plate.appendChild(bet); }

    seat.appendChild(plate);
    wrap.appendChild(seat);
  }
}

function renderHole() {
  const h = el("hole"); h.innerHTML = "";
  const me = state.seats.find(s => s.is_human);
  if (me && me.cards) me.cards.forEach(c => h.appendChild(cardEl(c)));
}

function renderSuspicion() {
  const lvl = state.human_suspicion || 0;
  el("susp-val").textContent = lvl;
  el("susp-fill").style.width = Math.min(100, lvl) + "%";
  el("susp-threshold").style.left = (state.suspicion_threshold || 72) + "%";
}

function renderControls() {
  const actionPanel = el("action-panel");
  const dealPanel = el("deal-panel");
  const showDeal = state.state === "idle";
  dealPanel.classList.toggle("hidden", !showDeal);

  if (!state.human_turn) { actionPanel.classList.add("hidden"); return; }
  actionPanel.classList.remove("hidden");
  const a = state.action;

  el("btn-fold").disabled = !a.can_fold;
  const call = el("btn-call");
  call.textContent = a.to_call === 0 ? "체크" : ("콜 " + a.call_cost);

  const slider = el("raise-slider"), input = el("raise-input"), raiseBtn = el("btn-raise");
  if (a.can_raise) {
    slider.min = a.min_raise_to; slider.max = a.max_raise_to; slider.value = a.min_raise_to;
    input.min = a.min_raise_to; input.max = a.max_raise_to; input.value = a.min_raise_to;
    slider.disabled = input.disabled = raiseBtn.disabled = false;
    raiseBtn.textContent = "레이즈";
  } else {
    slider.disabled = input.disabled = raiseBtn.disabled = true;
  }
  const allin = el("btn-allin");
  allin.disabled = !a.can_allin;
  allin.textContent = "올인 " + a.max_raise_to;
}

function renderTazza() {
  const stashBtn = el("btn-stash");
  stashBtn.disabled = !state.can_stash;
  el("btn-swap0").disabled = !state.can_swap;
  el("btn-swap1").disabled = !state.can_swap;
  el("stashed").textContent = state.stashed ? ("손에 숨긴 카드: " + fmtCode(state.stashed)) : "";
  el("tazza-mid").classList.toggle("hidden", !state.human_turn);
}

function fmtCode(code) { return code[0] + SUIT[code[1]]; }

function renderLog() {
  const log = el("log"); log.innerHTML = "";
  for (const line of state.log) {
    const d = document.createElement("div");
    d.className = "line" + classifyLog(line);
    d.textContent = line;
    log.appendChild(d);
  }
  log.scrollTop = log.scrollHeight;
}
function classifyLog(line) {
  if (line.includes("걸렸")) return " caught";
  if (line.startsWith("[당신]")) return " me";
  if (line.includes("획득")) return " win";
  if (line.startsWith("──")) return " hand";
  return "";
}

function renderResult() {
  const modal = el("result-modal");
  if (!state.hand_over || !state.results) { modal.classList.add("hidden"); return; }
  const r = state.results;
  const body = el("result-body"); body.innerHTML = "";
  const meDelta = r.deltas[0];
  el("result-title").textContent = meDelta > 0 ? "🎉 이번 판 승리!"
    : (meDelta < 0 ? "이번 판은 졌습니다" : "무승부");

  if (r.showdown && r.showdown.length) {
    const sd = document.createElement("div"); sd.className = "sd";
    sd.innerHTML = "<b>쇼다운</b>: " + r.showdown.map(x =>
      `${x.name} [${x.cards.map(fmtCode).join(" ")}] ${x.hand}`).join(" · ");
    body.appendChild(sd);
  }
  for (const w of r.winners) {
    const d = document.createElement("div"); d.className = "win";
    d.textContent = `승자: ${w.name} (+${w.amount})`;
    body.appendChild(d);
  }
  for (const c of r.caught) {
    const d = document.createElement("div"); d.className = "caught";
    d.textContent = `⚠ ${c.name} 걸렸다! 벌금 ${c.fine}`;
    body.appendChild(d);
  }
  modal.classList.remove("hidden");
}

// ------------------------------------------------------------------ actions
async function doAction(kind, amount) { apply(await api("/api/action", { kind, amount })); }

function bindEvents() {
  el("btn-new").onclick = async () => apply(await api("/api/new"));
  el("btn-deal").onclick = async () => apply(await api("/api/start_hand", {}));
  el("btn-next").onclick = async () => apply(await api("/api/start_hand", {}));

  el("btn-fold").onclick = () => doAction("fold");
  el("btn-call").onclick = () => doAction(state.action.to_call === 0 ? "check" : "call");
  el("btn-raise").onclick = () => doAction("raise", parseInt(el("raise-input").value, 10));
  el("btn-allin").onclick = () => doAction("allin");

  el("btn-stash").onclick = async () => apply(await api("/api/stash"));
  el("btn-swap0").onclick = async () => apply(await api("/api/swap", { hole_index: 0 }));
  el("btn-swap1").onclick = async () => apply(await api("/api/swap", { hole_index: 1 }));

  const slider = el("raise-slider"), input = el("raise-input");
  slider.oninput = () => { input.value = slider.value; };
  input.oninput = () => { slider.value = input.value; };

  // Stacking picker
  el("btn-stack-toggle").onclick = openPicker;
  el("btn-stack-cancel").onclick = () => el("stack-modal").classList.add("hidden");
  el("btn-stack-go").onclick = confirmStack;
  // A second "밑장 설계" entry point from the result modal.
  const stackFromResult = document.createElement("button");
  stackFromResult.className = "btn tazza"; stackFromResult.textContent = "🎴 밑장 설계 후 딜";
  stackFromResult.onclick = () => { el("result-modal").classList.add("hidden"); openPicker(); };
  el("btn-next").after(stackFromResult);
}

function openPicker() {
  el("result-modal").classList.add("hidden");
  pickSel = [];
  const picker = el("picker"); picker.innerHTML = "";
  const ranks = "23456789TJQKA".split(""), suits = "cdhs".split("");
  for (const s of suits) for (const r of ranks) {
    const code = r + s;
    const b = document.createElement("div");
    b.className = "pick" + (RED.has(s) ? " red" : "");
    b.textContent = r + SUIT[s];
    b.onclick = () => togglePick(code, b);
    picker.appendChild(b);
  }
  el("btn-stack-go").disabled = true;
  el("stack-modal").classList.remove("hidden");
}

function togglePick(code, node) {
  const i = pickSel.indexOf(code);
  if (i >= 0) { pickSel.splice(i, 1); node.classList.remove("sel"); }
  else if (pickSel.length < 2) { pickSel.push(code); node.classList.add("sel"); }
  el("btn-stack-go").disabled = pickSel.length !== 2;
}

async function confirmStack() {
  const rig = {
    cards: pickSel,
    false_shuffle: el("opt-shuffle").checked,
    false_cut: el("opt-cut").checked,
  };
  el("stack-modal").classList.add("hidden");
  apply(await api("/api/start_hand", { rig }));
}

// ------------------------------------------------------------------ boot
window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  apply(await apiGet("/api/state"));
});
