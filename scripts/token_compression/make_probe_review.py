"""Build a standalone HTML review tool for the case-marking probe items.

Reads results/token_compression/pilot/probe_items_draft.csv and writes
probe_review.html next to it. Open the HTML in any browser: mark each item
as OK / needs fixing (with a comment), progress is kept in localStorage,
and the finished review exports to probe_review_marks.csv.

The review UI is intentionally in Lithuanian: the probe targets Lithuanian
case morphology and the reviewer must be a native speaker.
"""

import json

import pandas as pd

from config import RESULTS_DIR

CSV = RESULTS_DIR / "probe_items_draft.csv"
OUT = RESULTS_DIR / "probe_review.html"

TEMPLATE = """<!DOCTYPE html>
<html lang="lt">
<head>
<meta charset="utf-8">
<title>Case-marking probe peržiūra</title>
<style>
  :root {
    --ok: #1a7f4e; --fix: #b3382c; --bg: #f5f4f0; --card: #ffffff;
    --ink: #1e1e1e; --muted: #7a776f; --accent: #2c5f8a;
  }
  * { box-sizing: border-box; }
  body { font-family: "Georgia", "Times New Roman", serif; background: var(--bg);
         color: var(--ink); margin: 0; padding: 0 0 80px; }
  header { position: sticky; top: 0; z-index: 5; background: var(--card);
           border-bottom: 2px solid #ddd8cf; padding: 14px 24px;
           display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }
  header h1 { font-size: 17px; margin: 0; font-weight: 600; }
  .progress { flex: 1; min-width: 200px; height: 10px; background: #e8e5de;
              border-radius: 5px; overflow: hidden; }
  .progress div { height: 100%; background: var(--ok); width: 0; transition: width .2s; }
  .counts { font-size: 13px; color: var(--muted); white-space: nowrap; }
  .counts b.ok { color: var(--ok); } .counts b.fix { color: var(--fix); }
  button { font: inherit; cursor: pointer; border-radius: 6px; border: 1px solid #ccc;
           padding: 6px 14px; background: #fff; }
  button:hover { border-color: #999; }
  .btn-export { background: var(--accent); color: #fff; border-color: var(--accent); }
  .filters { padding: 10px 24px; display: flex; gap: 8px; font-size: 13px; }
  .filters button.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  main { max-width: 900px; margin: 0 auto; padding: 8px 16px; }
  .card { background: var(--card); border: 1px solid #e2ded5; border-radius: 10px;
          padding: 18px 22px; margin: 14px 0; }
  .card.ok { border-left: 5px solid var(--ok); }
  .card.fix { border-left: 5px solid var(--fix); }
  .card.current { outline: 2px solid var(--accent); }
  .id { font-size: 12px; color: var(--muted); letter-spacing: .5px; }
  .passage { font-size: 16px; line-height: 1.55; margin: 8px 0; }
  .passage mark { background: #fdeeb3; padding: 1px 3px; border-radius: 3px; }
  .qa { margin: 6px 0 10px; font-size: 15px; }
  .qa .q { font-weight: 600; }
  .opts span { display: inline-block; background: #f0ede6; border-radius: 5px;
               padding: 2px 10px; margin: 2px 6px 2px 0; font-size: 14px; }
  .opts span.correct { background: #d9efe3; border: 1px solid var(--ok); }
  .en { font-size: 13px; color: var(--muted); font-style: italic; margin-top: 6px; }
  .actions { display: flex; gap: 8px; margin-top: 10px; align-items: center; flex-wrap: wrap; }
  .actions .ok-btn.sel { background: var(--ok); color: #fff; border-color: var(--ok); }
  .actions .fix-btn.sel { background: var(--fix); color: #fff; border-color: var(--fix); }
  .comment { flex: 1; min-width: 220px; padding: 6px 10px; border: 1px solid #ccc;
             border-radius: 6px; font: inherit; font-size: 14px; display: none; }
  .comment.show { display: block; }
  .hint { text-align: center; color: var(--muted); font-size: 13px; padding: 10px; }
  footer { position: fixed; bottom: 0; left: 0; right: 0; background: var(--card);
           border-top: 2px solid #ddd8cf; padding: 10px 24px; display: flex;
           gap: 10px; justify-content: center; }
</style>
</head>
<body>
<header>
  <h1>Case-marking probe &mdash; 75 itemai</h1>
  <div class="progress"><div id="bar"></div></div>
  <span class="counts" id="counts"></span>
</header>
<div class="filters">
  <button data-f="all" class="active">Visi</button>
  <button data-f="todo">Nepažymėti</button>
  <button data-f="ok">Gerai</button>
  <button data-f="fix">Taisytini</button>
</div>
<p class="hint">Klavišai: <b>G</b> &mdash; gerai, <b>T</b> &mdash; taisyti,
<b>&darr;/&uarr;</b> &mdash; kitas/ankstesnis itemas. Žymos saugomos naršyklėje.</p>
<main id="list"></main>
<footer>
  <button id="approveRest">Pažymėti likusius kaip gerus</button>
  <button id="reset">Išvalyti žymas</button>
  <button class="btn-export" id="export">Eksportuoti CSV</button>
</footer>
<script>
const ITEMS = __DATA__;
const KEY = "probe_review_v1";
let marks = JSON.parse(localStorage.getItem(KEY) || "{}");
let filter = "all", cursor = 0;

function save() { localStorage.setItem(KEY, JSON.stringify(marks)); }

function highlight(passage, critical) {
  return passage.replace(critical, "<mark>" + critical + "</mark>");
}

function render() {
  const list = document.getElementById("list");
  list.innerHTML = "";
  const visible = ITEMS.filter(it => {
    const m = marks[it.probe_id];
    if (filter === "todo") return !m;
    if (filter === "ok") return m && m.status === "ok";
    if (filter === "fix") return m && m.status === "fix";
    return true;
  });
  visible.forEach((it, i) => {
    const m = marks[it.probe_id] || {};
    const card = document.createElement("div");
    card.className = "card " + (m.status || "") + (i === cursor ? " current" : "");
    card.dataset.id = it.probe_id;
    const opts = it.options_lt.split(" | ").map((o, k) =>
      `<span class="${k === it.correct_option ? "correct" : ""}">${o}</span>`).join("");
    card.innerHTML = `
      <div class="id">${it.probe_id}</div>
      <div class="passage">${highlight(it.passage_lt, it.critical_lt)}</div>
      <div class="qa"><span class="q">${it.question_lt}</span></div>
      <div class="opts">${opts}</div>
      <div class="en">${it.critical_en} &mdash; ${it.question_en}</div>
      <div class="actions">
        <button class="ok-btn ${m.status === "ok" ? "sel" : ""}">Gerai</button>
        <button class="fix-btn ${m.status === "fix" ? "sel" : ""}">Taisyti</button>
        <input class="comment ${m.status === "fix" ? "show" : ""}"
               placeholder="Kas negerai?" value="${m.comment || ""}">
      </div>`;
    card.querySelector(".ok-btn").onclick = () => mark(it.probe_id, "ok");
    card.querySelector(".fix-btn").onclick = () => mark(it.probe_id, "fix");
    card.querySelector(".comment").oninput = e => {
      marks[it.probe_id] = marks[it.probe_id] || { status: "fix" };
      marks[it.probe_id].comment = e.target.value; save(); update();
    };
    card.onclick = () => { cursor = i; refreshCurrent(); };
    list.appendChild(card);
  });
  update();
}

function refreshCurrent() {
  document.querySelectorAll(".card").forEach((c, i) =>
    c.classList.toggle("current", i === cursor));
}

function mark(id, status) {
  const prev = marks[id];
  marks[id] = { status, comment: (prev && prev.comment) || "" };
  save();
  const wasCursor = cursor;
  render();
  cursor = Math.min(wasCursor + (filter === "all" ? 1 : 0),
                    document.querySelectorAll(".card").length - 1);
  refreshCurrent();
  const cur = document.querySelectorAll(".card")[cursor];
  if (cur) cur.scrollIntoView({ block: "center", behavior: "smooth" });
}

function update() {
  const vals = Object.values(marks);
  const ok = vals.filter(m => m.status === "ok").length;
  const fix = vals.filter(m => m.status === "fix").length;
  document.getElementById("bar").style.width = (100 * (ok + fix) / ITEMS.length) + "%";
  document.getElementById("counts").innerHTML =
    `<b class="ok">${ok} gerai</b> &middot; <b class="fix">${fix} taisytini</b> &middot; ` +
    `${ITEMS.length - ok - fix} liko`;
}

document.querySelectorAll(".filters button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".filters button").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); filter = b.dataset.f; cursor = 0; render();
});

document.getElementById("approveRest").onclick = () => {
  ITEMS.forEach(it => { if (!marks[it.probe_id]) marks[it.probe_id] = { status: "ok", comment: "" }; });
  save(); render();
};
document.getElementById("reset").onclick = () => {
  if (confirm("Išvalyti visas žymas?")) { marks = {}; save(); render(); }
};
document.getElementById("export").onclick = () => {
  const rows = [["probe_id", "status", "comment"]];
  ITEMS.forEach(it => {
    const m = marks[it.probe_id] || {};
    rows.push([it.probe_id, m.status || "", (m.comment || "").replace(/"/g, "'")]);
  });
  const csv = rows.map(r => r.map(v => `"${v}"`).join(",")).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "probe_review_marks.csv";
  a.click();
};

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const cards = document.querySelectorAll(".card");
  if (!cards.length) return;
  if (e.key === "ArrowDown") { cursor = Math.min(cursor + 1, cards.length - 1); }
  else if (e.key === "ArrowUp") { cursor = Math.max(cursor - 1, 0); }
  else if (e.key.toLowerCase() === "g") { mark(cards[cursor].dataset.id, "ok"); return; }
  else if (e.key.toLowerCase() === "t") { mark(cards[cursor].dataset.id, "fix"); return; }
  else return;
  e.preventDefault();
  refreshCurrent();
  cards[cursor].scrollIntoView({ block: "center", behavior: "smooth" });
});

render();
</script>
</body>
</html>
"""


def main() -> None:
    df = pd.read_csv(CSV)
    cols = ["probe_id", "passage_lt", "critical_lt", "critical_en",
            "question_lt", "question_en", "options_lt", "correct_option"]
    data = df[cols].to_dict(orient="records")
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print(f"-> {OUT} ({len(data)} itemu)")


if __name__ == "__main__":
    main()
