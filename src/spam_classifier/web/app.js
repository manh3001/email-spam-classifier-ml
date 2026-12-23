const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function showBanner(msg) {
  const b = $("status-banner");
  b.textContent = msg;
  b.classList.remove("hidden");
}
function clearBanner() { $("status-banner").classList.add("hidden"); }

// Green (low spam prob) -> red (high). prob in [0,1].
function barColor(prob) {
  const hue = Math.round((1 - prob) * 120); // 120=green, 0=red
  return `hsl(${hue}, 70%, 45%)`;
}
function barHTML(prob) {
  const p = Math.min(1, Math.max(0, Number.isFinite(prob) ? prob : 0));
  const pct = Math.round(p * 100);
  return `<div class="bar"><span style="width:${pct}%;background:${barColor(p)}"></span></div>
          <small>${pct}% spam</small>`;
}
function labelTag(label) {
  const cls = label === "SPAM" ? "SPAM" : "HAM";
  return `<span class="label-tag label-${cls}">${esc(label)}</span>`;
}

// Highlight each word by its push toward spam or ham. Empty when unsupported.
function explanationHTML(explanation) {
  if (!explanation || explanation.length === 0) return "";
  // The floor of 1 keeps weak evidence from looking strong.
  const peak = explanation.reduce((max, w) => Math.max(max, Math.abs(w.score)), 1);
  const words = explanation.map(({ word, score }) => {
    const title = `${score > 0 ? "+" : ""}${score.toFixed(2)}`;
    if (Math.abs(score) < 0.1) return `<span title="${title}">${esc(word)}</span>`;
    const cls = score > 0 ? "word-spam" : "word-ham";
    const strength = (Math.abs(score) / peak).toFixed(2);
    return `<span class="word ${cls}" style="--strength:${strength}" title="${title}">${esc(word)}</span>`;
  }).join(" ");
  return `<p class="explanation">${words}</p>
          <p class="legend"><span class="word word-spam" style="--strength:1">pushes toward spam</span>
            <span class="word word-ham" style="--strength:1">pushes toward ham</span>
            Stronger color means more influence.</p>`;
}

async function postPredict(messages) {
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages, explain: true }),
  });
  if (res.status === 422) {
    throw new Error("Send up to 100 messages of 5,000 characters each.");
  }
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(detail.detail || `Request failed (${res.status})`);
  }
  return res.json();
}

async function loadMetrics() {
  try {
    const res = await fetch("/metrics");
    if (!res.ok) return; // panel stays hidden
    const m = await res.json();
    const fmt = (v) => (typeof v === "number" ? v.toFixed(3) : v);
    $("metrics-content").innerHTML = `
      <p><strong>Model:</strong> ${esc(m.best_model ?? "?")}</p>
      <p><strong>Spam F1:</strong> ${esc(fmt(m.spam_f1))} &nbsp;
         <strong>Precision:</strong> ${esc(fmt(m.spam_precision))} &nbsp;
         <strong>Recall:</strong> ${esc(fmt(m.spam_recall))}</p>`;
    $("metrics-panel").classList.remove("hidden");
  } catch (_) { /* leave hidden */ }
}

// Single
$("single-input").addEventListener("input", (e) => {
  $("single-btn").disabled = e.target.value.trim() === "";
});
$("single-btn").addEventListener("click", async () => {
  clearBanner();
  try {
    const [r] = await postPredict([$("single-input").value]);
    $("single-result").innerHTML =
      `<div class="result-card">${labelTag(r.label)} ${barHTML(r.spam_probability)}${explanationHTML(r.explanation)}</div>`;
  } catch (err) { showBanner(err.message); }
});

// Batch
$("batch-file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (file) $("batch-input").value = await file.text();
});
$("batch-btn").addEventListener("click", async () => {
  clearBanner();
  const lines = $("batch-input").value.split("\n").map((l) => l.trim()).filter(Boolean);
  if (lines.length === 0) { showBanner("Enter at least one message."); return; }
  try {
    const results = await postPredict(lines);
    const tbody = $("batch-result").querySelector("tbody");
    tbody.innerHTML = results.map((r, i) => {
      const why = explanationHTML(r.explanation);
      const button = why && `<button class="why-btn" aria-expanded="false" aria-controls="why-${i}">Why?</button>`;
      const row = `<tr><td>${esc(r.text)}</td><td>${labelTag(r.label)} ${button}</td><td>${barHTML(r.spam_probability)}</td></tr>`;
      return why ? `${row}<tr id="why-${i}" class="hidden"><td colspan="3">${why}</td></tr>` : row;
    }).join("");
    $("batch-result").classList.remove("hidden");
  } catch (err) { showBanner(err.message); }
});

$("batch-result").addEventListener("click", (e) => {
  const button = e.target.closest(".why-btn");
  if (!button) return;
  const hidden = $(button.getAttribute("aria-controls")).classList.toggle("hidden");
  button.setAttribute("aria-expanded", String(!hidden));
});

loadMetrics();
