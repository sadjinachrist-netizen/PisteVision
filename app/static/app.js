// PisteVision — tableau de bord opérateur (temps réel via Server-Sent Events)
const $ = (s) => document.querySelector(s);
const state = { alerts: new Map(), cameras: [], events: [], health: null, stats: null };
const STATUS = {
  a_verifier: ["À vérifier", "warn"],
  confirme: ["Débris confirmé", "red"],
  traite: ["Débris retiré", "green"],
  faux_positif: ["Faux positif", ""],
};
const CAM_STATUS = { en_ligne: ["En ligne", "green"], hors_ligne: ["Hors ligne", "red"], connexion: ["Connexion…", "warn"], arretee: ["Arrêtée", ""] };

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const hhmmss = (iso) => (iso ? iso.slice(11, 19) : "—");
const pct = (x) => `${Math.round(x * 100)} %`;

function operator() {
  try { return localStorage.getItem("pv-operator") || ""; } catch { return ""; }
}
function setOperator() {
  const name = prompt("Nom de l'opérateur (tracé dans les décisions) :", operator());
  if (name === null) return;
  try { localStorage.setItem("pv-operator", name.trim()); } catch {}
  $("#op-name").textContent = name.trim() || "—";
}

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

// ---------- Navigation ----------
const TITLES = { overview: "Vue d'ensemble", alerts: "Alertes", history: "Journal", cameras: "Capteurs", analyse: "Analyse d'image", system: "Système" };
function show(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.add("hidden"));
  $(`#view-${view}`).classList.remove("hidden");
  document.querySelectorAll(".nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("#crumb").textContent = TITLES[view];
  if (view === "system") renderSystem();
}
document.querySelectorAll(".nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));

// ---------- Rendu ----------
function statusBadge(s) {
  const [t, c] = STATUS[s] || [s, ""];
  return `<span class="badge ${c}">${t}</span>`;
}
function actionButtons(a) {
  if (a.status !== "a_verifier") return `<button class="smallbtn" data-act="a_verifier" data-id="${a.id}">Rouvrir</button>`;
  return `<button class="smallbtn primary" data-act="confirme" data-id="${a.id}">Confirmer le débris</button>`
    + `<button class="smallbtn" data-act="faux_positif" data-id="${a.id}">Faux positif</button>`;
}

function renderAlerts() {
  const all = [...state.alerts.values()].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const open = all.filter((a) => a.status === "a_verifier" || a.status === "confirme");
  const nOpen = all.filter((a) => a.status === "a_verifier").length;
  $("#nav-open").textContent = nOpen;
  $("#k-open").textContent = nOpen;
  $("#open-badge").textContent = `${nOpen} alerte${nOpen > 1 ? "s" : ""}`;
  $("#open-alerts").innerHTML = open.length
    ? open.slice(0, 8).map((a) => `
      <div class="alert ${a._new ? "new" : ""}">
        <img src="/api/alerts/${a.id}/image" data-zoom="${a.id}" alt="Capture ${a.id}">
        <div>
          <div class="alerttop"><span>${esc(a.id)} · ${esc(a.label)}</span>${statusBadge(a.status)}</div>
          <div class="details"><b>Zone :</b> ${esc(a.zone)} · ${esc(a.camera_name)}<br><b>Heure :</b> ${hhmmss(a.created_at)} · vu à ${hhmmss(a.last_seen_at)}<br><b>Confiance du modèle :</b> ${pct(a.conf)}</div>
          ${a.status === "confirme"
            ? `<button class="smallbtn primary" data-act="traite" data-id="${a.id}">Débris retiré</button>`
            : actionButtons(a)}
        </div>
      </div>`).join("")
    : `<div class="empty">Aucune alerte en cours.<br>La piste est surveillée en continu.</div>`;

  const f = $("#alert-filter").value;
  const rows = all.filter((a) => !f || a.status === f);
  $("#alerts-body").innerHTML = rows.length
    ? rows.map((a) => `<tr>
        <td><img src="/api/alerts/${a.id}/image" data-zoom="${a.id}" alt=""></td>
        <td><b>${esc(a.id)}</b></td><td>${esc(a.created_at.replace("T", " "))}</td>
        <td>${esc(a.camera_name)}<br><span class="muted">${esc(a.zone)}</span></td>
        <td>${esc(a.label)}</td><td>${pct(a.conf)}</td><td>${statusBadge(a.status)}</td>
        <td class="muted">${a.decided_by ? esc(a.decided_by) + "<br>" : ""}${a.decided_at ? hhmmss(a.decided_at) : "—"}</td>
        <td>${a.status === "confirme" ? `<button class="smallbtn primary" data-act="traite" data-id="${a.id}">Débris retiré</button>` : actionButtons(a)}</td></tr>`).join("")
    : `<tr><td colspan="9" class="empty">Aucune alerte.</td></tr>`;
}

function renderCameras() {
  const cams = state.cameras;
  const online = cams.filter((c) => c.status === "en_ligne");
  $("#k-cams").textContent = `${online.length}/${cams.length}`;
  const lats = online.map((c) => c.latence_ms).filter((x) => x > 0);
  $("#k-lat").textContent = lats.length ? `${Math.round(lats.reduce((a, b) => a + b, 0) / lats.length)} ms` : "— ms";

  const grid = $("#cam-grid");
  if (!cams.length) {
    grid.innerHTML = `<div class="empty">Aucun capteur connecté. Ajoutez une caméra dans <a href="#" data-goto="cameras">Capteurs</a>.</div>`;
  } else {
    // On ne recrée pas les <img> MJPEG à chaque rafraîchissement (le flux serait coupé).
    const ids = cams.map((c) => String(c.id));
    grid.querySelectorAll(".cam").forEach((el) => { if (!ids.includes(el.dataset.id)) el.remove(); });
    grid.querySelector(".empty")?.remove();
    for (const c of cams) {
      let el = grid.querySelector(`.cam[data-id="${c.id}"]`);
      if (!el) {
        el = document.createElement("div");
        el.className = "cam";
        el.dataset.id = c.id;
        el.innerHTML = `<div class="screen"></div><div class="cam-foot"></div>`;
        grid.appendChild(el);
      }
      const screen = el.querySelector(".screen");
      const live = c.status === "en_ligne";
      if (live && !screen.querySelector("img")) screen.innerHTML = `<img src="/api/cameras/${c.id}/stream.mjpg" data-live="${c.id}" alt="Flux ${esc(c.name)}">`;
      if (!live) screen.innerHTML = `<div class="offline">${c.status === "hors_ligne" ? "⚠ Capteur hors ligne<br><span class='tiny'>reconnexion automatique…</span>" : "Connexion au capteur…"}</div>`;
      const [st, cls] = CAM_STATUS[c.status] || [c.status, ""];
      el.querySelector(".cam-foot").innerHTML = `<b>${esc(c.name)}</b><span class="muted">${esc(c.zone)} · ${esc(c.sensor)}</span>
        <span class="muted">${c.fps_analyse ?? 0} img/s · ${c.latence_ms ?? 0} ms · ${c.objets_en_observation ?? 0} en observation</span><span class="badge ${cls}">${st}</span>`;
    }
  }

  // Mise à jour des lignes sur place : recréer les boutons toutes les 2 s faisait rater les clics sur « Retirer ».
  const body = $("#cams-body");
  if (!cams.length) {
    body.innerHTML = `<tr><td colspan="7" class="empty">Aucun capteur.</td></tr>`;
    return;
  }
  body.querySelectorAll("tr:not([data-id])").forEach((tr) => tr.remove());
  const camIds = cams.map((c) => String(c.id));
  body.querySelectorAll("tr[data-id]").forEach((tr) => { if (!camIds.includes(tr.dataset.id)) tr.remove(); });
  for (const c of cams) {
    let tr = body.querySelector(`tr[data-id="${c.id}"]`);
    if (!tr) {
      tr = document.createElement("tr");
      tr.dataset.id = c.id;
      tr.innerHTML = `<td></td><td></td><td></td><td class="muted src"></td><td></td><td class="muted"></td>
        <td><button class="smallbtn danger" data-delcam="${c.id}"></button></td>`;
      body.appendChild(tr);
    }
    const [st, cls] = CAM_STATUS[c.status] || [c.status, ""];
    const td = tr.children;
    td[0].innerHTML = `<b>${esc(c.name)}</b>`;
    td[1].textContent = c.zone;
    td[2].textContent = c.sensor + (c.tiles > 1 ? ` · tuiles ${c.tiles}×${c.tiles}` : "");
    td[3].innerHTML = `${esc(c.source_type || "")}<br>${esc(c.source)}`;
    td[4].innerHTML = `<span class="badge ${cls}">${st}</span>`;
    td[5].innerHTML = `${c.fps_analyse ?? 0} img/s<br>${c.latence_ms ?? 0} ms`;
    td[6].firstElementChild.textContent = state.delArmed === String(c.id) ? "Confirmer ?" : "Retirer";
  }
}

function eventRow(e) {
  return `<div class="logrow"><span class="muted">${hhmmss(e.ts)}</span><span class="logdot ${e.type}"></span><div>${esc(e.message)}<small class="muted">${esc(e.type)}</small></div></div>`;
}
function renderEvents() {
  $("#events-short").innerHTML = state.events.slice(0, 6).map(eventRow).join("") || `<div class="empty">Aucun événement.</div>`;
  $("#events-full").innerHTML = state.events.map(eventRow).join("") || `<div class="empty">Aucun événement.</div>`;
}

function renderStats() {
  const s = state.stats;
  if (!s) return;
  $("#k-today").textContent = s.aujourdhui;
  $("#k-fp").textContent = `Taux de faux positifs : ${s.taux_faux_positifs == null ? "—" : pct(s.taux_faux_positifs)}`;
}

function renderSystem() {
  const h = state.health;
  if (!h) return;
  const m = h.modele;
  const up = h.uptime_s;
  $("#sys").innerHTML = `<div class="kv">
    <div>État</div><div>${h.ok ? '<span class="badge green">Opérationnel</span>' : '<span class="badge red">Modèle absent</span>'}</div>
    <div>Fonctionne depuis</div><div>${Math.floor(up / 3600)} h ${Math.floor((up % 3600) / 60)} min</div>
    <div>Capteurs en ligne</div><div>${h.cameras_en_ligne} / ${h.cameras_total}</div>
    <div>Modèle</div><div>${m ? esc(m.model) : "—"}</div>
    <div>Moteur d'inférence</div><div>${m ? esc(m.runtime) : "—"}</div>
    <div>Taille d'entrée</div><div>${m ? m.imgsz + " px" : "—"}</div>
    <div>Classes de débris</div><div>${m ? m.classes + " : " + esc(Object.values(m.names).join(", ")) : "—"}</div></div>`;
  const r = h.reglages;
  $("#rules").innerHTML = `<p>1. Chaque capteur est analysé <b>${r.proc_fps} fois par seconde</b>, sur la dernière image reçue (pas de retard accumulé).</p>
    <p>2. Une détection doit dépasser <b>${pct(r.conf)}</b> de confiance.</p>
    <p>3. Une alerte n'est créée que si l'objet reste <b>visible et immobile pendant ${r.confirm_s} s</b> : un reflet, un oiseau ou un véhicule qui passe ne déclenchent pas d'alerte.</p>
    <p>4. Les objets très grands (avion, véhicule) sont ignorés.</p>
    <p>5. Un même objet n'est signalé qu'une fois tant que l'alerte n'est pas traitée.</p>
    <p>6. <b>Aucune intervention sans validation humaine</b> : l'agent confirme ou rejette chaque alerte, et sa décision est journalisée.</p>`;
}

// ---------- Actions ----------
document.addEventListener("click", async (e) => {
  const t = e.target;
  if (t.dataset.act) {
    try {
      const a = await api(`/api/alerts/${t.dataset.id}`, { method: "PATCH", body: JSON.stringify({ status: t.dataset.act, decided_by: operator() || null }) });
      state.alerts.set(a.id, a);
      renderAlerts();
      refreshStats();
    } catch (err) { toast(err.message); }
  } else if (t.dataset.zoom) {
    const a = state.alerts.get(t.dataset.zoom);
    $("#modal-img").src = t.src;
    $("#modal-cap").innerHTML = a ? `<span>${esc(a.id)} · ${esc(a.label)} · ${pct(a.conf)}</span><span>${esc(a.zone)} · ${esc(a.created_at.replace("T", " "))}</span>` : "";
    $("#modal").classList.remove("hidden");
  } else if (t.dataset.live) {
    $("#modal-img").src = t.src;
    $("#modal-cap").textContent = "Flux en direct";
    $("#modal").classList.remove("hidden");
  } else if (t.dataset.delcam) {
    // Confirmation en deux clics dans la page : confirm() est bloqué par certains navigateurs intégrés.
    if (state.delArmed !== t.dataset.delcam) {
      state.delArmed = t.dataset.delcam;
      t.textContent = "Confirmer ?";
      setTimeout(() => { if (state.delArmed === t.dataset.delcam) { state.delArmed = null; renderCameras(); } }, 8000);
      return;
    }
    state.delArmed = null;
    try {
      await api(`/api/cameras/${t.dataset.delcam}`, { method: "DELETE" });
      toast("Capteur retiré");
    } catch (err) { toast(err.message); }
    refreshCameras();
  } else if (t.dataset.goto) {
    e.preventDefault();
    show(t.dataset.goto);
  }
});
$("#modal-close").onclick = () => { $("#modal").classList.add("hidden"); $("#modal-img").src = ""; };
$("#alert-filter").onchange = renderAlerts;
$("#op-edit").onclick = (e) => { e.preventDefault(); setOperator(); };

$("#cam-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = Object.fromEntries(new FormData(e.target));
  fd.tiles = Number(fd.tiles);
  try {
    await api("/api/cameras", { method: "POST", body: JSON.stringify(fd) });
    e.target.reset();
    refreshCameras();
    toast(`Capteur « ${fd.name} » connecté`);
  } catch (err) { toast(err.message); }
});

$("#img-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  $("#img-meta").textContent = "Analyse en cours…";
  try {
    const r = await fetch(`/api/detect?tiles=${$("#img-tiles").value}`, { method: "POST", body });
    if (!r.ok) throw new Error((await r.json()).detail);
    const d = await r.json();
    $("#img-result").src = d.image;
    $("#img-result").classList.remove("hidden");
    $("#img-meta").textContent = `${d.detections.length} objet(s) · ${d.latence_ms} ms · ${d.taille[0]}×${d.taille[1]} px`;
    $("#img-dets").innerHTML = d.detections.length
      ? `<table class="table"><thead><tr><th>Objet</th><th>Confiance</th><th>Boîte (px)</th></tr></thead><tbody>${d.detections
          .map((x) => `<tr><td>${esc(x.label)}</td><td>${pct(x.conf)}</td><td class="muted">${x.x1}, ${x.y1} → ${x.x2}, ${x.y2}</td></tr>`).join("")}</tbody></table>`
      : `<div class="empty">Aucun débris détecté au-dessus du seuil.</div>`;
  } catch (err) { $("#img-meta").textContent = "Erreur : " + err.message; }
});

// ---------- Notifications ----------
let toastTimer;
function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.style.display = "none"), 6000);
}
function beep() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.value = 880; g.gain.value = 0.08;
    o.connect(g); g.connect(ctx.destination); o.start(); o.stop(ctx.currentTime + 0.25);
  } catch {}
}

// ---------- Données ----------
async function refreshCameras() { try { state.cameras = await api("/api/cameras"); renderCameras(); } catch {} }
async function refreshStats() { try { state.stats = await api("/api/stats"); renderStats(); } catch {} }
async function refreshHealth() {
  try {
    state.health = await api("/api/health");
    $("#model-tag").textContent = state.health.modele ? `Modèle : ${state.health.modele.model}` : "Modèle absent";
    if (!$("#view-system").classList.contains("hidden")) renderSystem();
  } catch {}
}

async function init() {
  $("#op-name").textContent = operator() || "—";
  $("#today").textContent = new Date().toLocaleDateString("fr-FR", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  setInterval(() => ($("#clock").textContent = new Date().toLocaleTimeString("fr-FR")), 1000);
  const [alerts, events] = await Promise.all([api("/api/alerts"), api("/api/events")]);
  alerts.forEach((a) => state.alerts.set(a.id, a));
  state.events = events;
  renderAlerts(); renderEvents();
  refreshCameras(); refreshStats(); refreshHealth();
  setInterval(refreshCameras, 2000);
  setInterval(refreshHealth, 10000);

  const es = new EventSource("/api/stream");
  es.addEventListener("hello", () => { $("#conn").textContent = "Connecté au serveur"; $("#conn").className = "conn on"; });
  es.onerror = () => { $("#conn").textContent = "Serveur injoignable — reconnexion…"; $("#conn").className = "conn off"; };
  es.addEventListener("alert", (m) => {
    const a = JSON.parse(m.data);
    const isNew = !state.alerts.has(a.id);
    a._new = isNew;
    state.alerts.set(a.id, a);
    renderAlerts();
    refreshStats();
    if (isNew) { toast(`Nouvelle alerte ${a.id} : ${a.label} — ${a.zone}`); beep(); }
    a._new = false;
  });
  es.addEventListener("camera", () => refreshCameras());
  es.addEventListener("event", (m) => { state.events.unshift(JSON.parse(m.data)); state.events = state.events.slice(0, 200); renderEvents(); });
}
init();
