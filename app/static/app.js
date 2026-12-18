// PisteVision — tableau de bord de la station au sol (temps réel via Server-Sent Events)
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const state = { me: null, alerts: new Map(), cameras: [], events: [], health: null, stats: null, tab: "", focus: null, es: null, timers: [] };

const STATUS = { a_verifier: ["À vérifier", "amber"], confirme: ["Débris confirmé", "red"], traite: ["Débris retiré", "green"], faux_positif: ["Faux positif", ""] };
const LEVEL = { urgent: ["Urgent", "red"], surveiller: ["À surveiller", "amber"] };
const CAM_STATUS = { en_ligne: ["En ligne", "green"], hors_ligne: ["Hors ligne", "red"], connexion: ["Connexion…", "amber"], attente: ["En attente du téléphone", "amber"], arretee: ["Arrêtée", ""] };
const ROLE = { admin: ["Administrateur", "orange"], agent: ["Agent", "blue"], observateur: ["Observateur", ""] };

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const hhmmss = (iso) => (iso ? iso.slice(11, 19) : "—");
const pct = (x) => `${Math.round(x * 100)} %`;
const can = (right) => !!state.me && state.me.droits.includes(right);
const badge = (pair, fallback) => { const [t, c] = pair || [fallback, ""]; return `<span class="badge ${c}">${esc(t)}</span>`; };

class AuthError extends Error {}
async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, credentials: "same-origin", ...opts });
  if (r.status === 401 && path !== "/api/login") { showLogin("Session expirée : reconnectez-vous."); throw new AuthError("Connexion requise"); }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

// ================= Connexion =================
function showLogin(msg = "") {
  stopLive();
  state.me = null;
  $("#app").classList.add("hidden");
  $("#login").classList.remove("hidden");
  $("#login-err").textContent = msg;
}
$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = Object.fromEntries(new FormData(e.target));
  $("#login-err").textContent = "";
  try {
    state.me = await api("/api/login", { method: "POST", body: JSON.stringify(fd) });
    e.target.reset();
    startApp();
  } catch (err) { $("#login-err").textContent = err.message; }
});
$("#logout").onclick = async () => { try { await api("/api/logout", { method: "POST" }); } catch {} showLogin(); };
$("#me-pass").onclick = async () => {
  const v = await ask({ title: "Changer mon mot de passe", fields: [
    { name: "old_password", label: "Mot de passe actuel", type: "password" },
    { name: "new_password", label: "Nouveau mot de passe (8 caractères minimum)", type: "password" }],
    submit: (v) => api("/api/me/password", { method: "POST", body: JSON.stringify(v) }) });
  if (v) { toast("Mot de passe modifié : reconnectez-vous."); showLogin(); }
};

// ================= Fenêtre de saisie =================
function fieldHtml(f) {
  const req = f.optional ? "" : "required";
  const ctl = f.type === "select"
    ? `<select name="${f.name}" ${req}>${f.options.map((o) => `<option value="${esc(o.v)}" ${String(o.v) === String(f.value ?? "") ? "selected" : ""}>${esc(o.l)}</option>`).join("")}</select>`
    : `<input name="${f.name}" type="${f.type || "text"}" value="${esc(f.value || "")}" ${f.list ? `list="${f.list}"` : ""} ${req}>`;
  return `<label ${f.hidden ? 'class="hidden"' : ""}>${esc(f.label)}${ctl}</label>`;
}
function ask({ title, text = "", fields, okLabel = "Valider", submit, onRender }) {
  return new Promise((resolve) => {
    $("#ask-title").textContent = title;
    $("#ask-text").textContent = text;
    $("#ask-err").textContent = "";
    $("#ask-ok").textContent = okLabel;
    $("#ask-fields").innerHTML = fields.map(fieldHtml).join("");
    if (onRender) onRender($("#ask-form"));
    $("#ask").classList.remove("hidden");
    setTimeout(() => $("#ask-fields input, #ask-fields select")?.focus(), 30);
    const close = (v) => { $("#ask").classList.add("hidden"); $("#ask-form").onsubmit = null; $("#ask-cancel").onclick = null; resolve(v); };
    $("#ask-cancel").onclick = () => close(null);
    $("#ask-form").onsubmit = async (e) => {
      e.preventDefault();
      const v = Object.fromEntries(new FormData(e.target));
      try { if (submit) await submit(v); close(v); } catch (err) { $("#ask-err").textContent = err.message; }
    };
  });
}

// ================= Navigation =================
const TITLES = { overview: "Vue d'ensemble", alerts: "Alertes", history: "Journal", stats: "Statistiques", cameras: "Capteurs", analyse: "Analyse photo / vidéo", users: "Comptes", system: "Système" };
function show(view) {
  $$(".view").forEach((v) => v.classList.add("hidden"));
  $(`#view-${view}`).classList.remove("hidden");
  $$(".nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $("#crumb").textContent = TITLES[view];
  if (view === "system") renderSystem();
  if (view === "users") refreshUsers();
  if (view === "alerts") refreshLearn();
  if (view === "stats") renderStats();
}
$$(".nav button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));

// ================= Alertes =================
function alertActions(a) {
  if (!can("decider")) return "";
  if (a.status === "confirme") return `<button class="smallbtn primary" data-act="traite" data-id="${a.id}">Débris retiré</button>`;
  if (a.status !== "a_verifier") return `<button class="smallbtn" data-act="a_verifier" data-id="${a.id}">Rouvrir</button>`;
  const confirm = a.kind === "inconnu"
    ? `<button class="smallbtn primary" data-name="${a.id}">Confirmer et nommer…</button>`
    : `<button class="smallbtn primary" data-act="confirme" data-id="${a.id}">Confirmer le débris</button>`;
  return confirm + `<button class="smallbtn" data-act="faux_positif" data-id="${a.id}">Faux positif</button>`;
}
// Position du débris : relevée sur place par l'agent, sinon GPS du véhicule ou caméra fixe au moment de la détection.
function posLine(a) {
  const maps = (lat, lon) => ` · <a href="https://www.google.com/maps/search/?api=1&query=${lat},${lon}" target="_blank" rel="noopener">carte</a>`;
  if (a.found_lat != null) return `<br>Position : <b>relevée sur place</b>${a.found_prec != null ? ` (±${Math.round(a.found_prec)} m)` : ""}${maps(a.found_lat, a.found_lon)}`;
  if (a.lat != null) return `<br>Position : ${a.pos_source === "vehicule" ? `GPS camionnette, débris à moins de ${Math.round(a.pos_prec || 0)} m` : "caméra fixe"}${maps(a.lat, a.lon)}`;
  return "";
}
const alertName = (a) => a.label_agent || (a.famille_agent ? `${famName(a.famille_agent)} (famille)` : nomOfClass(a.label)?.nom || a.label);  // nom français du catalogue
const sortAlerts = (list) => list.sort((a, b) => (a.status === "a_verifier" && a.level === "urgent" ? 0 : 1) - (b.status === "a_verifier" && b.level === "urgent" ? 0 : 1) || b.created_at.localeCompare(a.created_at));

function renderAlerts() {
  const all = [...state.alerts.values()];
  const pending = all.filter((a) => a.status === "a_verifier");
  const nUrgent = pending.filter((a) => a.level === "urgent").length;
  const nWatch = pending.filter((a) => a.level !== "urgent").length;
  const nUnknown = pending.filter((a) => a.kind === "inconnu").length;
  $("#nav-open").textContent = pending.length;
  $("#nav-open").classList.toggle("zero", !pending.length);
  $("#k-urgent").textContent = nUrgent;
  $("#k-watch").textContent = nWatch;
  $("#k-unknown").textContent = `dont ${nUnknown} objet${nUnknown > 1 ? "s" : ""} inconnu${nUnknown > 1 ? "s" : ""}`;
  $("#open-badge").textContent = `${pending.length} à vérifier`;
  $("#open-badge").className = `badge ${nUrgent ? "red" : pending.length ? "amber" : ""}`;

  let open = all.filter((a) => a.status === "a_verifier" || a.status === "confirme");
  if (state.tab === "inconnu") open = open.filter((a) => a.kind === "inconnu");
  else if (state.tab) open = open.filter((a) => a.level === state.tab);
  $("#open-alerts").innerHTML = open.length
    ? sortAlerts(open).slice(0, 12).map((a) => `
      <div class="alert ${a.kind === "inconnu" ? "inconnu" : a.level} ${a.status !== "a_verifier" ? "done" : ""} ${a._new ? "new" : ""}">
        <img src="/api/alerts/${a.id}/image" data-zoom="${a.id}" alt="Capture ${a.id}" loading="lazy">
        <div>
          <div class="alerttop"><span>${esc(a.id)} · ${esc(alertName(a))}</span>${a.status === "a_verifier" ? badge(LEVEL[a.level]) : badge(STATUS[a.status])}</div>
          <div class="details"><b>${esc(a.zone)}</b> · ${esc(a.camera_name)} · ${hhmmss(a.created_at)}<br>
            ${a.kind === "inconnu" ? "Objet absent des 31 classes : repéré par comparaison avec la piste propre" : `Confiance du modèle : <b>${pct(a.conf)}</b>`}
            ${a.kind === "inconnu" && a.status === "a_verifier" && a.suggestion ? `<br>Idée du modèle : <b>${esc(suggestionText(a))}</b>` : ""}
            ${posLine(a)}
            ${a.prise_par && (a.status === "a_verifier" || a.status === "confirme") ? `<br><b>${esc(a.prise_par)}</b> est en route (depuis ${hhmmss(a.prise_at)})` : ""}
            ${a.decided_by ? `<br>Décision : ${esc(a.decided_by)} à ${hhmmss(a.decided_at)}` : ""}</div>
          <div class="btns">${alertActions(a)}</div>
        </div>
      </div>`).join("")
    : `<div class="empty">Aucune alerte ${state.tab ? "dans cette catégorie" : "en cours"}.<br>La piste est surveillée en continu.</div>`;

  const fs = $("#f-status").value, fl = $("#f-level").value, fk = $("#f-kind").value;
  const rows = all.filter((a) => (!fs || a.status === fs) && (!fl || a.level === fl) && (!fk || a.kind === fk))
    .sort((a, b) => b.created_at.localeCompare(a.created_at));
  $("#alerts-body").innerHTML = rows.length
    ? rows.map((a) => `<tr>
        <td><img src="/api/alerts/${a.id}/image" data-zoom="${a.id}" alt="" loading="lazy"></td>
        <td><b>${esc(a.id)}</b></td><td>${esc(a.created_at.replace("T", " "))}</td>
        <td>${esc(a.camera_name)}<br><span class="tiny">${esc(a.zone)}</span></td>
        <td>${esc(alertName(a))}${a.label_agent ? `<br><span class="tiny">détecté : ${esc(a.label)}</span>` : ""}<br><span class="tiny">${a.kind === "inconnu" ? "objet inconnu" : pct(a.conf)}</span></td>
        <td>${badge(LEVEL[a.level])}</td><td>${badge(STATUS[a.status])}</td>
        <td class="tiny">${a.decided_by ? esc(a.decided_by) + "<br>" : ""}${a.decided_at ? hhmmss(a.decided_at) : "—"}</td>
        <td><div class="btns">${alertActions(a)}</div></td></tr>`).join("")
    : `<tr><td colspan="9" class="empty">Aucune alerte.</td></tr>`;
  renderRunway();
}
$("#alert-tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]");
  if (!b) return;
  state.tab = b.dataset.tab;
  $$("#alert-tabs button").forEach((x) => x.classList.toggle("active", x === b));
  renderAlerts();
});
["#f-status", "#f-level", "#f-kind"].forEach((s) => ($(s).onchange = renderAlerts));

async function decide(id, status, label_agent = null, famille = null) {
  try {
    const a = await api(`/api/alerts/${id}`, { method: "PATCH", body: JSON.stringify({ status, label_agent, famille }) });
    state.alerts.set(a.id, a);
    renderAlerts();
    refreshStats();
  } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
}

// ================= Plan de piste =================
function renderRunway() {
  const svg = $("#runway");
  if (!svg) return;
  const cams = state.cameras;
  const open = [...state.alerts.values()].filter((a) => a.status === "a_verifier");
  const X0 = 60, X1 = 940, Y0 = 55, Y1 = 98;
  let s = `<rect x="${X0}" y="${Y0}" width="${X1 - X0}" height="${Y1 - Y0}" rx="3" fill="#4a5b6d" stroke="#3a4a5b" stroke-width="1.5"/>`;
  for (let x = X0 + 70; x < X1 - 60; x += 46) s += `<rect x="${x}" y="${(Y0 + Y1) / 2 - 1.5}" width="24" height="3" fill="#ffffff" opacity=".9"/>`;
  for (let k = 0; k < 6; k++) {
    s += `<rect x="${X0 + 10}" y="${Y0 + 5 + k * 6.3}" width="26" height="3" fill="#ffffff" opacity=".85"/>`;
    s += `<rect x="${X1 - 36}" y="${Y0 + 5 + k * 6.3}" width="26" height="3" fill="#ffffff" opacity=".85"/>`;
  }
  s += `<text x="${X0 + 44}" y="${(Y0 + Y1) / 2 + 5}" fill="#ffffff" font-size="14" font-weight="700">04</text><text x="${X1 - 64}" y="${(Y0 + Y1) / 2 + 5}" fill="#ffffff" font-size="14" font-weight="700">22</text>`;
  if (!cams.length) s += `<text x="500" y="135" text-anchor="middle" fill="#5b7189" font-size="13">Aucune caméra : ajoutez un capteur pour la voir apparaître sur le plan.</text>`;
  cams.forEach((c, i) => {
    const x = cams.length === 1 ? 500 : 150 + (i * 700) / (cams.length - 1);
    const up = i % 2 === 0;
    const y = up ? 22 : 130;
    const col = { en_ligne: "#15924f", hors_ligne: "#e5383b" }[c.status] || "#d98a04";
    s += `<line x1="${x}" y1="${up ? y + 9 : y - 9}" x2="${x}" y2="${up ? Y0 : Y1}" stroke="${col}" stroke-dasharray="3 3" opacity=".7"/>`;
    s += `<g class="rw-cam" data-cam="${c.id}"><circle class="node" cx="${x}" cy="${y}" r="8" fill="${col}" stroke="#ffffff" stroke-width="3"/>`;
    s += `<text x="${x + 14}" y="${y + 4}" fill="#13283d" font-size="12.5" font-weight="600">${esc(c.name)}</text>`;
    s += `<text x="${x + 14}" y="${y + (up ? 18 : -12)}" fill="#5b7189" font-size="11">${esc(c.zone)}</text></g>`;
    open.filter((a) => a.camera_id === c.id).forEach((a, k) => {
      const ax = Math.max(X0 + 4, Math.min(X1 - 4, x + ((a.x1 + a.x2) / 2 / (a.frame_w || 1) - 0.5) * 90));
      const ay = Y0 + 6 + (((a.y1 + a.y2) / 2) / (a.frame_h || 1)) * (Y1 - Y0 - 12);
      const ac = a.kind === "inconnu" ? "#2563eb" : a.level === "urgent" ? "#e5383b" : "#d98a04";
      s += `<g class="rw-cam" data-cam="${c.id}"><circle cx="${ax}" cy="${ay}" r="7" fill="${ac}" opacity=".25"><animate attributeName="r" values="6;12;6" dur="1.6s" repeatCount="indefinite"/></circle>`;
      s += `<rect x="${ax - 4}" y="${ay - 4}" width="8" height="8" fill="none" stroke="${ac}" stroke-width="2"/></g>`;
    });
  });
  svg.innerHTML = s;
}
$("#runway").addEventListener("click", (e) => {
  const g = e.target.closest("[data-cam]");
  if (!g) return;
  state.focus = g.dataset.cam;
  $$(".cam").forEach((el) => el.classList.toggle("focus", el.dataset.id === state.focus));
  $(`.cam[data-id="${state.focus}"]`)?.scrollIntoView({ behavior: "smooth", block: "center" });
});

// ================= Caméras =================
function renderCameras() {
  const cams = state.cameras;
  const online = cams.filter((c) => c.status === "en_ligne");
  $("#k-cams").textContent = `${online.length}/${cams.length}`;
  const lats = online.map((c) => c.latence_ms).filter((x) => x > 0);
  $("#k-lat").textContent = lats.length ? `${Math.round(lats.reduce((a, b) => a + b, 0) / lats.length)} ms` : "—";

  const grid = $("#cam-grid");
  if (!cams.length) {
    grid.innerHTML = `<div class="empty">Aucun capteur connecté.${can("camera_gerer") ? ` Ajoutez une caméra dans <a href="#" data-goto="cameras">Capteurs</a>.` : ""}</div>`;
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
        el.innerHTML = `<div class="cam-head"></div><div class="screen"></div><div class="cam-foot"></div>`;
        grid.appendChild(el);
      }
      el.classList.toggle("focus", state.focus === String(c.id));
      const screen = el.querySelector(".screen");
      const live = c.status === "en_ligne";
      if (live && !screen.querySelector("img")) screen.innerHTML = `<img src="/api/cameras/${c.id}/stream.mjpg" data-live="${c.id}" alt="Flux ${esc(c.name)}">`;
      if (!live) {
        const msg = c.status === "hors_ligne" ? "⚠ Capteur hors ligne<br><span class='tiny'>reconnexion automatique…</span>"
          : c.status === "attente" ? "En attente du téléphone<br><span class='tiny'>ouvrez la page Caméra et touchez Démarrer</span>" : "Connexion au capteur…";
        if (screen.dataset.msg !== msg) { screen.innerHTML = `<div class="offline">${msg}</div>`; screen.dataset.msg = msg; }
      } else screen.dataset.msg = "";
      const cmp = c.comparaison;
      const cmpTxt = !cmp ? "inconnus : désactivé" : { calibrage: "piste propre : calibrage…", perturbe: "image perturbée", actif: "comparaison active" }[cmp.etat];
      el.querySelector(".cam-head").innerHTML = `<div><b>${esc(c.name)}</b> <span class="tiny">· ${esc(c.zone)}</span></div>${badge(CAM_STATUS[c.status], c.status)}`;
      el.querySelector(".cam-foot").innerHTML = `<div class="stats"><span><b>${c.fps_analyse ?? 0}</b> img/s</span><span><b>${c.latence_ms ?? 0}</b> ms</span>
        <span><b>${c.objets_en_observation ?? 0}</b> en observation</span><span><b>${c.inconnus_en_observation ?? 0}</b> inconnu(s)</span><span>${cmpTxt}</span></div>
        ${can("camera_recaler") && cmp ? `<button class="smallbtn" data-recal="${c.id}" title="Reprendre l'image de référence quand la piste est vide">Recaler piste propre</button>` : ""}`;
    }
  }

  // Tableau des capteurs : mis à jour sur place pour ne pas faire rater les clics.
  const body = $("#cams-body");
  if (!cams.length) { body.innerHTML = `<tr><td colspan="7" class="empty">Aucun capteur.</td></tr>`; return; }
  body.querySelectorAll("tr:not([data-id])").forEach((tr) => tr.remove());
  const camIds = cams.map((c) => String(c.id));
  body.querySelectorAll("tr[data-id]").forEach((tr) => { if (!camIds.includes(tr.dataset.id)) tr.remove(); });
  for (const c of cams) {
    let tr = body.querySelector(`tr[data-id="${c.id}"]`);
    if (!tr) {
      tr = document.createElement("tr");
      tr.dataset.id = c.id;
      tr.innerHTML = `<td></td><td></td><td></td><td class="tiny src"></td><td></td><td class="tiny"></td><td>${can("camera_gerer") ? `<button class="smallbtn danger" data-delcam="${c.id}"></button>` : ""}</td>`;
      body.appendChild(tr);
    }
    const td = tr.children;
    td[0].innerHTML = `<b>${esc(c.name)}</b>`;
    td[1].textContent = c.zone;
    td[2].textContent = c.sensor + (c.tiles > 1 ? ` · tuiles ${c.tiles}×${c.tiles}` : "") + (c.unknown ? " · inconnus" : "");
    td[3].innerHTML = `${esc(c.source_type || "")}<br>${esc(c.source)}`;
    td[4].innerHTML = badge(CAM_STATUS[c.status], c.status);
    td[5].innerHTML = `${c.fps_analyse ?? 0} img/s<br>${c.latence_ms ?? 0} ms`;
    const del = td[6].firstElementChild;
    if (del) del.textContent = state.delArmed === String(c.id) ? "Confirmer ?" : "Retirer";
  }
}

$("#src-kind").onchange = () => {
  const k = $("#src-kind").value;
  $("#src-wrap").classList.toggle("hidden", k === "navigateur");
  $("#src-input").required = k !== "navigateur";
  $("#src-input").placeholder = { reseau: "rtsp://192.168.1.20:554/flux · http://…/video", webcam: "0", fichier: "chemin/vers/video.mp4" }[k] || "";
  if (k === "webcam" && !$("#src-input").value) $("#src-input").value = "0";
};
$("#cam-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = Object.fromEntries(new FormData(e.target));
  const body = { name: fd.name, zone: fd.zone, sensor: fd.sensor, tiles: Number(fd.tiles), unknown: !!fd.unknown,
    source: fd.kind === "navigateur" ? "navigateur" : (fd.source || "").trim() };
  const gps = (fd.gps || "").trim();
  if (gps) {
    const m = gps.match(/^(-?\d+(?:[.,]\d+)?)\s*[;,\s]\s*(-?\d+(?:[.,]\d+)?)$/);
    if (!m) return toast("Position : écrivez « latitude, longitude », par ex. 6.1656, 1.2544");
    body.lat = Number(m[1].replace(",", ".")); body.lon = Number(m[2].replace(",", "."));
  }
  try {
    await api("/api/cameras", { method: "POST", body: JSON.stringify(body) });
    e.target.reset(); $("#src-kind").onchange();
    refreshCameras();
    toast(fd.kind === "navigateur" ? `Capteur « ${fd.name} » créé : ouvrez la page Caméra sur le téléphone.` : `Capteur « ${fd.name} » connecté`);
  } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
});

// ================= Journal =================
function eventRow(e) {
  return `<div class="logrow"><span class="muted">${hhmmss(e.ts)}</span><span class="logdot ${esc(e.type)}"></span><div>${esc(e.message)}<small>${esc(e.type)}</small></div></div>`;
}
function renderEvents() {
  $("#events-short").innerHTML = state.events.slice(0, 7).map(eventRow).join("") || `<div class="empty">Aucun événement.</div>`;
  $("#events-full").innerHTML = state.events.map(eventRow).join("") || `<div class="empty">Aucun événement.</div>`;
}

// ================= Statistiques, système =================
function renderStats() {
  const s = state.stats;
  if (!s) return;
  $("#k-fph").textContent = s.faux_positifs_par_heure == null ? "—" : String(s.faux_positifs_par_heure).replace(".", ",");
  const h = s.heures_camera;
  $("#k-fph-sub").textContent = h >= 0.05 ? `${s.faux_positifs_session} sur ${h.toFixed(1).replace(".", ",")} h de surveillance` : "mesure en cours (moins de 3 min)";
}
function renderSystem() {
  const h = state.health;
  if (!h) return;
  const m = h.modele, up = h.uptime_s, r = h.reglages;
  $("#sys").innerHTML = `<div class="kv">
    <div>État</div><div>${h.ok ? badge(["Opérationnel", "green"]) : badge(["Modèle absent", "red"])}</div>
    <div>Fonctionne depuis</div><div>${Math.floor(up / 3600)} h ${Math.floor((up % 3600) / 60)} min</div>
    <div>Capteurs en ligne</div><div>${h.cameras_en_ligne} / ${h.cameras_total}</div>
    <div>Modèle</div><div>${m ? esc(m.model) : "—"}</div>
    <div>Moteur d'inférence</div><div>${m ? esc(m.runtime) : "—"}</div>
    <div>Taille d'entrée</div><div>${m ? m.imgsz + " px" : "—"}</div>
    <div>Classes de débris</div><div>${m ? m.classes + " : " + esc(Object.values(m.names).join(", ")) : "—"}</div></div>`;
  $("#rules").innerHTML = `<p>1. Chaque capteur est analysé <b>${r.proc_fps} fois par seconde</b>, sur la dernière image reçue (pas de retard accumulé).</p>
    <p>2. <b>Débris connus</b> : une détection doit dépasser <b>${pct(r.conf)}</b> de confiance (seuil bas, pour ne rien rater).</p>
    <p>3. <b>Objets inconnus</b> : chaque caméra compare l'image à sa référence « piste propre » ; une zone nouvelle et immobile est signalée même si le modèle ne la connaît pas.</p>
    <p>4. Une alerte n'est créée que si l'objet reste <b>immobile pendant ${r.confirm_s} s</b> (${r.unknown_confirm_s} s pour un objet inconnu) et apparaît sur au moins la moitié des images : reflets, oiseaux et véhicules qui passent sont écartés.</p>
    <p>5. <b>Deux niveaux</b> : <span class="badge red">Urgent</span> si le débris est connu avec au moins ${pct(r.urgent_conf)} de confiance (alarme sonore) ; <span class="badge amber">À surveiller</span> sinon, et pour tout objet inconnu.</p>
    <p>6. Un même objet n'est signalé qu'une fois tant que l'alerte n'est pas traitée.</p>
    <p>7. <b>Aucune intervention sans validation humaine</b> : l'agent confirme ou rejette chaque alerte ; sa décision est signée et journalisée. Les fausses alertes par heure sont mesurées en continu.</p>`;
}
async function refreshLearn() {
  try {
    const l = await api("/api/apprentissage");
    const dest = (e) => e.objectif === 0 ? `renforce la classe <b>${esc(e.export)}</b>`
      : e.export === state.cat.corps_etranger ? `<b>${esc(e.export)}</b> en attendant`
      : `classe à part <b>${esc(e.export)}</b>`;
    const meter = (e) => e.objectif
      ? `<div class="meter ${e.images >= e.objectif ? "ok" : ""}"><i style="width:${Math.min(100, e.images / e.objectif * 100)}%"></i></div><span class="tiny">${e.images}/${e.objectif}</span>`
      : `<span class="tiny">${e.images}</span>`;
    const statut = (e) => e.statut === "en_attente" ? badge(["Nom en attente", "amber"]) : e.statut === "famille" ? badge(["Famille seule", ""]) : "";
    const pending = l.en_attente.length ? `<div class="pending"><b>Noms en attente de validation</b>
      ${l.en_attente.map((n) => `<div class="pendrow"><span><b>${esc(n.nom)}</b> · ${esc(n.famille_nom)}<span class="tiny"> · proposé par ${esc(n.created_by || "—")}</span></span>
        ${can("noms") ? `<span class="btns"><button class="smallbtn primary" data-nomok="${n.id}">Valider…</button><button class="smallbtn" data-nommerge="${n.id}">Fusionner…</button><button class="smallbtn danger" data-nomdel="${n.id}">Supprimer</button></span>` : ""}</div>`).join("")}</div>` : "";
    $("#learn").innerHTML = (l.images
      ? `<p><b>${l.images}</b> image(s) issues de ${l.alertes} alerte(s) : ${l.positives} d'objets, ${l.negatives} de fausses alertes (exemples négatifs).
         <span class="tiny">Un nouveau nom devient une classe à part à partir de ${l.seuil} images ; avant, ses images entrent dans « ${esc(state.cat.corps_etranger || "Corps étranger")} ».</span></p>
         ${l.par_nom.length ? `<div class="tablewrap"><table class="table"><thead><tr><th>Nom</th><th>Famille</th><th>Images</th><th>À l'entraînement</th></tr></thead><tbody>
         ${l.par_nom.map((e) => `<tr><td><b>${esc(e.nom)}</b> ${statut(e)}<br><span class="tiny">${e.alertes} alerte(s)</span></td><td>${esc(e.famille || "—")}</td><td>${meter(e)}</td><td class="tiny">${dest(e)}</td></tr>`).join("")}
         </tbody></table></div>` : ""}`
      : `<div class="empty">Aucune alerte décidée pour l'instant. Chaque décision d'agent ajoute des exemples ici.</div>`) + pending;
  } catch {}
}

// ================= Catalogue de noms =================
async function refreshCatalogue() { try { state.cat = await api("/api/noms"); } catch {} }
const famName = (id) => (state.cat?.familles || []).find((f) => f.id === id)?.nom || id || "";
const famOpts = () => state.cat.familles.map((f) => ({ v: f.id, l: f.nom }));
const nomOfClass = (classe) => (state.cat?.noms || []).find((n) => n.classe === classe && n.statut === "officiel");
function suggestionText(a) {
  if (!a.suggestion) return "";
  const n = nomOfClass(a.suggestion);
  return `${n ? n.nom : a.suggestion} (${pct(a.suggestion_conf)})`;
}
async function reloadAlerts() {
  (await api("/api/alerts")).forEach((a) => state.alerts.set(a.id, a));
  renderAlerts();
}
async function nameDialog(a) {
  await refreshCatalogue();
  const n0 = a.label_agent ? state.cat.noms.find((n) => n.nom === a.label_agent) : (a.suggestion ? nomOfClass(a.suggestion) : null);
  const fam0 = a.famille_agent || n0?.famille || "";
  const nameOpts = (fam) => [{ v: "", l: fam ? "— Nom précis (facultatif) —" : "— Choisissez d'abord la famille —" },
    ...state.cat.noms.filter((n) => n.famille === fam).map((n) => ({ v: n.nom, l: n.statut === "officiel" ? n.nom : `${n.nom} (en attente)` })),
    { v: "__autre__", l: "Autre (préciser)…" }];
  const sugg = suggestionText(a);
  const v = await ask({
    title: `Confirmer ${a.id} et nommer l'objet`, okLabel: "Confirmer le débris",
    text: (sugg ? `Idée du modèle : ${sugg}. ` : "") + "Choisissez au moins la famille. Le nom précis sert au prochain réentraînement ; un nom tapé librement sera validé par l'administrateur.",
    fields: [
      { name: "famille", label: "Famille", type: "select", value: fam0, options: [{ v: "", l: "— Choisir la famille —" }, ...famOpts()] },
      { name: "nom", label: "Nom précis", type: "select", optional: true, value: n0?.nom || "", options: nameOpts(fam0) },
      { name: "autre", label: "Nouveau nom", optional: true, hidden: true },
    ],
    onRender: (form) => {
      const { famille, nom, autre } = form.elements;
      const sync = () => {
        const on = nom.value === "__autre__";
        autre.closest("label").classList.toggle("hidden", !on);
        autre.required = on;
        if (on) autre.focus();
      };
      famille.onchange = () => { nom.innerHTML = nameOpts(famille.value).map((o) => `<option value="${esc(o.v)}">${esc(o.l)}</option>`).join(""); sync(); };
      nom.onchange = sync;
    },
  });
  if (!v) return;
  const label = v.nom === "__autre__" ? v.autre.trim() : v.nom;
  await decide(a.id, "confirme", label || null, v.famille);
  if (v.nom === "__autre__") toast(`« ${label} » enregistré, en attente de validation par l'administrateur`);
  await refreshCatalogue();
  refreshLearn();
}
async function catalogueAction(d) {
  const n = state.cat.noms.find((x) => String(x.id) === (d.nomok || d.nommerge || d.nomdel));
  try {
    if (d.nomadd) {
      const v = await ask({ title: "Ajouter un nom au catalogue", okLabel: "Ajouter",
        text: "Il sera proposé aux agents dans la famille choisie.",
        fields: [{ name: "famille", label: "Famille", type: "select", options: famOpts() }, { name: "nom", label: "Nom" }],
        submit: (v) => api("/api/noms", { method: "POST", body: JSON.stringify(v) }) });
      if (v) toast(`« ${v.nom} » ajouté`);
    } else if (d.nomok) {
      const v = await ask({ title: "Valider un nouveau nom", okLabel: "Valider",
        text: "Corrigez l'orthographe ou la famille si besoin. Le nom rejoindra la liste proposée aux agents.",
        fields: [{ name: "nom", label: "Nom", value: n.nom }, { name: "famille", label: "Famille", type: "select", value: n.famille, options: famOpts() }],
        submit: (v) => api(`/api/noms/${n.id}`, { method: "PATCH", body: JSON.stringify({ ...v, statut: "officiel" }) }) });
      if (v) toast(`« ${v.nom} » validé`);
    } else if (d.nommerge) {
      const targets = state.cat.noms.filter((x) => x.statut === "officiel")
        .sort((x, y) => (x.famille === n.famille ? 0 : 1) - (y.famille === n.famille ? 0 : 1) || x.nom.localeCompare(y.nom));
      const v = await ask({ title: `Fusionner « ${n.nom} »`, okLabel: "Fusionner",
        text: "Les alertes qui portent ce nom prendront le nom choisi. Utile pour une faute de frappe ou un doublon.",
        fields: [{ name: "vers", label: "Dans le nom", type: "select", options: targets.map((x) => ({ v: x.id, l: `${x.nom} · ${famName(x.famille)}` })) }],
        submit: (v) => api(`/api/noms/${n.id}/fusionner`, { method: "POST", body: JSON.stringify({ vers: Number(v.vers) }) }) });
      if (v) toast(`« ${n.nom} » fusionné`);
    } else if (d.nomdel) {
      await api(`/api/noms/${n.id}`, { method: "DELETE" });
      toast(`« ${n.nom} » supprimé`);
    }
  } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
  await refreshCatalogue();
  await reloadAlerts();
  refreshLearn();
}

// ================= Comptes =================
async function refreshUsers() {
  if (!can("comptes")) return;
  try {
    const users = await api("/api/users");
    $("#users-body").innerHTML = users.map((u) => `<tr><td><b>${esc(u.full_name)}</b></td><td>${esc(u.username)}</td><td>${badge(ROLE[u.role], u.role)}</td>
      <td class="tiny">${esc(u.created_at.replace("T", " ").slice(0, 16))}</td>
      <td><div class="btns"><button class="smallbtn" data-resetpw="${u.id}" data-uname="${esc(u.username)}">Mot de passe</button>
      ${u.id !== state.me.id ? `<button class="smallbtn danger" data-deluser="${u.id}">${state.delUser === String(u.id) ? "Confirmer ?" : "Supprimer"}</button>` : ""}</div></td></tr>`).join("");
  } catch {}
}
$("#user-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = Object.fromEntries(new FormData(e.target));
  try {
    await api("/api/users", { method: "POST", body: JSON.stringify(fd) });
    e.target.reset();
    toast(`Compte « ${fd.username} » créé`);
    refreshUsers();
  } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
});

// ================= Clics =================
document.addEventListener("click", async (e) => {
  const t = e.target.closest("[data-act],[data-name],[data-zoom],[data-live],[data-delcam],[data-recal],[data-goto],[data-resetpw],[data-deluser],[data-nomok],[data-nommerge],[data-nomdel],[data-nomadd]");
  if (!t) return;
  const d = t.dataset;
  if (d.act) decide(d.id, d.act);
  else if (d.name) {
    const a = state.alerts.get(d.name);
    if (a) nameDialog(a);
  } else if (d.nomok || d.nommerge || d.nomdel || d.nomadd) {
    catalogueAction(d);
  } else if (d.zoom) {
    const a = state.alerts.get(d.zoom);
    $("#modal-img").src = t.src;
    $("#modal-cap").innerHTML = a ? `<span>${esc(a.id)} · ${esc(alertName(a))} · ${a.kind === "inconnu" ? "objet inconnu" : pct(a.conf)}</span><span>${esc(a.zone)} · ${esc(a.created_at.replace("T", " "))}</span>` : "";
    $("#modal").classList.remove("hidden");
  } else if (d.live) {
    $("#modal-img").src = t.src;
    $("#modal-cap").textContent = "Flux en direct";
    $("#modal").classList.remove("hidden");
  } else if (d.recal) {
    try { await api(`/api/cameras/${d.recal}/recaler`, { method: "POST" }); toast("Référence en cours de recalage : gardez la piste vide 3 secondes."); } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
  } else if (d.delcam) {
    // Confirmation en deux clics dans la page : confirm() est bloqué par certains navigateurs intégrés.
    if (state.delArmed !== d.delcam) {
      state.delArmed = d.delcam; t.textContent = "Confirmer ?";
      setTimeout(() => { if (state.delArmed === d.delcam) { state.delArmed = null; renderCameras(); } }, 8000);
      return;
    }
    state.delArmed = null;
    try { await api(`/api/cameras/${d.delcam}`, { method: "DELETE" }); toast("Capteur retiré"); } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
    refreshCameras();
  } else if (d.goto) {
    e.preventDefault(); show(d.goto);
  } else if (d.resetpw) {
    const v = await ask({ title: `Nouveau mot de passe pour « ${d.uname} »`, text: "Ses sessions ouvertes seront fermées.",
      fields: [{ name: "password", label: "Nouveau mot de passe (8 caractères minimum)", type: "password" }],
      submit: (v) => api(`/api/users/${d.resetpw}/password`, { method: "POST", body: JSON.stringify(v) }) });
    if (v) toast("Mot de passe réinitialisé");
  } else if (d.deluser) {
    if (state.delUser !== d.deluser) {
      state.delUser = d.deluser; t.textContent = "Confirmer ?";
      setTimeout(() => { if (state.delUser === d.deluser) { state.delUser = null; refreshUsers(); } }, 8000);
      return;
    }
    state.delUser = null;
    try { await api(`/api/users/${d.deluser}`, { method: "DELETE" }); toast("Compte supprimé"); } catch (err) { if (!(err instanceof AuthError)) toast(err.message); }
    refreshUsers();
  }
});
$("#modal-close").onclick = () => { $("#modal").classList.add("hidden"); $("#modal-img").src = ""; };
$("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("#modal-close").onclick(); });

// ================= Analyse d'image =================
$("#img-input").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  $("#img-meta").textContent = "Analyse en cours…";
  try {
    const r = await fetch(`/api/detect?tiles=${$("#img-tiles").value}`, { method: "POST", body, credentials: "same-origin" });
    if (r.status === 401) return showLogin("Session expirée : reconnectez-vous.");
    if (!r.ok) throw new Error((await r.json()).detail);
    const d = await r.json();
    $("#img-result").src = d.image;
    $("#img-result").classList.remove("hidden");
    $("#img-meta").textContent = `${d.detections.length} objet(s) · ${d.latence_ms} ms · ${d.taille[0]}×${d.taille[1]} px`;
    $("#img-dets").innerHTML = d.detections.length
      ? `<table class="table"><thead><tr><th>Objet</th><th>Confiance</th><th>Boîte (px)</th></tr></thead><tbody>${d.detections
          .map((x) => `<tr><td>${esc(x.label)}</td><td>${pct(x.conf)}</td><td class="tiny">${x.x1}, ${x.y1} → ${x.x2}, ${x.y2}</td></tr>`).join("")}</tbody></table>`
      : `<div class="empty">Aucun débris détecté au-dessus du seuil.</div>`;
  } catch (err) { $("#img-meta").textContent = "Erreur : " + err.message; }
});

// ================= Statistiques annuelles =================
const MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
const MOIS_LONG = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre", "novembre", "décembre"];
const dmy = (iso) => (iso ? `${iso.slice(8, 10)}/${iso.slice(5, 7)}/${iso.slice(0, 4)}` : "—");
const plural = (n, one, many) => `${n} ${n > 1 ? many : one}`;

async function renderStats() {
  const year = $("#st-year").value, base = $("#st-base").value;
  const q = `?base=${base}${year ? `&annee=${year}` : ""}`;
  let d;
  try { d = await api(`/api/stats/annee${q}`); } catch (e) { $("#st-body").innerHTML = `<div class="panel"><div class="empty">${esc(e.message)}</div></div>`; return; }
  const years = [...new Set([new Date().getFullYear(), ...d.annees])].sort((a, b) => b - a);
  $("#st-year").innerHTML = years.map((y) => `<option value="${y}" ${y === d.annee ? "selected" : ""}>${y}</option>`).join("");
  $("#st-csv").href = `/api/stats/annee.csv?annee=${d.annee}&base=${base}`;

  const quoi = base === "confirmes" ? "débris confirmés par un agent" : "débris détectés (faux positifs exclus)";
  const periode = d.en_cours ? `année ${d.annee} en cours, au ${dmy(new Date().toISOString())}` : `année ${d.annee}`;
  if (!d.total) {
    $("#st-body").innerHTML = `<div class="panel"><div class="empty">Aucun ${esc(quoi)} pour l'${esc(periode)}.</div></div>`;
    return;
  }
  const t = d.top;
  const evol = d.annee_precedente
    ? (() => { const v = Math.round((d.total - d.annee_precedente) / d.annee_precedente * 100); return `${v > 0 ? "+" : ""}${v} % par rapport à ${d.annee - 1} (${d.annee_precedente})`; })()
    : `pas de données pour ${d.annee - 1}`;
  const hero = t ? `
    <div class="st-hero">
      <div class="st-rank">N° 1</div>
      <div class="st-hero-main">
        <div class="k">Débris le plus rencontré · ${esc(periode)}</div>
        <div class="st-name">${esc(t.nom)}</div>
        <div class="muted">${esc(t.famille_nom)} · ${plural(t.n, "fois", "fois")} sur ${d.total - d.inconnus_non_nommes} débris identifiés (${pct(t.part)})
          · surtout en ${MOIS_LONG[t.mois_pic - 1]} · ${plural(t.urgent, "alerte urgente", "alertes urgentes")}</div>
        ${d.ex_aequo.length ? `<div class="tiny">À égalité avec : ${d.ex_aequo.map(esc).join(", ")}</div>` : ""}
      </div>
      <div class="st-hero-n"><b>${t.n}</b><span>détections</span></div>
    </div>` : `<div class="panel"><div class="empty">Seulement des objets inconnus non nommés cette année : nommez-les depuis la page Alertes.</div></div>`;

  const maxM = Math.max(...d.par_mois, 1);
  const months = d.par_mois.map((n, i) => `<div class="st-col" title="${MOIS_LONG[i]} : ${n}"><span class="n">${n || ""}</span><div class="bar" style="height:${(n / maxM) * 100}%"></div><span class="m">${MOIS[i]}</span></div>`).join("");
  const maxT = d.classement[0]?.n || 1;
  const rows = d.classement.map((x, i) => `<tr class="${i === 0 ? "first" : ""}"><td>${i + 1}</td><td><b>${esc(x.nom)}</b></td><td class="muted">${esc(x.famille_nom)}</td>
    <td><div class="st-barcell"><div class="st-hbar"><span style="width:${(x.n / maxT) * 100}%"></span></div><b>${x.n}</b></div></td><td>${pct(x.part)}</td><td>${x.urgent}</td>
    <td class="muted">${MOIS_LONG[x.mois_pic - 1]}</td><td class="muted">${dmy(x.premier)} → ${dmy(x.dernier)}</td></tr>`).join("");
  const list = (items, key) => { const m = Math.max(...items.map((x) => x.n), 1); return items.map((x) => `<div class="st-li"><span>${esc(x[key])}</span><div class="st-hbar"><span style="width:${(x.n / m) * 100}%"></span></div><b>${x.n}</b></div>`).join("") || `<div class="empty">—</div>`; };
  const ps = d.par_statut;

  $("#st-body").innerHTML = `
    <div class="st-print-title"><b>PisteVision · Bilan ${d.annee}</b><span>${esc(quoi)} · édité le ${new Date().toLocaleDateString("fr-FR")}</span></div>
    ${hero}
    <div class="metrics st-metrics">
      <div class="metric"><div class="k">${base === "confirmes" ? "Débris confirmés" : "Débris détectés"}</div><div class="value">${d.total}</div><div class="tiny">${esc(evol)}</div></div>
      <div class="metric teal"><div class="k">Types différents</div><div class="value">${d.classement.length}</div><div class="tiny">sur l'année</div></div>
      <div class="metric red"><div class="k">Retirés de la piste</div><div class="value">${ps.traite}</div><div class="tiny">${ps.confirme} confirmé(s) en attente de retrait</div></div>
      <div class="metric amber"><div class="k">Encore à vérifier</div><div class="value">${ps.a_verifier}</div><div class="tiny">${plural(d.inconnus_non_nommes, "objet inconnu non nommé", "objets inconnus non nommés")}</div></div>
      <div class="metric"><div class="k">Fausses alertes</div><div class="value">${ps.faux_positif}</div><div class="tiny">non comptées dans le bilan</div></div>
    </div>
    <div class="panel"><div class="ph"><div><h3>Détections par mois</h3><p>${esc(quoi)}</p></div></div><div class="pb"><div class="st-months">${months}</div></div></div>
    <div class="panel"><div class="ph"><div><h3>Classement des débris</h3><p>Du plus rencontré au moins rencontré · nom donné par l'agent s'il a corrigé l'alerte</p></div></div>
      <div class="tablewrap"><table class="table st-table"><thead><tr><th>Rang</th><th>Débris</th><th>Famille</th><th>Nombre</th><th>Part</th><th>Urgentes</th><th>Mois le plus fréquent</th><th>Première → dernière fois</th></tr></thead><tbody>${rows}</tbody></table></div></div>
    <div class="grid2">
      <div class="panel"><div class="ph"><div><h3>Par famille</h3><p>Métal, outil, caoutchouc…</p></div></div><div class="pb">${list(d.par_famille, "nom")}</div></div>
      <div class="panel"><div class="ph"><div><h3>Par zone de la piste</h3><p>Où les débris apparaissent le plus</p></div></div><div class="pb">${list(d.par_zone, "zone")}</div></div>
    </div>`;
}
$("#st-year").addEventListener("change", renderStats);
$("#st-base").addEventListener("change", renderStats);
$("#st-print").addEventListener("click", () => window.print());

// ================= Analyse d'une vidéo =================
document.querySelectorAll("#ana-tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#ana-tabs button").forEach((x) => x.classList.toggle("active", x === b));
  $("#ana-photo").classList.toggle("hidden", b.dataset.mode !== "photo");
  $("#ana-video").classList.toggle("hidden", b.dataset.mode !== "video");
}));

const V = { job: null, timer: null, frames: [], step: 0.5, size: [0, 0], url: null };
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

$("#vid-input").addEventListener("change", (e) => {
  const file = e.target.files[0];
  $("#vid-start").disabled = !file;
  if (!file) return;
  if (V.url) URL.revokeObjectURL(V.url);
  V.url = URL.createObjectURL(file);
  V.frames = [];
  $("#vid-player").src = V.url;
  $("#vid-wrap").classList.remove("hidden");
  $("#vid-hint").classList.add("hidden");
  $("#vid-meta").textContent = `${file.name} · ${(file.size / 1048576).toFixed(1)} Mo`;
  $("#vid-dets").innerHTML = `<div class="empty">Vidéo prête. Cliquez sur « Lancer l'analyse ».</div>`;
  if (!V.loop) { V.loop = true; drawVideoBoxes(); }
});

$("#vid-start").addEventListener("click", async () => {
  const file = $("#vid-input").files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  $("#vid-start").disabled = true;
  $("#vid-progress").classList.remove("hidden");
  $("#vid-cancel").classList.remove("hidden");
  $("#vid-bar").style.width = "0%";
  $("#vid-status").textContent = "Envoi de la vidéo à la station…";
  try {
    const fps = $("#vid-fps").value;
    const r = await fetch(`/api/detect-video?fps=${fps}&tiles=${$("#vid-tiles").value}`, { method: "POST", body, credentials: "same-origin" });
    if (r.status === 401) return showLogin("Session expirée : reconnectez-vous.");
    if (!r.ok) throw new Error((await r.json()).detail);
    V.job = (await r.json()).id;
    V.step = 1 / Number(fps);
    clearInterval(V.timer);
    V.timer = setInterval(pollVideo, 800);
  } catch (err) {
    $("#vid-status").textContent = "Erreur : " + err.message;
    $("#vid-start").disabled = false;
  }
});

$("#vid-cancel").addEventListener("click", async () => {
  if (V.job) await fetch(`/api/detect-video/${V.job}/annuler`, { method: "POST", credentials: "same-origin" });
});

async function pollVideo() {
  try {
    const r = await fetch(`/api/detect-video/${V.job}?cadres=1`, { credentials: "same-origin" });
    if (!r.ok) throw new Error((await r.json()).detail);
    const d = await r.json();
    $("#vid-bar").style.width = `${Math.round(d.progression * 100)}%`;
    if (d.statut === "analyse" || d.statut === "attente") {
      $("#vid-status").textContent = `Analyse en cours : ${Math.round(d.progression * 100)} % · ${d.images_analysees} images · ${d.temps_s} s`;
      return;
    }
    clearInterval(V.timer);
    $("#vid-start").disabled = false;
    $("#vid-cancel").classList.add("hidden");
    if (d.statut === "erreur") { $("#vid-status").textContent = "Erreur : " + d.erreur; return; }
    $("#vid-status").textContent = `${d.statut === "annule" ? "Analyse annulée" : "Analyse terminée"} : ${d.images_analysees} images en ${d.temps_s} s`;
    V.frames = d.cadres || [];
    V.size = d.taille;
    showVideoResult(d);
  } catch (err) {
    clearInterval(V.timer);
    $("#vid-status").textContent = "Erreur : " + err.message;
    $("#vid-start").disabled = false;
  }
}

function showVideoResult(d) {
  const urgent = d.objets.filter((o) => o.urgent).length;
  $("#vid-meta").textContent = `${d.objets.length} débris · ${urgent} sûr(s) à plus de 60 % · vidéo de ${mmss(d.duree_s)} · ${d.taille[0]}×${d.taille[1]} px`;
  $("#vid-hint").classList.remove("hidden");
  $("#vid-dets").innerHTML = d.objets.length
    ? `<div class="vid-list">${d.objets.map((o) => `
        <div class="vid-item" data-t="${o.meilleur_s}">
          <img src="/api/detect-video/${d.id}/${o.n}.jpg" alt="${esc(o.objet)}" loading="lazy">
          <div><div><span class="t">${mmss(o.debut_s)}</span> · <b>${esc(o.objet)}</b>
            ${o.urgent ? '<span class="badge-u">Urgent</span>' : '<span class="badge-w">À vérifier</span>'}</div>
            <div class="tiny">Confiance max ${pct(o.confiance)} · vu sur ${o.vu} image(s) · de ${mmss(o.debut_s)} à ${mmss(o.fin_s)}</div></div>
        </div>`).join("")}</div>`
    : `<div class="empty">Aucun débris détecté au-dessus du seuil dans cette vidéo.</div>`;
  document.querySelectorAll(".vid-item").forEach((el) => el.addEventListener("click", () => {
    const p = $("#vid-player");
    p.currentTime = Number(el.dataset.t);
    p.pause();
    p.scrollIntoView({ behavior: "smooth", block: "center" });
  }));
}

function framesAt(t) {
  // Dernière image analysée avant t, si elle est assez proche (sinon pas de cadre : rien n'était visible)
  let lo = 0, hi = V.frames.length - 1, best = null;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (V.frames[mid].t <= t + 0.05) { best = V.frames[mid]; lo = mid + 1; } else hi = mid - 1;
  }
  return best && t - best.t <= V.step * 1.2 ? best.d : [];
}

function drawVideoBoxes() {
  const p = $("#vid-player"), c = $("#vid-canvas");
  const w = p.clientWidth, h = p.clientHeight;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const vw = p.videoWidth || V.size[0], vh = p.videoHeight || V.size[1];
  if (vw && vh && V.frames.length) {
    const sc = Math.min(w / vw, h / vh), ox = (w - vw * sc) / 2, oy = (h - vh * sc) / 2;
    const kx = vw / (V.size[0] || vw), ky = vh / (V.size[1] || vh);
    ctx.lineWidth = 2;
    ctx.font = "600 12px Segoe UI, Arial, sans-serif";
    for (const [x1, y1, x2, y2, label, conf] of framesAt(p.currentTime)) {
      const X = ox + x1 * kx * sc, Y = oy + y1 * ky * sc, W = (x2 - x1) * kx * sc, H = (y2 - y1) * ky * sc;
      const col = conf >= 0.6 ? "#e5383b" : "#e0702c";
      ctx.strokeStyle = col; ctx.strokeRect(X, Y, W, H);
      const txt = `${label} ${Math.round(conf * 100)} %`, tw = ctx.measureText(txt).width + 8;
      ctx.fillStyle = col; ctx.fillRect(X, Math.max(0, Y - 18), tw, 18);
      ctx.fillStyle = "#fff"; ctx.fillText(txt, X + 4, Math.max(13, Y - 5));
    }
  }
  requestAnimationFrame(drawVideoBoxes);
}

// ================= Notifications =================
let toastTimer;
function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.style.display = "none"), 6000);
}
// Son d'alerte. Le navigateur n'autorise le son qu'après un premier clic sur la page : on prépare
// le lecteur à ce moment-là, puis il sert pour toutes les alertes.
let audioCtx = null;
document.addEventListener("pointerdown", () => {
  try { audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)(); audioCtx.resume(); } catch {}
}, { passive: true });
function beep(urgent) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    audioCtx.resume();
    const t = audioCtx.currentTime + 0.05;
    // Urgent : sirène à deux tons répétée trois fois (≈ 1,5 s). À surveiller : deux notes douces.
    const tones = urgent ? [0, 1, 2].flatMap((i) => [[988, i * 0.5], [740, i * 0.5 + 0.25]]) : [[660, 0], [880, 0.22]];
    for (const [f, t0] of tones) {
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      o.type = urgent ? "square" : "sine";
      o.frequency.value = f;
      const v = urgent ? 0.12 : 0.2;
      g.gain.setValueAtTime(0.0001, t + t0);
      g.gain.exponentialRampToValueAtTime(v, t + t0 + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + t0 + 0.22);
      o.connect(g); g.connect(audioCtx.destination); o.start(t + t0); o.stop(t + t0 + 0.24);
    }
  } catch {}
}

// ================= Données en direct =================
async function refreshCameras() { try { state.cameras = await api("/api/cameras"); renderCameras(); renderRunway(); } catch {} }
async function refreshStats() { try { state.stats = await api("/api/stats"); renderStats(); } catch {} }
async function refreshHealth() {
  try {
    state.health = await api("/api/health");
    $("#model-tag").textContent = state.health.modele ? `Modèle : ${state.health.modele.model}` : "Modèle absent";
    if (!$("#view-system").classList.contains("hidden")) renderSystem();
  } catch {}
}

function stopLive() {
  state.timers.forEach(clearInterval);
  state.timers = [];
  if (state.es) { state.es.close(); state.es = null; }
}

async function startApp() {
  $("#login").classList.add("hidden");
  $("#app").classList.remove("hidden");
  const me = state.me;
  $("#me-name").textContent = me.full_name;
  $("#me-role").outerHTML = `<span id="me-role">${badge(ROLE[me.role], me.role)}</span>`;
  $$("[data-right]").forEach((el) => el.classList.toggle("hidden", !can(el.dataset.right)));
  // Connexion désactivée (sans PV_AUTH=1) : ni compte affiché, ni déconnexion, ni page Comptes.
  $$(".who, [data-view='users']").forEach((el) => el.classList.toggle("hidden", !me.auth));
  $("#cam-url").textContent = `${location.origin}/camera.html`;
  $("#agent-url").textContent = `${location.origin}/agent.html`;
  $("#today").textContent = new Date().toLocaleDateString("fr-FR", { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  if (!$("#src-kind").dataset.ready) { $("#src-kind").onchange(); $("#src-kind").dataset.ready = "1"; }
  show("overview");

  stopLive();
  const [alerts, events, health] = await Promise.all([api("/api/alerts"), api("/api/events"), api("/api/health")]);
  state.alerts.clear();
  alerts.forEach((a) => state.alerts.set(a.id, a));
  state.events = events;
  state.health = health;
  await refreshCatalogue();
  renderAlerts(); renderEvents();
  refreshCameras(); refreshStats(); refreshHealth();
  state.timers.push(setInterval(refreshCameras, 2000), setInterval(refreshHealth, 10000), setInterval(refreshStats, 15000));

  state.sseOk = false;
  const es = new EventSource("/api/stream");
  state.es = es;
  es.addEventListener("hello", () => { state.sseOk = true; $("#conn").textContent = "Connecté au serveur (temps réel)"; $("#conn").className = "conn on"; });
  es.onerror = () => { state.sseOk = false; };
  es.addEventListener("alert", (m) => onAlert(JSON.parse(m.data)));
  es.addEventListener("camera", () => refreshCameras());
  es.addEventListener("event", (m) => { state.events.unshift(JSON.parse(m.data)); state.events = state.events.slice(0, 200); renderEvents(); });
  // Mode de secours : certains tunnels et proxys bloquent le flux temps réel (SSE). On interroge alors le serveur.
  state.timers.push(setInterval(() => { if (!state.sseOk) poll(); }, 3000));
}

function onAlert(a) {
  const old = state.alerts.get(a.id);
  const isNew = !old;
  if (old && old.status === a.status && old.last_seen_at === a.last_seen_at && old.label_agent === a.label_agent && old.prise_par === a.prise_par) return;
  a._new = isNew;
  state.alerts.set(a.id, a);
  renderAlerts();
  refreshStats();
  if (isNew) {
    const what = a.kind === "inconnu" ? "objet inconnu" : (nomOfClass(a.label)?.nom || a.label);
    toast(`${a.level === "urgent" ? "ALERTE URGENTE" : "À surveiller"} ${a.id} : ${what} — ${a.zone}`);
    beep(a.level === "urgent");
  }
  a._new = false;
}

async function poll() {
  try {
    const [alerts, events] = await Promise.all([api("/api/alerts?limit=100"), api("/api/events?limit=60")]);
    alerts.reverse().forEach(onAlert);
    if (events.length && (!state.events.length || events[0].id !== state.events[0].id)) { state.events = events; renderEvents(); }
    $("#conn").textContent = "Connecté au serveur (actualisation toutes les 3 s)";
    $("#conn").className = "conn on";
  } catch (err) {
    if (!(err instanceof AuthError)) { $("#conn").textContent = "Serveur injoignable — nouvel essai…"; $("#conn").className = "conn off"; }
  }
}

setInterval(() => ($("#clock").textContent = new Date().toLocaleTimeString("fr-FR")), 1000);
(async () => {
  try {
    const r = await fetch("/api/me", { credentials: "same-origin" });
    if (!r.ok) return showLogin();
    state.me = await r.json();
    startApp();
  } catch { showLogin("Serveur injoignable."); }
})();
