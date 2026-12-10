/* VisionBench website logic: hardware panel, auto-tune, and the live lab. Talks to the local Python server. */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = (v, d = 1) => (v == null || !isFinite(v) ? "—" : Number(v).toFixed(d));
  const ms = (v) => (v == null || !isFinite(v) ? "—" : `${Number(v).toFixed(v < 10 ? 2 : 1)} ms`);
  const sleep = (t) => new Promise((r) => setTimeout(r, t));

  async function api(path, opts) {
    let res;
    try { res = await fetch(path, opts); } catch { throw new Error("Cannot reach the VisionBench server. Is it still running?"); }
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
    return body;
  }
  function saveJSON(name, obj) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" }));
    a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  // ------------------------------------------------------------------ 3D scene + scroll choreography
  const params = new URLSearchParams(location.search);
  try {
    window.VBScene._info = window.VBScene.start($("#stage"), $("#labels"), { quality: params.get("q") || (params.has("lite") ? "lite" : "") });
    if (params.has("phase")) window.VBScene.setPhase(parseFloat(params.get("phase")));
  } catch (e) {
    document.documentElement.classList.add("no-webgl");
    console.warn("3D scene disabled:", e.message);
  }
  const io = new IntersectionObserver((entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("in")), { threshold: 0.12 });
  $$(".reveal").forEach((el) => io.observe(el));
  const navLinks = $$("[data-nav]");
  const secIO = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + (e.target.id === "tune" ? "hardware" : e.target.id)));
  }), { rootMargin: "-45% 0px -45% 0px" });
  ["pixels", "features", "detect", "hardware", "tune", "lab"].forEach((id) => secIO.observe($("#" + id)));
  const labIO = new IntersectionObserver((entries) => entries.forEach((e) => window.VBScene && window.VBScene.setDim(e.intersectionRatio > 0.18 ? 0.9 : 0)), { threshold: [0, 0.18, 0.4] });
  labIO.observe($("#lab"));
  setInterval(() => {
    const p = window.VBScene ? window.VBScene.state.phase : 0, inLab = window.VBScene && window.VBScene.state.dimTarget > 0.5;
    $("#illus").classList.toggle("off", p > 3.75 || inLab || p < 0.02 && scrollY < 4);
  }, 250);

  // ------------------------------------------------------------------ state
  const S = { health: null, models: null, hw: null, mode: "max", measured: {}, report: null, job: null, tab: "live",
    src: null, dets: [], busy: false, rts: [], conf: 0.3, filter: "", send: "1280", mirror: false, still: false, lastBench: null, lastStress: null, gboxes: null };

  // ------------------------------------------------------------------ status + hardware panel
  async function refreshHealth() {
    try {
      S.health = await api("/api/health");
      const m = S.health.model_loaded, st = $("#status");
      if (m) {
        const prov = (m.providers[0] || "CPU").replace("ExecutionProvider", "");
        if (S.lastModel !== m.model) { S.lastModel = m.model; if (S.src && S.src.kind === "image") detect(); }
        $("#status-text").textContent = `${m.label} · ${prov} · ready`; st.className = "status ready";
        window.VBScene && window.VBScene.setChosen(m.model);
      } else if (S.job || S.serverTuning) { $("#status-text").textContent = "loading model…"; st.className = "status busy"; }
      else { $("#status-text").textContent = "no model · run Auto-tune"; st.className = "status"; }
      $("#tab-battle").hidden = !S.health.gemini.configured;
      renderLadder();
    } catch { $("#status-text").textContent = "server offline"; $("#status").className = "status"; }
  }
  function gpuLine(g) { return `${esc(g.name)}${g.vram_mb ? ` · ${(g.vram_mb / 1024).toFixed(g.vram_mb >= 1024 ? 0 : 1)} GB` : ""}`; }
  function renderDevice(hw) {
    const cpu = hw.cpu, mem = hw.memory, acc = hw.accelerator;
    const rows = [
      ["System", `${esc(hw.os)} · Python ${esc(hw.python)}`],
      ["CPU", `${esc(cpu.brand)}<br><span class="muted">${cpu.physical_cores} cores / ${cpu.logical_cores} threads${cpu.max_mhz ? ` · up to ${(cpu.max_mhz / 1000).toFixed(1)} GHz` : ""}</span>`],
      ["Memory", mem.total_mb ? `${(mem.total_mb / 1024).toFixed(1)} GB <span class="muted">(${(mem.available_mb / 1024).toFixed(1)} GB free)</span>` : "unknown"],
      ["Graphics", hw.gpus.length ? hw.gpus.map(gpuLine).join("<br>") : '<span class="muted">no dedicated GPU detected</span>'],
      ["Will run on", `<b>${esc(acc.label)}</b>`],
    ];
    $("#device").innerHTML = rows.map(([k, v]) => `<div class="row"><span>${k}</span><span>${v}</span></div>`).join("") +
      hw.hints.map((h) => `<div class="tip">Tip: ${esc(h)}</div>`).join("");
  }
  function renderModes(modes) {
    const box = $("#modes"); box.innerHTML = "";
    modes.forEach((m) => {
      const id = m.id, b = document.createElement("button"); b.className = "mode"; b.setAttribute("role", "radio"); b.setAttribute("aria-checked", String(id === S.mode)); b.dataset.mode = id;
      b.innerHTML = `<b>${esc(m.label)}</b><span>${esc(m.text)}</span>`;
      b.onclick = () => { S.mode = id; $$(".mode", box).forEach((x) => x.setAttribute("aria-checked", String(x.dataset.mode === id))); };
      box.appendChild(b);
    });
  }
  function renderLadder() {
    if (!S.models) return;
    const cur = S.health && S.health.model_loaded ? S.health.model_loaded.model : null, maxLog = Math.log10(1 + 99.1);
    $("#ladder tbody").innerHTML = S.models.models.map((m) => {
      const meas = S.measured[m.id];
      const dev = meas ? `<b>${ms(meas)}</b> <span class="muted">· ${num(1000 / meas, 1)} FPS</span>` : `<span class="muted">${m.downloaded ? "downloaded" : `${m.size_mb} MB to download`}</span>`;
      return `<tr class="${m.id === cur ? "chosen" : ""}"><td>${esc(m.label)}${m.id === cur ? '<span class="tag on">LOADED</span>' : ""}</td>
        <td>${m.params_m} M<span class="pbar" style="width:${Math.max(4, 100 * Math.log10(1 + m.params_m) / maxLog)}%"></span></td>
        <td>${m.gflops}</td><td>${m.coco_map}</td><td>${dev}</td>
        <td><button class="use" data-use="${m.id}" ${m.id === cur || S.job ? "disabled" : ""}>Use</button></td></tr>`;
    }).join("");
    $$("[data-use]").forEach((b) => (b.onclick = () => loadModel(b.dataset.use)));
  }
  async function refreshModels() { S.models = await api("/api/models"); if (!$("#modes").children.length) renderModes(S.models.modes); renderLadder(); }

  // ------------------------------------------------------------------ jobs (auto-tune / download)
  function logLine(text, cls = "") {
    const log = $("#tune-log"); log.hidden = false;
    const d = document.createElement("div"); if (cls) d.className = cls; d.textContent = text; log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
  }
  async function followJob(id, title) {
    S.job = id; $("#tune-btn").classList.add("busy"); $("#tune-btn").disabled = true; $("#tune-log").textContent = ""; $("#tune-note").textContent = "";
    const bar = $("#tune-progress"); bar.hidden = false; $("span", bar).style.width = "0%";
    let since = 0, dl = null, final = null; refreshHealth(); renderLadder();
    logLine(title);
    while (true) {
      let j; try { j = await api(`/api/jobs/${id}?since=${since}`); } catch (e) { logLine(e.message, "bad"); break; }
      since = j.next;
      for (const e of j.events) {
        if (e.stage === "download") {
          const pct = e.total ? (100 * e.done) / e.total : 0; $("span", bar).style.width = pct.toFixed(1) + "%";
          const text = `${e.message}… ${(e.done / 2 ** 20).toFixed(0)} / ${(e.total / 2 ** 20).toFixed(0)} MB`;
          if (dl) dl.textContent = text; else dl = logLine(text);
        } else if (e.stage === "sense") { /* shown in the device card */ }
        else { dl = null; logLine(e.message, e.stage === "measure" ? "ok" : e.stage === "error" ? "bad" : ""); if (e.stage === "measure") S.measured[e.model] = e.latency_ms; if (e.stage !== "download") $("span", bar).style.width = "0%"; }
      }
      if (j.status !== "running") { final = j; break; }
      renderLadder();
      await sleep(450);
    }
    S.job = null; $("#tune-btn").classList.remove("busy"); $("#tune-btn").disabled = false; $("span", bar).style.width = "100%";
    if (final && final.status === "done" && final.result && final.result.chosen) {
      S.report = final.result; const c = final.result.chosen;
      $("#tune-note").textContent = `${final.result.mode_label}: ${c.label} (${c.params_m} M parameters) at ${ms(c.latency_ms)} per frame on ${c.providers[0].replace("ExecutionProvider", "")}. ${final.result.note}`;
      for (const s of final.result.steps) S.measured[s.model] = s.latency_ms;
      logLine(`Chosen: ${c.label}`, "ok");
    } else if (final && final.status === "error") $("#tune-note").textContent = "Something went wrong: " + final.error;
    await refreshModels(); await refreshHealth(); updateButtons();
  }
  async function startAutotune() {
    try { const j = await api("/api/autotune", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode: S.mode }) }); followJob(j.id, `Auto-tuning (${S.mode})…`); }
    catch (e) { $("#tune-note").textContent = e.message; }
  }
  async function loadModel(id) {
    try { const j = await api("/api/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: id }) }); followJob(j.id, `Loading ${id}…`); }
    catch (e) { $("#tune-note").textContent = e.message; }
  }
  $("#tune-btn").onclick = startAutotune;
  $("#cta-tune").addEventListener("click", () => setTimeout(() => { if (!S.job && !(S.health && S.health.model_loaded)) startAutotune(); }, 900));

  // ------------------------------------------------------------------ lab: sources
  const view = $("#view"), vctx = view.getContext("2d"), frame = document.createElement("canvas"), fctx = frame.getContext("2d", { willReadFrequently: false });
  const vid = $("#vid"), stageBox = $("#stage-box");
  const showErr = (m) => { const e = $("#err"); e.textContent = m; e.hidden = !m; };
  function stopSource() {
    if (vid.srcObject) { vid.srcObject.getTracks().forEach((t) => t.stop()); vid.srcObject = null; }
    vid.pause(); vid.removeAttribute("src"); vid.load();
    if (S.src && S.src.url) URL.revokeObjectURL(S.src.url);
    S.src = null;
  }
  function clearAll() {
    stopSource(); S.dets = []; S.tracks = []; S.gboxes = null; stageBox.dataset.empty = "true"; $("#hud").hidden = true; $("#play").hidden = true; $("#cmp") && $("#cmp").remove();
    ["#m-lat", "#m-rt", "#m-fps", "#m-cnt"].forEach((s) => ($(s).textContent = "—")); $("#dets").innerHTML = ""; S.rts = []; showErr(""); updateButtons();
  }
  function updateButtons() {
    const has = !!S.src && frame.width > 1, ready = !!(S.health && S.health.model_loaded);
    ["#shot", "#clear"].forEach((s) => ($(s).disabled = !has));
    $("#bench-run").disabled = !(has && ready); $("#stress-run").disabled = !(has && ready); $("#battle-run").disabled = !has;
    $("#play").hidden = !(S.src && S.src.kind === "video");
  }
  function sizeFrame(w, h) {
    const cap = 4096, s = Math.min(1, cap / Math.max(w, h));
    const W = Math.max(1, Math.round(w * s)), H = Math.max(1, Math.round(h * s));
    if (frame.width !== W || frame.height !== H) { frame.width = W; frame.height = H; view.width = W; view.height = H; }
  }
  function openImage(file) {
    clearAll(); const url = URL.createObjectURL(file), img = new Image();
    img.onload = () => { S.src = { kind: "image", url, name: file.name, el: img }; sizeFrame(img.naturalWidth, img.naturalHeight); fctx.drawImage(img, 0, 0, frame.width, frame.height); stageBox.dataset.empty = "false"; hud(file.name); redraw(); updateButtons(); detect(); };
    img.onerror = () => showErr("That image could not be opened.");
    img.src = url;
  }
  function openVideo(file) {
    clearAll(); const url = URL.createObjectURL(file); vid.src = url; vid.loop = true; vid.muted = true;
    vid.onloadedmetadata = () => { S.src = { kind: "video", url, name: file.name, el: vid }; sizeFrame(vid.videoWidth, vid.videoHeight); stageBox.dataset.empty = "false"; hud(file.name); vid.play(); tick(); updateButtons(); };
    vid.onerror = () => showErr("That video could not be opened by this browser.");
  }
  async function openCamera(deviceId) {
    clearAll();
    const q = $("#cam-res").value, size = { max: [4096, 2160], 1080: [1920, 1080], 720: [1280, 720], 480: [640, 480] }[q];
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: size[0] }, height: { ideal: size[1] }, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) } });
      vid.srcObject = stream; vid.loop = false; await vid.play();
      S.src = { kind: "camera", name: "Webcam", el: vid }; S.mirror = $("#mirror").checked;
      sizeFrame(vid.videoWidth, vid.videoHeight); stageBox.dataset.empty = "false"; hud(`Webcam ${vid.videoWidth}×${vid.videoHeight}`); tick(); updateButtons();
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput"), sel = $("#cam-sel");
      sel.hidden = cams.length < 2; sel.innerHTML = cams.map((c, i) => `<option value="${esc(c.deviceId)}">${esc(c.label || "Camera " + (i + 1))}</option>`).join("");
      const cur = stream.getVideoTracks()[0].getSettings().deviceId; if (cur) sel.value = cur;
    } catch (e) {
      showErr(e && e.name === "NotAllowedError" ? "Camera permission was denied. Allow camera access in your browser, then try again." : `Camera could not start: ${e && e.message ? e.message : "unknown error"}`);
    }
  }
  function hud(text) { $("#hud").hidden = false; $("#hud-model").textContent = text; }
  function openFile(file) { if (!file) return; if (file.type.startsWith("video/")) openVideo(file); else if (file.type.startsWith("image/")) openImage(file); else showErr("Choose an image or a video file."); }

  // ------------------------------------------------------------------ lab: drawing and detection
  // Smoothed, animated boxes: each detection is matched to the previous frame's box of the same class (IoU),
  // eases toward its new position, and new boxes play a short 3D scan-in.
  S.tracks = []; let trackId = 0;
  const iou = (a, b) => { const x = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0])), y = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1])), i = x * y; return i / (a[2] * a[3] + b[2] * b[3] - i || 1); };
  function updateTracks(dets) {
    const now = performance.now(), live = S.tracks.filter((t) => !t.dead), used = new Set();
    for (const d of dets) {
      let best = null, bi = 0.25;
      for (const t of live) if (!used.has(t) && t.cls === d.class) { const v = iou(t.target, d.bbox); if (v > bi) { bi = v; best = t; } }
      if (best) { used.add(best); best.target = d.bbox.slice(); best.score = d.score; }
      else S.tracks.push({ id: ++trackId, cls: d.class, score: d.score, box: d.bbox.slice(), target: d.bbox.slice(), born: now, dead: 0 });
    }
    for (const t of live) if (!used.has(t)) t.dead = now;
    kick();
  }
  let lastAnim = performance.now(), animRaf = 0;
  function kick() { if (!animRaf) animRaf = requestAnimationFrame(anim); }
  function anim(now) {
    animRaf = 0; const dt = Math.min(0.1, (now - lastAnim) / 1000); lastAnim = now; let moving = false;
    const k = 1 - Math.exp(-dt * 16);
    for (const t of S.tracks) for (let i = 0; i < 4; i++) { const d = t.target[i] - t.box[i]; if (Math.abs(d) > 0.3) moving = true; t.box[i] += d * k; }
    S.tracks = S.tracks.filter((t) => !t.dead || now - t.dead < 350);
    const animating = S.tracks.some((t) => now - t.born < 900 || t.dead);
    if (S.src) redraw(now);
    if (moving || animating) kick();
  }
  function visible() { const t = S.filter.toLowerCase().split(",").map((s) => s.trim()).filter(Boolean); return S.dets.filter((d) => !t.length || t.some((x) => d.class.toLowerCase().includes(x))); }
  function redraw(now = performance.now()) {
    const W = view.width, H = view.height, mirror = S.src && S.src.kind === "camera" && S.mirror;
    vctx.save(); if (mirror) { vctx.translate(W, 0); vctx.scale(-1, 1); } vctx.drawImage(frame, 0, 0); vctx.restore();
    const lw = Math.max(2, W / 420), fs = Math.max(12, Math.round(W / 70)); vctx.font = `600 ${fs}px ui-monospace, Menlo, Consolas, monospace`; vctx.textBaseline = "top";
    const terms = S.filter.toLowerCase().split(",").map((s) => s.trim()).filter(Boolean);
    const ease = (t) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);
    for (const t of S.tracks) {
      if (terms.length && !terms.some((x) => t.cls.toLowerCase().includes(x))) continue;
      let [x, y, w, h] = t.box; if (mirror) x = W - x - w;
      const age = (now - t.born) / 1000, inT = ease(age / 0.45), fade = t.dead ? 1 - Math.min(1, (now - t.dead) / 350) : 1;
      // scan-in: box unfolds from a flat line (like a plane rotating toward the viewer), with a sweeping light bar
      const tilt = 1 - inT, cy = y + h / 2, hh = h * (0.08 + 0.92 * inT), yy = cy - hh / 2, ww = w * (0.94 + 0.06 * inT), xx = x + (w - ww) / 2;
      vctx.save(); vctx.globalAlpha = fade;
      vctx.shadowColor = "rgba(94,240,212,.85)"; vctx.shadowBlur = lw * (4 + 8 * tilt);
      vctx.fillStyle = `rgba(94,240,212,${0.10 * inT + 0.18 * tilt})`; vctx.fillRect(xx, yy, ww, hh);
      vctx.lineWidth = lw * 0.6; vctx.strokeStyle = "rgba(94,240,212,.55)"; vctx.strokeRect(xx, yy, ww, hh);
      const c = Math.min(ww, hh) * 0.22; vctx.lineWidth = lw * 1.6; vctx.strokeStyle = "#5ef0d4"; vctx.beginPath();
      for (const [px, py, sx, sy] of [[xx, yy, 1, 1], [xx + ww, yy, -1, 1], [xx + ww, yy + hh, -1, -1], [xx, yy + hh, 1, -1]]) { vctx.moveTo(px + sx * c, py); vctx.lineTo(px, py); vctx.lineTo(px, py + sy * c); }
      vctx.stroke();
      if (age < 0.9) { const sy = yy + hh * Math.min(1, age / 0.9); const g = vctx.createLinearGradient(0, sy - hh * 0.18, 0, sy); g.addColorStop(0, "rgba(94,240,212,0)"); g.addColorStop(1, `rgba(180,255,240,${0.55 * (1 - age / 0.9)})`); vctx.fillStyle = g; vctx.fillRect(xx, Math.max(yy, sy - hh * 0.18), ww, Math.min(hh * 0.18, sy - yy)); }
      vctx.shadowBlur = 0;
      const label = `${t.cls} ${Math.round(t.score * 100)}%`, tw = vctx.measureText(label).width + 10, ty = Math.max(0, yy - fs - 8);
      vctx.globalAlpha = fade * inT; vctx.fillStyle = "#5ef0d4"; vctx.fillRect(xx, ty, tw, fs + 8); vctx.fillStyle = "#04110f"; vctx.fillText(label, xx + 5, ty + 4);
      vctx.restore();
    }
    if (S.gboxes && S.tab === "battle") {
      vctx.lineWidth = lw; vctx.setLineDash([lw * 3, lw * 2]); vctx.strokeStyle = "#9d82ff";
      for (const g of S.gboxes) { const [y1, x1, y2, x2] = g.box_2d; vctx.strokeRect((x1 / 1000) * W, (y1 / 1000) * H, ((x2 - x1) / 1000) * W, ((y2 - y1) / 1000) * H); vctx.fillStyle = "#9d82ff"; vctx.fillText(g.label, (x1 / 1000) * W + 4, (y1 / 1000) * H + 4); }
      vctx.setLineDash([]);
    }
  }
  function listDets() {
    const items = visible().slice().sort((a, b) => b.score - a.score).slice(0, 40);
    $("#dets").innerHTML = items.map((d) => `<li><span>${esc(d.class)}</span><i>${Math.round(d.score * 100)}%</i></li>`).join("");
    $("#m-cnt").textContent = String(visible().length);
  }
  async function frameBlob(scale, type = "image/jpeg", q = 0.88) {
    const c = document.createElement("canvas"); c.width = Math.max(1, Math.round(frame.width * scale)); c.height = Math.max(1, Math.round(frame.height * scale));
    c.getContext("2d").drawImage(frame, 0, 0, c.width, c.height);
    return new Promise((r) => c.toBlob(r, type, q));
  }
  function sendScale() { const m = Math.max(frame.width, frame.height); return S.send === "native" ? 1 : Math.min(1, Number(S.send) / m); }
  async function detect() {
    if (S.busy || !S.src) return; S.busy = true;
    try {
      const scale = sendScale(), blob = await frameBlob(scale), t0 = performance.now();
      const res = await api(`/api/detect?conf=${S.conf}`, { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob });
      const rt = performance.now() - t0; S.rts.push(rt); if (S.rts.length > 12) S.rts.shift();
      S.dets = res.detections.map((d) => ({ ...d, bbox: d.bbox.map((v) => v / scale) })); updateTracks(S.dets);
      $("#m-lat").textContent = ms(res.timing_ms.total); $("#m-rt").textContent = ms(rt);
      $("#m-fps").textContent = `${num(1000 / (S.rts.reduce((a, b) => a + b, 0) / S.rts.length), 1)} /s`;
      $("#hud-fps").textContent = `${res.model.label} · ${res.model.providers[0].replace("ExecutionProvider", "")}`;
      const avg = S.rts.reduce((x, y) => x + y, 0) / S.rts.length, tip = $("#speed-tip");
      tip.hidden = !(S.src.kind !== "image" && S.rts.length >= 4 && avg > 200);
      if (!tip.hidden) tip.innerHTML = `Detection updates about ${num(1000 / avg, 1)} times a second with ${esc(res.model.label)}. For smoother video, pick <b>Realtime</b> under “Your device” and auto-tune again, or choose 640 px above.`;
      showErr(""); listDets(); redraw();
    } catch (e) {
      if (/No model is loaded/.test(e.message)) { $("#hud-fps").textContent = "model loading… detection starts automatically"; showErr(""); }
      else showErr(e.message);
      await sleep(700); // back off, then the video/camera loop simply tries again
    }
    finally { S.busy = false; }
  }
  let looping = false;
  function tick() {
    if (looping) return; looping = true;
    const step = () => {
      if (!S.src || S.src.kind === "image") { looping = false; return; }
      if ((vid.readyState >= 2 && !vid.paused || S.src.kind === "camera") && vid.videoWidth) {
        sizeFrame(vid.videoWidth, vid.videoHeight); fctx.drawImage(vid, 0, 0, frame.width, frame.height);
        kick(); if (!S.busy) detect();
      }
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  $("#play").onclick = () => { if (vid.paused) { vid.play(); $("#play").textContent = "⏸"; } else { vid.pause(); $("#play").textContent = "▶"; } };

  // controls
  $("#pick").onclick = $("#pick2").onclick = () => $("#file").click();
  $("#file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };
  $("#cam-btn").onclick = $("#cam-btn2").onclick = () => openCamera();
  $("#cam-sel").onchange = (e) => openCamera(e.target.value);
  $("#cam-res").onchange = () => { if (S.src && S.src.kind === "camera") openCamera($("#cam-sel").value || undefined); };
  $("#mirror").onchange = (e) => { S.mirror = e.target.checked; redraw(); };
  $("#clear").onclick = clearAll;
  $("#shot").onclick = () => view.toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "visionbench-detection.png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); });
  $("#conf").oninput = (e) => { S.conf = Number(e.target.value); $("#conf-out").textContent = S.conf.toFixed(2); if (S.src && S.src.kind === "image") detect(); };
  $("#send").onchange = (e) => (S.send = e.target.value);
  $("#cls").oninput = (e) => { S.filter = e.target.value; listDets(); kick(); };
  ["dragenter", "dragover"].forEach((ev) => stageBox.addEventListener(ev, (e) => { e.preventDefault(); stageBox.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => stageBox.addEventListener(ev, (e) => { e.preventDefault(); stageBox.classList.remove("drag"); }));
  stageBox.addEventListener("drop", (e) => openFile(e.dataTransfer.files[0]));

  // ------------------------------------------------------------------ tabs
  $$("#tabs button").forEach((b) => (b.onclick = () => {
    S.tab = b.dataset.tab; $$("#tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    $$(".pane").forEach((p) => (p.hidden = p.dataset.pane !== S.tab)); showErr(""); redraw();
  }));

  // ------------------------------------------------------------------ benchmark
  $("#runs").oninput = (e) => ($("#runs-out").textContent = e.target.value);
  $("#bench-run").onclick = async () => {
    const btn = $("#bench-run"); btn.disabled = true; btn.textContent = "Measuring…"; showErr("");
    try {
      const blob = await frameBlob(1, "image/jpeg", 0.95);
      const r = await api(`/api/benchmark?runs=${$("#runs").value}`, { method: "POST", headers: { "Content-Type": "image/jpeg" }, body: blob });
      S.lastBench = r; const t = r.total;
      $("#bench-res").hidden = false; $("#b-mean").textContent = ms(t.mean); $("#b-med").textContent = ms(t.median); $("#b-p95").textContent = ms(t.p95); $("#b-fps").textContent = `${num(t.fps, 1)} /s`;
      const stages = [["Preprocess", r.preprocess.median], ["Inference", r.inference.median], ["Postprocess", r.postprocess.median]], top = Math.max(...stages.map((s) => s[1]));
      $("#bench-bars").hidden = false; $("#bench-bars").innerHTML = stages.map(([n, v]) => `<div>${n}<span class="t"><i style="width:${(100 * v) / top}%"></i></span>${ms(v)}</div>`).join("");
      $("#bench-export").hidden = false;
    } catch (e) { showErr(e.message); }
    btn.disabled = false; btn.textContent = "Run benchmark"; updateButtons();
  };
  $("#bench-export").onclick = () => S.lastBench && saveJSON("visionbench-benchmark.json", S.lastBench);

  // ------------------------------------------------------------------ stress test
  api("/api/stress/kinds").then((kinds) => {
    $("#stress-kind").innerHTML = kinds.map((k) => `<option value="${k.id}">${esc(k.label)}</option>`).join("");
    const upd = () => ($("#stress-note").textContent = (kinds.find((k) => k.id === $("#stress-kind").value) || {}).note || ""); $("#stress-kind").onchange = upd; upd();
  }).catch(() => {});
  $("#stress-int").oninput = (e) => ($("#stress-out").textContent = Number(e.target.value).toFixed(2));
  function paintCmp(canvas, src, dets) {
    const c = canvas.getContext("2d"); canvas.width = src.width || src.naturalWidth; canvas.height = src.height || src.naturalHeight; c.drawImage(src, 0, 0);
    const lw = Math.max(2, canvas.width / 400), fs = Math.max(12, Math.round(canvas.width / 60)); c.lineWidth = lw; c.font = `600 ${fs}px ui-monospace, monospace`; c.textBaseline = "top";
    for (const d of dets) { const [x, y, w, h] = d.bbox; c.strokeStyle = "#5ef0d4"; c.strokeRect(x, y, w, h); const t = `${d.class} ${Math.round(d.score * 100)}%`; const tw = c.measureText(t).width + 8; c.fillStyle = "#5ef0d4"; c.fillRect(x, Math.max(0, y - fs - 6), tw, fs + 6); c.fillStyle = "#04110f"; c.fillText(t, x + 4, Math.max(0, y - fs - 6) + 3); }
  }
  $("#stress-run").onclick = async () => {
    const btn = $("#stress-run"); btn.disabled = true; btn.textContent = "Running both…"; showErr("");
    try {
      const fd = new FormData(); fd.append("image", await frameBlob(1, "image/jpeg", 0.95), "frame.jpg");
      fd.append("kind", $("#stress-kind").value); fd.append("intensity", $("#stress-int").value); fd.append("conf", S.conf);
      const r = await api("/api/stress", { method: "POST", body: fd }); S.lastStress = { ...r, changed_image: undefined };
      const sm = r.summary; $("#stress-res").hidden = false;
      $("#s-cnt").textContent = `${sm.count_before} → ${sm.count_after}`;
      $("#s-conf").textContent = sm.mean_confidence_before == null || sm.mean_confidence_after == null ? "—" : `${Math.round(sm.mean_confidence_before * 100)}% → ${Math.round(sm.mean_confidence_after * 100)}%`;
      $("#s-lat").textContent = `${num(sm.latency_before_ms, 0)} → ${num(sm.latency_after_ms, 0)} ms`; $("#stress-export").hidden = false;
      let cmp = $("#cmp"); if (!cmp) { cmp = document.createElement("div"); cmp.id = "cmp"; cmp.className = "cmp"; cmp.innerHTML = '<figure><canvas></canvas><figcaption>Original</figcaption></figure><figure><canvas></canvas><figcaption></figcaption></figure>'; $(".stage-wrap").appendChild(cmp); }
      $$("figcaption", cmp)[1].textContent = `${$("#stress-kind").selectedOptions[0].textContent} · ${Number(r.intensity).toFixed(2)}`;
      const img = new Image(); img.onload = () => { paintCmp($$("canvas", cmp)[0], frame, r.before.detections); paintCmp($$("canvas", cmp)[1], img, r.after.detections); cmp.scrollIntoView({ block: "nearest", behavior: "smooth" }); };
      img.src = r.changed_image;
    } catch (e) { showErr(e.message); }
    btn.disabled = false; btn.textContent = "Compare before / after"; updateButtons();
  };
  $("#stress-export").onclick = () => S.lastStress && saveJSON("visionbench-stress.json", S.lastStress);

  // ------------------------------------------------------------------ optional Gemini battle
  $("#battle-run").onclick = async () => {
    const btn = $("#battle-run"); btn.disabled = true; btn.textContent = "Asking both…"; showErr(""); $("#battle-out").innerHTML = "";
    try {
      const fd = new FormData(); fd.append("image", await frameBlob(1, "image/jpeg", 0.92), "frame.jpg"); fd.append("targets", $("#targets").value);
      const r = await api("/api/gemini", { method: "POST", body: fd }); S.gboxes = r.analysis.boxes; redraw();
      $("#battle-out").innerHTML = `<p class="note">${esc(r.analysis.scene_summary)}</p>` + r.analysis.boxes.map((g) => `<div class="find"><b>${esc(g.label)}</b><span>${esc(g.visual_evidence)}</span></div>`).join("") +
        `<div class="metrics"><div><span>Gemini round trip</span><b>${ms(r.remote_ms)}</b></div><div><span>Local model</span><b>${r.local ? ms(r.local.timing_ms.total) : "—"}</b></div></div><p class="note">${esc(r.note)}</p>`;
    } catch (e) { showErr(e.message); }
    btn.disabled = false; btn.textContent = "Run battle"; updateButtons();
  };

  // ------------------------------------------------------------------ boot
  (async function boot() {
    try {
      const [hw] = await Promise.all([api("/api/hardware"), refreshModels(), refreshHealth()]);
      S.hw = hw; renderDevice(hw);
      // Attach to an auto-tune that the server started at launch, or show the last result
      const last = await api("/api/jobs?kind=autotune").catch(() => null);
      if (last && last.id) {
        if (last.status === "running") { S.serverTuning = true; followJob(last.id, "Auto-tune started at launch…"); }
        else if (last.status === "done" && last.result) {
          S.report = last.result; for (const s of last.result.steps) S.measured[s.model] = s.latency_ms;
          const c = last.result.chosen; $("#tune-note").textContent = `${last.result.mode_label}: ${c.label} (${c.params_m} M parameters) at ${ms(c.latency_ms)} per frame. ${last.result.note}`; renderLadder();
        }
      }
    } catch (e) { $("#device").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
    (function poll() { refreshHealth().finally(() => setTimeout(poll, S.health && S.health.model_loaded && !S.job ? 6000 : 1200)); })();
  })();
})();
