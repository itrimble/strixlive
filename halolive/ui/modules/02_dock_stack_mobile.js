  /* ---- ENGINE Tab Stack & AV Sources Injection ---- */
  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function isEngineTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="engine"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  async function refreshStackAndAv() {
    const wrap = document.getElementById("strix-stack-wrap");
    if (!wrap) return;
    try {
      const [hRes, avRes] = await Promise.all([
        fetch("/health").then((r) => (r.ok ? r.json() : null)).catch(() => null),
        fetch("/v1/local/av/sources").then((r) => (r.ok ? r.json() : null)).catch(() => null),
      ]);
      const kv = document.getElementById("strix-stack-kv");
      if (kv && hRes && hRes.stack) {
        const s = hRes.stack;
        const latInfo = hRes.latency || {};
        const latParts = [];
        if (latInfo.first_audio_ms != null) latParts.push(`turn ${Math.round(latInfo.first_audio_ms)} ms`);
        if (latInfo.tts_ms != null) latParts.push(`tts ${Math.round(latInfo.tts_ms)} ms`);
        if (latInfo.chunk_ms != null) latParts.push(`chunk ${Math.round(latInfo.chunk_ms)} ms`);
        const gpuPct = latInfo.gpu_busy_pct != null ? latInfo.gpu_busy_pct : (hRes.npu ? hRes.npu.gpu_busy_pct : null);
        if (gpuPct != null) latParts.push(`iGPU ${gpuPct}%`);
        const toolsLabel = s.tools || (hRes.tools ? `${hRes.tools.total ?? hRes.tools.builtin ?? 0} tools` : "");
        const mcpLabel = s.mcp || (hRes.tools && Array.isArray(hRes.tools.mcp_servers)
          ? (hRes.tools.mcp_servers.filter((m) => m.connected).map((m) => `${m.name} (${m.tools})`).join(", ") || "None configured")
          : "");
        const order = [
          ["Host", s.host || hRes.hostname],
          ["Latency", latParts.join(" · ") || "waiting for turn"],
          ["Face", s.face],
          ["Voice", s.voice],
          ["Ears", s.ears],
          ["Mind", s.mind],
          ["NPU", s.npu],
          ["Presence", s.presence],
          ["Memory", s.memory],
          ["Motion", s.motion],
          ["Portrait Gen", s.portrait_gen],
          ["Camera", s.camera],
          ["Mic", s.mic],
          ["Tools", toolsLabel],
          ["MCP", mcpLabel],
        ].filter(([, v]) => v);
        kv.innerHTML = order.map(([k, v]) => `<dt>${escHtml(k)}</dt><dd>${escHtml(v)}</dd>`).join("");
      }
      let brDevs = [];
      if (navigator.mediaDevices && typeof navigator.mediaDevices.enumerateDevices === "function") {
        try { brDevs = await navigator.mediaDevices.enumerateDevices(); } catch {}
      }
      const brCams = brDevs.filter((d) => d.kind === "videoinput");
      const brMics = brDevs.filter((d) => d.kind === "audioinput");

      const camSel = document.getElementById("strix-cam-select");
      if (camSel && avRes) {
        const opts = ['<option value="off">Off</option>'];
        (avRes.cameras || []).forEach((c) => {
          opts.push(`<option value="host:${escHtml(c.id)}">Host · ${escHtml(c.label)}</option>`);
        });
        opts.push('<option value="browser:default">Browser · Default camera</option>');
        brCams.forEach((d, idx) => {
          if (!d.deviceId) return;
          opts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Camera " + (idx + 1)))}</option>`);
        });
        camSel.innerHTML = opts.join("");
        const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
        if (browserCamOn) {
          camSel.value = avPrefs.camDeviceId ? `browser:${avPrefs.camDeviceId}` : "browser:default";
        } else if (avRes.active_camera) {
          camSel.value = `host:${avRes.active_camera}`;
        } else {
          camSel.value = "off";
        }
      }

      const micSel = document.getElementById("strix-mic-select");
      if (micSel && avRes) {
        const mopts = ['<option value="browser:default">Browser · Default mic</option>'];
        brMics.forEach((d, idx) => {
          if (!d.deviceId) return;
          mopts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Microphone " + (idx + 1)))}</option>`);
        });
        (avRes.mics || []).forEach((m) => {
          mopts.push(`<option value="host:${escHtml(m.id)}">Host · ${escHtml(m.label)}</option>`);
        });
        micSel.innerHTML = mopts.join("");
        if (avRes.active_mic) {
          micSel.value = `host:${avRes.active_mic}`;
        } else if (avPrefs.micDeviceId) {
          micSel.value = `browser:${avPrefs.micDeviceId}`;
        } else {
          micSel.value = "browser:default";
        }
      }

      const visSel = document.getElementById("strix-vision-select");
      if (visSel && avRes && avRes.vision_source) {
        visSel.value = avRes.vision_source;
      }
      const mirSel = document.getElementById("strix-mirror-select");
      if (mirSel) {
        mirSel.value = avPrefs.mirror === false ? "off" : "on";
      }
    } catch {}
  }

  let stackTimer = null;
  function ensureEngineStackUi() {
    if (!isEngineTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane || document.getElementById("strix-stack-wrap")) return;

    const wrap = document.createElement("div");
    wrap.id = "strix-stack-wrap";
    wrap.innerHTML = `
      <p class="cap">Stack</p>
      <dl class="kv" id="strix-stack-kv"><dt>Status</dt><dd>Loading…</dd></dl>
      <div class="strix-cap-row"><p class="cap">AV Sources</p><div style="display:flex;gap:6px;"><button type="button" class="pip-btn" id="strix-av-test-open">Camera &amp; Mic Test</button><button type="button" class="pip-btn" id="strix-av-refresh">Refresh</button></div></div>
      <div class="strix-av-grid">
        <div class="strix-av-row"><label for="strix-cam-select">Video feed</label><select id="strix-cam-select" class="strix-av-select"></select></div>
        <div class="strix-av-row"><label for="strix-mic-select">Mic feed</label><select id="strix-mic-select" class="strix-av-select"></select></div>
        <div class="strix-av-row"><label for="strix-vision-select">AI Vision</label>
          <select id="strix-vision-select" class="strix-av-select">
            <option value="auto">Auto (active camera)</option>
            <option value="host">Host camera (/dev/video*)</option>
            <option value="browser">Browser camera</option>
          </select>
        </div>
        <div class="strix-av-row"><label for="strix-mirror-select">Mirror</label>
          <select id="strix-mirror-select" class="strix-av-select">
            <option value="on">Mirrored (self-view)</option>
            <option value="off">Normal (unmirrored)</option>
          </select>
        </div>
        <div class="strix-av-row"><label for="strix-vref-file">Voice Ref (.wav)</label>
          <input id="strix-vref-file" type="file" accept=".wav,audio/wav" class="strix-av-select" />
        </div>
      </div>`;

    const note = Array.from(pane.children).find((el) => el.tagName === "P" && el.classList.contains("note"));
    if (note) pane.insertBefore(wrap, note);
    else pane.append(wrap);

    const camSel = wrap.querySelector("#strix-cam-select");
    const micSel = wrap.querySelector("#strix-mic-select");
    const visSel = wrap.querySelector("#strix-vision-select");
    const mirSel = wrap.querySelector("#strix-mirror-select");
    const refBtn = wrap.querySelector("#strix-av-refresh");

    if (mirSel) {
      mirSel.value = avPrefs.mirror === false ? "off" : "on";
      mirSel.addEventListener("change", () => {
        avPrefs.mirror = mirSel.value !== "off";
        saveAvPrefs();
        applyMirror();
      });
    }

    refBtn.addEventListener("click", () => { refreshStackAndAv(); });
    const avTestOpenBtn = wrap.querySelector("#strix-av-test-open");
    if (avTestOpenBtn) {
      avTestOpenBtn.addEventListener("click", () => {
        if (typeof openAccessTab === "function") openAccessTab("av");
      });
    }

    const vrefInp = wrap.querySelector("#strix-vref-file");
    if (vrefInp) {
      vrefInp.addEventListener("change", async () => {
        const f = vrefInp.files && vrefInp.files[0];
        if (!f) return;
        const buf = await f.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = "";
        for (let i = 0; i < bytes.length; i += 0x8000) {
          bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
        }
        const h = await fetch("/health").then((r) => r.json()).catch(() => ({}));
        const ent = (h && h.entity) || "default";
        await fetch("/v1/live/voice_ref", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: ent, wav_b64: btoa(bin) }),
        }).catch(() => {});
        vrefInp.value = "";
        setTimeout(refreshStackAndAv, 200);
      });
    }

    camSel.addEventListener("change", async () => {
      const val = camSel.value || "off";
      const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
      if (val === "off") {
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: "off", browser_cam_active: false }),
        }).catch(() => {});
        localCamActive = false;
        stopLocalStream();
        if (browserCamOn && bCamBtn) bCamBtn.click();
        syncLocalCamVisibility();
      } else if (val.startsWith("host:")) {
        const dev = val.slice(5);
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: dev, vision_source: "host", browser_cam_active: false }),
        }).catch(() => {});
        if (browserCamOn && bCamBtn) bCamBtn.click();
        localCamActive = true;
        localCamHidden = false;
        syncLocalCamVisibility();
        startLocalStream(true);
      } else if (val.startsWith("browser:")) {
        const devId = val.slice(8);
        avPrefs.camDeviceId = devId === "default" ? "" : devId;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ vision_source: "browser", browser_cam_active: true }),
        }).catch(() => {});
        stopLocalStream();
        if (bCamBtn) {
          if (browserCamOn) {
            bCamBtn.click();
            setTimeout(() => bCamBtn.click(), 260);
          } else {
            bCamBtn.click();
          }
        }
      }
      setTimeout(refreshStackAndAv, 200);
    });

    micSel.addEventListener("change", async () => {
      const val = micSel.value || "browser:default";
      const bMicBtn = document.getElementById("bMic");
      if (val.startsWith("host:")) {
        const dev = val.slice(5);
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: dev }),
        }).catch(() => {});
        if (bMicBtn && bMicBtn.classList.contains("on")) bMicBtn.click();
      } else {
        const devId = val.slice(8);
        avPrefs.micDeviceId = devId === "default" ? "" : devId;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: "off" }),
        }).catch(() => {});
        if (bMicBtn && bMicBtn.classList.contains("on")) {
          bMicBtn.click();
          setTimeout(() => bMicBtn.click(), 260);
        }
      }
      setTimeout(refreshStackAndAv, 200);
    });

    visSel.addEventListener("change", async () => {
      await fetch("/v1/local/av/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ vision_source: visSel.value }),
      }).catch(() => {});
      setTimeout(refreshStackAndAv, 150);
    });

    refreshStackAndAv();
  }

  const paneEl = document.getElementById("pane");
  if (paneEl) {
    new MutationObserver(() => {
      if (isEngineTabOpen() && !document.getElementById("strix-stack-wrap")) {
        ensureEngineStackUi();
      }
    }).observe(paneEl, { childList: true });
  }
  const tabsEl = document.getElementById("tabs");
  if (tabsEl) {
    tabsEl.addEventListener("click", () => setTimeout(ensureEngineStackUi, 30));
  }
  ["gear", "bMore"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", () => setTimeout(ensureEngineStackUi, 40));
  });
  new MutationObserver(() => {
    if (isEngineTabOpen()) {
      ensureEngineStackUi();
      if (!stackTimer) stackTimer = setInterval(() => { if (isEngineTabOpen()) refreshStackAndAv(); }, 4000);
    } else if (stackTimer) {
      clearInterval(stackTimer);
      stackTimer = null;
    }
  }).observe(document.body, { attributes: true, attributeFilter: ["class"] });

  /* ---- Automatic Touch / Mobile Adaptation + Collapsible Top Dock ---- */
  function detectTouchUi() {
    const coarse = typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches;
    const uaMob = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "");
    const narrowTouch = (navigator.maxTouchPoints > 0 && window.innerWidth <= 1024) || window.innerWidth <= 820;
    return Boolean(coarse || uaMob || narrowTouch);
  }
  const DOCK_KEY = "strixlive.dock.v1";
  const topRight = document.getElementById("topRight");
  let topDock = document.getElementById("strixTopDock");
  let telPill = document.getElementById("strixTelemetryPill");
  if (topRight && !topDock) {
    topDock = document.createElement("div");
    topDock.id = "strixTopDock";
    telPill = document.createElement("button");
    telPill.id = "strixTelemetryPill";
    telPill.type = "button";
    telPill.innerHTML = '<i class="dot"></i><span>strix · --</span>';

    const dockItems = document.createElement("div");
    dockItems.className = "strix-dock-items";

    const modeBtn = document.createElement("button");
    modeBtn.id = "strixModePill";
    modeBtn.type = "button";
    modeBtn.dataset.mode = "cascade";
    modeBtn.innerHTML = `<i class="mode-dot"></i><span>Cascade</span>`;
    modeBtn.title = "Quick-switch conversational mode: Cascade (81 tools) vs Hangout (low-latency banter)";

    const scrBtn = document.createElement("button");
    scrBtn.id = "strixScreenBtn";
    scrBtn.type = "button";
    scrBtn.textContent = "Screen";
    scrBtn.title = "Share desktop or window frames for AI screen vision";

    const accBtn = document.createElement("button");
    accBtn.id = "strixAccessBtn";
    accBtn.type = "button";
    accBtn.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2.5 4h7M12.5 4h1M2.5 8h2M7.5 8h6M2.5 12h5M10.5 12h3"/><circle cx="11" cy="4" r="1.4"/><circle cx="6" cy="8" r="1.4"/><circle cx="9" cy="12" r="1.4"/></svg><span>Settings</span>`;
    accBtn.title = "Settings — Permissions, Presence, Audio & Video, Connectors, Workspace";

    dockItems.append(modeBtn, scrBtn, accBtn);

    function syncModePill(mode) {
      const m = String(mode || "cascade").toLowerCase();
      modeBtn.dataset.mode = m;
      const lbl = m === "hangout" ? "Hangout" : (m === "omni" ? "Omni" : "Cascade");
      const sp = modeBtn.querySelector("span");
      if (sp) sp.textContent = lbl;
      modeBtn.classList.toggle("hangout", m === "hangout");
      modeBtn.classList.toggle("omni", m === "omni");
    }
    fetch("/v1/capabilities")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => { if (d && d.presence && d.presence.brain_mode) syncModePill(d.presence.brain_mode); })
      .catch(() => {});
    window.addEventListener("strix:presence-updated", (ev) => {
      if (ev && ev.detail && ev.detail.brain_mode) syncModePill(ev.detail.brain_mode);
    });
    modeBtn.addEventListener("click", async () => {
      const cur = modeBtn.dataset.mode || "cascade";
      const next = cur === "cascade" ? "hangout" : "cascade";
      syncModePill(next);
      try {
        await fetch("/v1/capabilities", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ presence: { brain_mode: next } }),
        });
        window.dispatchEvent(new CustomEvent("strix:presence-updated", { detail: { brain_mode: next } }));
      } catch {}
    });

    const dockTog = document.createElement("button");
    dockTog.id = "strixDockToggle";
    dockTog.type = "button";
    dockTog.title = "Collapse / expand toolbar controls";
    dockTog.setAttribute("aria-label", "Collapse or expand top bar controls");
    dockTog.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6.5 3.5L11 8l-4.5 4.5"/></svg>`;

    topDock.append(telPill, dockItems, dockTog);
    const gearEl = document.getElementById("gear");
    if (gearEl && gearEl.parentNode === topRight) {
      topRight.insertBefore(topDock, gearEl);
    } else {
      topRight.insertBefore(topDock, topRight.firstChild);
    }

    let savedDock = null;
    try { savedDock = localStorage.getItem(DOCK_KEY); } catch {}
    let userPinnedDock = savedDock === "expanded";
    const initCollapsed = savedDock === "collapsed" || (savedDock === null && detectTouchUi() && window.innerWidth < 640);
    topDock.classList.toggle("collapsed", initCollapsed);

    dockTog.addEventListener("click", () => {
      const next = !topDock.classList.contains("collapsed");
      userPinnedDock = !next;
      topDock.classList.toggle("collapsed", next);
      try { localStorage.setItem(DOCK_KEY, next ? "collapsed" : "expanded"); } catch {}
    });
    telPill.addEventListener("click", () => {
      if (topDock.classList.contains("collapsed")) {
        userPinnedDock = true;
        topDock.classList.remove("collapsed");
        try { localStorage.setItem(DOCK_KEY, "expanded"); } catch {}
      } else {
        const b = document.getElementById("strixAccessBtn");
        if (b) b.click();
      }
    });
    new MutationObserver(() => {
      if (document.body.dataset.scene === "call" && window.innerWidth < 640 && !userPinnedDock) {
        topDock.classList.add("collapsed");
      }
    }).observe(document.body, { attributes: true, attributeFilter: ["data-scene"] });
  }

  function syncVisualViewport() {
    const vv = window.visualViewport;
    if (!vv) {
      document.documentElement.style.setProperty("--strix-kb-offset", "0px");
      return;
    }
    const raw = Math.max(0, Math.round((window.innerHeight || vv.height) - vv.height - vv.offsetTop));
    const kb = raw >= 80 ? raw : 0;
    document.documentElement.style.setProperty("--strix-kb-offset", `${kb}px`);
  }
  syncVisualViewport();
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", syncVisualViewport);
    window.visualViewport.addEventListener("scroll", syncVisualViewport);
  }
  window.addEventListener("resize", syncVisualViewport);

  function syncTouchMode() {
    const isTouch = detectTouchUi();
    document.documentElement.classList.toggle("strix-touch", isTouch);
    document.body.dataset.strixTouch = isTouch ? "1" : "0";
    const scrBtn = document.getElementById("strixScreenBtn");
    if (scrBtn) {
      const canDisplay = Boolean(navigator.mediaDevices && typeof navigator.mediaDevices.getDisplayMedia === "function");
      scrBtn.hidden = isTouch || !canDisplay;
    }
  }
  syncTouchMode();
  window.addEventListener("resize", syncTouchMode);
  if (typeof window.matchMedia === "function") {
    const mq = window.matchMedia("(pointer: coarse)");
    if (typeof mq.addEventListener === "function") mq.addEventListener("change", syncTouchMode);
  }
  async function updateTelemetryPill() {
    if (!telPill || document.hidden) return;
    try {
      const r = await fetch("/health");
      if (!r.ok) return;
      const h = await r.json();
      const host = h.hostname || (h.stack && String(h.stack.host || "").split(" ")[0]) || "strix";
      const lat = h.latency || {};
      const ms = lat.first_audio_ms != null ? `${Math.round(lat.first_audio_ms)} ms` : (lat.chunk_ms != null ? `${Math.round(lat.chunk_ms)} ms chunk` : "ready");
      const span = telPill.querySelector("span");
      if (span) span.textContent = `${host} · ${ms}`;
      telPill.title = `Host: ${host} | Turn 1st audio: ${lat.first_audio_ms ?? "-"} ms | TTS: ${lat.tts_ms ?? "-"} ms | Video chunk: ${lat.chunk_ms ?? "-"} ms`;
    } catch {}
  }
  if (telPill) {
    updateTelemetryPill();
    setInterval(updateTelemetryPill, 3000);
  }

