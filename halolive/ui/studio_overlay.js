<script>
(() => {
  const KEY = "strixlive.pip.v1";
  const pip = document.getElementById("pip");
  if (!pip || pip.dataset.pipEnhanced) return;
  pip.dataset.pipEnhanced = "1";
  const selfVideo = document.getElementById("selfCam");

  const RATIOS = [
    { label: "1:1", value: 1 },
    { label: "4:3", value: 4 / 3 },
    { label: "16:9", value: 16 / 9 },
  ];
  const PRESETS = [124, 240, 360];

  const localImg = document.createElement("img");
  localImg.id = "pipLocalCam";
  localImg.alt = "Always-on Logitech C922";
  pip.append(localImg);

  const tools = document.createElement("div");
  tools.id = "pip-tools";
  const localToggleBtn = document.createElement("button");
  localToggleBtn.type = "button";
  localToggleBtn.className = "pip-btn";
  localToggleBtn.title = "Hide always-on C922 preview";
  localToggleBtn.textContent = "C922";
  localToggleBtn.hidden = true;
  const ratioBtn = document.createElement("button");
  ratioBtn.type = "button";
  ratioBtn.className = "pip-btn";
  ratioBtn.title = "Cycle camera aspect ratio";
  ratioBtn.textContent = "1:1";
  const mirrorBtn = document.createElement("button");
  mirrorBtn.type = "button";
  mirrorBtn.className = "pip-btn on";
  mirrorBtn.title = "Mirror camera horizontally";
  mirrorBtn.textContent = "⇄";
  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "pip-btn";
  resetBtn.title = "Reset camera position and size";
  resetBtn.textContent = "↺";
  const avGearBtn = document.createElement("button");
  avGearBtn.type = "button";
  avGearBtn.className = "pip-btn";
  avGearBtn.id = "pip-av-gear";
  avGearBtn.title = "Camera & Mic Controls";
  avGearBtn.textContent = "⚙";
  tools.append(localToggleBtn, ratioBtn, mirrorBtn, avGearBtn, resetBtn);

  const grip = document.createElement("div");
  grip.id = "pip-resize";
  grip.title = "Drag to resize camera (hold Shift for free aspect)";
  pip.append(tools, grip);

  let state = null;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && Number.isFinite(parsed.left) && Number.isFinite(parsed.top) && Number.isFinite(parsed.width)) {
        state = parsed;
      }
    }
  } catch {}

  function ratioIndex() {
    const r = (state && Number(state.ratio)) || 1;
    let best = 0, diff = 99;
    RATIOS.forEach((item, idx) => {
      const d = Math.abs(item.value - r);
      if (d < diff) { diff = d; best = idx; }
    });
    return best;
  }

  function clampState(s) {
    const margin = 12;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    const mobile = vw <= 860 || document.documentElement.classList.contains("strix-touch");
    const minTop = mobile ? 62 : margin;
    const minBottom = mobile ? 84 : margin;
    const maxWCap = mobile && vw <= 860 ? Math.min(260, vw - margin * 2) : Math.min(640, vw - margin * 2);
    const w = Math.max(84, Math.min(Math.max(84, maxWCap), Math.round(s.width)));
    const ratio = Number(s.ratio) > 0.2 ? Number(s.ratio) : 1;
    let h = Number.isFinite(s.height) ? Math.round(s.height) : Math.round(w / ratio);
    const maxHCap = Math.max(72, vh - minTop - minBottom);
    h = Math.max(72, Math.min(Math.min(640, maxHCap), h));
    const left = Math.max(margin, Math.min(vw - w - margin, Math.round(s.left)));
    const top = Math.max(minTop, Math.min(Math.max(minTop, vh - h - minBottom), Math.round(s.top)));
    return { left, top, width: w, height: h, ratio };
  }

  function render(save = false) {
    if (!state) {
      pip.classList.remove("pip-custom");
      pip.style.left = "";
      pip.style.top = "";
      pip.style.width = "";
      pip.style.height = "";
      ratioBtn.textContent = "1:1";
      if (save) {
        try { localStorage.removeItem(KEY); } catch {}
      }
      return;
    }
    state = clampState(state);
    pip.classList.add("pip-custom");
    pip.style.left = state.left + "px";
    pip.style.top = state.top + "px";
    pip.style.width = state.width + "px";
    pip.style.height = state.height + "px";
    ratioBtn.textContent = RATIOS[ratioIndex()].label;
    if (save) {
      try { localStorage.setItem(KEY, JSON.stringify(state)); } catch {}
    }
  }

  function ensureCustomState() {
    if (state) return state;
    const rect = pip.getBoundingClientRect();
    const w = rect.width > 0 ? rect.width : 124;
    const h = rect.height > 0 ? rect.height : w;
    state = {
      left: rect.width > 0 ? rect.left : (window.innerWidth - w - 32),
      top: rect.height > 0 ? rect.top : (window.innerHeight - h - 30),
      width: w,
      height: h,
      ratio: w / Math.max(1, h),
    };
    return state;
  }

  let drag = null;
  pip.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("#pip-tools")) return;
    const isResize = e.target === grip || Boolean(e.target.closest("#pip-resize"));
    const hadCustomState = Boolean(state);
    const cur = { ...ensureCustomState() };
    drag = {
      mode: isResize ? "resize" : "move",
      id: e.pointerId,
      sx: e.clientX,
      sy: e.clientY,
      base: cur,
      hadCustomState,
      moved: false,
    };
    pip.classList.add("pip-dragging");
    try { pip.setPointerCapture(e.pointerId); } catch {}
    e.preventDefault();
  });

  pip.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    const dx = e.clientX - drag.sx;
    const dy = e.clientY - drag.sy;
    if (Math.hypot(dx, dy) > 3) drag.moved = true;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 720;
    if (drag.mode === "move") {
      state = {
        ...drag.base,
        left: drag.base.left + dx,
        top: drag.base.top + dy,
      };
    } else {
      const ratio = drag.base.ratio || 1;
      const maxW = Math.min(640, vw - drag.base.left - 12);
      const maxH = Math.min(640, vh - drag.base.top - 12);
      if (e.shiftKey) {
        const w = Math.max(96, Math.min(maxW, drag.base.width + dx));
        const h = Math.max(72, Math.min(maxH, drag.base.height + dy));
        state = { ...drag.base, width: w, height: h, ratio: w / h };
      } else {
        const delta = Math.abs(dx) >= Math.abs(dy) ? dx : dy * ratio;
        let w = Math.max(96, Math.min(maxW, drag.base.width + delta));
        let h = w / ratio;
        if (h > maxH) { h = maxH; w = h * ratio; }
        state = { ...drag.base, width: w, height: h, ratio };
      }
    }
    render(false);
  });

  function endDrag(e) {
    if (!drag || e.pointerId !== drag.id) return;
    pip.classList.remove("pip-dragging");
    try { pip.releasePointerCapture(e.pointerId); } catch {}
    if (drag.moved) {
      render(true);
    } else {
      if (!drag.hadCustomState) state = null;
      if (document.documentElement.classList.contains("strix-touch") || (window.innerWidth || 1280) <= 860) {
        pip.classList.toggle("pip-tools-open");
      }
    }
    drag = null;
  }
  pip.addEventListener("pointerup", endDrag);
  pip.addEventListener("pointercancel", endDrag);
  document.addEventListener("pointerdown", (e) => {
    if (!pip.contains(e.target)) pip.classList.remove("pip-tools-open");
  });

  pip.addEventListener("dblclick", (e) => {
    if (e.target.closest("#pip-tools") || e.target === grip) return;
    const cur = ensureCustomState();
    const nextW = PRESETS.find((p) => p > cur.width + 20) || PRESETS[0];
    const ratio = cur.ratio || 1;
    const nextH = Math.round(nextW / ratio);
    const dw = nextW - cur.width;
    const dh = nextH - cur.height;
    state = {
      left: cur.left - dw,
      top: cur.top - dh,
      width: nextW,
      height: nextH,
      ratio,
    };
    render(true);
  });

  ratioBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const cur = ensureCustomState();
    const next = RATIOS[(ratioIndex() + 1) % RATIOS.length];
    const nextH = Math.round(cur.width / next.value);
    state = {
      ...cur,
      top: cur.top - (nextH - cur.height),
      height: nextH,
      ratio: next.value,
    };
    render(true);
  });

  resetBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    state = null;
    render(true);
  });

  let localCamActive = false;
  let localCamHidden = false;
  let localStreamOn = false;
  let localRetryTimer = null;
  const AV_KEY = "strixlive.av.v1";
  let avPrefs = {
    camDeviceId: "",
    micDeviceId: "",
    speakerId: "",
    speakerVolume: 1.0,
    mirror: true,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    camBrightness: 100,
    camContrast: 100,
    camSaturation: 100,
  };
  try {
    const rawAv = localStorage.getItem(AV_KEY);
    if (rawAv) avPrefs = { ...avPrefs, ...JSON.parse(rawAv) };
  } catch {}
  function saveAvPrefs() {
    try { localStorage.setItem(AV_KEY, JSON.stringify(avPrefs)); } catch {}
  }
  function cssCamFilter() {
    const b = Number(avPrefs.camBrightness ?? 100);
    const c = Number(avPrefs.camContrast ?? 100);
    const s = Number(avPrefs.camSaturation ?? 100);
    if (b === 100 && c === 100 && s === 100) return "";
    return `brightness(${b}%) contrast(${c}%) saturate(${s}%)`;
  }
  function applyVideoFilters() {
    const f = cssCamFilter();
    if (selfVideo) selfVideo.style.filter = f;
    const brPrev = document.getElementById("strixAvBrVideo");
    if (brPrev) brPrev.style.filter = f;
  }
  function applyMirror() {
    const on = avPrefs.mirror !== false;
    pip.classList.toggle("pip-mirrored", on);
    pip.classList.toggle("pip-unmirrored", !on);
    mirrorBtn.classList.toggle("on", on);
    const msel = document.getElementById("strix-mirror-select");
    if (msel) msel.value = on ? "on" : "off";
    const avStage = document.getElementById("strixAvVideoStage");
    if (avStage) avStage.classList.toggle("mirrored", on);
  }
  mirrorBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    avPrefs.mirror = avPrefs.mirror === false;
    saveAvPrefs();
    applyMirror();
  });
  avGearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (typeof openAccessTab === "function") openAccessTab("av");
  });
  applyMirror();
  applyVideoFilters();

  if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function" && !navigator.mediaDevices.__strixWrapped) {
    const origGum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = (constraints) => {
      const next = constraints && typeof constraints === "object" ? { ...constraints } : {};
      if (next.video && avPrefs.camDeviceId) {
        next.video = typeof next.video === "object"
          ? { ...next.video, deviceId: { ideal: avPrefs.camDeviceId } }
          : { deviceId: { ideal: avPrefs.camDeviceId } };
      }
      if (next.audio) {
        const audioObj = typeof next.audio === "object" ? { ...next.audio } : {};
        if (avPrefs.micDeviceId && !audioObj.deviceId) {
          audioObj.deviceId = { ideal: avPrefs.micDeviceId };
        }
        if (audioObj.echoCancellation === undefined) audioObj.echoCancellation = avPrefs.echoCancellation !== false;
        if (audioObj.noiseSuppression === undefined) audioObj.noiseSuppression = avPrefs.noiseSuppression !== false;
        if (audioObj.autoGainControl === undefined) audioObj.autoGainControl = avPrefs.autoGainControl !== false;
        next.audio = audioObj;
      }
      return origGum(next);
    };
    navigator.mediaDevices.__strixWrapped = true;
  }

  function startLocalStream(force = false) {
    if (localRetryTimer) {
      clearTimeout(localRetryTimer);
      localRetryTimer = null;
    }
    if (localStreamOn && !force) return;
    localStreamOn = true;
    localImg.src = "/v1/local/camera.mjpg?t=" + Date.now();
  }

  function stopLocalStream() {
    if (localRetryTimer) {
      clearTimeout(localRetryTimer);
      localRetryTimer = null;
    }
    localStreamOn = false;
    localImg.removeAttribute("src");
  }

  localImg.addEventListener("error", () => {
    if (!localStreamOn) return;
    localStreamOn = false;
    localImg.removeAttribute("src");
    localRetryTimer = setTimeout(syncLocalCamVisibility, 1500);
  });

  function syncLocalCamVisibility() {
    const inCall = document.body.dataset.scene === "call";
    const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
    if (localCamActive && inCall && !browserCamOn && !localCamHidden) {
      localImg.style.display = "block";
      if (selfVideo) selfVideo.style.display = "none";
      if (pip.hidden) pip.hidden = false;
      localToggleBtn.hidden = false;
      localToggleBtn.textContent = "C922";
      startLocalStream();
    } else {
      stopLocalStream();
      localImg.style.display = "none";
      if (selfVideo) selfVideo.style.display = "";
      localToggleBtn.hidden = !localCamActive;
      if (localCamActive && localCamHidden && inCall && !browserCamOn && !pip.hidden) {
        pip.hidden = true;
      }
    }
  }

  localToggleBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    localCamHidden = !localCamHidden;
    syncLocalCamVisibility();
  });

  fetch("/v1/local/camera/status")
    .then((r) => (r.ok ? r.json() : null))
    .then((st) => {
      if (st && st.active) {
        localCamActive = true;
        syncLocalCamVisibility();
      }
    })
    .catch(() => {});

  window.addEventListener("beforeunload", stopLocalStream);
  window.addEventListener("resize", () => { if (state) render(false); });
  new MutationObserver(() => {
    syncLocalCamVisibility();
    if (!pip.hidden && state) render(false);
  }).observe(pip, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(() => {
    syncLocalCamVisibility();
  }).observe(document.body, { attributes: true, attributeFilter: ["data-scene"] });
  if (selfVideo) {
    let lastBrowserCam = Boolean(selfVideo.srcObject);
    const onSelfCamChange = () => {
      const nowOn = Boolean(selfVideo.srcObject);
      if (nowOn !== lastBrowserCam) {
        lastBrowserCam = nowOn;
        fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ browser_cam_active: nowOn }),
        }).catch(() => {});
      }
      syncLocalCamVisibility();
    };
    new MutationObserver(onSelfCamChange).observe(selfVideo, {
      attributes: true,
      attributeFilter: ["srcObject"],
    });
    selfVideo.addEventListener("loadedmetadata", onSelfCamChange);
    selfVideo.addEventListener("emptied", onSelfCamChange);
  }
  const bCamBtn = document.getElementById("bCam");
  if (bCamBtn) {
    bCamBtn.addEventListener("click", () => {
      if (localCamActive) localCamHidden = false;
      setTimeout(syncLocalCamVisibility, 180);
    });
  }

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

    const scrBtn = document.createElement("button");
    scrBtn.id = "strixScreenBtn";
    scrBtn.type = "button";
    scrBtn.textContent = "Screen";
    scrBtn.title = "Share desktop or window frames for AI screen vision";

    const accBtn = document.createElement("button");
    accBtn.id = "strixAccessBtn";
    accBtn.type = "button";
    accBtn.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2.5 4h7M12.5 4h1M2.5 8h2M7.5 8h6M2.5 12h5M10.5 12h3"/><circle cx="11" cy="4" r="1.4"/><circle cx="6" cy="8" r="1.4"/><circle cx="9" cy="12" r="1.4"/></svg><span>Settings</span>`;
    accBtn.title = "Settings — Permissions, Audio & Video, Connectors, Workspace";

    dockItems.append(scrBtn, accBtn);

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

  /* ---- MEMORY Tab + MOTION v2 Studio Controls ---- */
  function activeSlugFromDom() {
    const h = document.getElementById("tag");
    const txt = (h && h.textContent) || "";
    const slug = txt.split("·")[0].trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "");
    return slug || "";
  }

  function ensureMemoryTabButton() {
    const tabs = document.getElementById("tabs");
    if (!tabs) return null;
    let btn = tabs.querySelector('[data-tab="memory"]');
    if (!btn) {
      btn = document.createElement("button");
      btn.dataset.tab = "memory";
      btn.textContent = "Memory";
      const mindBtn = tabs.querySelector('[data-tab="mind"]');
      if (mindBtn && mindBtn.nextSibling) tabs.insertBefore(btn, mindBtn.nextSibling);
      else tabs.append(btn);
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        tabs.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("on", b === btn));
        renderMemoryTab();
      });
    }
    btn.hidden = document.body.dataset.scene !== "call";
    return btn;
  }

  function isMemoryTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="memory"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  function isMotionTabOpen() {
    const btn = document.querySelector('#tabs [data-tab="motion"]');
    return Boolean(document.body.classList.contains("drawer") && btn && btn.classList.contains("on"));
  }

  let memSearchTimer = null;
  let memLastQuery = "";
  let memLastCat = "all";

  async function renderMemoryTab(query = memLastQuery) {
    if (!isMemoryTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane) return;
    memLastQuery = query;
    let wrap = document.getElementById("strix-mem-wrap");
    if (!wrap) {
      pane.innerHTML = '<div id="strix-mem-wrap"><p class="note">Loading memories…</p></div>';
      wrap = document.getElementById("strix-mem-wrap");
    }
    try {
      const h = await fetch("/health").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      const ent = encodeURIComponent(h.entity || activeSlugFromDom() || "default");
      const q = encodeURIComponent(query || "");
      const ov = await fetch(`/v1/memory/overview?entity=${ent}&q=${q}`).then((r) => r.json());
      const st = ov.settings || {};
      const emb = ov.embedder || {};
      const items = (ov.items || []).filter((it) => {
        if (memLastCat === "all") return true;
        if (memLastCat === "avatar") return it.scope && it.scope !== "shared";
        return it.category === memLastCat;
      });
      const episodes = ov.episodes || [];
      const privOn = Boolean(st.session_private);
      const autoOn = st.auto_memory_enabled !== false;

      wrap.innerHTML = `
        <div class="strix-cap-row"><p class="cap">Memory</p><span class="strix-mem-badge">${escHtml(emb.enabled ? `${emb.model} ${emb.dim || 768}d` : "FTS5")}</span></div>
        <div class="strix-mem-bar">
          <button type="button" class="pip-btn ${privOn ? "on" : ""}" id="strix-mem-priv">${privOn ? "Private call: ON" : "Don't remember call"}</button>
          <button type="button" class="pip-btn ${autoOn ? "on" : ""}" id="strix-mem-auto">${autoOn ? "Auto-learn: ON" : "Auto-learn: OFF"}</button>
          <button type="button" class="pip-btn" id="strix-mem-sum">Summarize now</button>
        </div>
        <input id="strix-mem-q" class="strix-mem-search" placeholder="Semantic + FTS search memories & past calls…" value="${escHtml(memLastQuery)}" />
        <div class="strix-mem-bar">
          ${[["all", "All"], ["personal", "About me"], ["preference", "Prefs"], ["person_place", "People & places"], ["project", "Projects"], ["avatar", "Shared w/ avatar"]].map(([k, lbl]) =>
            `<button type="button" class="pip-btn ${memLastCat === k ? "on" : ""}" data-mcat="${k}">${lbl}</button>`
          ).join("")}
        </div>
        <div class="strix-av-grid" style="margin-bottom:14px">
          <input id="strix-mem-new-k" class="strix-av-select" style="height:32px" placeholder="Fact key (e.g. favorite_drink)" />
          <input id="strix-mem-new-v" class="strix-av-select" style="height:32px" placeholder="Fact value" />
          <div class="strix-mem-bar" style="margin:0">
            <select id="strix-mem-new-s" class="strix-av-select" style="width:auto;height:30px"><option value="shared">Shared (all avatars)</option><option value="avatar">Avatar-only</option></select>
            <button type="button" class="pip-btn on" id="strix-mem-add" style="height:30px;padding:0 12px">Save fact</button>
          </div>
        </div>
        <p class="cap">Saved Facts (${items.length})</p>
        ${items.length ? items.map((it) => `
          <div class="strix-mem-item" data-fid="${it.id}">
            <div class="strix-mem-head"><strong>${escHtml(it.key)}</strong><div class="strix-mem-actions">
              <button type="button" class="pip-btn" data-fedit="${it.id}" data-fkey="${escHtml(it.key)}" data-fval="${escHtml(it.value)}">Edit</button>
              <button type="button" class="pip-btn" data-fdel="${it.id}">Del</button>
            </div></div>
            <div class="strix-mem-val">${escHtml(it.value)}</div>
            <div class="strix-mem-meta">${escHtml(it.category)} · ${escHtml(it.scope)} · ${escHtml(it.age || "")}</div>
          </div>`).join("") : '<p class="note">No matching facts yet.</p>'}
        <p class="cap" style="margin-top:16px">Our Conversations (${episodes.length})</p>
        ${episodes.length ? episodes.map((ep) => `
          <div class="strix-mem-item" data-eid="${ep.id}">
            <div class="strix-mem-head"><strong>${escHtml((ep.started_at || "").slice(0, 10))} · ${escHtml(ep.age || "")}</strong>
              <button type="button" class="pip-btn" data-edel="${ep.id}">Del</button>
            </div>
            <div class="strix-mem-val">${escHtml(ep.summary)}</div>
            ${ep.open_loops ? `<div class="strix-mem-meta">Open loop: ${escHtml(ep.open_loops)}</div>` : ""}
          </div>`).join("") : '<p class="note">No saved conversation summaries yet.</p>'}
      `;

      const qInput = wrap.querySelector("#strix-mem-q");
      if (qInput) {
        qInput.addEventListener("input", () => {
          clearTimeout(memSearchTimer);
          memSearchTimer = setTimeout(() => renderMemoryTab(qInput.value), 240);
        });
      }
      wrap.querySelectorAll("[data-mcat]").forEach((b) => b.addEventListener("click", () => {
        memLastCat = b.dataset.mcat || "all";
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelector("#strix-mem-priv")?.addEventListener("click", async () => {
        await fetch("/v1/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_private: !privOn }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-auto")?.addEventListener("click", async () => {
        await fetch("/v1/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ auto_memory_enabled: !autoOn }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-sum")?.addEventListener("click", async () => {
        await fetch("/v1/memory/episodes/summarize", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({}) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelector("#strix-mem-add")?.addEventListener("click", async () => {
        const k = (wrap.querySelector("#strix-mem-new-k")?.value || "").trim();
        const v = (wrap.querySelector("#strix-mem-new-v")?.value || "").trim();
        const sc = wrap.querySelector("#strix-mem-new-s")?.value || "shared";
        if (!k || !v) return;
        await fetch("/v1/memory/facts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: k, value: v, scope: sc }) });
        renderMemoryTab(memLastQuery);
      });
      wrap.querySelectorAll("[data-fdel]").forEach((b) => b.addEventListener("click", async () => {
        await fetch("/v1/memory/facts/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: Number(b.dataset.fdel) }) });
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelectorAll("[data-fedit]").forEach((b) => b.addEventListener("click", async () => {
        const nextVal = window.prompt(`Update "${b.dataset.fkey}":`, b.dataset.fval || "");
        if (nextVal == null || !nextVal.trim()) return;
        await fetch("/v1/memory/facts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: b.dataset.fkey, value: nextVal.trim() }) });
        renderMemoryTab(memLastQuery);
      }));
      wrap.querySelectorAll("[data-edel]").forEach((b) => b.addEventListener("click", async () => {
        await fetch("/v1/memory/episodes/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: Number(b.dataset.edel) }) });
        renderMemoryTab(memLastQuery);
      }));
    } catch {}
  }

  async function ensureMotionV2Ui(focusClip = "") {
    if (!isMotionTabOpen()) return;
    const pane = document.getElementById("pane");
    if (!pane || document.getElementById("strix-mv2-wrap")) return;
    const wrap = document.createElement("div");
    wrap.id = "strix-mv2-wrap";
    wrap.className = "strix-mv2-box";
    wrap.innerHTML = `<p class="cap">Motion Forge v2 (LivePortrait)</p><p class="note">Loading studio v2…</p>`;
    pane.append(wrap);
    try {
      const h = await fetch("/health").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      const ent = encodeURIComponent(h.entity || activeSlugFromDom() || "default");
      const st = await fetch(`/v1/motion/v2/status?entity=${ent}`).then((r) => r.json());
      const perfs = st.performances || [];
      const clips = st.clips || [];
      const clipChoices = ["wink", "nod", "head-shake", "smile", "laugh", "idle-warm", "idle-breath", "idle-curious", "idle-think", "idle-smug", "idle-amped"];
      wrap.innerHTML = `
        <p class="cap">Motion Forge v2 (${st.liveportrait_ready ? "LivePortrait Ready" : "LivePortrait Offline"})</p>
        <div class="strix-av-grid">
          <div class="strix-av-row"><label>Renderer</label><select id="mv2-renderer" class="strix-av-select">
            <option value="liveportrait" ${st.liveportrait_ready ? "selected" : ""}>LivePortrait (Performance)</option>
            <option value="ltx">LTX-Video (Prompt I2V)</option>
          </select></div>
          <div class="strix-av-row"><label for="mv2-clip">Clip</label><select id="mv2-clip" class="strix-av-select">
            ${clipChoices.map((c) => `<option value="${c}">${c}</option>`).join("")}
          </select></div>
          <div class="strix-av-row"><label for="mv2-perf">Driving</label><select id="mv2-perf" class="strix-av-select">
            ${perfs.length ? perfs.map((p) => `<option value="${escHtml(p.id)}">${escHtml(p.category)} · ${escHtml(p.title || p.id)}</option>`).join("") : '<option value="">Default bundled performance</option>'}
          </select></div>
          <div class="strix-av-row"><label for="mv2-mult">Intensity</label><input id="mv2-mult" type="range" min="0.4" max="1.6" step="0.1" value="1.0" style="width:100%" /></div>
        </div>
        <div class="strix-mem-bar">
          <button type="button" class="pip-btn on" id="mv2-render">Render Clip</button>
          <button type="button" class="pip-btn" id="mv2-rollback">Rollback LTX</button>
          <span class="strix-mem-badge" id="mv2-status">${clips.length} clips · ${perfs.length} performances</span>
        </div>
        <div class="strix-av-row strix-take"><label for="mv2-variant">Compare</label>
          <select id="mv2-variant" class="strix-av-select"></select>
          <button type="button" class="pip-btn" id="mv2-use" disabled>Use take</button>
        </div>
        <div class="strix-mv2-compare" id="mv2-compare"></div>
      `;

      const clip = wrap.querySelector("#mv2-clip");
      const compare = wrap.querySelector("#mv2-variant");
      const use = wrap.querySelector("#mv2-use");
      const badge = wrap.querySelector("#mv2-status");
      if (clipChoices.includes(focusClip)) clip.value = focusClip;

      function updateCompare() {
        const cid = clip.value;
        const info = clips.find((c) => c.id === cid) || {};
        const comp = wrap.querySelector("#mv2-compare");
        const variant = compare.value;
        use.disabled = true;
        badge.textContent = clips.length + " clips · " + perfs.length + " performances";
        const ts = Date.now();
        const video = (id, kind, label) => {
          const params = new URLSearchParams({ entity: st.entity, clip: id, kind, t: ts });
          return `<div class="strix-mv2-card">
            <video muted playsinline preload="auto" src="/v1/motion/v2/preview?${params}"></video>
            <small>${escHtml(label)}</small></div>`;
        };
        const current = info.id
          ? video(cid, "active", "Active · " + (info.variant || info.renderer || "ltx"))
          : '<small>No active clip</small>';
        // Each saved take is already addressable by its clip__variant basename.
        const other = variant ? video(cid + "__" + variant, "active", variant)
          : info.has_rollback ? video(cid, "rollback", "Previous LTX") : "";
        comp.innerHTML = current + other;
        const pair = Array.from(comp.querySelectorAll("video"));
        function replay() {
          if (!comp.contains(pair[0])) return;
          for (const v of pair) {
            v.currentTime = 0;
            v.play().catch(() => {});
          }
        }
        // Restart together even if the resting frames occur at different times.
        for (const v of pair) {
          v.addEventListener("loadeddata", () => {
            if (!comp.contains(v) || !pair.every((p) => p.readyState >= 2)) return;
            use.disabled = !variant || variant === info.variant;
            replay();
          }, { once: true });
          v.addEventListener("ended", () => { if (pair.every((p) => p.ended)) replay(); });
          v.addEventListener("error", () => {
            if (!comp.contains(v)) return;
            use.disabled = true;
            badge.textContent = "Preview unavailable";
          });
        }
      }
      function loadTakes() {
        const info = clips.find((c) => c.id === clip.value) || {};
        // Default the driver to the selected gesture. A saved preview never rerenders it.
        const performance = perfs.find((p) => p.clip_id === clip.value);
        if (performance) wrap.querySelector("#mv2-perf").value = performance.id;
        const items = (info.variants || []).filter((v) => v.variant !== info.variant);
        compare.replaceChildren(new Option(info.has_rollback ? "Previous LTX" : "Choose a saved take", ""));
        for (const item of items) compare.add(new Option(item.variant, item.variant));
        compare.disabled = !items.length;
        wrap.querySelector("#mv2-rollback").disabled = !info.has_rollback;
        updateCompare();
      }
      clip.addEventListener("change", loadTakes);
      compare.addEventListener("change", updateCompare);
      use.addEventListener("click", async () => {
        const cid = clip.value;
        const variant = compare.value;
        if (!variant || use.disabled) return;
        const controls = Array.from(wrap.querySelectorAll("button,select,input")).filter((c) => !c.disabled);
        controls.forEach((c) => { c.disabled = true; });
        badge.textContent = "Switching…";
        const res = await fetch("/v1/motion/v2/select_variant", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: st.entity, clip_id: cid, variant }),
        }).then((r) => r.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (!res.ok) {
          badge.textContent = res.error || "Could not switch take";
          controls.forEach((c) => { c.disabled = false; });
        } else if (wrap.isConnected) {
          wrap.remove();
          ensureMotionV2Ui(cid);
        }
      });
      loadTakes();
      wrap.querySelector("#mv2-render")?.addEventListener("click", async () => {
        const badge = wrap.querySelector("#mv2-status");
        if (badge) badge.textContent = "Rendering…";
        const res = await fetch("/v1/motion/v2/render", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            entity: st.entity,
            clip_id: wrap.querySelector("#mv2-clip")?.value || "wink",
            renderer: wrap.querySelector("#mv2-renderer")?.value || "liveportrait",
            performance_id: wrap.querySelector("#mv2-perf")?.value || "",
            driving_multiplier: Number(wrap.querySelector("#mv2-mult")?.value || 1.0),
          }),
        }).then((r) => r.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (badge) badge.textContent = res.ok ? `Rendered ${res.frames}f (${res.elapsed_s}s)` : `Error: ${res.error || "failed"}`;
        if (res.ok) {
          wrap.remove();
          ensureMotionV2Ui(clip.value);
        }
      });
      wrap.querySelector("#mv2-rollback")?.addEventListener("click", async () => {
        const cid = wrap.querySelector("#mv2-clip")?.value || "wink";
        const res = await fetch("/v1/motion/v2/rollback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entity: st.entity, clip_id: cid }),
        }).then((r) => r.json()).catch(() => ({ ok: false }));
        const badge = wrap.querySelector("#mv2-status");
        if (badge) badge.textContent = res.ok ? `Rolled back ${cid}` : `No LTX rollback for ${cid}`;
        if (res.ok && wrap.isConnected) { wrap.remove(); ensureMotionV2Ui(cid); }
      });
    } catch {}
  }

  ensureMemoryTabButton();
  if (paneEl) {
    new MutationObserver(() => {
      ensureMemoryTabButton();
      if (isMemoryTabOpen() && !document.getElementById("strix-mem-wrap")) renderMemoryTab();
      if (isMotionTabOpen() && !document.getElementById("strix-mv2-wrap")) ensureMotionV2Ui();
    }).observe(paneEl, { childList: true });
  }
  new MutationObserver(() => { ensureMemoryTabButton(); }).observe(document.body, { attributes: true, attributeFilter: ["data-scene", "class"] });
  if (tabsEl) {
    tabsEl.addEventListener("click", () => setTimeout(() => {
      ensureMemoryTabButton();
      if (isMemoryTabOpen()) renderMemoryTab();
      if (isMotionTabOpen()) ensureMotionV2Ui();
    }, 35));
  }

  if (!pip.hidden && state) render(false);

  /* ---- Settings Modal, Narration Card & Interactive Approvals ---- */
  const CHEVRON_SVG = `<svg class="strix-chev" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5L10.5 8 6 12.5"/></svg>`;
  const SEARCH_SVG = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14"/></svg>`;

  function navIconSvg(tab) {
    const icons = {
      permissions: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 1.5l5 2v4c0 3.2-2.1 5.6-5 6.8-2.9-1.2-5-3.6-5-6.8v-4l5-2z"/></svg>`,
      voice: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M8 2.2v11.6M4.5 5v6M11.5 4.2v7.6M1.8 7v2M14.2 6.5v3"/></svg>`,
      av: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><rect x="1.8" y="4" width="8.8" height="8" rx="1.6"/><path d="M10.6 6.7l3.6-2v6.6l-3.6-2V6.7z"/></svg>`,
      connectors: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4.5v-2M10 4.5v-2M4.5 4.5h7v2.8a3.5 3.5 0 0 1-7 0V4.5zM8 10.8V14"/></svg>`,
      folders: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M2 4.2h4.4l1.4 1.4H14v6.7H2V4.2z"/></svg>`,
      tutor: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M2.5 3.2h4.6c.5 0 .9.4.9.9v8.7c-.6-.5-1.4-.8-2.2-.8H2.5V3.2zM13.5 3.2H8.9c-.5 0-.9.4-.9.9v8.7c.6-.5 1.4-.8 2.2-.8h3.3V3.2z"/></svg>`,
      agents: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3.2 4.5L6.5 8l-3.3 3.5M8.2 11.5h4.6"/></svg>`,
    };
    return icons[tab] || icons.connectors;
  }

  function connIconSvg(id) {
    const tiles = {
      outlook: ["#0a66c2", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><rect x="3.5" y="5.5" width="17" height="13" rx="2.2" stroke="#fff" stroke-width="1.8"/><path d="M4.5 7l7.5 5.5L19.5 7" stroke="#fff" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`],
      mac_bridge: ["#1f2937", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><rect x="3.5" y="5" width="17" height="11.5" rx="2" stroke="#f8fafc" stroke-width="1.7"/><path d="M8.5 19.5h7M12 16.5v3" stroke="#93c5fd" stroke-width="1.8" stroke-linecap="round"/></svg>`],
      gmail: ["#dc2626", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M4.5 7.5v9a1.5 1.5 0 001.5 1.5h12a1.5 1.5 0 001.5-1.5v-9L12 13 4.5 7.5z" fill="rgba(255,255,255,.16)" stroke="#fff" stroke-width="1.7" stroke-linejoin="round"/><path d="M4.5 7.5L12 13l7.5-5.5" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/></svg>`],
      reminders: ["#2563eb", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><circle cx="7" cy="8" r="1.3" fill="#fff"/><circle cx="7" cy="12" r="1.3" fill="#fff"/><circle cx="7" cy="16" r="1.3" fill="#fff"/><path d="M10.5 8h7M10.5 12h7M10.5 16h7" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/></svg>`],
      imessage: ["#16a34a", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M12 5C7.6 5 4 7.9 4 11.4c0 2 1.2 3.8 3 4.9l-.8 3.1 3.3-1.7c.8.2 1.6.3 2.5.3 4.4 0 8-2.9 8-6.6S16.4 5 12 5z" fill="#fff"/></svg>`],
      brave: ["#ea580c", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M12 3.8l6 2.5-1 7.2c-.4 2.8-2.4 5-5 6.4-2.6-1.4-4.6-3.6-5-6.4l-1-7.2 6-2.5z" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/><path d="M9.5 11.2l2.5 2 2.5-2" stroke="#fff" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>`],
      exa: ["#1d4ed8", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M12 4l6.8 14H5.2L12 4z" stroke="#fff" stroke-width="1.8" stroke-linejoin="round"/><path d="M9 13h6" stroke="#93c5fd" stroke-width="1.7" stroke-linecap="round"/></svg>`],
      tavily: ["#0f766e", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><circle cx="11" cy="11" r="5.5" stroke="#fff" stroke-width="1.8"/><path d="M15.2 15.2L19.5 19.5" stroke="#5eead4" stroke-width="2" stroke-linecap="round"/></svg>`],
      serper: ["#4f46e5", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M5 12h14M12 5a9.5 9.5 0 010 14M12 5a9.5 9.5 0 000 14" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/><circle cx="12" cy="12" r="7.2" stroke="#fff" stroke-width="1.7"/></svg>`],
      firecrawl: ["#b45309", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M12.5 4c2.8 2.6 4.5 5.4 4.5 8.2A5 5 0 117 12.2c0-1.6.7-3.1 1.7-4.5.3 1.7 1.1 2.7 2.1 3.1.2-2.4.7-4.7 1.7-6.8z" fill="#fde68a"/></svg>`],
      ddgs_fallback: ["#c2410c", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><circle cx="12" cy="12" r="7.5" stroke="#fff" stroke-width="1.8"/><path d="M9.5 10.5a2.5 2.5 0 015 0c0 1.4-2.5 2-2.5 3.5" stroke="#fde68a" stroke-width="1.8" stroke-linecap="round"/><circle cx="12" cy="16.5" r="1" fill="#fff"/></svg>`],
      notion: ["#18181b", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><rect x="4.5" y="4.5" width="15" height="15" rx="2.6" fill="#ffffff"/><path d="M8.5 16.2V7.8h1.9l3.7 5.6V7.8h1.7v8.4h-1.8l-3.8-5.7v5.7H8.5z" fill="#18181b"/></svg>`],
      obsidian: ["#5b21b6", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M12.2 3.5l5.3 4.1 1.4 7.3-4.6 5.6-6.2-2.1-2-6.9 6.1-8z" fill="#a78bfa" stroke="#ede9fe" stroke-width="1.4" stroke-linejoin="round"/><path d="M12.2 3.5l1.6 8.3 5.1 3.1M13.8 11.8l.5 8.7M8.1 18.4l5.7-6.6" stroke="#4c1d95" stroke-width="1.3"/></svg>`],
      shared_brain: ["#18181b", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M9 5.5A3.5 3.5 0 005.5 9v6A3.5 3.5 0 009 18.5h1V5.5H9zM15 5.5h-1v13h1a3.5 3.5 0 003.5-3.5V9A3.5 3.5 0 0015 5.5z" stroke="#f4f4f5" stroke-width="1.7"/><circle cx="8.5" cy="10" r="1" fill="#f97316"/><circle cx="15.5" cy="14" r="1" fill="#38bdf8"/></svg>`],
      github: ["#18181b", `<svg viewBox="0 0 24 24" width="20" height="20" fill="#ffffff"><path d="M12 3a9 9 0 00-2.84 17.54c.45.08.62-.2.62-.43v-1.5c-2.52.55-3.05-1.08-3.05-1.08-.41-1.04-1-1.32-1-1.32-.82-.56.06-.55.06-.55.9.06 1.38.93 1.38.93.8 1.38 2.1.98 2.62.75.08-.58.31-.98.57-1.2-2.01-.23-4.12-1-4.12-4.46 0-.99.35-1.8.93-2.43-.09-.23-.4-1.15.09-2.4 0 0 .76-.24 2.48.93a8.6 8.6 0 014.52 0c1.72-1.17 2.48-.93 2.48-.93.49 1.25.18 2.17.09 2.4.58.63.93 1.44.93 2.43 0 3.47-2.12 4.23-4.14 4.45.32.28.61.83.61 1.67v2.48c0 .24.16.52.62.43A9 9 0 0012 3z"/></svg>`],
      huggingface: ["#ca8a04", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><circle cx="12" cy="12" r="7.5" fill="#fef08a"/><circle cx="9.6" cy="10.2" r="1.1" fill="#18181b"/><circle cx="14.4" cy="10.2" r="1.1" fill="#18181b"/><path d="M9 13.8c.9 1.2 2 1.7 3 1.7s2.1-.5 3-1.7" stroke="#18181b" stroke-width="1.6" stroke-linecap="round"/></svg>`],
      cua_driver: ["#0369a1", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M6.5 4.5l11 6.8-5.1 1.3-2.1 5.1-3.8-13.2z" fill="#fff"/></svg>`],
      fleet_machines: ["#047857", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><rect x="4" y="5" width="16" height="5" rx="1.2" stroke="#fff" stroke-width="1.6"/><rect x="4" y="14" width="16" height="5" rx="1.2" stroke="#fff" stroke-width="1.6"/><circle cx="7.5" cy="7.5" r=".9" fill="#6ee7b7"/><circle cx="7.5" cy="16.5" r=".9" fill="#6ee7b7"/></svg>`],
      coding_agents: ["#27272a", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><path d="M6 8l4 4-4 4M12 16h6" stroke="#f4f4f5" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>`],
      vbd_voice: ["#7c3aed", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><rect x="9.5" y="4.5" width="5" height="9" rx="2.5" stroke="#fff" stroke-width="1.7"/><path d="M6.5 11.5a5.5 5.5 0 0011 0M12 17v2.8" stroke="#fff" stroke-width="1.7" stroke-linecap="round"/></svg>`],
      tailscale: ["#1e293b", `<svg viewBox="0 0 24 24" width="20" height="20" fill="#94a3b8"><circle cx="7.5" cy="7.5" r="1.4"/><circle cx="12" cy="7.5" r="1.4" fill="#fff"/><circle cx="16.5" cy="7.5" r="1.4"/><circle cx="7.5" cy="12" r="1.4" fill="#fff"/><circle cx="12" cy="12" r="1.4" fill="#fff"/><circle cx="16.5" cy="12" r="1.4" fill="#fff"/><circle cx="7.5" cy="16.5" r="1.4"/><circle cx="12" cy="16.5" r="1.4" fill="#fff"/><circle cx="16.5" cy="16.5" r="1.4"/></svg>`],
    };
    const [bg, svg] = tiles[id] || ["#27272a", `<svg viewBox="0 0 24 24" width="20" height="20" fill="none"><circle cx="12" cy="12" r="6" stroke="#e4e4e7" stroke-width="1.8"/></svg>`];
    return `<div class="strix-conn-ico" style="background:${bg}">${svg}</div>`;
  }

  let accModal = document.getElementById("strixAccessModal");
  if (!accModal) {
    let sideCollapsed = false;
    try { sideCollapsed = localStorage.getItem("strixlive.side.v1") === "1"; } catch {}
    accModal = document.createElement("div");
    accModal.id = "strixAccessModal";
    accModal.hidden = true;
    accModal.innerHTML = `<div class="strix-acc-shell${sideCollapsed ? " side-collapsed" : ""}" id="strixAccShell" role="dialog" aria-label="StrixLive Settings">
      <div class="strix-acc-side">
        <div class="strix-side-head">
          <span class="strix-side-title">Settings</span>
          <button type="button" id="strixSideToggle" title="Collapse / expand sidebar" aria-label="Collapse or expand settings sidebar">
            <svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M10 3.5L5.5 8 10 12.5"/></svg>
          </button>
        </div>
        <input class="strix-acc-search" id="strixAccSearch" placeholder="Search settings...">
        <div class="strix-acc-sec">App</div>
        <button class="strix-acc-nav on" data-acc-tab="permissions" title="Permissions">${navIconSvg("permissions")}<span>Permissions</span></button>
        <button class="strix-acc-nav" data-acc-tab="av" title="Audio & Video">${navIconSvg("av")}<span>Audio &amp; Video</span></button>
        <button class="strix-acc-nav" data-acc-tab="voice" title="Voice & Narration">${navIconSvg("voice")}<span>Voice &amp; Narration</span></button>
        <div class="strix-acc-sec">Integrations</div>
        <button class="strix-acc-nav" data-acc-tab="connectors" title="Connectors">${navIconSvg("connectors")}<span>Connectors</span></button>
        <div class="strix-acc-sec">Workspace</div>
        <button class="strix-acc-nav" data-acc-tab="folders" title="Shared Folders">${navIconSvg("folders")}<span>Shared Folders</span></button>
        <button class="strix-acc-nav" data-acc-tab="tutor" title="Tutor Mode">${navIconSvg("tutor")}<span>Tutor Mode</span></button>
        <button class="strix-acc-nav" data-acc-tab="agents" title="Coding Agents">${navIconSvg("agents")}<span>Coding Agents</span></button>
      </div>
      <div class="strix-acc-main" id="strixAccMain"></div>
    </div>`;
    document.body.append(accModal);
    const sideTog = document.getElementById("strixSideToggle");
    const shellEl = document.getElementById("strixAccShell");
    if (sideTog && shellEl) {
      sideTog.addEventListener("click", () => {
        const next = !shellEl.classList.contains("side-collapsed");
        shellEl.classList.toggle("side-collapsed", next);
        try { localStorage.setItem("strixlive.side.v1", next ? "1" : "0"); } catch {}
      });
    }
  }

  let stageCard = document.getElementById("strixStageCard");
  if (!stageCard) {
    stageCard = document.createElement("aside");
    stageCard.id = "strixStageCard";
    stageCard.hidden = true;
    stageCard.innerHTML = `<div class="strix-stage-head">
      <span class="strix-stage-kind" id="strixStageKind">NOTE</span>
      <strong id="strixStageTitle" style="flex:1;font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Stage Card</strong>
      <button type="button" class="strix-acc-close" id="strixStageClose" title="Hide card">&times;</button>
    </div>
    <div class="strix-stage-body" id="strixStageBody"></div>
    <div class="strix-stage-foot" id="strixStageFoot"></div>`;
    document.body.append(stageCard);
  }

  let aprToast = document.getElementById("strixApprovalToast");
  if (!aprToast) {
    aprToast = document.createElement("div");
    aprToast.id = "strixApprovalToast";
    aprToast.hidden = true;
    document.body.append(aprToast);
  }

  let curAccTab = "permissions";
  let accFilter = "";
  let capCache = null;
  let connCache = null;
  let curConnCat = "all";
  let connFilter = "";
  let connTestOut = {};
  let openSetupId = "";
  let outlookDev = null;
  let outlookAuthUrlVal = "";
  let bashConfirmPending = false;
  let avTestState = {
    camStream: null,
    micStream: null,
    camGen: 0,
    micGen: 0,
    ctrlTab: "image",
    fitMode: "contain",
    ctx: null,
    analyser: null,
    raf: 0,
    rec: null,
    recTimer: 0,
    recCdTimer: 0,
    recAudio: null,
    chimeTimer: 0,
    camCtrlTimer: 0,
    camCtrls: [],
    camDevice: "",
  };

  function stopCamPreview() {
    avTestState.camGen += 1;
    if (avTestState.camCtrlTimer) { clearTimeout(avTestState.camCtrlTimer); avTestState.camCtrlTimer = 0; }
    if (avTestState.camStream) {
      try { avTestState.camStream.getTracks().forEach((t) => t.stop()); } catch {}
      avTestState.camStream = null;
    }
    const brVid = document.getElementById("strixAvBrVideo");
    if (brVid) { try { brVid.srcObject = null; } catch {} }
    const hostImg = document.getElementById("strixAvHostImg");
    if (hostImg) hostImg.removeAttribute("src");
  }

  function stopMicMonitor() {
    avTestState.micGen += 1;
    if (avTestState.raf) { cancelAnimationFrame(avTestState.raf); avTestState.raf = 0; }
    if (avTestState.recTimer) { clearTimeout(avTestState.recTimer); avTestState.recTimer = 0; }
    if (avTestState.recCdTimer) { clearInterval(avTestState.recCdTimer); avTestState.recCdTimer = 0; }
    if (avTestState.rec && avTestState.rec.state !== "inactive") {
      try { avTestState.rec.stop(); } catch {}
    }
    avTestState.rec = null;
    if (avTestState.recAudio) {
      try { avTestState.recAudio.pause(); avTestState.recAudio.src = ""; } catch {}
      avTestState.recAudio = null;
    }
    if (avTestState.micStream) {
      try { avTestState.micStream.getTracks().forEach((t) => t.stop()); } catch {}
      avTestState.micStream = null;
    }
    if (avTestState.ctx) {
      try { avTestState.ctx.close(); } catch {}
      avTestState.ctx = null;
      avTestState.analyser = null;
    }
  }

  function stopAvTestStreams() {
    if (avTestState.chimeTimer) { clearInterval(avTestState.chimeTimer); avTestState.chimeTimer = 0; }
    stopCamPreview();
    stopMicMonitor();
  }
  window.addEventListener("beforeunload", stopAvTestStreams);

  function openAccessTab(tabName) {
    if (!accModal) return;
    if (curAccTab === "av" && tabName !== "av") stopAvTestStreams();
    curAccTab = tabName || "permissions";
    accModal.querySelectorAll("[data-acc-tab]").forEach((b) => b.classList.toggle("on", b.dataset.accTab === curAccTab));
    capCache = null;
    accModal.hidden = false;
    renderAccessModal();
  }

  function ringSvg(enabled, total) {
    const r = 27;
    const c = 2 * Math.PI * r;
    const pct = total > 0 ? Math.max(0, Math.min(1, enabled / total)) : 0;
    const off = c * (1 - pct);
    return `<div class="strix-ring">
      <svg width="68" height="68" viewBox="0 0 68 68">
        <circle cx="34" cy="34" r="${r}" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="6"></circle>
        <circle cx="34" cy="34" r="${r}" fill="none" stroke="#10b981" stroke-width="6" stroke-linecap="round"
          stroke-dasharray="${c.toFixed(1)}" stroke-dashoffset="${off.toFixed(1)}"></circle>
      </svg>
      <div class="strix-ring-txt">${enabled}/${total}<small>Enabled</small></div>
    </div>`;
  }

  function pillClass(val) {
    if (val === true || val === "enabled" || val === "allow" || val === "index" || val === "connected") return "ok";
    if (val === "ready") return "ready";
    if (val === "ask" || val === "read_only" || val === "needs_auth" || val === "warning" || val === "needs_setup") return "warn";
    return "off";
  }

  function filterMatch(text) {
    if (!accFilter) return true;
    return String(text || "").toLowerCase().includes(accFilter);
  }

  async function postCaps(patch) {
    const r = await fetch("/v1/capabilities", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (r.ok) capCache = await r.json();
    await renderAccessModal();
  }

  async function renderAccessModal() {
    const main = document.getElementById("strixAccMain");
    if (!main) return;
    if (!capCache) {
      capCache = await fetch("/v1/capabilities").then((r) => (r.ok ? r.json() : null)).catch(() => null);
    }
    const caps = capCache || { enabled_count: 0, total_count: 6, permissions: {}, search_providers: {}, exhausted_search: {}, shared_folders: [], mcp_policies: {}, narration: {}, keys: {}, mcp: { servers: [] } };
    const perms = caps.permissions || {};
    const searchP = caps.search_providers || {};
    const exhaustedSearch = caps.exhausted_search || {};
    const keys = caps.keys || {};
    const titles = {
      permissions: "Permissions",
      av: "Audio & Video Test",
      connectors: "Connectors",
      folders: "Shared Folders & Project RAG",
      tutor: "Tutor Mode (Any Subject)",
      agents: "Coding-Agent Worktree Dispatcher",
      voice: "Voice Control & Plain-English Narration",
    };

    const subs = {
      folders: "Index approved local folders into private SQLite FTS5 project search (read-only)",
      tutor: "Generate structured lessons, speaker notes, and interactive quizzes on any topic",
      agents: "Launch Claude Code or Codex tasks inside isolated git worktrees",
      voice: "Configure plain-English stage cards, dictation bridge, wake word, and backchannels",
    };

    let bodyHtml = "";
    if (curAccTab === "connectors") {
      bodyHtml += `<div class="strix-acc-top strix-acc-top-conn">
        <div class="strix-acc-title-wrap">
          <h2>Connectors</h2>
          <p class="strix-acc-sub">Manage API keys, Notion &amp; Obsidian knowledgebases, Outlook, search engines, and MCP policies</p>
        </div>
        <div class="strix-conn-actions">
          <button type="button" class="strix-btn-dark" id="strixMcpReloadBtn">Reload MCP</button>
          <button type="button" class="strix-btn-dark" id="strixConnRefresh">Refresh</button>
          <button type="button" class="strix-btn-white" id="strixConnAddBtn">Add</button>
        </div>
        <button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button>
      </div>`;
    } else if (curAccTab === "av") {
      bodyHtml += `<div class="strix-acc-top">
        <div>
          <h2>Audio &amp; Video</h2>
          <p class="strix-acc-sub">Test your camera, microphone, and speakers and tune hardware image controls</p>
        </div>
        <button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button>
      </div>`;
    } else if (curAccTab === "voice") {
      const nar = caps.narration || {};
      const narOn = [nar.plain_english_card, nar.vbd_voice_bridge, nar.ambient_wake_mode, nar.backchannel_pass].filter(Boolean).length;
      bodyHtml += `<div class="strix-acc-top">
        <div>
          <h2>${escHtml(titles.voice)}</h2>
          <p class="strix-acc-sub">${escHtml(subs.voice)}</p>
        </div>
        <div style="display:flex;align-items:center;gap:10px;flex:none;">
          <span class="strix-pill ${narOn > 0 ? "ok" : "off"}" id="strixVoiceCountPill">${narOn} / 4 Enabled</span>
          <button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button>
        </div>
      </div>`;
    } else if (curAccTab === "permissions") {
      const boolKeys = ["web_search", "local_files", "camera_vision", "screen_context", "proactive_alerts", "memory"];
      const modeKeys = ["personal_comms", "computer_use", "coding_agents", "destructive_policy"];
      const permOn = boolKeys.filter((k) => Boolean(perms[k])).length + modeKeys.filter((k) => !["off", "block"].includes(String(perms[k] || ""))).length;
      const permTotal = boolKeys.length + modeKeys.length;
      bodyHtml += `<div class="strix-acc-top"><h2>${escHtml(titles.permissions)}</h2><button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button></div>`;
      bodyHtml += `<div class="strix-acc-hero"><div><h3>Control what StrixLive can see and do</h3><p>Manage tool access, local folders, computer use, worktree agents, and shell execution policy. Destructive actions prompt for approval unless set to Full.</p></div>${ringSvg(permOn, permTotal)}</div>`;
    } else {
      bodyHtml += `<div class="strix-acc-top">
        <div>
          <h2>${escHtml(titles[curAccTab] || "Settings")}</h2>
          ${subs[curAccTab] ? `<p class="strix-acc-sub">${escHtml(subs[curAccTab])}</p>` : ""}
        </div>
        <button type="button" class="strix-acc-close" id="strixAccCloseBtn">&times;</button>
      </div>`;
    }

    if (curAccTab === "permissions") {
      const boolRows = [
        ["web_search", "Web Search", "Allow live lookup across Brave, Exa, Tavily, Serper & fallback search"],
        ["local_files", "Shared Folders & Files", "Read and index approved folders while keeping secrets and *tax* blocked"],
        ["camera_vision", "Camera Vision", "Attach USB webcam or browser frames only on visual questions"],
        ["screen_context", "Screen & IDE Vision", "Attach shared desktop/window frame on screen or error questions"],
        ["proactive_alerts", "Proactive Briefings & Alerts", "Background morning briefings, GPU thermal warnings & job alerts"],
        ["memory", "Persistent Memory", "Save and recall user facts, project progress, and episodic summaries"],
      ];
      bodyHtml += `<div class="strix-acc-list">`;
      for (const [k, lbl, desc] of boolRows) {
        if (!filterMatch(lbl + " " + desc)) continue;
        const on = Boolean(perms[k]);
        bodyHtml += `<div class="strix-acc-row"><div><strong>${lbl}</strong><small>${desc}</small></div><button type="button" class="strix-pill ${on ? "ok" : "off"}" data-perm-bool="${k}">${on ? "Enabled" : "Off"}</button></div>`;
      }
      const modeRows = [
        ["personal_comms", "Personal Calendar, Reminders & Comms", "Read calendar/reminders/messages or send after interactive approval", ["off", "read_only", "ask"]],
        ["computer_use", "Computer Use (Cua Driver)", "Control apps via accessibility tree & typed browser automation", ["off", "read_only", "ask"]],
        ["coding_agents", "Coding Agents (Worktrees)", "Launch Claude Code / Codex in isolated git worktrees", ["off", "ask", "allow"]],
        ["destructive_policy", "Terminal & Destructive Writes", "Policy for shell commands and mutating MCP actions", ["block", "ask", "allow"]],
      ];
      for (const [k, lbl, desc, opts] of modeRows) {
        if (!filterMatch(lbl + " " + desc)) continue;
        const cur = String(perms[k] || opts[0]);
        bodyHtml += `<div class="strix-acc-row"><div><strong>${lbl}</strong><small>${desc}</small></div><select class="strix-acc-sel" data-perm-mode="${k}">${opts.map((o) => `<option value="${o}" ${o === cur ? "selected" : ""}>${o.replace("_", " ")}</option>`).join("")}</select></div>`;
      }
      bodyHtml += `</div>`;

      const bashMode = String(perms.bash_access || "ask");
      if (filterMatch("full bash access shell terminal command advanced warning")) {
        const bashBadgeCls = bashMode === "full" ? "danger" : (bashMode === "off" ? "off" : "warn");
        const bashBadgeTxt = bashMode === "full" ? "FULL BASH ACTIVE" : (bashMode === "off" ? "Blocked" : "Ask Approval");
        bodyHtml += `<div class="strix-warn-box${(bashMode === "full" || bashConfirmPending) ? " danger" : ""}">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
            <div style="min-width:0;">
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <strong style="font-size:14px;color:#f8fafc;">Full Bash Access</strong>
                <span class="strix-pill ${bashBadgeCls}">${bashBadgeTxt}</span>
              </div>
              <small style="display:block;font-size:12.5px;color:#d4d4d8;margin-top:3px;">Unrestricted shell execution mode for advanced users</small>
            </div>
            <select class="strix-acc-sel" id="strixBashAccessSel">
              <option value="ask" ${bashMode === "ask" && !bashConfirmPending ? "selected" : ""}>Ask Approval (Recommended)</option>
              <option value="off" ${bashMode === "off" && !bashConfirmPending ? "selected" : ""}>Blocked</option>
              <option value="full" ${(bashMode === "full" || bashConfirmPending) ? "selected" : ""}>Full Bash Access (Unrestricted)</option>
            </select>
          </div>
          <p class="strix-warn-txt"><strong>Warning:</strong> Full Bash Access allows StrixLive to execute arbitrary shell commands on this machine without confirmation, including editing or deleting files and installing packages. Use only on trusted local workstations.</p>`;
        if (bashConfirmPending && bashMode !== "full") {
          bodyHtml += `<div id="strixBashConfirmBox" style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:4px;border-top:1px solid rgba(248,113,113,.28);">
            <span style="font-size:12.5px;color:#fecaca;font-weight:600;">Confirm enabling unrestricted Bash execution?</span>
            <div style="display:flex;gap:8px;">
              <button type="button" class="strix-btn-dark" id="strixBashCancelBtn">Cancel</button>
              <button type="button" class="strix-pill danger" id="strixBashConfirmBtn">I understand — Enable Full Bash</button>
            </div>
          </div>`;
        }
        bodyHtml += `</div>`;
      }
    } else if (curAccTab === "connectors") {
      if (!connCache) {
        connCache = await fetch("/v1/connectors").then((r) => (r.ok ? r.json() : null)).catch(() => null);
      }
      const conns = (connCache && connCache.connectors) || [];
      const catCounts = { all: conns.length, personal: 0, search: 0, dev: 0 };
      for (const c of conns) {
        if (c.category && catCounts[c.category] !== undefined) catCounts[c.category] += 1;
      }
      const cats = [
        ["all", "All", catCounts.all],
        ["personal", "Personal", catCounts.personal],
        ["search", "Search", catCounts.search],
        ["dev", "Dev & MCP", catCounts.dev],
      ];
      const lblMap = { connected: "Connected", ready: "Ready", needs_auth: "Needs Auth", needs_setup: "Needs Setup", warning: "Warning", error: "Error", not_installed: "Not Installed" };
      const dotMap = { connected: "ok", ready: "ready", needs_auth: "warn", needs_setup: "warn", warning: "warn" };
      bodyHtml += `<div class="strix-conn-toolbar">
        <div class="strix-conn-tabs">
          ${cats.map(([ck, cl, cnt]) => `<button type="button" class="strix-conn-tab${curConnCat === ck ? " on" : ""}" data-conn-cat="${ck}">${escHtml(cl)}<span>${cnt}</span></button>`).join("")}
        </div>
        <div class="strix-conn-search-wrap">
          ${SEARCH_SVG}
          <input class="strix-conn-search" id="strixConnSearch" placeholder="Search connectors" value="${escHtml(connFilter)}">
        </div>
      </div><div class="strix-conn-rows">`;
      let visibleCount = 0;
      for (const c of conns) {
        if (curConnCat !== "all" && c.category !== curConnCat) continue;
        const hay = `${c.name} ${c.slug || ""} ${c.detail} ${c.category} ${c.status}`;
        if (!filterMatch(hay)) continue;
        if (connFilter && !hay.toLowerCase().includes(connFilter)) continue;
        visibleCount += 1;
        const stLbl = lblMap[c.status] || c.status;
        const dotCls = dotMap[c.status] || "off";
        const isOn = c.enabled !== undefined ? Boolean(c.enabled) : (c.status === "connected" || c.status === "ready");
        const isOpen = openSetupId === c.id;
        const lastMsg = connTestOut[c.id] || "";
        bodyHtml += `<div class="strix-conn-item${isOpen ? " open" : ""}">
          <div class="strix-conn-row" data-conn-row="${escHtml(c.id)}">
            ${connIconSvg(c.id)}
            <div class="strix-conn-meta">
              <div class="strix-conn-title">
                <span>${escHtml(c.name)}</span>
                ${c.slug ? `<span class="strix-conn-slug">${escHtml(c.slug)}</span>` : ""}
                <span class="strix-conn-dot ${dotCls}" title="${escHtml(stLbl)}"></span>
              </div>
              <div class="strix-conn-desc">${escHtml(c.detail || "")}</div>
            </div>
            <div class="strix-conn-right">
              <button type="button" class="strix-switch${isOn ? " on" : ""}" data-conn-toggle="${escHtml(c.id)}" aria-pressed="${isOn ? "true" : "false"}" aria-label="Toggle ${escHtml(c.name)}"${c.toggleable === false ? " disabled" : ""}></button>
              ${CHEVRON_SVG}
            </div>
          </div>`;
        if (isOpen) {
          bodyHtml += `<div class="strix-conn-drawer">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
              <span class="strix-pill ${pillClass(c.status)}">${escHtml(stLbl)}</span>
              <div style="display:flex;gap:8px;align-items:center;">
                ${c.testable ? `<button type="button" class="strix-acc-btn" data-conn-test="${escHtml(c.id)}">Test Connection</button>` : ""}
              </div>
            </div>`;
          if (c.setup_hint && c.status !== "connected") {
            bodyHtml += `<p class="strix-conn-note">${escHtml(c.setup_hint)}</p>`;
          }
          if (lastMsg) {
            bodyHtml += `<p class="strix-conn-note" style="color:#67e8f9;">${escHtml(lastMsg)}</p>`;
          }
          if (c.key_spec) {
            const ks = c.key_spec;
            const srcTxt = ks.has_key
              ? (ks.source === "connectors"
                ? `Saved in Connectors (${ks.masked || "••••"})`
                : (ks.source === "keyfile" ? `Loaded from ~/.config/agent-keys (${ks.masked || "••••"})` : `From environment (${ks.masked || "••••"})`))
              : "Not configured";
            bodyHtml += `<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                <span class="strix-conn-note" style="font-weight:600;color:#e4e4e7;">${escHtml(ks.label || "API Key")}</span>
                <span class="strix-key-src">${escHtml(srcTxt)}</span>
              </div>
              <div class="strix-acc-form">
                <input class="strix-acc-inp" type="password" autocomplete="off" data-conn-key-inp="${escHtml(c.id)}" placeholder="${escHtml(ks.has_key ? `Replace ${ks.env} (${ks.masked})` : (ks.placeholder || ks.env))}">
                <button type="button" class="strix-btn-dark" data-conn-key-eye="${escHtml(c.id)}">Show</button>
                <button type="button" class="strix-acc-btn" data-conn-key-save="${escHtml(c.id)}">Save Key</button>
                ${c.testable ? `<button type="button" class="strix-acc-btn" data-conn-key-savetest="${escHtml(c.id)}">Save &amp; Test</button>` : ""}
                ${ks.source === "connectors" ? `<button type="button" class="strix-pill off" data-conn-key-clear="${escHtml(c.id)}">Clear</button>` : ""}
              </div>`;
          }
          if (c.mcp_server) {
            const wp = String(c.write_policy || "block");
            bodyHtml += `<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
              <span class="strix-conn-note">MCP Write Policy (<code>${escHtml(c.mcp_server)}</code>)</span>
              <select class="strix-acc-sel" data-conn-mcp-policy="${escHtml(c.id)}">
                <option value="block" ${wp === "block" ? "selected" : ""}>Read-Only (Block Writes)</option>
                <option value="ask" ${wp === "ask" ? "selected" : ""}>Prompt Approval</option>
                <option value="allow" ${wp === "allow" ? "selected" : ""}>Allow All Writes</option>
              </select>
            </div>`;
          }
          if (c.id === "outlook") {
            const cfg = c.config || {};
            bodyHtml += `<p class="strix-conn-note">Connect Microsoft Graph without Azure CLI. Enter an Azure App Registration Client ID (or run <code>outlook-setup.sh</code> cleanly):</p>
              <div class="strix-acc-form">
                <input class="strix-acc-inp" id="strixOlCid" placeholder="Azure Client ID (saved: ${escHtml(cfg.client_id_preview || "none")})">
                <input class="strix-acc-inp" id="strixOlTenant" value="${escHtml(cfg.tenant_id || "common")}" placeholder="Tenant ID (default: common)" style="max-width:160px;">
                <input class="strix-acc-inp" id="strixOlSecret" type="password" placeholder="Client Secret (optional${cfg.has_secret ? ", already saved" : ""})">
                <button type="button" class="strix-acc-btn" id="strixOlSaveBtn">Save App Config</button>
              </div>
              <div class="strix-acc-form">
                <button type="button" class="strix-acc-btn" id="strixOlDevBtn">Sign in via Device Code</button>
                <button type="button" class="strix-acc-btn" id="strixOlAuthUrlBtn">Browser Redirect URL</button>
                ${cfg.has_tokens ? `<button type="button" class="strix-pill off" id="strixOlDiscBtn">Disconnect</button>` : ""}
              </div>`;
            if (outlookDev && outlookDev.user_code) {
              bodyHtml += `<div style="padding:10px 12px;border-radius:8px;border:1px solid rgba(52,211,153,.35);background:rgba(20,20,22,.85);display:flex;flex-direction:column;gap:8px;">
                <p class="strix-conn-note">1. Open <a href="${escHtml(outlookDev.verification_uri || "https://microsoft.com/devicelogin")}" target="_blank" rel="noopener" style="color:#38bdf8;">${escHtml(outlookDev.verification_uri || "https://microsoft.com/devicelogin")}</a> and enter code:</p>
                <div><span class="strix-conn-code">${escHtml(outlookDev.user_code)}</span></div>
                <div class="strix-acc-form"><button type="button" class="strix-acc-btn" id="strixOlPollBtn">Complete Sign-In (Check Token)</button></div>
              </div>`;
            }
            if (outlookAuthUrlVal) {
              bodyHtml += `<div style="padding:10px 12px;border-radius:8px;border:1px solid rgba(255,255,255,.1);background:rgba(20,20,22,.85);display:flex;flex-direction:column;gap:8px;">
                <p class="strix-conn-note">Open <a href="${escHtml(outlookAuthUrlVal)}" target="_blank" rel="noopener" style="color:#38bdf8;">Microsoft Login</a>, then paste the redirected <code>http://localhost/?code=...</code> URL below:</p>
                <div class="strix-acc-form">
                  <input class="strix-acc-inp" id="strixOlRedirUrl" placeholder="Paste full http://localhost/?code=... URL or code">
                  <button type="button" class="strix-acc-btn" id="strixOlExchBtn">Exchange Code</button>
                </div>
              </div>`;
            }
          }
          if (c.id === "mac_bridge") {
            bodyHtml += `<p class="strix-conn-note">Run on your Mac: <code>python3 bin/strixlive-companion.py --host 0.0.0.0 --port 8796 --share-screen</code></p>
              <div class="strix-acc-form">
                <input class="strix-acc-inp" id="strixBrUrl" value="${escHtml(c.url || "")}" placeholder="http://<mac-tailscale-ip>:8796">
                <input class="strix-acc-inp" id="strixBrTok" type="password" placeholder="Bridge Bearer Token (${c.has_token ? "saved" : "optional"})">
                <button type="button" class="strix-acc-btn" id="strixBrSaveBtn">Save &amp; Test</button>
              </div>`;
          }
          if (c.id === "notion") {
            const nwp = String(c.write_policy || "ask");
            bodyHtml += `<div class="strix-acc-form">
              <input class="strix-acc-inp" id="strixNotPageId" value="${escHtml(c.default_page_id || "")}" placeholder="Default Memory Page ID (optional UUID)">
              <select class="strix-acc-sel" id="strixNotPolicy">
                <option value="block" ${nwp === "block" ? "selected" : ""}>Read-Only (Block Writes)</option>
                <option value="ask" ${nwp === "ask" ? "selected" : ""}>Prompt Approval</option>
                <option value="allow" ${nwp === "allow" ? "selected" : ""}>Allow Note Writes</option>
              </select>
              <button type="button" class="strix-acc-btn" id="strixNotSaveBtn">Save Notion Settings</button>
            </div>`;
          }
          if (c.id === "obsidian") {
            const owp = String(c.write_policy || "ask");
            bodyHtml += `<div class="strix-acc-form">
              <input class="strix-acc-inp" id="strixObsPath" value="${escHtml(c.vault_path || "")}" placeholder="Vault path (e.g. /mnt/nas/obsidian-vault)">
              <input class="strix-acc-inp" id="strixObsFolder" value="${escHtml(c.notes_folder || "StrixLive")}" placeholder="Notes subfolder (e.g. StrixLive)" style="max-width:170px;">
              <select class="strix-acc-sel" id="strixObsPolicy">
                <option value="block" ${owp === "block" ? "selected" : ""}>Read-Only (Block Writes)</option>
                <option value="ask" ${owp === "ask" ? "selected" : ""}>Prompt Approval</option>
                <option value="allow" ${owp === "allow" ? "selected" : ""}>Allow Note Writes</option>
              </select>
              <button type="button" class="strix-acc-btn" id="strixObsSaveBtn">Save &amp; Index Vault</button>
            </div>`;
          }
          bodyHtml += `</div>`;
        }
        bodyHtml += `</div>`;
      }
      if (!visibleCount) {
        bodyHtml += `<p class="strix-conn-note" style="padding:18px 4px;">No connectors match your filter.</p>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "folders") {
      const folders = caps.shared_folders || [];
      bodyHtml += `<div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixFldLabel" placeholder="Label (e.g. Cyber Notes)">
        <input class="strix-acc-inp" id="strixFldPath" placeholder="/path/to/folder">
        <select class="strix-acc-sel" id="strixFldMode"><option value="index">Read + Index</option><option value="read_only">Read-Only</option><option value="off">Off</option></select>
        <button type="button" class="strix-acc-btn" id="strixFldAddBtn">Share Folder</button>
      </div><div class="strix-acc-list">`;
      for (const f of folders) {
        if (!filterMatch((f.label || "") + " " + (f.path || ""))) continue;
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(f.label)}</strong><small>${escHtml(f.path)}</small></div>
          <div style="display:flex;gap:6px;align-items:center;">
            <span class="strix-pill ${pillClass(f.mode)}">${escHtml(f.mode)}</span>
            <button type="button" class="strix-acc-btn" data-fld-del="${escHtml(f.id)}">Remove</button>
          </div></div>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "av") {
      const barsHtml = Array.from({ length: 24 }, () => `<div class="strix-vu-bar"></div>`).join("");
      bodyHtml += `<div class="strix-av-card">
        <div class="strix-av-studio">
          <div class="strix-av-preview-col">
            <div class="strix-av-stage${avPrefs.mirror !== false ? " mirrored" : ""}${avTestState.fitMode === "fill" ? " fill" : ""}" id="strixAvVideoStage">
              <img id="strixAvHostImg" alt="Host camera preview" hidden>
              <video id="strixAvBrVideo" autoplay playsinline muted hidden></video>
              <div class="strix-av-empty" id="strixAvNoCam">Select a camera source below to preview live video</div>
              <span class="strix-av-badge" id="strixAvCamBadge">Camera</span>
              <div class="strix-av-hud">
                <button type="button" class="strix-btn-dark" id="strixAvFitBtn">${avTestState.fitMode === "fill" ? "Fill" : "Fit"}</button>
                <button type="button" class="strix-btn-dark" id="strixAvMirrorBtn">${avPrefs.mirror !== false ? "Mirror: On" : "Mirror: Off"}</button>
                <button type="button" class="strix-btn-dark" id="strixAvCamReset">Reset</button>
              </div>
            </div>
            <div class="strix-acc-form">
              <select class="strix-acc-sel" id="strixAvCamSel" style="flex:1 1 200px;"></select>
              <select class="strix-acc-sel" id="strixAvVisionSel">
                <option value="auto">AI Vision: Auto</option>
                <option value="host">AI Vision: Host</option>
                <option value="browser">AI Vision: Browser</option>
              </select>
            </div>
          </div>
          <div class="strix-av-ctrl-panel">
            <div class="strix-av-subtabs" id="strixAvCtrlTabs">
              <button type="button" class="strix-av-subtab${avTestState.ctrlTab === "image" ? " on" : ""}" data-av-ctrltab="image">Image</button>
              <button type="button" class="strix-av-subtab${avTestState.ctrlTab === "lighting" ? " on" : ""}" data-av-ctrltab="lighting">Lighting</button>
              <button type="button" class="strix-av-subtab${avTestState.ctrlTab === "lens" ? " on" : ""}" data-av-ctrltab="lens">Lens</button>
            </div>
            <div class="strix-ctrl-stack" id="strixAvCtrlWrap"><p class="strix-conn-note">Loading camera controls…</p></div>
          </div>
        </div>
      </div>
      <div class="strix-av-audio-deck">
        <div class="strix-av-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
            <h3>Microphone Test</h3>
            <span class="strix-key-src" id="strixAvMicDb">Idle</span>
          </div>
          <select class="strix-acc-sel" id="strixAvMicSel" style="width:100%;"></select>
          <div class="strix-acc-form">
            <div class="strix-vu-meter" id="strixAvMicMeter">${barsHtml}</div>
            <button type="button" class="strix-btn-dark" id="strixAvMicEnableBtn" hidden>Enable Meter</button>
            <button type="button" class="strix-acc-btn" id="strixAvMicTestBtn">Test Mic</button>
          </div>
          <div class="strix-mini-toggles">
            <div class="strix-mini-toggle"><span>Echo cancellation</span><button type="button" class="strix-switch sm${avPrefs.echoCancellation !== false ? " on" : ""}" id="strixAvEcSw" aria-pressed="${avPrefs.echoCancellation !== false ? "true" : "false"}"></button></div>
            <div class="strix-mini-toggle"><span>Noise suppression</span><button type="button" class="strix-switch sm${avPrefs.noiseSuppression !== false ? " on" : ""}" id="strixAvNsSw" aria-pressed="${avPrefs.noiseSuppression !== false ? "true" : "false"}"></button></div>
            <div class="strix-mini-toggle"><span>Auto gain control</span><button type="button" class="strix-switch sm${avPrefs.autoGainControl !== false ? " on" : ""}" id="strixAvAgcSw" aria-pressed="${avPrefs.autoGainControl !== false ? "true" : "false"}"></button></div>
          </div>
          <p class="strix-conn-note" id="strixAvMicStatus">Speak to check input levels or click Test Mic to record and play back.</p>
        </div>
        <div class="strix-av-card">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
            <h3>Speaker Test</h3>
            <span class="strix-key-src" id="strixAvSpkVolLbl">${Math.round((avPrefs.speakerVolume ?? 1.0) * 100)}%</span>
          </div>
          <select class="strix-acc-sel" id="strixAvSpkSel" style="width:100%;"></select>
          <div class="strix-acc-form">
            <input type="range" min="0" max="100" value="${Math.round((avPrefs.speakerVolume ?? 1.0) * 100)}" class="strix-ctrl-range" id="strixAvSpkVol" style="flex:1 1 120px;">
            <button type="button" class="strix-acc-btn" id="strixAvSpkTestBtn">Test Speaker</button>
          </div>
          <div class="strix-vu-meter" id="strixAvSpkMeter" style="flex:none;">${barsHtml}</div>
          <p class="strix-conn-note" id="strixAvSpkStatus">Ready to play Zoom-style test chime.</p>
        </div>
      </div>`;
    } else if (curAccTab === "tutor") {
      const [subsRes, lesRes] = await Promise.all([
        fetch("/v1/tutor/subjects").then((r) => (r.ok ? r.json() : { subjects: [] })).catch(() => ({ subjects: [] })),
        fetch("/v1/tutor/lessons").then((r) => (r.ok ? r.json() : { lessons: [] })).catch(() => ({ lessons: [] })),
      ]);
      const subs = subsRes.subjects || [];
      const lessons = lesRes.lessons || [];
      const folders = caps.shared_folders || [];
      bodyHtml += `<div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixTutSubject" placeholder="Subject (e.g. Cybersecurity, Linux, Rust)">
        <input class="strix-acc-inp" id="strixTutTopic" placeholder="Lesson Topic (e.g. WireGuard & NAT)">
        <select class="strix-acc-sel" id="strixTutFolder"><option value="">All Shared Folders</option>${folders.map((f) => `<option value="${escHtml(f.id)}">${escHtml(f.label)}</option>`).join("")}</select>
        <button type="button" class="strix-acc-btn" id="strixTutGenBtn">Teach / Present</button>
      </div><div class="strix-acc-list">`;
      for (const l of lessons.slice(0, 6)) {
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(l.topic)}</strong><small>${escHtml(l.subject_id)} · ${l.slide_count} slides · ${l.quiz_count} quiz Qs</small></div>
          <button type="button" class="strix-acc-btn" data-tut-open="${escHtml(l.id)}">Present</button></div>`;
      }
      if (!lessons.length && subs.length) {
        for (const s of subs) {
          bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(s.name)}</strong><small>${escHtml(s.description || "Ready for lesson")}</small></div></div>`;
        }
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "agents") {
      const jobsRes = await fetch("/v1/dispatch/jobs").then((r) => (r.ok ? r.json() : { jobs: [] })).catch(() => ({ jobs: [] }));
      const jobs = jobsRes.jobs || [];
      bodyHtml += `<div class="strix-acc-form">
        <select class="strix-acc-sel" id="strixAgCli"><option value="claude">Claude Code</option><option value="codex">Codex CLI</option></select>
        <input class="strix-acc-inp" id="strixAgRepo" placeholder="Repo path or project name (e.g. halolive-0.2)">
        <input class="strix-acc-inp" id="strixAgTask" placeholder="Task for isolated git worktree...">
        <button type="button" class="strix-acc-btn" id="strixAgLaunchBtn">Launch Worktree</button>
      </div><div class="strix-acc-list">`;
      for (const j of jobs.slice(0, 8)) {
        bodyHtml += `<div class="strix-acc-row"><div><strong>${escHtml(j.agent)} · ${escHtml(j.repo_name)} (${escHtml(j.status)})</strong><small>${escHtml(j.branch)} — ${escHtml(j.task)}</small></div>
          <button type="button" class="strix-acc-btn" data-job-clean="${escHtml(j.id)}">Cleanup</button></div>`;
      }
      bodyHtml += `</div>`;
    } else if (curAccTab === "voice") {
      const nar = caps.narration || {};
      const vbd = await fetch("/v1/vbd/status").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
      bodyHtml += `<div class="strix-acc-list">
        <div class="strix-acc-row"><div><strong>Plain-English Narration Card</strong><small>Show clean diffs, errors, and slides on stage while speaking simple explanations</small></div>
          <button type="button" class="strix-pill ${nar.plain_english_card ? "ok" : "off"}" data-nar-toggle="plain_english_card">${nar.plain_english_card ? "Enabled" : "Off"}</button></div>
        <div class="strix-acc-row"><div><strong>VBD Voice / Handy Bridge</strong><small>Hotkey: ${escHtml(vbd.handy_hotkey || "Left Command")} · Webhook: <code>POST /v1/vbd/dictate</code></small></div>
          <button type="button" class="strix-pill ${nar.vbd_voice_bridge ? "ok" : "off"}" data-nar-toggle="vbd_voice_bridge">${nar.vbd_voice_bridge ? "Enabled" : "Off"}</button></div>
        <div class="strix-acc-row"><div><strong>Ambient Wake Word Mode</strong><small>Stay in standby until 'Hey Amanda', 'Amanda', or 'Hey Halo' is spoken</small></div>
          <button type="button" class="strix-pill ${nar.ambient_wake_mode ? "ok" : "off"}" data-nar-toggle="ambient_wake_mode">${nar.ambient_wake_mode ? "Enabled" : "Off"}</button></div>
        <div class="strix-acc-row"><div><strong>Backchannel Pass-Through</strong><small>Ignore brief 'mm-hmm' / 'okay' acknowledgments while avatar speaks</small></div>
          <button type="button" class="strix-pill ${nar.backchannel_pass ? "ok" : "off"}" data-nar-toggle="backchannel_pass">${nar.backchannel_pass ? "Enabled" : "Off"}</button></div>
      </div>
      <div class="strix-acc-form">
        <input class="strix-acc-inp" id="strixVbdTestTxt" placeholder="Send test dictated phrase into StrixLive...">
        <button type="button" class="strix-acc-btn" id="strixVbdSendBtn">Send Dictation</button>
        <button type="button" class="strix-acc-btn" id="strixBriefNowBtn">Trigger Briefing Now</button>
      </div>`;
    }

    main.innerHTML = bodyHtml;

    const closeBtn = document.getElementById("strixAccCloseBtn");
    if (closeBtn) closeBtn.addEventListener("click", () => { stopAvTestStreams(); accModal.hidden = true; });
    main.querySelectorAll("[data-perm-bool]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.permBool;
        postCaps({ permissions: { [k]: !perms[k] }, reload_mcp: k === "web_search" });
      });
    });
    main.querySelectorAll("[data-perm-mode]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const k = sel.dataset.permMode;
        postCaps({ permissions: { [k]: sel.value }, reload_mcp: k === "computer_use" });
      });
    });
    const bashSel = document.getElementById("strixBashAccessSel");
    if (bashSel) {
      bashSel.addEventListener("change", () => {
        const nextVal = bashSel.value;
        const curBash = String(perms.bash_access || "ask");
        if (nextVal === "full" && curBash !== "full") {
          bashConfirmPending = true;
          renderAccessModal();
        } else {
          bashConfirmPending = false;
          postCaps({ permissions: { bash_access: nextVal } });
        }
      });
    }
    const bashCancelBtn = document.getElementById("strixBashCancelBtn");
    if (bashCancelBtn) {
      bashCancelBtn.addEventListener("click", () => {
        bashConfirmPending = false;
        renderAccessModal();
      });
    }
    const bashConfirmBtn = document.getElementById("strixBashConfirmBtn");
    if (bashConfirmBtn) {
      bashConfirmBtn.addEventListener("click", () => {
        bashConfirmPending = false;
        postCaps({ permissions: { bash_access: "full" } });
      });
    }
    main.querySelectorAll("[data-nar-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.narToggle;
        const cur = Boolean((caps.narration || {})[k]);
        postCaps({ narration: { [k]: !cur } });
      });
    });
    const addFldBtn = document.getElementById("strixFldAddBtn");
    if (addFldBtn) {
      addFldBtn.addEventListener("click", async () => {
        const label = document.getElementById("strixFldLabel").value.trim();
        const path = document.getElementById("strixFldPath").value.trim();
        const mode = document.getElementById("strixFldMode").value;
        if (!path) return;
        await fetch("/v1/capabilities/folders", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ label: label || path.split("/").pop(), path, mode, reindex: mode === "index" }),
        });
        capCache = null;
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-fld-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/v1/capabilities/folders?id=${encodeURIComponent(btn.dataset.fldDel)}`, { method: "DELETE" });
        capCache = null;
        await renderAccessModal();
      });
    });
    const mcpReload = document.getElementById("strixMcpReloadBtn");
    if (mcpReload) {
      mcpReload.addEventListener("click", async () => {
        await fetch("/v1/capabilities", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reload_mcp: true, reload_sync: true }),
        }).catch(() => {});
        connCache = null;
        capCache = null;
        await renderAccessModal();
      });
    }

    const tutBtn = document.getElementById("strixTutGenBtn");
    if (tutBtn) {
      tutBtn.addEventListener("click", async () => {
        const sub = document.getElementById("strixTutSubject").value.trim() || "General";
        const topic = document.getElementById("strixTutTopic").value.trim();
        const fid = document.getElementById("strixTutFolder").value;
        if (!topic) return;
        await fetch("/v1/tutor/subjects", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: sub, folder_ids: fid ? [fid] : [] }),
        });
        await fetch("/v1/tutor/lessons", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ subject: sub, topic }),
        });
        await refreshStageCard(true);
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-tut-open]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/v1/tutor/present", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lesson_id: btn.dataset.tutOpen, slide_index: 0 }),
        });
        accModal.hidden = true;
        await refreshStageCard(true);
      });
    });

    const agBtn = document.getElementById("strixAgLaunchBtn");
    if (agBtn) {
      agBtn.addEventListener("click", async () => {
        const agent = document.getElementById("strixAgCli").value;
        const repo_path = document.getElementById("strixAgRepo").value.trim();
        const task = document.getElementById("strixAgTask").value.trim();
        if (!task) return;
        await fetch("/v1/dispatch/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent, repo_path, task }),
        });
        await refreshStageCard(true);
        await renderAccessModal();
      });
    }
    main.querySelectorAll("[data-job-clean]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/v1/dispatch/cleanup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_id: btn.dataset.jobClean }),
        });
        await renderAccessModal();
      });
    });
    const vbdBtn = document.getElementById("strixVbdSendBtn");
    if (vbdBtn) {
      vbdBtn.addEventListener("click", async () => {
        const text = document.getElementById("strixVbdTestTxt").value.trim();
        if (!text) return;
        await fetch("/v1/vbd/dictate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, source: "ui_test" }),
        });
        await refreshStageCard(true);
      });
    }
    const briefNowBtn = document.getElementById("strixBriefNowBtn");
    if (briefNowBtn) {
      briefNowBtn.addEventListener("click", async () => {
        await fetch("/v1/proactive/trigger", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind: "morning", speak: true }),
        });
        await refreshStageCard(true);
      });
    }
    main.querySelectorAll("[data-conn-cat]").forEach((btn) => {
      btn.addEventListener("click", () => { curConnCat = btn.dataset.connCat; renderAccessModal(); });
    });
    const connRefBtn = document.getElementById("strixConnRefresh");
    if (connRefBtn) {
      connRefBtn.addEventListener("click", () => { connCache = null; renderAccessModal(); });
    }
    const connAddBtn = document.getElementById("strixConnAddBtn");
    if (connAddBtn) {
      connAddBtn.addEventListener("click", () => {
        curConnCat = "all";
        connFilter = "";
        openSetupId = "outlook";
        renderAccessModal();
      });
    }
    const connSearchInp = document.getElementById("strixConnSearch");
    if (connSearchInp) {
      connSearchInp.addEventListener("input", async () => {
        const selStart = connSearchInp.selectionStart;
        const selEnd = connSearchInp.selectionEnd;
        connFilter = connSearchInp.value.trim().toLowerCase();
        await renderAccessModal();
        const nextInp = document.getElementById("strixConnSearch");
        if (nextInp) {
          nextInp.focus();
          if (typeof selStart === "number" && typeof selEnd === "number") {
            try { nextInp.setSelectionRange(selStart, selEnd); } catch (_) {}
          }
        }
      });
    }
    main.querySelectorAll("[data-conn-row]").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target && e.target.closest("[data-conn-toggle]")) return;
        const id = row.dataset.connRow;
        openSetupId = openSetupId === id ? "" : id;
        renderAccessModal();
      });
    });
    main.querySelectorAll("[data-conn-toggle]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (btn.disabled) return;
        const id = btn.dataset.connToggle;
        const nextOn = !btn.classList.contains("on");
        btn.disabled = true;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id, enabled: nextOn }),
        }).then((x) => x.json()).catch((err) => ({ ok: false, error: String(err) }));
        if (!r.ok) {
          connTestOut[id] = `Toggle error: ${r.error || "failed"}`;
          openSetupId = id;
        }
        connCache = null;
        capCache = null;
        await renderAccessModal();
      });
    });
    main.querySelectorAll("[data-conn-key-eye]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.connKeyEye;
        const inp = main.querySelector(`[data-conn-key-inp="${id}"]`);
        if (!inp) return;
        const show = inp.type === "password";
        inp.type = show ? "text" : "password";
        btn.textContent = show ? "Hide" : "Show";
      });
    });
    async function saveConnApiKey(id, andTest) {
      const inp = main.querySelector(`[data-conn-key-inp="${id}"]`);
      const apiKey = inp ? inp.value.trim() : "";
      if (!apiKey) {
        connTestOut[id] = "Paste a non-empty API key first.";
        await renderAccessModal();
        return;
      }
      connTestOut[id] = andTest ? "Saving & testing…" : "Saving key…";
      const r = await fetch("/v1/connectors/configure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id, api_key: apiKey }),
      }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
      if (!r.ok) {
        connTestOut[id] = `Save failed: ${r.error || "error"}`;
        await renderAccessModal();
        return;
      }
      if (andTest) {
        const tr = await fetch("/v1/connectors/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut[id] = tr.ok
          ? `Key saved (${r.masked || "ok"}) — test OK: ${JSON.stringify(tr).slice(0, 120)}`
          : `Key saved (${r.masked || "ok"}), but test failed: ${tr.error || "check key"}`;
      } else {
        connTestOut[id] = `API key saved (${r.masked || "ok"}).`;
      }
      connCache = null;
      capCache = null;
      await renderAccessModal();
    }
    main.querySelectorAll("[data-conn-key-save]").forEach((btn) => {
      btn.addEventListener("click", () => saveConnApiKey(btn.dataset.connKeySave, false));
    });
    main.querySelectorAll("[data-conn-key-savetest]").forEach((btn) => {
      btn.addEventListener("click", () => saveConnApiKey(btn.dataset.connKeySavetest, true));
    });
    main.querySelectorAll("[data-conn-key-clear]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.connKeyClear;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id, clear_key: true }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut[id] = r.ok ? "Saved API key cleared." : `Error: ${r.error || "failed"}`;
        connCache = null;
        capCache = null;
        await renderAccessModal();
      });
    });
    main.querySelectorAll("[data-conn-mcp-policy]").forEach((sel) => {
      sel.addEventListener("change", async () => {
        const id = sel.dataset.connMcpPolicy;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id, write_policy: sel.value }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut[id] = r.ok ? `Write policy set to ${sel.value}.` : `Policy error: ${r.error || "failed"}`;
        connCache = null;
        capCache = null;
        await renderAccessModal();
      });
    });
    main.querySelectorAll("[data-conn-test]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.connTest;
        connTestOut[id] = "Testing…";
        await renderAccessModal();
        const r = await fetch("/v1/connectors/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut[id] = r.ok
          ? (id === "outlook" ? `Connected: Inbox ${r.total} emails (${r.unread} unread)` : `OK: ${JSON.stringify(r).slice(0, 140)}`)
          : `Failed: ${r.error || "Check setup"}`;
        connCache = null;
        await renderAccessModal();
      });
    });
    const olSave = document.getElementById("strixOlSaveBtn");
    if (olSave) {
      olSave.addEventListener("click", async () => {
        const client_id = document.getElementById("strixOlCid").value.trim();
        const tenant_id = document.getElementById("strixOlTenant").value.trim() || "common";
        const client_secret = document.getElementById("strixOlSecret").value.trim();
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: "outlook", client_id, tenant_id, client_secret }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut.outlook = r.ok ? "App configuration saved." : `Error: ${r.error}`;
        connCache = null;
        await renderAccessModal();
      });
    }
    const olDevBtn = document.getElementById("strixOlDevBtn");
    if (olDevBtn) {
      olDevBtn.addEventListener("click", async () => {
        const r = await fetch("/v1/connectors/outlook/device_code", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
          .then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (r.ok) { outlookDev = r; connTestOut.outlook = "Enter the code at Microsoft Device Login, then click Complete Sign-In."; }
        else { connTestOut.outlook = `Device code error: ${r.error}`; }
        await renderAccessModal();
      });
    }
    const olPollBtn = document.getElementById("strixOlPollBtn");
    if (olPollBtn && outlookDev) {
      olPollBtn.addEventListener("click", async () => {
        const r = await fetch("/v1/connectors/outlook/poll", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ device_code: outlookDev.device_code }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (r.ok && r.status === "connected") {
          outlookDev = null;
          connCache = null;
          connTestOut.outlook = "Outlook connected!";
        } else if (r.ok && r.status === "pending") {
          connTestOut.outlook = "Still waiting for browser confirmation — click Complete Sign-In again after approving.";
        } else {
          connTestOut.outlook = `Sign-in failed: ${r.error}`;
        }
        await renderAccessModal();
      });
    }
    const olAuthBtn = document.getElementById("strixOlAuthUrlBtn");
    if (olAuthBtn) {
      olAuthBtn.addEventListener("click", async () => {
        const r = await fetch("/v1/connectors/outlook/auth_url", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
          .then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (r.ok && r.auth_url) { outlookAuthUrlVal = r.auth_url; }
        else { connTestOut.outlook = `Auth URL error: ${r.error}`; }
        await renderAccessModal();
      });
    }
    const olExchBtn = document.getElementById("strixOlExchBtn");
    if (olExchBtn) {
      olExchBtn.addEventListener("click", async () => {
        const code_or_url = document.getElementById("strixOlRedirUrl").value.trim();
        const r = await fetch("/v1/connectors/outlook/exchange", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ code_or_url }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        if (r.ok) { outlookAuthUrlVal = ""; connCache = null; connTestOut.outlook = "Outlook connected via code exchange!"; }
        else { connTestOut.outlook = `Code exchange failed: ${r.error}`; }
        await renderAccessModal();
      });
    }
    const olDiscBtn = document.getElementById("strixOlDiscBtn");
    if (olDiscBtn) {
      olDiscBtn.addEventListener("click", async () => {
        await fetch("/v1/connectors/outlook/disconnect", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
        connCache = null;
        connTestOut.outlook = "Disconnected Outlook tokens.";
        await renderAccessModal();
      });
    }
    const brSaveBtn = document.getElementById("strixBrSaveBtn");
    if (brSaveBtn) {
      brSaveBtn.addEventListener("click", async () => {
        const url = document.getElementById("strixBrUrl").value.trim();
        const token = document.getElementById("strixBrTok").value.trim();
        const payload = { id: "mac_bridge", url };
        if (token) payload.token = token;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut.mac_bridge = r.ok ? (r.reachable ? `Connected to ${r.url}` : `Saved URL, but bridge is unreachable at ${r.url}`) : `Error: ${r.error}`;
        connCache = null;
        await renderAccessModal();
      });
    }
    const notSaveBtn = document.getElementById("strixNotSaveBtn");
    if (notSaveBtn) {
      notSaveBtn.addEventListener("click", async () => {
        const default_page_id = document.getElementById("strixNotPageId").value.trim();
        const write_policy = document.getElementById("strixNotPolicy").value;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: "notion", default_page_id, write_policy }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut.notion = r.ok ? `Notion settings saved (${r.write_policy}).` : `Error: ${r.error}`;
        connCache = null;
        await renderAccessModal();
      });
    }
    const obsSaveBtn = document.getElementById("strixObsSaveBtn");
    if (obsSaveBtn) {
      obsSaveBtn.addEventListener("click", async () => {
        const vault_path = document.getElementById("strixObsPath").value.trim();
        const notes_folder = document.getElementById("strixObsFolder").value.trim() || "StrixLive";
        const write_policy = document.getElementById("strixObsPolicy").value;
        const r = await fetch("/v1/connectors/configure", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: "obsidian", vault_path, notes_folder, write_policy, index_in_rag: true }),
        }).then((x) => x.json()).catch((e) => ({ ok: false, error: String(e) }));
        connTestOut.obsidian = r.ok
          ? `Obsidian saved (${r.write_policy})${r.indexed ? " and queued for FTS5 indexing." : "."}`
          : `Error: ${r.error}`;
        connCache = null;
        capCache = null;
        await renderAccessModal();
      });
    }
    if (curAccTab === "av") {
      initAvTestTab();
    } else {
      stopAvTestStreams();
    }
  }

  async function initAvTestTab() {
    stopAvTestStreams();
    const stageEl = document.getElementById("strixAvVideoStage");
    const camSel = document.getElementById("strixAvCamSel");
    const visSel = document.getElementById("strixAvVisionSel");
    const fitBtn = document.getElementById("strixAvFitBtn");
    const mirBtn = document.getElementById("strixAvMirrorBtn");
    const rstBtn = document.getElementById("strixAvCamReset");
    const ctrlTabsEl = document.getElementById("strixAvCtrlTabs");
    const ctrlWrap = document.getElementById("strixAvCtrlWrap");
    const hostImg = document.getElementById("strixAvHostImg");
    const brVid = document.getElementById("strixAvBrVideo");
    const noCam = document.getElementById("strixAvNoCam");
    const camBadge = document.getElementById("strixAvCamBadge");
    const micSel = document.getElementById("strixAvMicSel");
    const micMeter = document.getElementById("strixAvMicMeter");
    const micDb = document.getElementById("strixAvMicDb");
    const micEnableBtn = document.getElementById("strixAvMicEnableBtn");
    const micTestBtn = document.getElementById("strixAvMicTestBtn");
    const micStatus = document.getElementById("strixAvMicStatus");
    const ecSw = document.getElementById("strixAvEcSw");
    const nsSw = document.getElementById("strixAvNsSw");
    const agcSw = document.getElementById("strixAvAgcSw");
    const spkSel = document.getElementById("strixAvSpkSel");
    const spkVol = document.getElementById("strixAvSpkVol");
    const spkVolLbl = document.getElementById("strixAvSpkVolLbl");
    const spkTestBtn = document.getElementById("strixAvSpkTestBtn");
    const spkMeter = document.getElementById("strixAvSpkMeter");
    const spkStatus = document.getElementById("strixAvSpkStatus");
    if (!camSel || !micSel || !spkSel) return;

    const V4L2_META = {
      brightness: { label: "Brightness", tab: "image", unit: "" },
      contrast: { label: "Contrast", tab: "image", unit: "" },
      saturation: { label: "Saturation", tab: "image", unit: "" },
      sharpness: { label: "Sharpness", tab: "image", unit: "" },
      gain: { label: "Gain", tab: "image", unit: "" },
      auto_exposure: { label: "Exposure Mode", tab: "lighting", unit: "" },
      exposure_time_absolute: { label: "Exposure Time", tab: "lighting", unit: "" },
      backlight_compensation: { label: "Backlight Comp", tab: "lighting", unit: "" },
      white_balance_automatic: { label: "Auto White Balance", tab: "lighting", unit: "" },
      white_balance_temperature: { label: "Color Temp", tab: "lighting", unit: "K" },
      power_line_frequency: { label: "Anti-Flicker", tab: "lighting", unit: "" },
      exposure_dynamic_framerate: { label: "Dynamic Low-Light FPS", tab: "lighting", unit: "" },
      zoom_absolute: { label: "Digital Zoom", tab: "lens", unit: "%" },
      pan_absolute: { label: "Pan", tab: "lens", unit: "" },
      tilt_absolute: { label: "Tilt", tab: "lens", unit: "" },
      focus_automatic_continuous: { label: "Auto Focus", tab: "lens", unit: "" },
      focus_absolute: { label: "Manual Focus", tab: "lens", unit: "" },
    };

    let lastCtrlState = { mode: "off", dev: "", ctrls: [], track: null };

    function paintMeter(meterEl, level) {
      if (!meterEl) return;
      const bars = meterEl.children;
      const n = bars.length;
      const lit = Math.round(Math.max(0, Math.min(1, level)) * n);
      for (let i = 0; i < n; i++) {
        const b = bars[i];
        b.className = "strix-vu-bar";
        if (i < lit) b.classList.add(i >= 19 ? "hot" : (i >= 13 ? "mid" : "on"));
      }
    }

    function metaFor(name) {
      if (V4L2_META[name]) return V4L2_META[name];
      const title = String(name || "").replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
      return { label: title, tab: "image", unit: "" };
    }

    function renderCtrlList(mode, dev, ctrls, track) {
      lastCtrlState = { mode, dev, ctrls: ctrls || [], track: track || null };
      if (!ctrlWrap) return;
      if (ctrlTabsEl) {
        ctrlTabsEl.style.display = mode === "host" ? "flex" : "none";
        ctrlTabsEl.querySelectorAll("[data-av-ctrltab]").forEach((b) => {
          b.classList.toggle("on", b.dataset.avCtrltab === avTestState.ctrlTab);
        });
      }

      if (mode === "host") {
        if (!ctrls || !ctrls.length) {
          ctrlWrap.innerHTML = `<p class="strix-conn-note">No hardware V4L2 controls reported for ${escHtml(dev || "camera")}.</p>`;
          return;
        }
        const filtered = ctrls.filter((c) => metaFor(c.name).tab === avTestState.ctrlTab);
        const list = filtered.length ? filtered : ctrls;
        let html = "";
        for (const c of list) {
          const meta = metaFor(c.name);
          const inactiveCls = c.inactive ? " inactive" : "";
          const dis = (c.inactive || c.read_only) ? " disabled" : "";
          const valLabel = meta.unit ? `${c.value} ${meta.unit}` : String(c.value);
          if (c.type === "bool") {
            const on = Number(c.value) !== 0;
            html += `<div class="strix-ctrl-item${inactiveCls}" style="flex-direction:row;align-items:center;justify-content:space-between;">
              <div class="strix-ctrl-head" style="justify-content:flex-start;"><span>${escHtml(meta.label)}</span></div>
              <button type="button" class="strix-switch sm${on ? " on" : ""}" data-v4l2-bool="${escHtml(c.name)}" aria-pressed="${on ? "true" : "false"}"${dis}></button>
            </div>`;
          } else if (c.type === "menu") {
            const opts = c.menu_options || [];
            html += `<div class="strix-ctrl-item${inactiveCls}">
              <div class="strix-ctrl-head"><span>${escHtml(meta.label)}</span><span>${escHtml(valLabel)}</span></div>
              <select class="strix-acc-sel" data-v4l2-menu="${escHtml(c.name)}"${dis}>
                ${opts.map((o) => `<option value="${o.value}" ${Number(o.value) === Number(c.value) ? "selected" : ""}>${escHtml(o.label)}</option>`).join("")}
              </select>
            </div>`;
          } else {
            html += `<div class="strix-ctrl-item${inactiveCls}">
              <div class="strix-ctrl-head"><span>${escHtml(meta.label)}</span><span data-v4l2-val="${escHtml(c.name)}">${escHtml(valLabel)}</span></div>
              <input type="range" class="strix-ctrl-range" data-v4l2-range="${escHtml(c.name)}" min="${c.min}" max="${c.max}" step="${c.step || 1}" value="${c.value}"${dis}>
            </div>`;
          }
        }
        ctrlWrap.innerHTML = html;

        const sendV4l2 = (patch, refresh) => {
          fetch("/v1/local/camera/controls", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ device: dev, controls: patch }),
          }).then((r) => r.json()).then((d) => {
            if (d && d.controls) {
              lastCtrlState.ctrls = d.controls;
              if (refresh && avTestState.camDevice === dev && curAccTab === "av" && !accModal.hidden) {
                renderCtrlList("host", dev, d.controls, null);
              }
            }
          }).catch(() => {});
        };
        ctrlWrap.querySelectorAll("[data-v4l2-bool]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const k = btn.dataset.v4l2Bool;
            const nextV = btn.classList.contains("on") ? 0 : 1;
            sendV4l2({ [k]: nextV }, true);
          });
        });
        ctrlWrap.querySelectorAll("[data-v4l2-menu]").forEach((sel) => {
          sel.addEventListener("change", () => sendV4l2({ [sel.dataset.v4l2Menu]: Number(sel.value) }, true));
        });
        ctrlWrap.querySelectorAll("[data-v4l2-range]").forEach((rng) => {
          rng.addEventListener("input", () => {
            const k = rng.dataset.v4l2Range;
            const meta = metaFor(k);
            const lbl = ctrlWrap.querySelector(`[data-v4l2-val="${k}"]`);
            if (lbl) lbl.textContent = meta.unit ? `${rng.value} ${meta.unit}` : rng.value;
            if (avTestState.camCtrlTimer) clearTimeout(avTestState.camCtrlTimer);
            avTestState.camCtrlTimer = setTimeout(() => sendV4l2({ [k]: Number(rng.value) }, false), 70);
          });
        });
        return;
      }

      if (mode === "browser") {
        let html = `<div class="strix-ctrl-item">
            <div class="strix-ctrl-head"><span>Preview Brightness</span><span id="strixSwBriVal">${avPrefs.camBrightness}%</span></div>
            <input type="range" class="strix-ctrl-range" id="strixSwBri" min="50" max="150" value="${avPrefs.camBrightness}">
          </div>
          <div class="strix-ctrl-item">
            <div class="strix-ctrl-head"><span>Preview Contrast</span><span id="strixSwConVal">${avPrefs.camContrast}%</span></div>
            <input type="range" class="strix-ctrl-range" id="strixSwCon" min="50" max="150" value="${avPrefs.camContrast}">
          </div>
          <div class="strix-ctrl-item">
            <div class="strix-ctrl-head"><span>Preview Saturation</span><span id="strixSwSatVal">${avPrefs.camSaturation}%</span></div>
            <input type="range" class="strix-ctrl-range" id="strixSwSat" min="0" max="200" value="${avPrefs.camSaturation}">
          </div>`;
        const hwNames = ["brightness", "contrast", "saturation", "sharpness", "zoom", "exposureCompensation", "colorTemperature", "focusDistance"];
        const capsObj = track && typeof track.getCapabilities === "function" ? (track.getCapabilities() || {}) : {};
        const setsObj = track && typeof track.getSettings === "function" ? (track.getSettings() || {}) : {};
        for (const hn of hwNames) {
          const cap = capsObj[hn];
          if (cap && typeof cap === "object" && Number.isFinite(cap.min) && Number.isFinite(cap.max)) {
            const val = Number.isFinite(setsObj[hn]) ? setsObj[hn] : cap.min;
            html += `<div class="strix-ctrl-item">
              <div class="strix-ctrl-head"><span>${escHtml(metaFor(hn).label)} (Camera)</span><span data-br-val="${escHtml(hn)}">${val}</span></div>
              <input type="range" class="strix-ctrl-range" data-br-hw="${escHtml(hn)}" min="${cap.min}" max="${cap.max}" step="${cap.step || 1}" value="${val}">
            </div>`;
          }
        }
        ctrlWrap.innerHTML = html;
        const bindSw = (id, key, lblId) => {
          const el = document.getElementById(id);
          const lb = document.getElementById(lblId);
          if (!el) return;
          el.addEventListener("input", () => {
            avPrefs[key] = Number(el.value);
            if (lb) lb.textContent = `${el.value}%`;
            saveAvPrefs();
            applyVideoFilters();
          });
        };
        bindSw("strixSwBri", "camBrightness", "strixSwBriVal");
        bindSw("strixSwCon", "camContrast", "strixSwConVal");
        bindSw("strixSwSat", "camSaturation", "strixSwSatVal");
        ctrlWrap.querySelectorAll("[data-br-hw]").forEach((rng) => {
          rng.addEventListener("input", async () => {
            const k = rng.dataset.brHw;
            const lb = ctrlWrap.querySelector(`[data-br-val="${k}"]`);
            if (lb) lb.textContent = rng.value;
            if (track && typeof track.applyConstraints === "function") {
              try { await track.applyConstraints({ advanced: [{ [k]: Number(rng.value) }] }); } catch {}
            }
          });
        });
        return;
      }

      ctrlWrap.innerHTML = `<p class="strix-conn-note">Camera is currently turned off. Select Host C922 or Browser camera to adjust image controls.</p>`;
    }

    async function refreshBrowserDeviceLabels() {
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      const devs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
      const curCam = camSel.value;
      const curMic = micSel.value;
      const curSpk = spkSel.value;
      const brCams = devs.filter((d) => d.kind === "videoinput");
      const brMics = devs.filter((d) => d.kind === "audioinput");
      const brSpks = devs.filter((d) => d.kind === "audiooutput");

      const hostCamOpts = Array.from(camSel.options).filter((o) => o.value === "off" || o.value.startsWith("host:")).map((o) => `<option value="${escHtml(o.value)}">${escHtml(o.textContent)}</option>`);
      const copts = [...hostCamOpts, '<option value="browser:default">Browser · Default camera</option>'];
      brCams.forEach((d, idx) => { if (d.deviceId) copts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Camera " + (idx + 1)))}</option>`); });
      camSel.innerHTML = copts.join("");
      if (Array.from(camSel.options).some((o) => o.value === curCam)) camSel.value = curCam;

      const hostMicOpts = Array.from(micSel.options).filter((o) => o.value.startsWith("host:")).map((o) => `<option value="${escHtml(o.value)}">${escHtml(o.textContent)}</option>`);
      const mopts = ['<option value="browser:default">Browser · Default mic</option>'];
      brMics.forEach((d, idx) => { if (d.deviceId) mopts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Mic " + (idx + 1)))}</option>`); });
      mopts.push(...hostMicOpts);
      micSel.innerHTML = mopts.join("");
      if (Array.from(micSel.options).some((o) => o.value === curMic)) micSel.value = curMic;

      const sopts = ['<option value="">Default System Speaker</option>'];
      brSpks.forEach((d, idx) => { if (d.deviceId) sopts.push(`<option value="${escHtml(d.deviceId)}">${escHtml(d.label || ("Speaker " + (idx + 1)))}</option>`); });
      spkSel.innerHTML = sopts.join("");
      if (Array.from(spkSel.options).some((o) => o.value === curSpk)) spkSel.value = curSpk;
    }

    async function startCameraPreview() {
      stopCamPreview();
      const myGen = avTestState.camGen;
      const camVal = camSel.value || "off";
      if (hostImg) { hostImg.hidden = true; hostImg.removeAttribute("src"); }
      if (brVid) { brVid.hidden = true; brVid.srcObject = null; }
      if (noCam) noCam.hidden = false;

      if (camVal.startsWith("host:")) {
        const dev = camVal.slice(5);
        avTestState.camDevice = dev;
        if (camBadge) camBadge.textContent = `Host · ${dev}`;
        if (hostImg) {
          hostImg.onload = () => {
            if (myGen === avTestState.camGen && camBadge && hostImg.naturalWidth) {
              camBadge.textContent = `Host · ${dev} · ${hostImg.naturalWidth}×${hostImg.naturalHeight}`;
            }
          };
          hostImg.src = `/v1/local/camera.mjpg?t=${Date.now()}`;
          hostImg.hidden = false;
        }
        if (noCam) noCam.hidden = true;
        if (ctrlWrap) ctrlWrap.innerHTML = `<p class="strix-conn-note">Loading hardware controls…</p>`;
        const ctrlRes = await fetch(`/v1/local/camera/controls?device=${encodeURIComponent(dev)}`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
        if (myGen !== avTestState.camGen || curAccTab !== "av" || accModal.hidden) return;
        renderCtrlList("host", dev, (ctrlRes && ctrlRes.controls) || [], null);
        return;
      }

      if (camVal.startsWith("browser:")) {
        const devId = camVal.slice(8);
        avTestState.camDevice = "";
        if (camBadge) camBadge.textContent = "Browser Camera";
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          renderCtrlList("browser", "", [], null);
          return;
        }
        try {
          const stream = await navigator.mediaDevices.getUserMedia({
            video: devId && devId !== "default" ? { deviceId: { ideal: devId } } : true,
            audio: false,
          });
          if (myGen !== avTestState.camGen || curAccTab !== "av" || accModal.hidden) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          avTestState.camStream = stream;
          const vTrack = stream.getVideoTracks()[0] || null;
          if (brVid && vTrack) {
            brVid.onloadedmetadata = () => {
              if (myGen === avTestState.camGen && camBadge && brVid.videoWidth) {
                camBadge.textContent = `${vTrack.label || "Browser Camera"} · ${brVid.videoWidth}×${brVid.videoHeight}`;
              }
            };
            brVid.srcObject = stream;
            brVid.hidden = false;
            applyVideoFilters();
            if (noCam) noCam.hidden = true;
            if (camBadge) camBadge.textContent = vTrack.label || "Browser Camera";
            renderCtrlList("browser", "", [], vTrack);
          }
          refreshBrowserDeviceLabels();
        } catch (err) {
          if (myGen !== avTestState.camGen || curAccTab !== "av" || accModal.hidden) return;
          if (camBadge) camBadge.textContent = "Camera Blocked";
          if (noCam) {
            noCam.textContent = `Camera permission error: ${err.message || err}`;
            noCam.hidden = false;
          }
          renderCtrlList("browser", "", [], null);
        }
        return;
      }

      avTestState.camDevice = "";
      if (camBadge) camBadge.textContent = "Camera Off";
      if (noCam) noCam.textContent = "Camera is turned off. Pick Host or Browser camera below.";
      renderCtrlList("off", "", [], null);
    }

    async function startMicMonitor(userInitiated = false) {
      stopMicMonitor();
      const myGen = avTestState.micGen;
      const micVal = micSel.value || "browser:default";
      paintMeter(micMeter, 0);
      if (micEnableBtn) micEnableBtn.hidden = true;

      if (micVal.startsWith("host:")) {
        if (micDb) micDb.textContent = "ALSA";
        if (micStatus) micStatus.textContent = `Host mic (${micVal.slice(5)}) ready — click Test Mic to record a 3s sample on strix1.`;
        return true;
      }

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (micDb) micDb.textContent = "Unsupported";
        if (micStatus) micStatus.textContent = "Browser microphone capture requires HTTPS or localhost.";
        return false;
      }

      if (!userInitiated && navigator.permissions && typeof navigator.permissions.query === "function") {
        try {
          const p = await navigator.permissions.query({ name: "microphone" });
          if (myGen !== avTestState.micGen || curAccTab !== "av" || accModal.hidden) return false;
          if (p.state === "denied") {
            if (micDb) micDb.textContent = "Blocked";
            if (micStatus) micStatus.textContent = "Microphone is blocked in site permissions — click the lock/tune icon in your browser bar to allow it, then click Test Mic.";
            return false;
          }
          if (p.state === "prompt") {
            if (micDb) micDb.textContent = "Ready";
            if (micStatus) micStatus.textContent = "Click Enable Meter or Test Mic to allow browser microphone access.";
            if (micEnableBtn) micEnableBtn.hidden = false;
            return false;
          }
        } catch {}
      }

      const mId = micVal.slice(8);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: false,
          audio: {
            ...(mId && mId !== "default" ? { deviceId: { ideal: mId } } : {}),
            echoCancellation: avPrefs.echoCancellation !== false,
            noiseSuppression: avPrefs.noiseSuppression !== false,
            autoGainControl: avPrefs.autoGainControl !== false,
          },
        });
        if (myGen !== avTestState.micGen || curAccTab !== "av" || accModal.hidden) {
          stream.getTracks().forEach((t) => t.stop());
          return false;
        }
        avTestState.micStream = stream;
        if (micEnableBtn) micEnableBtn.hidden = true;
        refreshBrowserDeviceLabels();

        const AC = window.AudioContext || window.webkitAudioContext;
        if (AC) {
          const ctx = new AC();
          if (ctx.state === "suspended") { try { await ctx.resume(); } catch {} }
          const srcNode = ctx.createMediaStreamSource(stream);
          const analyser = ctx.createAnalyser();
          analyser.fftSize = 512;
          srcNode.connect(analyser);
          avTestState.ctx = ctx;
          avTestState.analyser = analyser;
          const bins = new Uint8Array(analyser.fftSize);
          const stepVu = () => {
            if (myGen !== avTestState.micGen || !avTestState.analyser || curAccTab !== "av" || accModal.hidden) return;
            analyser.getByteTimeDomainData(bins);
            let sumSq = 0;
            for (let i = 0; i < bins.length; i++) {
              const n = (bins[i] - 128) / 128;
              sumSq += n * n;
            }
            const rms = Math.sqrt(sumSq / bins.length);
            paintMeter(micMeter, Math.min(1, rms * 3.8));
            if (micDb) {
              const db = rms > 0.0005 ? Math.max(-60, Math.round(20 * Math.log10(rms))) : -60;
              micDb.textContent = `${db} dB`;
            }
            avTestState.raf = requestAnimationFrame(stepVu);
          };
          stepVu();
        }
        if (micStatus) micStatus.textContent = "Live input meter active — speak normally or click Test Mic to record and play back.";
        return true;
      } catch (err) {
        if (myGen !== avTestState.micGen || curAccTab !== "av" || accModal.hidden) return false;
        if (micDb) micDb.textContent = "Blocked";
        if (micEnableBtn) micEnableBtn.hidden = false;
        if (micStatus) {
          const msg = String(err && (err.message || err.name || err));
          micStatus.textContent = /denied|dismissed|allowed/i.test(msg)
            ? `Microphone access ${msg}. Allow Microphone in site settings (address bar icon), then click Enable Meter or Test Mic.`
            : `Microphone error: ${msg}`;
        }
        return false;
      }
    }

    const [avRes, brDevs] = await Promise.all([
      fetch("/v1/local/av/sources").then((r) => (r.ok ? r.json() : null)).catch(() => null),
      (navigator.mediaDevices && navigator.mediaDevices.enumerateDevices) ? navigator.mediaDevices.enumerateDevices().catch(() => []) : Promise.resolve([]),
    ]);
    if (curAccTab !== "av" || accModal.hidden) return;
    const brCams = (brDevs || []).filter((d) => d.kind === "videoinput");
    const brMics = (brDevs || []).filter((d) => d.kind === "audioinput");
    const brSpks = (brDevs || []).filter((d) => d.kind === "audiooutput");

    const copts = ['<option value="off">Off (no camera)</option>'];
    ((avRes && avRes.cameras) || []).forEach((c) => copts.push(`<option value="host:${escHtml(c.id)}">Host · ${escHtml(c.label)}</option>`));
    copts.push('<option value="browser:default">Browser · Default camera</option>');
    brCams.forEach((d, idx) => { if (d.deviceId) copts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Camera " + (idx + 1)))}</option>`); });
    camSel.innerHTML = copts.join("");
    if (Boolean(selfVideo && selfVideo.srcObject)) camSel.value = avPrefs.camDeviceId ? `browser:${avPrefs.camDeviceId}` : "browser:default";
    else if (avRes && avRes.active_camera) camSel.value = `host:${avRes.active_camera}`;
    else if ((avRes && avRes.cameras || []).length) camSel.value = `host:${avRes.cameras[0].id}`;
    else camSel.value = "browser:default";

    const mopts = ['<option value="browser:default">Browser · Default mic</option>'];
    brMics.forEach((d, idx) => { if (d.deviceId) mopts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Mic " + (idx + 1)))}</option>`); });
    ((avRes && avRes.mics) || []).forEach((m) => mopts.push(`<option value="host:${escHtml(m.id)}">Host · ${escHtml(m.label)}</option>`));
    micSel.innerHTML = mopts.join("");
    if (avRes && avRes.active_mic) micSel.value = `host:${avRes.active_mic}`;
    else if (avPrefs.micDeviceId && Array.from(micSel.options).some((o) => o.value === `browser:${avPrefs.micDeviceId}`)) micSel.value = `browser:${avPrefs.micDeviceId}`;
    else micSel.value = "browser:default";

    const sopts = ['<option value="">Default System Speaker</option>'];
    brSpks.forEach((d, idx) => { if (d.deviceId) sopts.push(`<option value="${escHtml(d.deviceId)}">${escHtml(d.label || ("Speaker " + (idx + 1)))}</option>`); });
    spkSel.innerHTML = sopts.join("");
    if (avPrefs.speakerId && Array.from(spkSel.options).some((o) => o.value === avPrefs.speakerId)) spkSel.value = avPrefs.speakerId;
    if (visSel && avRes && avRes.vision_source) visSel.value = avRes.vision_source;

    if (ctrlTabsEl) {
      ctrlTabsEl.querySelectorAll("[data-av-ctrltab]").forEach((btn) => {
        btn.addEventListener("click", () => {
          avTestState.ctrlTab = btn.dataset.avCtrltab;
          renderCtrlList(lastCtrlState.mode, lastCtrlState.dev, lastCtrlState.ctrls, lastCtrlState.track);
        });
      });
    }

    camSel.addEventListener("change", async () => {
      const val = camSel.value || "off";
      if (val.startsWith("host:")) {
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: val.slice(5), vision_source: "host", browser_cam_active: false }),
        }).catch(() => {});
        localCamActive = true;
        localCamHidden = false;
        syncLocalCamVisibility();
      } else if (val.startsWith("browser:")) {
        const id = val.slice(8);
        avPrefs.camDeviceId = id === "default" ? "" : id;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ vision_source: "browser", browser_cam_active: true }),
        }).catch(() => {});
      } else {
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera: "off", browser_cam_active: false }),
        }).catch(() => {});
      }
      await startCameraPreview();
    });

    micSel.addEventListener("change", async () => {
      const val = micSel.value || "browser:default";
      if (val.startsWith("host:")) {
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: val.slice(5) }),
        }).catch(() => {});
      } else {
        const id = val.slice(8);
        avPrefs.micDeviceId = id === "default" ? "" : id;
        saveAvPrefs();
        await fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mic: "off" }),
        }).catch(() => {});
      }
      await startMicMonitor(true);
    });

    if (visSel) {
      visSel.addEventListener("change", () => {
        fetch("/v1/local/av/select", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ vision_source: visSel.value }),
        }).catch(() => {});
      });
    }
    if (fitBtn && stageEl) {
      fitBtn.addEventListener("click", () => {
        avTestState.fitMode = avTestState.fitMode === "fill" ? "contain" : "fill";
        stageEl.classList.toggle("fill", avTestState.fitMode === "fill");
        fitBtn.textContent = avTestState.fitMode === "fill" ? "Fill" : "Fit";
      });
    }
    if (mirBtn) {
      mirBtn.addEventListener("click", () => {
        avPrefs.mirror = avPrefs.mirror === false;
        saveAvPrefs();
        applyMirror();
        mirBtn.textContent = avPrefs.mirror !== false ? "Mirror: On" : "Mirror: Off";
      });
    }
    if (rstBtn) {
      rstBtn.addEventListener("click", async () => {
        const val = camSel.value || "off";
        if (val.startsWith("host:")) {
          const d = await fetch("/v1/local/camera/controls/reset", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ device: val.slice(5) }),
          }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
          if (d && d.controls) renderCtrlList("host", val.slice(5), d.controls, null);
        } else {
          avPrefs.camBrightness = 100;
          avPrefs.camContrast = 100;
          avPrefs.camSaturation = 100;
          saveAvPrefs();
          applyVideoFilters();
          await startCameraPreview();
        }
      });
    }
    [
      [ecSw, "echoCancellation"],
      [nsSw, "noiseSuppression"],
      [agcSw, "autoGainControl"],
    ].forEach(([sw, key]) => {
      if (!sw) return;
      sw.addEventListener("click", () => {
        const nextOn = !sw.classList.contains("on");
        sw.classList.toggle("on", nextOn);
        sw.setAttribute("aria-pressed", nextOn ? "true" : "false");
        avPrefs[key] = nextOn;
        saveAvPrefs();
        if ((micSel.value || "").startsWith("browser:") && avTestState.micStream) {
          startMicMonitor(true);
        }
      });
    });

    if (micEnableBtn) {
      micEnableBtn.addEventListener("click", () => { startMicMonitor(true); });
    }

    if (micTestBtn) {
      micTestBtn.addEventListener("click", async () => {
        const micVal = micSel.value || "browser:default";
        if (micVal.startsWith("host:")) {
          micTestBtn.disabled = true;
          micTestBtn.textContent = "Recording 3s…";
          if (micStatus) micStatus.textContent = `Recording 3 seconds from ${micVal.slice(5)} on strix1…`;
          try {
            const resp = await fetch("/v1/local/mic/test", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ device: micVal.slice(5), duration_s: 3 }),
            });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const blob = await resp.blob();
            const url = URL.createObjectURL(blob);
            const audio = new Audio(url);
            audio.volume = avPrefs.speakerVolume ?? 1.0;
            if (avPrefs.speakerId && typeof audio.setSinkId === "function") {
              try { await audio.setSinkId(avPrefs.speakerId); } catch {}
            }
            avTestState.recAudio = audio;
            if (micStatus) micStatus.textContent = "Playing back host mic recording…";
            audio.onended = () => {
              URL.revokeObjectURL(url);
              if (micStatus) micStatus.textContent = "Host mic test playback complete.";
            };
            await audio.play();
          } catch (err) {
            if (micStatus) micStatus.textContent = `Host mic test error: ${err.message || err}`;
          } finally {
            micTestBtn.disabled = false;
            micTestBtn.textContent = "Test Mic";
          }
          return;
        }

        if (avTestState.rec && avTestState.rec.state === "recording") {
          clearTimeout(avTestState.recTimer);
          clearInterval(avTestState.recCdTimer);
          avTestState.rec.stop();
          return;
        }
        if (!avTestState.micStream || !avTestState.micStream.getAudioTracks().length) {
          const ok = await startMicMonitor(true);
          if (!ok) return;
        }
        if (!avTestState.micStream || !avTestState.micStream.getAudioTracks().length || typeof MediaRecorder === "undefined") {
          if (micStatus) micStatus.textContent = "Browser microphone stream or MediaRecorder unavailable.";
          return;
        }
        const chunks = [];
        const audioOnly = new MediaStream(avTestState.micStream.getAudioTracks());
        const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(t)) || "";
        const rec = mime ? new MediaRecorder(audioOnly, { mimeType: mime }) : new MediaRecorder(audioOnly);
        avTestState.rec = rec;
        let rem = 4;
        micTestBtn.textContent = `Stop (${rem}s)`;
        if (micStatus) micStatus.textContent = "Recording 4 seconds… speak into your mic.";
        avTestState.recCdTimer = setInterval(() => {
          rem -= 1;
          if (rem > 0 && avTestState.rec === rec && rec.state === "recording") {
            micTestBtn.textContent = `Stop (${rem}s)`;
          }
        }, 1000);
        rec.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };
        rec.onstop = async () => {
          clearInterval(avTestState.recCdTimer);
          avTestState.recCdTimer = 0;
          micTestBtn.textContent = "Test Mic";
          avTestState.rec = null;
          if (!chunks.length) {
            if (micStatus) micStatus.textContent = "No audio captured — check your microphone input level.";
            return;
          }
          const blob = new Blob(chunks, { type: rec.mimeType || mime || "audio/webm" });
          const url = URL.createObjectURL(blob);
          const audio = new Audio(url);
          audio.volume = avPrefs.speakerVolume ?? 1.0;
          if (avPrefs.speakerId && typeof audio.setSinkId === "function") {
            try { await audio.setSinkId(avPrefs.speakerId); } catch {}
          }
          avTestState.recAudio = audio;
          if (micStatus) micStatus.textContent = "Playing back your recording…";
          audio.onended = () => {
            URL.revokeObjectURL(url);
            if (micStatus) micStatus.textContent = "Playback complete.";
          };
          audio.play().catch((err) => {
            if (micStatus) micStatus.textContent = `Playback error: ${err.message || err}`;
          });
        };
        rec.start(100);
        avTestState.recTimer = setTimeout(() => {
          if (rec.state === "recording") rec.stop();
        }, 4000);
      });
    }

    spkSel.addEventListener("change", () => {
      avPrefs.speakerId = spkSel.value || "";
      saveAvPrefs();
    });
    if (spkVol) {
      spkVol.addEventListener("input", () => {
        const pct = Number(spkVol.value);
        avPrefs.speakerVolume = Math.max(0, Math.min(1, pct / 100));
        if (spkVolLbl) spkVolLbl.textContent = `${pct}%`;
        saveAvPrefs();
      });
    }
    if (spkTestBtn) {
      spkTestBtn.addEventListener("click", async () => {
        if (avTestState.chimeTimer) {
          clearInterval(avTestState.chimeTimer);
          avTestState.chimeTimer = 0;
          paintMeter(spkMeter, 0);
          spkTestBtn.textContent = "Test Speaker";
          if (spkStatus) spkStatus.textContent = "Speaker test stopped.";
          return;
        }
        const AC = window.AudioContext || window.webkitAudioContext;
        if (!AC) return;
        const ctx = new AC();
        if (avPrefs.speakerId && typeof ctx.setSinkId === "function") {
          try { await ctx.setSinkId(avPrefs.speakerId); } catch {}
        }
        if (ctx.state === "suspended") { try { await ctx.resume(); } catch {} }
        spkTestBtn.textContent = "Stop";
        if (spkStatus) spkStatus.textContent = "Playing Zoom-style test chime…";
        const notes = [523.25, 659.25, 783.99, 1046.5];
        const vol = Math.max(0.02, (avPrefs.speakerVolume ?? 1.0) * 0.25);
        notes.forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          const t0 = ctx.currentTime + idx * 0.22;
          osc.type = "sine";
          osc.frequency.setValueAtTime(freq, t0);
          gain.gain.setValueAtTime(0.0001, t0);
          gain.gain.exponentialRampToValueAtTime(vol, t0 + 0.03);
          gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.32);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(t0);
          osc.stop(t0 + 0.34);
        });
        let tick = 0;
        avTestState.chimeTimer = setInterval(() => {
          tick += 1;
          paintMeter(spkMeter, tick <= 12 ? (0.45 + 0.4 * Math.sin(tick * 0.7)) : 0);
          if (tick > 14) {
            clearInterval(avTestState.chimeTimer);
            avTestState.chimeTimer = 0;
            paintMeter(spkMeter, 0);
            spkTestBtn.textContent = "Test Speaker";
            if (spkStatus) spkStatus.textContent = "Test chime complete.";
            try { ctx.close(); } catch {}
          }
        }, 90);
      });
    }

    startCameraPreview();
    startMicMonitor(false);
  }

  accModal.querySelectorAll("[data-acc-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      openAccessTab(btn.dataset.accTab);
    });
  });
  const accSearch = document.getElementById("strixAccSearch");
  if (accSearch) {
    accSearch.addEventListener("input", () => {
      accFilter = accSearch.value.trim().toLowerCase();
      renderAccessModal();
    });
  }
  accModal.addEventListener("click", (e) => {
    if (e.target === accModal) {
      stopAvTestStreams();
      accModal.hidden = true;
    }
  });
  const accOpenBtn = document.getElementById("strixAccessBtn");
  if (accOpenBtn) {
    accOpenBtn.addEventListener("click", () => {
      openAccessTab(curAccTab || "permissions");
    });
  }

  let lastCardId = "";
  async function refreshStageCard(forceShow = false) {
    try {
      const r = await fetch("/v1/stage/card");
      if (!r.ok) return;
      const d = await r.json();
      if (!d.active || !d.card) {
        if (forceShow) stageCard.hidden = true;
        return;
      }
      const c = d.card;
      const changed = c.id !== lastCardId;
      lastCardId = c.id;
      document.getElementById("strixStageKind").textContent = String(c.kind || "NOTE").toUpperCase();
      document.getElementById("strixStageTitle").textContent = c.title || "Stage";
      const safeBody = escHtml(c.body || "").replace(/```([\s\S]*?)```/g, (_, code) => `<pre>${code}</pre>`);
      document.getElementById("strixStageBody").innerHTML = safeBody;
      const foot = document.getElementById("strixStageFoot");
      const meta = c.metadata || {};
      if (meta.lesson_id) {
        const idx = Number(meta.slide_index || 0);
        const cnt = Number(meta.slide_count || 1);
        foot.innerHTML = `<button type="button" class="strix-acc-btn" id="strixSlidePrev" ${idx <= 0 ? "disabled" : ""}>Prev</button>
          <span style="font-size:12px;color:#94a3b8;">Slide ${idx + 1}/${cnt}</span>
          <button type="button" class="strix-acc-btn" id="strixSlideNext" ${idx >= cnt - 1 ? "disabled" : ""}>Next</button>`;
        const prevBtn = document.getElementById("strixSlidePrev");
        const nextBtn = document.getElementById("strixSlideNext");
        if (prevBtn) prevBtn.addEventListener("click", async () => {
          await fetch("/v1/tutor/present", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lesson_id: meta.lesson_id, slide_index: Math.max(0, idx - 1) }) });
          refreshStageCard(true);
        });
        if (nextBtn) nextBtn.addEventListener("click", async () => {
          await fetch("/v1/tutor/present", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lesson_id: meta.lesson_id, slide_index: Math.min(cnt - 1, idx + 1) }) });
          refreshStageCard(true);
        });
      } else {
        foot.innerHTML = `<button type="button" class="strix-acc-btn" id="strixCardClear">Dismiss</button>`;
        const clr = document.getElementById("strixCardClear");
        if (clr) clr.addEventListener("click", async () => {
          await fetch("/v1/stage/card/clear", { method: "POST" });
          stageCard.hidden = true;
        });
      }
      if (forceShow || changed) stageCard.hidden = false;
    } catch {}
  }

  const stageCloseEl = document.getElementById("strixStageClose");
  if (stageCloseEl) stageCloseEl.addEventListener("click", () => { stageCard.hidden = true; });

  async function pollApprovals() {
    if (document.hidden) return;
    try {
      const r = await fetch("/v1/capabilities/approvals");
      if (!r.ok) return;
      const d = await r.json();
      const pending = d.pending || [];
      if (!pending.length) { aprToast.hidden = true; return; }
      const item = pending[0];
      aprToast.hidden = false;
      aprToast.innerHTML = `<div style="font-size:12px;color:#fbbf24;font-weight:700;margin-bottom:4px;">APPROVAL REQUIRED · ${escHtml(item.source || "tool")}</div>
        <div style="font-size:13.5px;margin-bottom:10px;">${escHtml(item.summary || item.tool)}</div>
        <div style="display:flex;gap:8px;justify-content:flex-end;">
          <button type="button" class="strix-pill off" id="strixAprDeny">Deny</button>
          <button type="button" class="strix-pill ok" id="strixAprAllow">Approve Once</button>
        </div>`;
      document.getElementById("strixAprAllow").addEventListener("click", async () => {
        await fetch("/v1/capabilities/approvals/resolve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: item.id, approved: true }) });
        pollApprovals();
      });
      document.getElementById("strixAprDeny").addEventListener("click", async () => {
        await fetch("/v1/capabilities/approvals/resolve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: item.id, approved: false }) });
        pollApprovals();
      });
    } catch {}
  }

  refreshStageCard(false);
  setInterval(() => refreshStageCard(false), 3000);
  setInterval(pollApprovals, 1500);

  // Screen Share capture -> /v1/local/screen/frame + PWA SW registration
  let scrStream = null;
  let scrTimer = null;
  const scrBtnEl = document.getElementById("strixScreenBtn");
  const stopScreenShare = () => {
    if (scrTimer) { clearInterval(scrTimer); scrTimer = null; }
    if (scrStream) { scrStream.getTracks().forEach((t) => t.stop()); scrStream = null; }
    if (scrBtnEl) { scrBtnEl.classList.remove("on"); scrBtnEl.textContent = "Screen"; }
  };
  if (scrBtnEl) {
    scrBtnEl.addEventListener("click", async () => {
      if (scrStream) { stopScreenShare(); return; }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
        alert("Screen sharing requires HTTPS or localhost in this browser.");
        return;
      }
      try {
        scrStream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 1 }, audio: false });
        const vid = document.createElement("video");
        vid.srcObject = scrStream;
        vid.muted = true;
        await vid.play();
        const canvas = document.createElement("canvas");
        const pushFrame = async () => {
          if (!scrStream || !vid.videoWidth) return;
          const w = Math.min(1280, vid.videoWidth);
          const h = Math.round(vid.videoHeight * (w / vid.videoWidth));
          canvas.width = w; canvas.height = h;
          const ctx = canvas.getContext("2d");
          if (!ctx) return;
          ctx.drawImage(vid, 0, 0, w, h);
          const b64 = canvas.toDataURL("image/jpeg", 0.72);
          await fetch("/v1/local/screen/frame", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_b64: b64, active_app: "Browser Screen Share", window_title: document.title }),
          }).catch(() => {});
        };
        scrStream.getVideoTracks().forEach((tr) => tr.addEventListener("ended", stopScreenShare));
        scrBtnEl.classList.add("on");
        scrBtnEl.textContent = "Screen On";
        await pushFrame();
        scrTimer = setInterval(pushFrame, 2000);
      } catch {
        stopScreenShare();
      }
    });
  }

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
})();
</script>
