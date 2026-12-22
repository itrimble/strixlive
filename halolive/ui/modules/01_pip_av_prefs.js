  const KEY = "strixlive.pip.v1";
  const pip = document.getElementById("pip");
  if (!pip || pip.dataset.pipEnhanced) return;
  pip.dataset.pipEnhanced = "1";
  const selfVideo = document.getElementById("selfCam");
  const isMobileDevice = () => {
    const uaMob = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || "");
    return Boolean(uaMob || (navigator.maxTouchPoints > 0 && window.innerWidth <= 1024));
  };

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
  const flipBtn = document.createElement("button");
  flipBtn.type = "button";
  flipBtn.className = "pip-btn";
  flipBtn.id = "pip-flip";
  flipBtn.title = "Switch front / rear camera";
  flipBtn.textContent = "⟳";
  flipBtn.hidden = true;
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
  tools.append(localToggleBtn, ratioBtn, mirrorBtn, flipBtn, avGearBtn, resetBtn);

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
  let localCamHidden = isMobileDevice();
  let localStreamOn = false;
  let localRetryTimer = null;
  let autoCamTriedForCall = false;
  let userTurnedCamOff = false;
  let flippingCam = false;
  const AV_KEY = "strixlive.av.v1";
  let avPrefs = {
    camDeviceId: "",
    micDeviceId: "",
    speakerId: "",
    speakerVolume: 1.0,
    mirror: true,
    facingMode: "user",
    mobileAutoCam: true,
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
    const rearMob = isMobileDevice() && avPrefs.facingMode === "environment" && Boolean(selfVideo && selfVideo.srcObject);
    const on = rearMob ? false : avPrefs.mirror !== false;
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
  flipBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    avPrefs.facingMode = avPrefs.facingMode === "environment" ? "user" : "environment";
    saveAvPrefs();
    applyMirror();
    const bCam = document.getElementById("bCam");
    if (!bCam || !selfVideo || !selfVideo.srcObject) return;
    flippingCam = true;
    bCam.click();
    setTimeout(() => {
      try {
        if (!selfVideo.srcObject && document.body.dataset.scene === "call") {
          bCam.click();
        }
      } finally {
        setTimeout(() => { flippingCam = false; }, 350);
      }
    }, 240);
  });
  avGearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (typeof openAccessTab === "function") openAccessTab("av");
  });
  applyMirror();
  applyVideoFilters();

  if (navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function" && !navigator.mediaDevices.__strixWrapped) {
    const origGum = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    const _gumFallbackNames = new Set(["OverconstrainedError", "NotFoundError", "NotReadableError", "TypeError", "ConstraintNotSatisfiedError"]);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      const next = constraints && typeof constraints === "object" ? { ...constraints } : {};
      if (next.video) {
        if (avPrefs.camDeviceId) {
          next.video = typeof next.video === "object"
            ? { ...next.video, deviceId: { ideal: avPrefs.camDeviceId } }
            : { deviceId: { ideal: avPrefs.camDeviceId } };
        } else if (isMobileDevice()) {
          const vidObj = typeof next.video === "object" ? { ...next.video } : {};
          if (!vidObj.facingMode) {
            vidObj.facingMode = { ideal: avPrefs.facingMode || "user" };
          }
          next.video = vidObj;
        }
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
      try {
        return await origGum(next);
      } catch (err) {
        const name = err && err.name ? String(err.name) : "";
        if (!_gumFallbackNames.has(name) || name === "NotAllowedError") {
          throw err;
        }
        const basic = {};
        if (constraints && typeof constraints === "object") {
          if (constraints.audio) basic.audio = true;
          if (constraints.video) basic.video = true;
        } else {
          basic.audio = true;
        }
        return await origGum(basic);
      }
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

  let lastBrowserCam = Boolean(selfVideo && selfVideo.srcObject);
  function syncBrowserCamServer(nowOn) {
    if (nowOn === lastBrowserCam) return;
    lastBrowserCam = nowOn;
    fetch("/v1/local/av/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ browser_cam_active: nowOn }),
    }).catch(() => {});
  }

  function syncLocalCamVisibility() {
    const mob = isMobileDevice();
    const inCall = document.body.dataset.scene === "call";
    const browserCamOn = Boolean(selfVideo && selfVideo.srcObject);
    syncBrowserCamServer(browserCamOn);
    flipBtn.hidden = !(mob && browserCamOn);
    if (browserCamOn) {
      stopLocalStream();
      localImg.style.display = "none";
      if (selfVideo) {
        selfVideo.style.display = "block";
        selfVideo.play().catch(() => {});
      }
      if (inCall && pip.hidden) pip.hidden = false;
      localToggleBtn.hidden = mob || !localCamActive;
      applyMirror();
      return;
    }
    if (!mob && localCamActive && inCall && !localCamHidden) {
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
      localToggleBtn.hidden = mob || !localCamActive;
      if (!pip.hidden && !browserCamOn && (!localCamActive || mob || localCamHidden)) {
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
      if (st && st.active && !isMobileDevice()) {
        localCamActive = true;
        syncLocalCamVisibility();
      }
    })
    .catch(() => {});

  function maybeAutoStartMobileCam() {
    if (!isMobileDevice() || !window.isSecureContext || avPrefs.mobileAutoCam === false) return;
    if (document.body.dataset.scene !== "call") {
      autoCamTriedForCall = false;
      userTurnedCamOff = false;
      return;
    }
    if (autoCamTriedForCall || userTurnedCamOff) return;
    autoCamTriedForCall = true;
    setTimeout(() => {
      if (document.body.dataset.scene !== "call" || userTurnedCamOff) return;
      if (selfVideo && selfVideo.srcObject) return;
      const bCam = document.getElementById("bCam");
      if (bCam && !bCam.classList.contains("on") && navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function") {
        bCam.click();
        setTimeout(syncLocalCamVisibility, 350);
      }
    }, 700);
  }

  window.addEventListener("beforeunload", stopLocalStream);
  window.addEventListener("resize", () => { if (state) render(false); });
  new MutationObserver(() => {
    syncLocalCamVisibility();
    if (!pip.hidden && state) render(false);
  }).observe(pip, { attributes: true, attributeFilter: ["hidden"] });
  new MutationObserver(() => {
    syncLocalCamVisibility();
    maybeAutoStartMobileCam();
  }).observe(document.body, { attributes: true, attributeFilter: ["data-scene"] });
  if (selfVideo) {
    const onSelfCamChange = () => syncLocalCamVisibility();
    ["loadedmetadata", "playing", "play", "pause", "emptied"].forEach((ev) => {
      selfVideo.addEventListener(ev, onSelfCamChange);
    });
  }
  const bCamBtn = document.getElementById("bCam");
  if (bCamBtn) {
    bCamBtn.addEventListener("click", () => {
      if (!flippingCam && document.body.dataset.scene === "call") {
        userTurnedCamOff = Boolean(selfVideo && selfVideo.srcObject);
      }
      if (localCamActive && !isMobileDevice()) localCamHidden = false;
      setTimeout(syncLocalCamVisibility, 200);
      setTimeout(syncLocalCamVisibility, 600);
    });
  }

