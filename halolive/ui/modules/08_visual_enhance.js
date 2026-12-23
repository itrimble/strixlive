
  /* ===== Pillar 6 & Studio Visual Polish: WebGL CAS, Living Backdrop, State Chip, Calm HUD & Browser Presence ===== */
  (function initVisualEnhance() {
    const SHARP_KEY = "strixlive.cas.sharpness.v1";
    let savedSharp = 0.34;
    try {
      const rawS = localStorage.getItem(SHARP_KEY);
      if (rawS !== null && !Number.isNaN(Number(rawS))) {
        savedSharp = Math.max(0, Math.min(0.65, Number(rawS)));
      }
    } catch {}

    const state = {
      webglEnabled: true,
      backdropEnabled: true,
      backdropTheme: "auto",
      visualPresence: true,
      sharpness: savedSharp,
      canvas: null,
      gl: null,
      prog: null,
      tex: null,
      uTexSize: null,
      uSharp: null,
      rafId: 0,
      rvfcId: 0,
      running: false,
      camTimer: 0,
      camCanvas: null,
      camBusy: false,
    };

    const VS_SRC = `
      attribute vec2 aPos;
      varying vec2 vUv;
      void main() {
        vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
        gl_Position = vec4(aPos, 0.0, 1.0);
      }
    `;

    // AMD FidelityFX-inspired Contrast-Adaptive Sharpening (CAS) + subtle warm studio grade
    const FS_SRC = `
      precision mediump float;
      uniform sampler2D uTex;
      uniform vec2 uTexSize;
      uniform float uSharp;
      varying vec2 vUv;

      void main() {
        vec2 px = 1.0 / max(uTexSize, vec2(1.0));
        vec3 c = texture2D(uTex, vUv).rgb;
        vec3 n = texture2D(uTex, vUv + vec2(0.0, -px.y)).rgb;
        vec3 s = texture2D(uTex, vUv + vec2(0.0,  px.y)).rgb;
        vec3 w = texture2D(uTex, vUv + vec2(-px.x, 0.0)).rgb;
        vec3 e = texture2D(uTex, vUv + vec2( px.x, 0.0)).rgb;

        vec3 mn = min(c, min(min(n, s), min(w, e)));
        vec3 mx = max(c, max(max(n, s), max(w, e)));

        vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(0.001)), 0.0, 1.0);
        amp = sqrt(amp);
        vec3 wt = -amp * mix(0.0, 0.24, clamp(uSharp / 0.65, 0.0, 1.0));
        vec3 outCol = (c + (n + s + w + e) * wt) / max(vec3(0.001), 1.0 + 4.0 * wt);

        // Subtle studio tone polish + ultra-gentle peripheral depth vignette
        outCol = clamp(outCol, 0.0, 1.0);
        vec3 sCurve = outCol * outCol * (3.0 - 2.0 * outCol);
        outCol = mix(outCol, sCurve, 0.055);
        outCol = clamp(outCol * vec3(1.01, 1.003, 0.994), 0.0, 1.0);
        vec2 centered = vUv - vec2(0.5);
        float vig = 1.0 - dot(centered, centered) * 0.14;
        outCol *= clamp(vig, 0.88, 1.0);
        gl_FragColor = vec4(outCol, 1.0);
      }
    `;

    function applyBackdropMode() {
      let tod = state.backdropTheme || "auto";
      if (tod === "auto") {
        const hour = new Date().getHours();
        if (hour >= 6 && hour < 12) tod = "morning";
        else if (hour >= 12 && hour < 17) tod = "afternoon";
        else if (hour >= 17 && hour < 22) tod = "evening";
        else tod = "night";
      }
      if (document.body.dataset.strixTod !== tod) {
        document.body.dataset.strixTod = tod;
      }
      const wantBg = Boolean(state.backdropEnabled);
      if (document.body.classList.contains("strix-ambient-backdrop") !== wantBg) {
        document.body.classList.toggle("strix-ambient-backdrop", wantBg);
      }
    }

    function ensureWebGL(figure) {
      if (state.canvas && state.canvas.isConnected) return Boolean(state.gl);
      const canvas = document.createElement("canvas");
      canvas.id = "strixEnhanceCanvas";
      canvas.className = "strix-enhance-canvas";
      canvas.width = 512;
      canvas.height = 512;
      canvas.setAttribute("aria-hidden", "true");
      figure.appendChild(canvas);
      state.canvas = canvas;

      const gl = canvas.getContext("webgl", { alpha: false, antialias: false, preserveDrawingBuffer: false });
      if (!gl) {
        canvas.style.display = "none";
        return false;
      }

      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
          gl.deleteShader(sh);
          return null;
        }
        return sh;
      };
      const vs = compile(gl.VERTEX_SHADER, VS_SRC);
      const fs = compile(gl.FRAGMENT_SHADER, FS_SRC);
      if (!vs || !fs) {
        canvas.style.display = "none";
        return false;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        canvas.style.display = "none";
        return false;
      }
      gl.useProgram(prog);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, "aPos");
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      state.gl = gl;
      state.prog = prog;
      state.tex = tex;
      state.uTexSize = gl.getUniformLocation(prog, "uTexSize");
      state.uSharp = gl.getUniformLocation(prog, "uSharp");
      return true;
    }

    function renderFrame(liveVideo) {
      const fig = document.getElementById("figure");
      if (!fig || !liveVideo) return;
      const inCall = document.body.dataset.scene === "call";
      const liveVisible =
        inCall &&
        state.webglEnabled &&
        liveVideo.readyState >= 2 &&
        liveVideo.videoWidth > 0 &&
        liveVideo.videoHeight > 0 &&
        window.getComputedStyle(liveVideo).opacity !== "0" &&
        window.getComputedStyle(liveVideo).display !== "none" &&
        !liveVideo.paused;

      if (!liveVisible) {
        if (state.canvas) state.canvas.classList.remove("on");
        liveVideo.classList.remove("strix-webgl-fallback");
        return;
      }
      if (!ensureWebGL(fig)) {
        liveVideo.classList.toggle("strix-webgl-fallback", Boolean(state.webglEnabled));
        return;
      }
      const gl = state.gl;
      const canvas = state.canvas;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.min(1024, Math.max(liveVideo.videoWidth, Math.round(fig.clientWidth * dpr)));
      const targetH = Math.min(1024, Math.max(liveVideo.videoHeight, Math.round(fig.clientHeight * dpr)));
      if (targetW > 0 && targetH > 0 && (canvas.width !== targetW || canvas.height !== targetH)) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(state.prog);
      gl.bindTexture(gl.TEXTURE_2D, state.tex);
      try {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, liveVideo);
      } catch {
        return;
      }
      gl.uniform2f(state.uTexSize, liveVideo.videoWidth, liveVideo.videoHeight);
      gl.uniform1f(state.uSharp, state.sharpness);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      canvas.classList.add("on");
    }

    function stopRenderLoop() {
      state.running = false;
      if (state.rafId) {
        window.cancelAnimationFrame(state.rafId);
        state.rafId = 0;
      }
      if (state.canvas) state.canvas.classList.remove("on");
    }

    function scheduleTick() {
      if (document.body.dataset.scene !== "call" || document.hidden) {
        stopRenderLoop();
        return;
      }
      state.running = true;
      const live = document.getElementById("live");
      if (live) renderFrame(live);
      if (live && typeof live.requestVideoFrameCallback === "function" && !live.paused && state.webglEnabled) {
        state.rvfcId = live.requestVideoFrameCallback(() => {
          scheduleTick();
        });
      } else {
        state.rafId = window.requestAnimationFrame(scheduleTick);
      }
    }

    function maybeStartLoop() {
      if (document.body.dataset.scene === "call" && !document.hidden && !state.running) {
        state.running = true;
        window.requestAnimationFrame(scheduleTick);
      } else if (document.body.dataset.scene !== "call") {
        stopRenderLoop();
      }
    }

    // Floating minimal Cognitive State Chip (Listening / Thinking / Speaking)
    let stateChip = document.getElementById("strixStateChip");
    if (!stateChip) {
      stateChip = document.createElement("div");
      stateChip.id = "strixStateChip";
      stateChip.setAttribute("aria-live", "polite");
      stateChip.innerHTML = `<i class="strix-state-dot"></i><span id="strixStateLabel"></span>`;
      document.body.append(stateChip);
    }
    const stateLabelEl = document.getElementById("strixStateLabel");
    function syncStateChip(rawState) {
      const s = String(rawState || document.body.dataset.strixState || "idle");
      const inCall = document.body.dataset.scene === "call";
      if (!inCall || s === "idle") {
        stateChip.classList.remove("show");
        stateChip.dataset.state = "idle";
        return;
      }
      const txt = s === "listening" ? "Listening" : (s === "thinking" ? "Thinking" : "Speaking");
      if (stateLabelEl) stateLabelEl.textContent = txt;
      stateChip.dataset.state = s;
      stateChip.classList.add("show");
    }
    window.addEventListener("strix:state", (ev) => syncStateChip(ev && ev.detail && ev.detail.state));

    // Auto-fading Calm HUD on desktop during live call (restores instantaneously on move/hover/touch)
    let calmTimer = 0;
    function wakeHud() {
      if (document.body.classList.contains("strix-hud-calm")) {
        document.body.classList.remove("strix-hud-calm");
      }
      if (calmTimer) clearTimeout(calmTimer);
      const isTouch = typeof window.matchMedia === "function" && window.matchMedia("(pointer: coarse)").matches;
      if (isTouch || document.body.dataset.scene !== "call") return;
      calmTimer = window.setTimeout(() => {
        const modal = document.getElementById("strixAccessModal");
        const modalOpen = modal && !modal.hidden;
        const drawerOpen = document.body.classList.contains("drawer");
        if (document.body.dataset.scene === "call" && !modalOpen && !drawerOpen) {
          document.body.classList.add("strix-hud-calm");
        }
      }, 5200);
    }
    ["mousemove", "mousedown", "keydown", "touchstart"].forEach((ev) => {
      window.addEventListener(ev, wakeHud, { passive: true });
    });

    // Browser camera -> Pillar 4 Presence Tracker hook (lightweight ~0.55 Hz 240px JPEG, 0% GPU)
    async function pushBrowserPresenceFrame() {
      if (state.camBusy || !state.visualPresence || document.hidden || document.body.dataset.scene !== "call") return;
      const vid = document.getElementById("selfCam");
      if (!vid || !vid.srcObject || vid.readyState < 2 || !vid.videoWidth) return;
      state.camBusy = true;
      try {
        if (!state.camCanvas) state.camCanvas = document.createElement("canvas");
        const w = 240;
        const h = Math.max(120, Math.round(vid.videoHeight * (w / vid.videoWidth)));
        state.camCanvas.width = w;
        state.camCanvas.height = h;
        const ctx = state.camCanvas.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(vid, 0, 0, w, h);
        const b64 = state.camCanvas.toDataURL("image/jpeg", 0.62);
        await fetch("/v1/presence/frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ frame_b64: b64 }),
        }).catch(() => {});
      } finally {
        state.camBusy = false;
      }
    }
    state.camTimer = window.setInterval(pushBrowserPresenceFrame, 1800);

    function applyPresenceConfig(pres) {
      if (!pres || typeof pres !== "object") return;
      if (pres.webgl_enhance !== undefined) state.webglEnabled = Boolean(pres.webgl_enhance);
      if (pres.ambient_backdrop !== undefined) state.backdropEnabled = Boolean(pres.ambient_backdrop);
      if (pres.backdrop_theme !== undefined) state.backdropTheme = String(pres.backdrop_theme || "auto");
      if (pres.visual_presence !== undefined) state.visualPresence = Boolean(pres.visual_presence);
      if (pres.webgl_sharpness !== undefined && !Number.isNaN(Number(pres.webgl_sharpness))) {
        state.sharpness = Math.max(0, Math.min(0.65, Number(pres.webgl_sharpness)));
        try { localStorage.setItem(SHARP_KEY, String(state.sharpness)); } catch {}
      }
      applyBackdropMode();
      const live = document.getElementById("live");
      if (live) renderFrame(live);
    }

    window.addEventListener("strix:presence-updated", (ev) => {
      applyPresenceConfig(ev && ev.detail);
    });
    document.addEventListener("visibilitychange", maybeStartLoop);
    window.addEventListener("resize", () => {
      const live = document.getElementById("live");
      if (live) renderFrame(live);
    });
    new MutationObserver(() => {
      maybeStartLoop();
      syncStateChip();
      wakeHud();
    }).observe(document.body, { attributes: true, attributeFilter: ["data-scene"] });

    fetch("/v1/capabilities")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && d.presence) applyPresenceConfig(d.presence);
        else applyBackdropMode();
      })
      .catch(() => applyBackdropMode());

    applyBackdropMode();
    window.setInterval(applyBackdropMode, 5 * 60 * 1000);
    maybeStartLoop();
  })();
