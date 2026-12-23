
  /* ===== Pillar 6: Client-side WebGL CAS sharpening & living ambient studio backdrop ===== */
  (function initVisualEnhance() {
    const state = {
      webglEnabled: true,
      backdropEnabled: true,
      sharpness: 0.34,
      canvas: null,
      gl: null,
      prog: null,
      tex: null,
      uTexSize: null,
      uSharp: null,
      rafId: 0,
      rvfcId: 0,
      lastVideo: null,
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

      float luma(vec3 c) {
        return dot(c, vec3(0.299, 0.587, 0.114));
      }

      void main() {
        vec2 px = 1.0 / max(uTexSize, vec2(1.0));
        vec3 c = texture2D(uTex, vUv).rgb;
        vec3 n = texture2D(uTex, vUv + vec2(0.0, -px.y)).rgb;
        vec3 s = texture2D(uTex, vUv + vec2(0.0,  px.y)).rgb;
        vec3 w = texture2D(uTex, vUv + vec2(-px.x, 0.0)).rgb;
        vec3 e = texture2D(uTex, vUv + vec2( px.x, 0.0)).rgb;

        vec3 mn = min(c, min(min(n, s), min(w, e)));
        vec3 mx = max(c, max(max(n, s), max(w, e)));

        // Contrast-adaptive weight: sharpens clean edges (eyes/lips/hair), suppresses noise amplification.
        vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(0.001)), 0.0, 1.0);
        amp = sqrt(amp);
        vec3 wt = -amp * mix(0.0, 0.22, clamp(uSharp, 0.0, 1.0));
        vec3 outCol = (c + (n + s + w + e) * wt) / max(vec3(0.001), 1.0 + 4.0 * wt);

        // Subtle studio tone polish: gentle S-curve micro-contrast & natural skin warmth
        outCol = clamp(outCol, 0.0, 1.0);
        vec3 sCurve = outCol * outCol * (3.0 - 2.0 * outCol);
        outCol = mix(outCol, sCurve, 0.06);
        outCol = clamp(outCol * vec3(1.012, 1.004, 0.992), 0.0, 1.0);
        gl_FragColor = vec4(outCol, 1.0);
      }
    `;

    function applyBackdropMode() {
      const hour = new Date().getHours();
      let tod = "evening";
      if (hour >= 6 && hour < 12) tod = "morning";
      else if (hour >= 12 && hour < 17) tod = "afternoon";
      else if (hour >= 17 && hour < 22) tod = "evening";
      else tod = "night";
      document.body.dataset.strixTod = tod;
      document.body.classList.toggle("strix-ambient-backdrop", Boolean(state.backdropEnabled));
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
      const liveVisible =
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

    function scheduleTick() {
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

    function applyPresenceConfig(pres) {
      if (!pres || typeof pres !== "object") return;
      if (pres.webgl_enhance !== undefined) state.webglEnabled = Boolean(pres.webgl_enhance);
      if (pres.ambient_backdrop !== undefined) state.backdropEnabled = Boolean(pres.ambient_backdrop);
      applyBackdropMode();
      const live = document.getElementById("live");
      if (live) renderFrame(live);
    }

    window.addEventListener("strix:presence-updated", (ev) => {
      applyPresenceConfig(ev && ev.detail);
    });

    fetch("/v1/capabilities")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && d.presence) applyPresenceConfig(d.presence);
        else applyBackdropMode();
      })
      .catch(() => applyBackdropMode());

    applyBackdropMode();
    window.setInterval(applyBackdropMode, 5 * 60 * 1000);
    window.requestAnimationFrame(scheduleTick);
  })();
