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
    if (isMobileDevice() || Boolean(selfVideo && selfVideo.srcObject)) camSel.value = avPrefs.camDeviceId ? `browser:${avPrefs.camDeviceId}` : "browser:default";
    else if (avRes && avRes.active_camera) camSel.value = `host:${avRes.active_camera}`;
    else if ((avRes && avRes.cameras || []).length) camSel.value = `host:${avRes.cameras[0].id}`;
    else camSel.value = "browser:default";

    const mopts = ['<option value="browser:default">Browser · Default mic</option>'];
    brMics.forEach((d, idx) => { if (d.deviceId) mopts.push(`<option value="browser:${escHtml(d.deviceId)}">Browser · ${escHtml(d.label || ("Mic " + (idx + 1)))}</option>`); });
    ((avRes && avRes.mics) || []).forEach((m) => mopts.push(`<option value="host:${escHtml(m.id)}">Host · ${escHtml(m.label)}</option>`));
    micSel.innerHTML = mopts.join("");
    if (!isMobileDevice() && avRes && avRes.active_mic) micSel.value = `host:${avRes.active_mic}`;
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

