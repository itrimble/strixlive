  /* ---- Settings Modal, Narration Card & Interactive Approvals ---- */
  const CHEVRON_SVG = `<svg class="strix-chev" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M6 3.5L10.5 8 6 12.5"/></svg>`;
  const SEARCH_SVG = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="7" cy="7" r="4.5"/><path d="M10.5 10.5L14 14"/></svg>`;

  function navIconSvg(tab) {
    const icons = {
      permissions: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 1.5l5 2v4c0 3.2-2.1 5.6-5 6.8-2.9-1.2-5-3.6-5-6.8v-4l5-2z"/></svg>`,
      presence: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><circle cx="8" cy="8" r="2.2"/><path d="M4.6 4.6a4.8 4.8 0 0 0 0 6.8M11.4 4.6a4.8 4.8 0 0 1 0 6.8M2.5 2.8a7.4 7.4 0 0 0 0 10.4M13.5 2.8a7.4 7.4 0 0 1 0 10.4"/></svg>`,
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
        <button class="strix-acc-nav" data-acc-tab="presence" title="Realtime Presence & Duplex">${navIconSvg("presence")}<span>Presence</span></button>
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
  let npuCache = null;
  let presStatusCache = null;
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
    npuCache = null;
    presStatusCache = null;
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

