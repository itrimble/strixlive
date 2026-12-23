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

  // Polished keyboard ergonomics: Esc closes Settings/Stage, M toggles mic, Shift+Space triggers barge-in.
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (accModal && !accModal.hidden) {
        stopAvTestStreams();
        accModal.hidden = true;
        e.preventDefault();
        return;
      }
      if (stageCard && !stageCard.hidden) {
        stageCard.hidden = true;
        e.preventDefault();
        return;
      }
    }
    const tag = String(e.target && e.target.tagName || "").toUpperCase();
    const editing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(e.target && e.target.isContentEditable);
    if (editing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (document.body.dataset.scene !== "call") return;
    if ((e.key === "m" || e.key === "M") && accModal && accModal.hidden) {
      const micBtn = document.getElementById("bMic");
      if (micBtn) { micBtn.click(); e.preventDefault(); }
    } else if (e.code === "Space" && e.shiftKey && accModal && accModal.hidden) {
      e.preventDefault();
      fetch("/v1/live/barge_in", { method: "POST" }).catch(() => {});
    }
  });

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

  async function maybeShowHttpsBanner() {
    if (window.isSecureContext || document.getElementById("strixHttpsBanner")) return;
    try {
      const d = await fetch("/health").then((r) => (r.ok ? r.json() : null)).catch(() => null);
      const base = d && typeof d.https_url === "string" ? d.https_url.trim() : "";
      if (!base) return;
      const cleanBase = base.replace(/\/+$/, "");
      const targetUrl = cleanBase + (window.location.pathname || "/") + (window.location.search || "");
      const banner = document.createElement("div");
      banner.id = "strixHttpsBanner";
      banner.innerHTML = `<span class="strix-https-txt">Phone mic &amp; cam need HTTPS (enable Tailscale DNS)</span>
        <a class="strix-https-btn" href="${escHtml(targetUrl)}">Open Secure Link</a>
        <button type="button" class="strix-https-dismiss" aria-label="Dismiss">&times;</button>`;
      banner.querySelector(".strix-https-dismiss")?.addEventListener("click", () => banner.remove());
      document.body.append(banner);
    } catch {}
  }
  maybeShowHttpsBanner();

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }
