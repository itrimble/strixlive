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

