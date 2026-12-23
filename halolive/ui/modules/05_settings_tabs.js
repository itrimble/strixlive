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
      presence: "Realtime Presence & Duplex (v0.4)",
      av: "Audio & Video Test",
      connectors: "Connectors",
      folders: "Shared Folders & Project RAG",
      tutor: "Tutor Mode (Any Subject)",
      agents: "Coding-Agent Worktree Dispatcher",
      voice: "Voice Control & Plain-English Narration",
    };

    const subs = {
      presence: "Tune reactive listening, Smart Turn v3.2, streaming voice cloning, gaze awareness, WebGL CAS & Hangout mode",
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
    } else if (curAccTab === "presence") {
      if (!presStatusCache) {
        presStatusCache = await fetch("/v1/presence/status").then((r) => (r.ok ? r.json() : null)).catch(() => null);
      }
      const pres = caps.presence || {};
      const activeCount = [
        pres.reactive_listening !== false,
        pres.smart_turn !== false,
        pres.streaming_tts !== false,
        pres.visual_presence !== false,
        pres.prosody_affect !== false,
        pres.webgl_enhance !== false,
        true,
      ].filter(Boolean).length;
      bodyHtml += `<div class="strix-acc-top strix-acc-top-conn">
        <div class="strix-acc-title-wrap">
          <h2>Realtime Presence &amp; Duplex (v0.4)</h2>
          <p class="strix-acc-sub">${escHtml(subs.presence)}</p>
        </div>
        <div class="strix-conn-actions">
          <span class="strix-pill ok">${activeCount} / 7 Pillars</span>
          <button type="button" class="strix-btn-dark" id="strixPresRefreshBtn">Refresh</button>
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

      if (filterMatch("amd xdna2 npu offload memory summaries briefings vision whisper stt sidecar")) {
        if (!npuCache) {
          npuCache = await fetch("/v1/npu/status").then((r) => (r.ok ? r.json() : null)).catch(() => null);
        }
        const npuPol = caps.npu || {};
        const npuOn = Boolean(npuPol.enabled !== false);
        const npuReach = Boolean(npuCache && npuCache.reachable);
        const npuConf = Boolean(npuCache && npuCache.configured);
        const npuModels = (npuCache && Array.isArray(npuCache.active_models) && npuCache.active_models.length)
          ? npuCache.active_models.join(" + ")
          : ((npuCache && Array.isArray(npuCache.models) && npuCache.models.length)
            ? npuCache.models.slice(0, 2).join(" + ")
            : ((npuCache && npuCache.llm_model) ? `${npuCache.llm_model} + ${npuCache.asr_model}` : "qwen3.5:2b + whisper-v3:turbo"));
        const npuBadgeCls = npuReach ? "ok" : (npuConf ? "warn" : "off");
        const npuBadgeTxt = npuReach ? `Online · ${npuModels}` : (npuConf ? "Standby (Offline)" : "Unconfigured");
        const visOff = String(npuPol.vision_offload || "off");
        const sttMode = String(npuPol.stt_mode || "auto");
        bodyHtml += `<div class="strix-acc-list" style="margin-top:14px;">
          <div class="strix-acc-row">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <strong>AMD XDNA2 NPU Offload</strong>
                <span class="strix-pill ${npuBadgeCls}">${escHtml(npuBadgeTxt)}</span>
              </div>
              <small>Offload episodic summaries, briefings, Whisper fallback, and optional vision to the XDNA2 NPU</small>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex:none;">
              <button type="button" class="strix-btn-dark" id="strixNpuRefreshBtn">Probe</button>
              <button type="button" class="strix-pill ${npuOn ? "ok" : "off"}" data-npu-bool="enabled">${npuOn ? "Enabled" : "Off"}</button>
            </div>
          </div>
          <div class="strix-acc-row">
            <div><strong>Memory Summaries on NPU</strong><small>Summarize calls cleanly on ${escHtml((npuCache && npuCache.llm_model) || "qwen3.5:2b")} without pausing GPU speech</small></div>
            <button type="button" class="strix-pill ${npuPol.memory_summaries !== false ? "ok" : "off"}" data-npu-bool="memory_summaries">${npuPol.memory_summaries !== false ? "Enabled" : "Off"}</button>
          </div>
          <div class="strix-acc-row">
            <div><strong>Proactive Briefings on NPU</strong><small>Polish morning &amp; thermal briefings in plain prose on the NPU sidecar</small></div>
            <button type="button" class="strix-pill ${npuPol.proactive_briefings !== false ? "ok" : "off"}" data-npu-bool="proactive_briefings">${npuPol.proactive_briefings !== false ? "Enabled" : "Off"}</button>
          </div>
          <div class="strix-acc-row">
            <div><strong>Vision Offload</strong><small>Keep fast 414ms vision on 35B iGPU (Hybrid default) or offload frames to NPU</small></div>
            <select class="strix-acc-sel" data-npu-sel="vision_offload">
              <option value="off" ${visOff === "off" ? "selected" : ""}>Off: 35B iGPU Vision (Recommended · Hybrid)</option>
              <option value="camera" ${visOff === "camera" ? "selected" : ""}>Camera only (NPU)</option>
              <option value="all" ${visOff === "all" ? "selected" : ""}>Camera + Screen (NPU)</option>
            </select>
          </div>
          <div class="strix-acc-row">
            <div><strong>Speech-to-Text Routing</strong><small>ROCm Parakeet gives ~106ms speed; NPU Whisper gives 0% iGPU contention</small></div>
            <select class="strix-acc-sel" data-npu-sel="stt_mode">
              <option value="auto" ${sttMode === "auto" ? "selected" : ""}>Auto: ROCm Parakeet + NPU Fallback</option>
              <option value="npu" ${sttMode === "npu" ? "selected" : ""}>NPU Whisper-V3-Turbo (0% iGPU)</option>
              <option value="parakeet" ${sttMode === "parakeet" ? "selected" : ""}>ROCm Parakeet Only</option>
            </select>
          </div>
        </div>`;
      }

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
    } else if (curAccTab === "presence") {
      const pres = caps.presence || {};
      const ps = presStatusCache || {};
      const rl = ps.reactive_listening || {};
      const st = ps.smart_turn || {};
      const ts = (ps.tts_streaming && ps.tts_streaming.tts) || {};
      const vp = ps.visual_presence || {};
      const bMode = String(pres.brain_mode || "cascade");
      const sharpPct = Math.round((pres.webgl_sharpness != null ? Number(pres.webgl_sharpness) : 0.34) * 100);
      const bdTheme = String(pres.backdrop_theme || "auto");

      const rlVal = rl.last_ms ? `${Math.round(10000 / Math.max(1, rl.last_ms))} FPS` : (rl.enabled ? "Armed" : "Off");
      const rlSub = rl.blocks ? `${rl.blocks} blocks · ${rl.last_ms} ms` : "AvatarForcing 2-branch CFG";
      const stVal = st.last_ms ? `${st.last_ms} ms` : (st.available ? "Ready" : "Fallback");
      const stSub = st.calls ? `${st.complete || 0} done · ${st.incomplete || 0} hold` : "8 MB INT8 CPU ONNX · 0% GPU";
      const tsVal = ts.last_tts_ms ? `${Math.round(ts.last_tts_ms)} ms` : (ts.streaming ? "Streaming" : "Ready");
      const tsSub = ts.last_rtf ? `${ts.backend || "tts"} · ${ts.last_rtf}× RTF` : `${ts.backend || "chatterbox"} token-chunk`;
      const vpVal = vp.user_present ? (vp.looking_at_avatar ? "Looking" : "Present") : (vp.landmarker_available ? "Standby" : "Off");
      const vpSub = vp.last_frame_ms
        ? `${vp.last_frame_ms} ms CPU · smile ${Math.round((vp.smile_score || 0) * 100)}%`
        : "MediaPipe 478-pt CPU · 0% GPU";

      bodyHtml += `<div class="strix-pres-grid">
        <div class="strix-pres-card"><span class="strix-pres-k">Reactive Listen</span><strong class="strix-pres-v">${escHtml(rlVal)}</strong><small>${escHtml(rlSub)}</small></div>
        <div class="strix-pres-card"><span class="strix-pres-k">Smart Turn v3.2</span><strong class="strix-pres-v">${escHtml(stVal)}</strong><small>${escHtml(stSub)}</small></div>
        <div class="strix-pres-card"><span class="strix-pres-k">Streaming Voice</span><strong class="strix-pres-v">${escHtml(tsVal)}</strong><small>${escHtml(tsSub)}</small></div>
        <div class="strix-pres-card"><span class="strix-pres-k">Visual Presence</span><strong class="strix-pres-v">${escHtml(vpVal)}</strong><small>${escHtml(vpSub)}</small></div>
      </div>`;

      if (vp.ambient_scene_note) {
        bodyHtml += `<div class="strix-pres-npu-note">
          <span class="strix-pill ready">XDNA2 NPU Glance</span>
          <span>${escHtml(vp.ambient_scene_note)}</span>
        </div>`;
      }

      const convRows = [
        ["reactive_listening", "Reactive Listening (AvatarForcing)", "Drive live nods, smiles, and listener attention from your voice & camera (0 GB extra VRAM)"],
        ["smart_turn", "Smart Turn v3.2 Endpointing", "8 MB CPU ONNX semantic+prosodic turn detection replaces fixed silence timeouts"],
        ["streaming_tts", "Streaming Voice Cloning TTS", "Incremental Chatterbox Turbo token-chunk streaming cuts first-audio wait ~8×"],
        ["prosody_affect", "Voice Prosody & Affect Cues", "Detect excited, quiet, laughing, or rushed tone on CPU to guide natural responses"],
        ["active_backchannel", "Active Listening Nods", "Trigger subtle non-interrupting nods when you pause mid-thought during long turns"],
        ["audio_polish", "Studio Audio Leveling", "Soft-knee RMS loudness normalization and subtle -54 dBFS room-tone continuity"],
      ];
      const visRows = [
        ["webgl_enhance", "Client WebGL CAS Sharpening", "Browser-side 5-tap contrast-adaptive sharpening + warm studio grade (0% server GPU)"],
        ["ambient_backdrop", "Living Studio Backdrop", "Atmospheric ambient backlighting behind the avatar portrait"],
        ["visual_presence", "CPU Visual Presence & Gaze", "MediaPipe 478-landmark gaze, smile, and nod/shake awareness (0% GPU)"],
        ["ambient_npu_glance", "Ambient NPU Scene Glance", "Event-triggered XDNA2 NPU qwen3.5:2b glance on arrival or scene changes (0% iGPU)"],
      ];

      bodyHtml += `<div class="strix-acc-sec" style="padding-left:2px;">Conversation &amp; Voice</div>
      <div class="strix-acc-list">
        <div class="strix-acc-row">
          <div><strong>Conversational Brain Mode</strong><small>Switch live between 81-tool Assistant mode, rapid Hangout banter, or full-duplex Omni</small></div>
          <select class="strix-acc-sel" data-pres-sel="brain_mode">
            <option value="cascade" ${bMode === "cascade" ? "selected" : ""}>Cascade: 35B + 81 Tools (Default)</option>
            <option value="hangout" ${bMode === "hangout" ? "selected" : ""}>Hangout: Low-Latency Banter</option>
            <option value="omni" ${bMode === "omni" ? "selected" : ""}>Omni / Full-Duplex S2S Bridge</option>
          </select>
        </div>
        ${convRows.filter(([, t, d]) => filterMatch(t + " " + d)).map(([k, title, desc]) => {
          const on = pres[k] !== false;
          return `<div class="strix-acc-row">
            <div><strong>${escHtml(title)}</strong><small>${escHtml(desc)}</small></div>
            <button type="button" class="strix-pill ${on ? "ok" : "off"}" data-pres-bool="${k}">${on ? "Enabled" : "Off"}</button>
          </div>`;
        }).join("")}
      </div>
      <div class="strix-acc-sec" style="padding-left:2px;">Visuals &amp; Camera Awareness</div>
      <div class="strix-acc-list">
        <div class="strix-acc-row">
          <div style="flex:1;min-width:0;">
            <div style="display:flex;align-items:center;gap:8px;">
              <strong>WebGL CAS Sharpness</strong>
              <span class="strix-mem-badge" id="strixSharpVal">${sharpPct}%</span>
            </div>
            <small>Dial client-side contrast-adaptive crispness live without adding server GPU load</small>
          </div>
          <input type="range" id="strixSharpSlider" class="strix-range" min="0" max="65" step="1" value="${sharpPct}" aria-label="WebGL CAS Sharpness">
        </div>
        <div class="strix-acc-row">
          <div><strong>Studio Backdrop Lighting</strong><small>Track local time of day automatically or lock a studio lighting mood</small></div>
          <select class="strix-acc-sel" data-pres-sel="backdrop_theme">
            <option value="auto" ${bdTheme === "auto" ? "selected" : ""}>Auto (Time of Day)</option>
            <option value="morning" ${bdTheme === "morning" ? "selected" : ""}>Morning Daylight</option>
            <option value="afternoon" ${bdTheme === "afternoon" ? "selected" : ""}>Afternoon Studio</option>
            <option value="evening" ${bdTheme === "evening" ? "selected" : ""}>Evening Amber Lamp</option>
            <option value="night" ${bdTheme === "night" ? "selected" : ""}>Midnight Indigo</option>
            <option value="obsidian" ${bdTheme === "obsidian" ? "selected" : ""}>Pure Obsidian</option>
          </select>
        </div>
        ${visRows.filter(([, t, d]) => filterMatch(t + " " + d)).map(([k, title, desc]) => {
          const on = pres[k] !== false;
          return `<div class="strix-acc-row">
            <div><strong>${escHtml(title)}</strong><small>${escHtml(desc)}</small></div>
            <button type="button" class="strix-pill ${on ? "ok" : "off"}" data-pres-bool="${k}">${on ? "Enabled" : "Off"}</button>
          </div>`;
        }).join("")}
      </div>`;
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
    main.querySelectorAll("[data-npu-bool]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.npuBool;
        const curNpu = caps.npu || {};
        const curVal = curNpu[k] !== undefined ? Boolean(curNpu[k]) : true;
        postCaps({ npu: { [k]: !curVal } });
      });
    });
    main.querySelectorAll("[data-npu-sel]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const k = sel.dataset.npuSel;
        postCaps({ npu: { [k]: sel.value } });
      });
    });
    main.querySelectorAll("[data-pres-bool]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.presBool;
        const curPres = caps.presence || {};
        const curVal = curPres[k] !== undefined ? Boolean(curPres[k]) : true;
        const nextVal = !curVal;
        postCaps({ presence: { [k]: nextVal } });
        window.dispatchEvent(new CustomEvent("strix:presence-updated", { detail: { ...curPres, [k]: nextVal } }));
      });
    });
    main.querySelectorAll("[data-pres-sel]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const k = sel.dataset.presSel;
        const curPres = caps.presence || {};
        postCaps({ presence: { [k]: sel.value } });
        window.dispatchEvent(new CustomEvent("strix:presence-updated", { detail: { ...curPres, [k]: sel.value } }));
      });
    });
    const presRefBtn = main.querySelector("#strixPresRefreshBtn");
    if (presRefBtn) {
      presRefBtn.addEventListener("click", () => {
        presStatusCache = null;
        renderAccessModal();
      });
    }
    const sharpSlider = main.querySelector("#strixSharpSlider");
    const sharpValEl = main.querySelector("#strixSharpVal");
    if (sharpSlider) {
      sharpSlider.addEventListener("input", () => {
        const pct = Math.max(0, Math.min(65, Number(sharpSlider.value) || 0));
        if (sharpValEl) sharpValEl.textContent = `${pct}%`;
        const val = Math.round(pct) / 100;
        const curPres = caps.presence || {};
        window.dispatchEvent(new CustomEvent("strix:presence-updated", { detail: { ...curPres, webgl_sharpness: val } }));
      });
      sharpSlider.addEventListener("change", () => {
        const pct = Math.max(0, Math.min(65, Number(sharpSlider.value) || 0));
        const val = Math.round(pct) / 100;
        const curPres = caps.presence || {};
        postCaps({ presence: { webgl_sharpness: val } });
        window.dispatchEvent(new CustomEvent("strix:presence-updated", { detail: { ...curPres, webgl_sharpness: val } }));
      });
    }
    const npuRefBtn = document.getElementById("strixNpuRefreshBtn");
    if (npuRefBtn) {
      npuRefBtn.addEventListener("click", async () => {
        npuCache = await fetch("/v1/npu/status?force=1").then((r) => (r.ok ? r.json() : null)).catch(() => null);
        await renderAccessModal();
      });
    }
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

