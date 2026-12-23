function wire(client) {
  let saidDelta = "";
  let capQueue = [];
  let activeSeg = null;
  let lastSpokenText = "";
  let sawSpeakSegment = false;
  let turnEnded = false;
  let speakingNow = false;
  let capTick = null;
  let anchorWaitTimer = null;

  function setPresenceState(nextState) {
    const clean = String(nextState || "idle");
    if (document.body.dataset.strixState === clean) return;
    document.body.dataset.strixState = clean;
    try {
      window.dispatchEvent(new CustomEvent("strix:state", { detail: { state: clean } }));
    } catch {}
  }
  setPresenceState("idle");

  function clearCapSchedule() {
    if (capTick) { clearInterval(capTick); capTick = null; }
    if (anchorWaitTimer) { clearTimeout(anchorWaitTimer); anchorWaitTimer = null; }
  }
  function resetCaptions({ hide = false } = {}) {
    clearCapSchedule();
    capQueue = [];
    activeSeg = null;
    lastSpokenText = "";
    saidDelta = "";
    sawSpeakSegment = false;
    turnEnded = false;
    if (hide) setCaption("");
  }
  function pumpCaption() {
    if (!activeSeg) {
      clearCapSchedule();
      if (!capQueue.length && turnEnded && lastSpokenText) setCaption(lastSpokenText, { fade: 3500 });
      return;
    }
    const now = performance.now();
    const elapsed = Math.max(0, now - activeSeg.startedAt);
    const dur = Math.max(400, activeSeg.durationMs || 1500);
    const frac = Math.min(1, Math.max(0.08, (elapsed + 60) / dur));
    const nWords = Math.max(1, Math.ceil(frac * activeSeg.words.length));
    const shown = activeSeg.words.slice(0, nWords).join(" ");
    const combined = lastSpokenText ? `${lastSpokenText} ${shown}` : shown;
    setCaption(combined);
    if (elapsed >= dur) {
      lastSpokenText = lastSpokenText ? `${lastSpokenText} ${activeSeg.text}` : activeSeg.text;
      activeSeg = capQueue.length ? capQueue.shift() : null;
      if (activeSeg) {
        activeSeg.startedAt = now;
      } else {
        clearCapSchedule();
        if (turnEnded || !speakingNow) setCaption(lastSpokenText, { fade: 3500 });
      }
    }
  }
  function beginActiveSegment() {
    if (activeSeg || !capQueue.length) return;
    if (anchorWaitTimer) { clearTimeout(anchorWaitTimer); anchorWaitTimer = null; }
    activeSeg = capQueue.shift();
    activeSeg.startedAt = performance.now();
    pumpCaption();
    if (!capTick) capTick = setInterval(pumpCaption, 50);
  }
  function scheduleSegmentStart() {
    if (activeSeg || !capQueue.length) return;
    if (speakingNow) {
      beginActiveSegment();
    } else if (!anchorWaitTimer) {
      anchorWaitTimer = setTimeout(() => {
        anchorWaitTimer = null;
        beginActiveSegment();
      }, 450);
    }
  }

  client.addEventListener("telemetry", (e) => {
    const t = e.detail || {};
    const wasSpeaking = speakingNow;
    speakingNow = t.state === "speaking";
    document.body.classList.toggle("speaking", speakingNow);
    if (speakingNow) {
      setPresenceState("speaking");
    } else if (wasSpeaking && document.body.dataset.strixState === "speaking") {
      setPresenceState("idle");
    }
    if (speakingNow && !wasSpeaking && !activeSeg && capQueue.length) {
      beginActiveSegment();
    } else if (!speakingNow && wasSpeaking && !activeSeg && !capQueue.length && lastSpokenText) {
      setCaption(lastSpokenText, { fade: 3500 });
    }
    if (t.mood && t.mood !== (ENGINE_MOOD[S.mood] || S.mood)) { S.mood = studioMood(t.mood); drawTag(); if (S.tab === "express") renderDrawer(); }
  });
  client.addEventListener("state", (e) => {
    const st = e.detail?.state;
    if (st === "failed" || st === "disconnected") { resetCaptions(); setPresenceState("idle"); setLive("bad", "Connection lost"); }
  });
  client.addEventListener("event", (e) => {
    const ev = e.detail || {};
    if (ev.type === "user.speech_start") { resetCaptions(); setPresenceState("listening"); setCaption("…", { you: true }); }
    else if (ev.type === "user.transcript" && ev.text) { resetCaptions(); setPresenceState("thinking"); setCaption(ev.text, { you: true }); }
    else if (ev.type === "assistant.barge_in") { resetCaptions({ hide: true }); setPresenceState("listening"); }
    else if (ev.type === "assistant.speak_segment") {
      if (ev.index === 0) resetCaptions();
      setPresenceState("speaking");
      sawSpeakSegment = true;
      const clean = spoken(ev.spoken_text || ev.text || "");
      if (clean) {
        const durMs = Number(ev.duration_ms) > 0
          ? Number(ev.duration_ms)
          : Math.max(700, Math.min(30000, Math.round((clean.length / 14.5) * 1000)));
        capQueue.push({ text: clean, words: clean.split(/\s+/), durationMs: durMs });
        scheduleSegmentStart();
      }
    }
    else if (ev.type === "assistant.text_delta" && ev.text) {
      saidDelta += ev.text;
      if (!sawSpeakSegment && !capQueue.length && !activeSeg) {
        setPresenceState("thinking");
        const clean = spoken(saidDelta);
        if (clean) setCaption(clean);
      }
    }
    else if (ev.type === "assistant.turn_end") {
      turnEnded = true;
      if (!speakingNow && !activeSeg && !capQueue.length) setPresenceState("idle");
      if (!sawSpeakSegment && ev.text) {
        setCaption(spoken(ev.text), { fade: 5000 });
        saidDelta = "";
      } else if (!activeSeg && !capQueue.length && lastSpokenText) {
        setCaption(lastSpokenText, { fade: 3500 });
      }
    }
    else if (ev.type === "call.error") toast(ev.error);
    else if (ev.type === "bridge.agent_connected" || ev.type === "bridge.agent_disconnected") refreshRuntime();
  });
}