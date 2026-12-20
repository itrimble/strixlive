# StrixLive 5-Part X Launch Thread (Ready Draft — Not Yet Published)

- **Draft JSON:** `content/x/2026-12-18-strixlive-5part.json`
- **Status:** Drafted & validated locally (not queued or posted to X)
- **Takeaway (verbatim in Part 3):** `On unified-memory mini-PCs, a sparse MoE beats a dense 30B model on GUI tool calls by 10x in speed and keeps 85 GB free for video.`
- **Tagged accounts:** `@AIatAMD`, `@AMD`, `@AnushElangovan`, `@trycua`, `@UnslothAI`, `@ggerganov`, `@digitalix`, `@matthewberman`, `@danielhanchen`

---

## Part 1 — Hook + Live Local Avatar Video (265 / 280 chars)

```text
I built a real-time talking AI avatar that runs 100% locally on one 128 GB AMD Strix Halo mini-PC—zero cloud GPUs. It renders 51 FPS lip-synced video with 98 ms voice TTS, pulls 21 W at idle, and still leaves 85 GB of unified RAM free. @AIatAMD @AMD @AnushElangovan
```

- **Video:** `docs/assets/demos/expressions-moods-showcase.mp4` (`1.3 MB`, 20.0 s, `h264 / yuv420p`)
- **Alt text:** `Synthetic male AI avatar demonstrating live speech lip sync, smiles, and facial expressions generated locally on AMD Strix Halo.`

---

## Part 2 — Live Pipeline, Lip Sync & `bench62_v5` + Benchmark Card (248 / 280 chars)

```text
How the live pipeline holds up: AvatarForcing renders at 51 FPS (195.9 ms chunks), barge-in stops audio in 3.1 ms, and LivePortrait joins cut face jumps from 52 to 0. A 0.16 ms normalizer clears math & acronyms (102/112 bench62_v5, 158/158 pytest).
```

- **Image:** `docs/assets/avatar-benchmark-card.png` (`473 KB`, 1600x900)
  - **Alt text:** `StrixLive Avatar Benchmark card showing 51 FPS AvatarForcing render speed, 195.9 ms latency, 102 of 112 bench62_v5 score, and 158 passing tests.`

---

## Part 3 — CUA Benchmark + Stealable Takeaway + Comparison Chart (260 / 280 chars)

```text
Tested @trycua on ROCm: Qwen 35B-A3B MoE hit 12/14 at 67.8 tok/s vs 7/14 for @UnslothAI Muse-Glimmer-30B on @ggerganov llama.cpp. On unified-memory mini-PCs, a sparse MoE beats a dense 30B model on GUI tool calls by 10x in speed and keeps 85 GB free for video.
```

- **Image:** `content/x/assets/benchmark-cua-models.png` (`170 KB`, 2400x820)
  - **Alt text:** `Bar chart comparing Computer-Use Agent tool-calling scores on AMD Strix Halo: 35B-A3B MoE scored 12 of 14 versus 7 of 14 for Muse-Glimmer-30B.`

---

## Part 4 — Codex-Style Access UI, 56 Tools & Capabilities (260 / 280 chars)

```text
It's also a local workbench with 56 tools (32 built-in + 24 MCP): Codex-style access toggles, shared-folder FTS5 RAG, Brave/Exa/Tavily search, interactive Tutor slides, worktree agents, and Z-Image-Turbo portraits that free 100% VRAM. @digitalix @matthewberman
```

- **Image:** `docs/assets/ui/ui-access-settings.png` (`185 KB`)
  - **Alt text:** `StrixLive Access and Capabilities modal with six toggles for web search, shared folders, camera vision, persistent memory, CUA driver, and coding agents.`

---

## Part 5 — Honest Caveats, Repo & Live Site + 2nd Live Video (257 / 280 chars)

```text
Caveats: Qwen3-1.7B cloning runs slower than Chatterbox, so Chatterbox stays default, and weights download separately. Grab the MIT repo & Strix Halo guide @AIatAMD @danielhanchen: https://github.com/itrimble/strixlive https://strixlive.remnantsecurity.com/
```

- **Video:** `docs/assets/demos/90s-rock-frontman.mp4` (`1.4 MB`, 11.6 s, `h264 / yuv420p`)
- **Alt text:** `Synthetic nineties rock frontman avatar speaking cleanly with AvatarForcing NFE=12 video synthesis and Kokoro 82M voice audio.`

---

## Optional Swap-In Public Assets (All Privacy-Clean & Pre-Verified)

- **Closer / fun video alternate for Part 5:** `docs/assets/demos/orange-alley-cat.mp4` (`1.6 MB`, 9.6 s, LivePortrait Animal ROCm `fp32`)
- **Sustained recital video alternate:** `docs/assets/demos/declaration-of-independence.mp4` (`949 KB`, 14.8 s)
- **Additional architecture & UI images:** `content/x/assets/architecture.png`, `docs/assets/ui/ui-tutor-stage.png`, `docs/assets/ui/ui-memory-tab.png`, `docs/assets/ui/ui-engine-stack.png`, `docs/assets/ui/ui-live-call.png`


---

# StrixLive v0.3 — 5-Part X Thread (Dec 19, 2026)

- **Draft JSON:** `content/x/2026-12-19-strixlive-v03-5part.json`
- **Takeaway (verbatim in Part 3):** `One ROCm flag—ROCBLAS_USE_HIPBLASLT=0—cut Qwen3 voice latency 14.4%, and 8-step bf16 AvatarForcing doubled MuseTalk's speed to 61 FPS.`
- **Tagged accounts:** `@AIatAMD`, `@AMD`, `@AnushElangovan`, `@UnslothAI`, `@ggerganov`, `@trycua`, `@digitalix`

---

## Part 1 — Memorable Contrarian Hook + Live Avatar Video (235 / 280 chars)

```text
Everyone assumes a real-time talking AI video avatar with 81 tools needs a cloud GPU rack. Mine runs at 61 FPS on one 128 GB AMD Strix Halo mini-PC—pulling 21 watts at idle and answering on my iPhone over Tailscale. Zero cloud. @AIatAMD @AMD @AnushElangovan
```

- **Video:** `docs/assets/demos/expressions-moods-showcase.mp4`

---

## Part 2 — Shootout Proof + Barge-In & Bench62 Numbers (263 / 280 chars)

```text
The numbers from tonight's shootout on strix1 (gfx1151): AvatarForcing NFE=8 bf16 hit 61.01 FPS (163.9 ms) rendering a full 512x512 head—2x MuseTalk v1.5's 31.17 FPS mouth crop. Interrupt mid-sentence? Audio stops in 2.9 ms. 105/112 bench62_v5, 170/170 pytest.
```

- **Image:** `content/x/assets/benchmark-video-tts.png`

---

## Part 3 — Stealable ROCm Discovery + Benchmark Scorecard (247 / 280 chars)

```text
We chased sluggish local TTS all afternoon—then flipped a single env var. One ROCm flag—ROCBLAS_USE_HIPBLASLT=0—cut Qwen3 voice latency 14.4%, and 8-step bf16 AvatarForcing doubled MuseTalk's speed to 61 FPS. @UnslothAI @ggerganov
```

- **Image:** `docs/assets/avatar-benchmark-card.png`

---

## Part 4 — 21 Connectors, C922 Lab & Touch Mobile UI (264 / 280 chars)

```text
Not a toy demo—a real desk workbench: 21 connectors (BYOK keys, Notion & Obsidian hooks, Outlook OAuth, Mac Companion), a Zoom-style webcam lab with 17 Logitech C922 sliders, Full Bash safety gates & a touch-adaptive phone UI with zero native app. @trycua @digitalix
```

- **Image:** `docs/assets/ui/ui-mobile-showcase.png`

---

## Part 5 — Honest Warts, Links, Question & Second Live Video (278 / 280 chars)

```text
Honest warts: weights fetch separately & amd_verified stays false until a full live cam capture. MIT repo, site & write-up: https://github.com/itrimble/strixlive https://strixlive.remnantsecurity.com/ https://blog.remnantsecurity.com/strixlive/2026-12-19/ What would you wire up?
```

- **Video:** `docs/assets/demos/90s-rock-frontman.mp4`
