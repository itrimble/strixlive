---
project: strixlive
title: "StrixLive Hits 61 FPS, 81 Tools, and a Touch-First Mobile Studio"
summary: "Cutting video steps pushed my local talking avatar to 61 frames a second on one mini desktop, sped up speech output by 14.4 percent, and added 21 connectors, hardware camera sliders and a phone layout."
format: longform
category: apps
tags:
  - strix-halo
  - local-ai
  - benchmarks
  - voice-audio
  - agent-workflows
stats: Video speed = 61.0 FPS | Speech suite = 105 of 112 | Active tools = 81 | Tests passed = 170 of 170
---

When I started tightening up the live avatar stack this week, I wanted to stop guessing which model changes actually mattered once everything sat on one machine together. Pushing StrixLive to its latest release on a single shared-memory mini desktop brought real-time video past sixty frames a second, cleared long-standing voice pronunciation stalls, expanded the assistant to eighty-one tools behind a unified connector panel, added hardware webcam controls, and rebuilt the browser interface so phones work naturally over an encrypted tunnel without shipping a separate mobile app.

The biggest jump didn't come from buying faster silicon; it came from stripping out wasted compute in the video and audio generators while breaking two oversized source files into focused modules that I can actually maintain without breaking live calls.

![StrixLive benchmark scorecard showing 61.01 FPS AvatarForcing video, 105 of 112 bench62_v5 score, 12 of 14 CUA WebArena score, and 170 passing tests](strixlive-benchmark-card.png)

*StrixLive v0.3 benchmark scorecard on AMD Strix Halo (`strix1`), recorded December 19, 2026.*

## Sixty-one frames per second without losing lip sync

Our headline render speed jumped from 51 frames per second to 61.01 frames per second after running a head-to-head video shootout on synthetic portraits with `benchmark_video_shootout.py`. Dropping AvatarForcing down from 12 denoising steps (`NFE=12`) to 8 steps (`NFE=8` in `bf16` at 512×512) cut each chunk down to 163.9 milliseconds and peaked at just 2.128 GB of allocated memory. Even better, six steps reached 77.78 FPS (`128.6 ms` per chunk), while MuseTalk v1.5 at `fp16` batch size 8 topped out at 31.17 FPS (`641.6 ms` for 20-frame chunks) and FlashHead Pro hit 20.89 FPS at `NFE=4`. Keeping `NFE=8` as our live default leaves a 2.4× speed cushion above the 25 FPS display target and keeps memory roomy enough to hold the rest of the studio resident alongside the language model.

On the voice side, a clean three-engine timing test showed why runtime flags still make or break ROCm throughput. Kokoro-82M—which I first leaned on when making [my coding agents talk back locally](/coding-agents-local-voice/2026-12-06/)—led latency by a mile at 92.2 to 161.3 milliseconds per utterance (`0.028×` real-time factor), which explains why simple status alerts snap back almost instantly. Chatterbox Turbo averaged 2,062.4 milliseconds at `0.561×` real-time factor, fast enough to stay ahead of playback once streaming starts, while zero-shot cloning with Qwen3-TTS 0.6B trailed at `1.093×` until we toggled `ROCBLAS_USE_HIPBLASLT=0`. That single environment change shaved 14.4% off Qwen3 generation time and brought its real-time factor down to `0.936×`. Because Chatterbox Turbo still streams cleaner cloning headroom during long replies, I kept it as the default voice for Amanda and Velvet while leaving Qwen3 selectable in settings.

![Video and voice shootout comparing AvatarForcing, MuseTalk v1.5, FlashHead Pro, Kokoro, Chatterbox Turbo, and Qwen3-0.6B](strixlive-video-tts-shootout.png)

*Measured video renderer throughput and ROCm speech synthesis latency shootout on strix1 (`gfx1151`), December 19, 2026.*

## Clearing speech rules and splitting a monolith

Pure frame rate doesn't help much if an avatar reads dollar amounts, IPv6 addresses, or command-line flags like punctuation soup. Tuning `clean_for_tts()` in our speech normalizer lifted the `bench62_v5` automated suite from 102 to 105 out of 112 points, including a clean 24 out of 24 across the twelve pronunciation prompts (`A7`–`A18`) with only 0.13 milliseconds of overhead per normalization pass. Measured barge-in cancellation held at 2.9 milliseconds when interrupting mid-sentence, and only four non-TTS reasoning prompts (`#2`, `#3`, `#5`, and `#10` on strict word counts and constraint counting) kept the score shy of a sweep. Alongside those accuracy gains, the full test suite grew to 170 passing pytest checks on `strix1` without a single skip.

The less visible win was untangling the codebase itself. `tools.py` had swelled past 2,500 lines and `gateway_launcher.py` was carrying inline HTML, CSS, and JavaScript alongside API handlers. Splitting the tool layer into ten single-purpose modules inside `halolive/mind/tools/` and pulling the frontend into standalone static assets inside `halolive/ui/` cut `gateway_launcher.py` nearly in half. That cleanup also let us surface 81 live tools cleanly: 49 built-in tools covering weather, web search, memory, hardware telemetry, timers, worktree coding agents, and tutor slides, plus 32 MCP tools loaded over stdio or HTTP.

## Twenty-one connectors, native notes hooks, and a hardware camera lab

Instead of burying search providers, keys, and local bridge permissions across separate tabs, I rolled them into one Connectors drawer covering 21 integrations across Personal, Search, and Developer groups. You can paste API keys directly from the browser for OpenAI, Anthropic, Brave, Exa, Tavily, Serper, GitHub, Hugging Face, and Perplexity, or clear any key in one click. Notion databases and local Obsidian markdown vaults now connect through native memory hooks rather than ad-hoc shell scripts, Outlook OAuth walks cleanly through device login when configured, and a lightweight Mac companion script proxies Apple Reminders and Messages across Tailscale. When a search provider returns an HTTP 402 or quota error, `_EXHAUSTED_PROVIDERS` blacklists it for the rest of the session and routes cleanly to the next healthy engine without stalling the reply.

![Twenty-one connectors inside the StrixLive Settings modal](strixlive-connectors-hub.png)

*The refactored 21-connector settings hub with live search failover, BYOK key management, and redacted Outlook OAuth state, December 19, 2026.*

Setting up calls used to mean guessing how dark the Logitech C922 looked until the room was already live. The new Audio & Video tab exposes all 17 V4L2 camera controls—Brightness, Contrast, Saturation, Sharpness, Gain, exposure mode, white balance, and digital pan/tilt/zoom—beside live Mirror and Fit toggles. Directly underneath sits a Zoom-style 24-bar microphone level meter with hardware echo cancellation switches and a quick speaker chime button so you can verify levels before joining a call. For power users who actually want the assistant editing files on disk, the redesigned Permissions screen separates read-only tools from a prominent orange Full Bash Access gate that defaults to manual confirmation.

![Audio and Video hardware controls with C922 sliders and mic meter](strixlive-av-lab.png)

*Zoom-style Audio & Video lab showing host C922 Image sliders, live Fit/Mirror preview, and audio test controls, December 19, 2026.*

## One interface that shrinks cleanly to an iPhone

Pulling StrixLive up on a phone over Tailscale used to clip settings headers, pin camera controls off-screen, and leave the call drawer fighting the dock. Adding responsive layout rules for small viewports, `100dvh` safe-area spacing, touch detection, horizontal scrolling nav tabs, a collapsible top dock, and a floating Picture-in-Picture toolbar fixes phone access without maintaining a native mobile binary. Pairing that layout with `bin/enable-tailscale-https.sh` gives iOS Safari and Android Chrome real HTTPS microphone permissions on `strix1` right away.

![Three mobile viewports showing StrixLive Home Carousel, 21-Connector Hub, and Live Call Sheet](strixlive-mobile-ui.png)

*Touch-adaptive iPhone layout across the Home Carousel, 21-Connector Settings tab, and Live Call sheet with floating PiP controls, December 19, 2026.*

There are still rough edges worth spelling out plainly. While every unit test, static check, and standalone benchmark number here ran directly on hardware and passed, `amd_verified` intentionally remains `false` in the server health payload until a complete live voice-and-camera call captures fresh end-to-end audio-visual telemetry on disk. Amanda's softened smile clips also remain staged privately offline until we complete another live comparison, model weights still download separately on a fresh clone, and an earlier multi-source sync cleanup wiped the untracked virtualenv and weights folder on my standby box `strix2`, so only `strix1` is serving live traffic tonight. Still, getting 61 FPS local rendering, sub-3 ms interruption recovery, 81 working tools, and full mobile control running out of one box at 21 W idle is the closest this setup has felt to a real daily driver.

## Sources

- [StrixLive repository on GitHub](https://github.com/itrimble/strixlive)
- [StrixLive project showcase and live benchmark summary](https://strixlive.remnantsecurity.com/)
- [Architecture shootout notes and timings (`2026-12-19-architecture-shootout.md`)](https://github.com/itrimble/strixlive/blob/main/docs/benchmarks/2026-12-19-architecture-shootout.md)
