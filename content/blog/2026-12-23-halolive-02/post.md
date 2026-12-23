---
project: strixlive
title: "StrixLive 0.4 Speaks Sooner, but Its Scorecard Was Too Kind"
summary: "My local talking avatar now usually starts speaking in under half a second. All seven new checks came back green, and one of them was hiding a wrong answer."
format: longform
category: apps
tags:
  - strix-halo
  - local-ai
  - benchmarks
  - voice-audio
stats: Median wait for first sound = 389.6 ms | Before = 3,176.6 ms | Turn clips judged right = 5 of 6 | Speech suite = 105 of 112
---

StrixLive, the talking avatar I run on a small desktop at home, used to need about three seconds to make a sound once it knew what to say. Now its cloned voice usually starts in under half a second. The update also tries to work out when you've finished talking, and whether you're looking at it. My test script said all of that passed, which turned out to be generous.

## The wait got shorter because the voice stopped finishing first

[The version I wrote about on December 19](/strixlive/2026-12-19/) used Chatterbox Turbo for the cloned voice, and it had to finish the whole opening clause before you heard any of it. Version 0.4 hands over the audio in pieces. The first piece is 16 speech tokens, roughly 0.6 seconds of sound, and the rest follows in blocks of 28 with a 14 ms crossfade over each join.

I timed the same sentence both ways on December 23. The median wait went from 3,176.6 ms to 389.6 ms, or 8.15 times shorter.

![Bar chart of five timed runs: 2,719.8 and 3,633.4 ms before streaming, then 2,657.8, 389.6 and 297.8 ms with streaming on](first-audio-runs.svg)

*All five timed runs of the same sentence, charted from the December 23, 2026 benchmark file. Look at the yellow bar: the first streaming run was no faster than the old way.*

That's two runs against three, so I wouldn't hang the decimal point on a wall. The first streaming run took 2,657.8 ms, and I don't know why. The script had already warmed the voice up with a short word.

The speech itself isn't being made eight times faster, either. The final 7.475-second line took 3.87 seconds to generate from start to finish. You just hear the beginning of it much earlier, and in a conversation that's the part I care about. I haven't measured how clean the joins between pieces sound.

## One of the green checks had a wrong answer in it

The other half of a conversation is knowing when to talk. StrixLive now runs [Smart Turn](https://github.com/pipecat-ai/smart-turn), a small open model from the Pipecat project that listens to how a sentence sounds and guesses whether the speaker is done. It took a median of 19.17 ms on the processor, with no graphics chip involved.

I gave it six clips, three complete sentences and three chopped off partway. It got five right. The sixth was "Wait, before you send that email, can you check whether the server is still running?" with everything after the 45 percent mark chopped off. Smart Turn scored it 0.9897 for finished, about as confident as it was on the real endings.

![Chart of Smart Turn scores for six clips, with five marked correct and the cut-off email sentence marked wrong at 0.9897](smart-turn-six-clips.svg)

*Smart Turn's score for each of the six test clips, charted from the December 23, 2026 benchmark file. The orange bar is a cut-off sentence it called finished.*

My script called this a pass, because all it asked was whether the model had run. My own write-up then quoted the two cut-off clips that worked and left out the third. The miss was sitting in the raw file the whole time.

It matters more than one clip in six sounds like it should. With Smart Turn on, StrixLive waits 320 ms of silence before acting, down from 550 ms. When the model says you're not done, it holds for up to 2.3 seconds. When it wrongly says you are, there's now less silence to save you. A second check reads the words themselves, but when I tried it on that email sentence it only objected if the text ended on the comma.

## The avatar was mostly looking at itself

The rest of 0.4 is about presence. The face can react while you talk instead of idling, [MediaPipe's face tracker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) estimates where you're looking and whether you're smiling, and a small analyzer guesses your tone of voice. Each one has its own switch.

![StrixLive v0.4 Presence settings tab showing four live telemetry cards, a 294 ms streaming voice readout, and individual toggles for reactive listening, Smart Turn, streaming voice and gaze](strixlive-presence-settings.png)

*The dedicated Presence tab in StrixLive's settings, captured from the running app on December 23, 2026 after moving all seven presence switches out of Permissions and adding live telemetry cards.*

![StrixLive v0.4 live call view showing the synthetic Studio Host avatar surrounded by a cyan Listening state aura, a floating Listening chip at top center, a Hangout mode pill in the dock, frosted captions, and Express mood controls](strixlive-live-call-v04.png)

*The updated live call stage on December 23, 2026, using a synthetic demo portrait to show the cyan Listening aura, top-center state chip, and one-click Cascade/Hangout pill.*

Here's what the script actually fed them. The listening face heard a synthetic tone, not a person, and rendered a 10-frame block in 154.8 ms, comfortably quicker than the 400 ms that block lasts on screen. The gaze tracker looked at the avatar's own portrait five times, with a median of 11.83 ms. It decided the avatar was present and looking at itself, which is hard to argue with.

So the parts run, and they're fast enough. Whether the nods look natural, or the gaze reading holds up on my face in my office light, is a question for a webcam and an actual conversation.

Two features are further off than their names suggest. The full-duplex mode, where both sides can talk at once, has no model attached yet and falls back to a mode that asks for shorter replies. The 3D head option is a connector waiting for a renderer.

## The wider tests slipped, and one new test cheats

I also reran the 112-point speech and reasoning suite. It scored 105, down from 108 the day before.

![Table comparing the suite on December 22 and 23: total 108 to 105, core prompts 84 to 81, pronunciation steady at 24 of 24](speech-suite-before-after.svg)

*The saved suite result from each day, December 22 and 23, 2026. Pronunciation held at 24 of 24, while the video chunks arrived further apart.*

Two prompts that passed on Tuesday lost points on Wednesday. One asks for a description of a cat without the letter "e", and the answer opened with "A cat is a small, feline animal with soft fur." The gap between video chunks also grew, from 156.5 ms to 254.5 ms. With one saved run per day I can't tell a regression from an off afternoon, so I'm not blaming the new features yet.

Then there's the unit suite. All 190 tests pass when they run together, in 32 seconds. Run the new face-tracking test by itself, though, and it fails every time. I tried it six times. It allows 250 ms for a frame, and a cold tracker needed 318 to 336 ms for its first one. Later frames in the same process took under 2 ms on a blank image. In the full run, something earlier has most likely warmed the tracker up already.

That's a small bug with a real symptom behind it: the avatar's first look at you after a restart costs about a third of a second. I'd rather warm the tracker at startup than raise the limit until the test goes quiet. After that, the turn check needs to fail when an answer is wrong, and I need to sit down in front of the camera and interrupt this thing myself.

## Sources

StrixLive's own files, read December 23, 2026:

- [Version 0.4 benchmark summary](https://github.com/itrimble/strixlive/blob/main/docs/benchmarks/2026-12-23-v04-presence-benchmarks.md) and the [raw results](https://github.com/itrimble/strixlive/blob/main/docs/benchmarks/2026-12-23-v04-presence-benchmarks.json), which include the missed clip
- [The benchmark script](https://github.com/itrimble/strixlive/blob/main/scripts/benchmark_v04_presence.py), which shows what each check was fed

The projects it builds on, opened the same day:

- [Smart Turn](https://github.com/pipecat-ai/smart-turn) and its [model card](https://huggingface.co/pipecat-ai/smart-turn-v3)
- [Chatterbox Turbo model card](https://huggingface.co/ResembleAI/chatterbox-turbo)
- [MediaPipe Face Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [AvatarForcing](https://github.com/taekyungki/AvatarForcing), the model that draws the face
