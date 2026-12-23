# vTalks Native Audio Intelligence — Research Charter

This document captures the research charter guiding the next evolution of **vTalks** (`src/vtalks/`) before any major speech-native architecture changes are committed.

## Architectural Principle
- **Lila Core (`lila-asi`)** remains responsible for reasoning, memory, and tool orchestration.
- **vTalks** serves as Lila's full-duplex auditory & vocal nervous system — preserving acoustic prosody, timing, emotion, interruptions, and backchannels instead of discarding them at a plain text boundary.

## Key Reference Direction: Fish Realtime-1 Mini & ATD
- **Separation of concerns:** Fish Realtime-1 Mini separates streaming audio reasoning (`Thinker`), streaming turn-detection (`ATD`: interruptions, backchannels, resumed speech, end-of-turn), and speech generation (`Live 3` / `Fish Speech`).
- **Local hardware reality:** The full 35B MoE Thinker (~67 GiB BF16, commercial threshold restrictions) is not a target for local 2-core Broadwell inference, **but** its modular design directly informs our research:
  1. Causal streaming audio representations & prosody retention.
  2. Lightweight dedicated **ATD-class turn-taking & barge-in detector** integrated with `libvtalks_dsp.so`.
  3. Direct speech-to-speech & full-duplex training experiments on Colab GPU, distilled cleanly for local CPU deployment.

## Current Baseline vs. Next Research Stages
- **Today (Live):** Pure-C11 DSP (`libvtalks_dsp.so`: AEC + Wiener Denoise + Speech-Gated AGC + Hybrid VAD), cross-OS audio capture (`libvtalks_audio.so` / `vtalks_audio.dll`), Windows SAPI PTT / `Fn+P` Always-Active Voice input, and warm persistent Kokoro-82M clause-by-clause speech output (`tts_server.py`).
- **Next Dedicated Research Phase:**
  1. Build/benchmark causal streaming audio encoder + ATD turn detector.
  2. Paired conversational + overlap/interruption dataset experiments on Colab.
  3. Distill into a compact local speech-native runtime under `src/vtalks/`.
