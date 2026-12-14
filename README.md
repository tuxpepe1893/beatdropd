# J715 Gravity voicing for Omarchy

**Experimental, offline only.** This branch targets the 15-inch M4 MacBook
Air and its six-channel speaker path. The program filter belongs before
Aurora's protected output. [Aurora's hardware rules](https://github.com/aurora-silicon/agent-guidelines/blob/main/policy/tracing-guidelines.md#safety-on-hardware)
require active speakerguardd v2 gating and owner approval for speaker playback.
[AID38 qualification](https://github.com/aurora-silicon/speakerguardd/issues/360)
is still open. Keep the normal speaker exclusions.

The package builds a configuration verifier and a private LV2 bundle. The
plug-in accepts stereo at 48 kHz and emits six program lanes to a test host.
It does not open a device, request a lease, read calibration or publish a
desktop sink. Only the host's original SGv2 graph may carry its output to
the amps after qualification. The standalone driver adapter and IPC bridge
are retained for comparison and fault injection. This branch exposes no
direct speaker playback command. The upstream deployment files describe
Gravity Linux and must stay out of an Omarchy install.

Run these software tests inside an isolated build environment with the
locked crates already cached.

```sh
cargo test --frozen --features pipewire -- --test-threads=1
cargo build --release --frozen --bin beatdropd --features verify-only
cargo build --release --frozen --lib --features sgv2-voicing
```

On the digest-verified AID38 speaker-3 path, the joined volume stage
applies the device's square-root HAL curve. The three automated shelves
move their edges together. This follows Aurora's [volume mapping](https://github.com/aurora-silicon/speakerguardd/blob/10d4acb1609efbf40006f81600aead7bca62bc2f/crates/sgv2-core/src/voicing/volume.rs)
and [shelf motion](https://github.com/aurora-silicon/speakerguardd/blob/10d4acb1609efbf40006f81600aead7bca62bc2f/crates/sgv2-core/src/voicing/chain.rs#L442-L457).
The original generic Gravity workers keep their existing taper and filters.
The selection rejects ambiguous anchors, a missing shelf, an unrecognized
range or an unexpected stage order. The file digest check is essential.

The graph keeps the generated volume mapping, lane permutation and
crossover requirements. A missing tuning, invalid volume, unsupported dB
override, invalid sample or incomplete port set produces silence and a
latched fault. A fresh instance is required after deactivation. A software
render showed residual channel differences from Aurora. The SPA host can
return success while both unconfigured plugins output silence. It does
not expose their health through the ordinary input control properties.
Do not infer physical protection from offline output, matched configuration
hashes or a previous check with another daemon.

A hard mute outputs exact zeros. Before admitting new program audio the
filter drains its stored samples on zeros for at least 12,288 frames, including
the mute itself. After 2,048 quiet frames at the new setting it can resume
on fresh input, with 960-frame input and output ramps. A quick mute may therefore clip the
start of a new sound. Failure to settle within a second at a fixed setting
latches a fault. This is an offline mitigation and requires independent review.

## Upstream Gravity Linux background

`beatdropd` is primarily responsible for both speaker safety and tuning in the
Gravity Linux audio stack. It sits between PipeWire and the raw ALSA speaker
PCM device, applying per-model acoustic tuning and real-time thermal,
mechanical, and power-rail protection so Apple Silicon laptop and desktop
speakers sound right without being damaged.

Both open- and closed-loop systems are supported. Closed-loop Macs feed
amplifier I/V sense telemetry into per-driver thermal and mechanical models;
open-loop Macs approximate electrical current and average power directly from
the drive waveform and feed those estimates into the same protection models.

### Upstream features

- **Per-Mac DSP pipeline:** At install time, we extract macOS tuning data for
  the system. At runtime, applies this per board tuning and a number of DSP
  steps including: full signal chain—loudness-compensated master volume (MVSC),
  crosstalk cancellation (XTC), pre-EQ, multiband dynamics (MBDRC), per-driver
  crossover/EQ, protection limiting, and output trim.
- **Fail-closed kernel watchdog:** The kernel driver boots with internal
  speakers muted and exposes an exclusive ALSA `"Speaker Volume Unlock"`
  control backed by a 50 ms hard-IRQ watchdog. `beatdropd` locks and renews
  this lease on every audio period; if the daemon crashes, stalls, or trips a
  safety fault, the kernel immediately hard-mutes the amplifiers.

All Macs are supported, though only MacBook Neo, MacBook Pro 16in M4 Max, and
M5 MacBook Air have been tested at the time of writing. No warranty is
provided; no guarantee is provided as to the safety of your speakers if you use
this code.

## Development and Reverse Engineering

`beatdropd` was created by clean-room reverse engineering of the macOS audio
stack. Specifically, audio samples were run through the macOS audio stack and,
at each step in the DSP stack, the changes to the audio were analyzed to
understand what transformations macOS was performing.

For full reverse engineering details, you can visit:

https://github.com/ADevWithAnIdea/mac-speaker-re

The whole codebase is written from scratch and does not use any code from other
audio safety or tuning daemons.

## Legal

Copyright (c) 2026 The Gravity Linux Contributors

`beatdropd` is licensed under the GNU General Public License, version 2 or (at
your option) any later version (`GPL-2.0-or-later`). See [LICENSE](LICENSE) for
the full text.
