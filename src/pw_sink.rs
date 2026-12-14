// SPDX-License-Identifier: GPL-2.0-or-later
//! User-session native PipeWire Audio/Sink (`beatdropd --pipewire-sink`).
//!
//! Runs inside the logged-in user's PipeWire session (`beatdropd-pipewire.service`),
//! registers `"Built-in Speakers"` natively in PipeWire, and streams unity-gain stereo
//! `f32` audio + desktop `mvsc` volume + mute state to the privileged system daemon
//! over `/run/omarchy-gravity-audio/audio.sock`.

use std::path::Path;

#[cfg(all(target_os = "linux", feature = "pipewire"))]
mod imp {
    use std::ffi::c_void;
    use std::path::Path;
    use std::time::Duration;

    use tracing::info;

    use crate::ipc::{UnixAudioClient, boottime_ns};

    type AudioCallback = unsafe extern "C" fn(
        userdata: *mut c_void,
        interleaved_stereo: *const f32,
        frames: u32,
        mvsc: f32,
        active: bool,
        muted: bool,
    ) -> bool;

    #[link(name = "pw_sink_shim", kind = "static")]
    #[link(name = "pipewire-0.3")]
    unsafe extern "C" {
        fn beatdrop_pw_run_sink(
            sample_rate: u32,
            period_frames: u32,
            initial_mvsc: f32,
            cb: AudioCallback,
            userdata: *mut c_void,
        ) -> i32;
    }

    struct SinkState {
        client: UnixAudioClient,
        period_frames: usize,
        accum: Vec<f32>,
        first_ns: u64,
        muted_frames: usize,
    }

    impl SinkState {
        fn push_audio(
            &mut self,
            samples: &[f32],
            frames: usize,
            mvsc: f32,
            active: bool,
            muted: bool,
        ) -> std::io::Result<()> {
            let now = boottime_ns()?;
            let chunk_samples = self.period_frames * 2;
            if !active || muted {
                self.accum.clear();
                // Immediate transitions use zero frames. For a small PipeWire
                // quantum, don't flood the server with whole muted periods.
                if !active {
                    self.muted_frames = 0;
                } else {
                    self.muted_frames += frames;
                    if self.muted_frames < self.period_frames {
                        return Ok(());
                    }
                    self.muted_frames %= self.period_frames;
                }
                return self
                    .client
                    .send_interleaved(&[0.; 512], mvsc, active, muted, now);
            }

            self.muted_frames = 0;
            if self.accum.is_empty() {
                self.first_ns = now;
            }
            self.accum.extend_from_slice(samples);
            while self.accum.len() >= chunk_samples {
                self.client.send_interleaved(
                    &self.accum[..chunk_samples],
                    mvsc,
                    true,
                    false,
                    self.first_ns,
                )?;
                self.accum.drain(..chunk_samples);
                self.first_ns = now;
            }
            Ok(())
        }
    }

    unsafe extern "C" fn on_pw_audio(
        userdata: *mut c_void,
        interleaved_stereo: *const f32,
        frames: u32,
        mvsc: f32,
        active: bool,
        muted: bool,
    ) -> bool {
        let state = unsafe { &mut *(userdata as *mut SinkState) };
        let slice = if interleaved_stereo.is_null() || frames == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(interleaved_stereo, (frames as usize) * 2) }
        };
        state
            .push_audio(slice, frames as usize, mvsc, active, muted)
            .is_ok()
    }

    pub fn run(audio_socket: &Path, initial_mvsc: f64) -> Result<(), String> {
        crate::runtime::linux_rt::pin_to_efficiency_cores();
        // Wait briefly for system daemon socket to learn exact period_frames/rate,
        // before publishing. A failed live IPC session must withdraw the sink.
        let mut rate = 48_000u32;
        let mut period = 256u32;
        let mut initial_client = None;
        for _ in 0..20 {
            if let Ok(c) = UnixAudioClient::connect(audio_socket) {
                rate = c.hello.sample_rate_hz;
                period = c.hello.period_frames;
                initial_client = Some(c);
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }

        if initial_client.is_none() || rate != 48_000 || period != 256 {
            return Err("no ready J715 protection service at 48 kHz/256 frames".into());
        }
        let mut state = SinkState {
            client: initial_client.unwrap(),
            period_frames: period as usize,
            accum: Vec::with_capacity((period as usize) * 8),
            first_ns: 0,
            muted_frames: 0,
        };

        info!(
            socket = %audio_socket.display(),
            rate,
            period,
            "starting native PipeWire Built-in Speakers sink"
        );
        let rc = unsafe {
            beatdrop_pw_run_sink(
                rate,
                period,
                initial_mvsc.clamp(0.0, 1.0) as f32,
                on_pw_audio,
                (&mut state as *mut SinkState).cast(),
            )
        };
        if rc != 0 {
            return Err(format!("PipeWire sink exited with status {rc}"));
        }
        Ok(())
    }
}

pub fn run_pipewire_sink(audio_socket: &Path, initial_mvsc: f64) -> Result<(), String> {
    #[cfg(all(target_os = "linux", feature = "pipewire"))]
    {
        imp::run(audio_socket, initial_mvsc)
    }
    #[cfg(not(all(target_os = "linux", feature = "pipewire")))]
    {
        let _ = (audio_socket, initial_mvsc);
        Err("this beatdropd binary was built without --features pipewire on Linux".to_string())
    }
}
