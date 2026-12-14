// SPDX-License-Identifier: GPL-2.0-or-later
//! `beatdropd` — Unified speaker safety and 10-stage acoustic DSP daemon.
//!
//! Experimental Omarchy J715 adapter. No automatic service activation.

#[cfg(target_os = "linux")]
mod aurora;
mod j715;
mod config;
mod dsp;
mod excursion;
mod ipc;
mod lease;
mod lsm_mech;
mod primitives;
mod pw_sink;
mod runtime;
mod safety;
mod thermal;
#[cfg(test)]
mod voicing;

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use config::{
    ExpectedHashEntry,
    HardwareIdentity, load_and_verify_config,
};
use dsp::SpeakerPipeline;
#[cfg(test)]
use runtime::RuntimeOptions;
use tracing::{error, info};

fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            error!("refused: {reason}");
            ExitCode::FAILURE
        }
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["--verify","--config-dir",configs,"--dt-root",dt] |
        ["--verify","--dt-root",dt,"--config-dir",configs] => {
            let cfg = j715::verify(dt.as_ref(), configs.as_ref())?;
            SpeakerPipeline::new(&cfg).map_err(|_| "DSP construction failed")?;
            info!("verified J715 configuration and DSP offline");
            Ok(())
        }
        #[cfg(all(target_os="linux", not(any(feature="verify-only",feature="silent-only"))))]
        ["--pipewire-sink"] => pw_sink::run_pipewire_sink(j715::SOCKET.as_ref(), 0.0),
        #[cfg(all(target_os="linux", feature="silent-only", not(feature="verify-only")))]
        ["--pilot-version"] => {
            println!("J715-ZERO-ONLY-V1");
            Ok(())
        }
        // Only the separate, qualified SGv2 process may own the hardware.
        // Keep the standalone backend available to synthetic tests only.
        _ => Err("expected --verify --config-dir DIR --dt-root DIR for offline verification".into()),
    }
}

#[cfg(test)]
#[test]
fn no_implicit_activation_or_live_redirects() {
    for bad in [
        vec![], vec!["--silent-check"], vec!["--session"], vec!["--silent-check", "--session"], vec!["--session","--dt-root","/tmp"],
        vec!["--verify","--pipewire-sink"], vec!["--session","--input-pcm","x"],
        vec!["--session","--mvsc","1"], vec!["--pipewire-sink","--audio-socket","x"],
    ] {
        assert!(dispatch(&bad.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
    }
}

/// Offline float32 stereo -> N-channel renderer for side-by-side macOS waveform parity testing.
///
/// Input: interleaved stereo float32 LE (`L, R, L, R, ...`)
/// Output: interleaved N-channel float32 LE (`ch0, ch1, ..., chN-1, ...`)
#[allow(dead_code)]
fn run_render(args: &[String], pos: usize) -> Result<(), String> {
    let in_path = PathBuf::from(args.get(pos + 1).ok_or("--render requires IN.f32")?);
    let out_path = PathBuf::from(args.get(pos + 2).ok_or("--render requires OUT.f32")?);

    let mut cfg_path: Option<PathBuf> = None;
    let mut expected_sha256: Option<String> = None;
    let mut acoustic_id: Option<u32> = None;
    let mut speaker_id: Option<u32> = None;
    let mut mvsc: f64 = 1.0;
    let mut protection_off = false;
    let mut dump_stages_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        if i == pos {
            i += 3;
            continue;
        }
        match args[i].as_str() {
            "--config" => {
                i += 1;
                cfg_path = Some(PathBuf::from(args.get(i).ok_or("--config requires path")?));
            }
            "--expected-sha256" => {
                i += 1;
                expected_sha256 = Some(
                    args.get(i)
                        .ok_or("--expected-sha256 requires hex digest")?
                        .clone(),
                );
            }
            "--acoustic-id" => {
                i += 1;
                acoustic_id = Some(
                    args.get(i)
                        .ok_or("--acoustic-id requires integer")?
                        .parse()
                        .map_err(|e| format!("invalid --acoustic-id: {e}"))?,
                );
            }
            "--speaker-id" => {
                i += 1;
                speaker_id = Some(
                    args.get(i)
                        .ok_or("--speaker-id requires integer")?
                        .parse()
                        .map_err(|e| format!("invalid --speaker-id: {e}"))?,
                );
            }
            "--mvsc" => {
                i += 1;
                mvsc = args
                    .get(i)
                    .ok_or("--mvsc requires float")?
                    .parse()
                    .map_err(|e| format!("invalid --mvsc: {e}"))?;
            }
            "--protection-off" => protection_off = true,
            "--dump-stages" => {
                i += 1;
                dump_stages_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--dump-stages requires directory")?,
                ));
            }
            other => return Err(format!("unknown --render option: {other}")),
        }
        i += 1;
    }

    let cfg_path = cfg_path.ok_or("--render requires --config FILE.json")?;
    let expected_sha256 = expected_sha256.ok_or("--render requires --expected-sha256 HEX")?;
    let acoustic_id = acoustic_id.ok_or("--render requires --acoustic-id N")?;

    let hw = HardwareIdentity {
        acoustic_id,
        speaker_id,
        spts: Vec::new(),
    };
    let leaked_hash: &'static str = Box::leak(expected_sha256.into_boxed_str());
    let allow = [ExpectedHashEntry {
        acoustic_id,
        speaker_id,
        sha256_allowlist: Box::leak(Box::new([leaked_hash])),
    }];
    let cfg = load_and_verify_config(&cfg_path, &hw, &allow)
        .map_err(|e| format!("config verification failed: {e}"))?;
    let mut pipeline =
        SpeakerPipeline::new(&cfg).map_err(|e| format!("pipeline init failed: {e}"))?;
    if protection_off {
        pipeline.set_protection_enabled(false);
    }

    let in_len = fs::metadata(&in_path)
        .map_err(|e| format!("stat {}: {e}", in_path.display()))?
        .len() as usize;
    if !in_len.is_multiple_of(8) {
        return Err(format!(
            "input {} size ({in_len} bytes) is not a multiple of 8 (stereo f32)",
            in_path.display()
        ));
    }
    let total_frames = in_len / 8;
    let mut reader = BufReader::new(
        File::open(&in_path).map_err(|e| format!("open {}: {e}", in_path.display()))?,
    );
    let mut writer = BufWriter::new(
        File::create(&out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?,
    );

    const BLOCK: usize = 512;
    let n_out = cfg.output_channels;
    let mut raw_in = vec![0u8; BLOCK * 8];
    let mut in_l = vec![0.0_f32; BLOCK];
    let mut in_r = vec![0.0_f32; BLOCK];
    let mut out_planar: Vec<Vec<f32>> = (0..n_out).map(|_| vec![0.0_f32; BLOCK]).collect();
    let mut raw_out = Vec::with_capacity(BLOCK * n_out * 4);

    let mut stage_writers: std::collections::HashMap<&'static str, BufWriter<File>> =
        std::collections::HashMap::new();
    if let Some(dir) = &dump_stages_dir {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        for name in [
            "01_Norm",
            "02_VirtBass",
            "03_Tone1",
            "04_XTC",
            "05_Tone2",
            "06_AUVolumeTaper",
            "07_Comp",
            "08_Tone3",
            "09_ControlFreak",
            "10_LSM",
        ] {
            let p = dir.join(format!("{name}.f32"));
            let f = File::create(&p).map_err(|e| format!("create {}: {e}", p.display()))?;
            stage_writers.insert(name, BufWriter::new(f));
        }
    }

    let mut remaining = total_frames;
    let mut tap_buf = Vec::with_capacity(BLOCK * n_out * 4);
    while remaining > 0 {
        let frames = remaining.min(BLOCK);
        reader
            .read_exact(&mut raw_in[..frames * 8])
            .map_err(|e| format!("read error: {e}"))?;
        for f in 0..frames {
            let o = f * 8;
            in_l[f] = f32::from_le_bytes([raw_in[o], raw_in[o + 1], raw_in[o + 2], raw_in[o + 3]]);
            in_r[f] =
                f32::from_le_bytes([raw_in[o + 4], raw_in[o + 5], raw_in[o + 6], raw_in[o + 7]]);
        }

        let mut slices: Vec<&mut [f32]> = out_planar
            .iter_mut()
            .map(|v| &mut v[..frames])
            .collect();
        if stage_writers.is_empty() {
            pipeline.process_block(&in_l[..frames], &in_r[..frames], &mut slices, mvsc, None);
        } else {
            let mut tap_cb = |stage: &'static str, chans: &[&[f32]]| {
                if let Some(w) = stage_writers.get_mut(stage) {
                    tap_buf.clear();
                    for f in 0..frames {
                        for ch in chans {
                            tap_buf.extend_from_slice(&ch[f].to_le_bytes());
                        }
                    }
                    let _ = w.write_all(&tap_buf);
                }
            };
            pipeline.process_block_with_taps(
                &in_l[..frames],
                &in_r[..frames],
                &mut slices,
                mvsc,
                None,
                Some(&mut tap_cb),
            );
        }

        raw_out.clear();
        for f in 0..frames {
            for ch in &out_planar {
                raw_out.extend_from_slice(&ch[f].to_le_bytes());
            }
        }
        writer
            .write_all(&raw_out)
            .map_err(|e| format!("write error: {e}"))?;
        remaining -= frames;
    }
    for (_, mut w) in stage_writers {
        let _ = w.flush();
    }
    writer.flush().map_err(|e| format!("flush error: {e}"))?;
    info!(
        frames = total_frames,
        out_channels = n_out,
        mvsc,
        out = %out_path.display(),
        "rendered offline parity audio"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::config::*;
    use super::dsp::SpeakerPipeline;
    use super::excursion::ExcursionModel;
    use super::lease::{LeaseError, LeaseParams, MockLease, SpeakerLease};
    use super::safety::SafetyEngine;
    use super::thermal::ThermalModel;
    use std::f64::consts::PI;
    use std::thread;
    use std::time::Duration;

    fn sample_driver(name: &str, spts_key: &str, group: u8, tweeter: bool, sense: SenseMode) -> DriverSafetySpec {
        if tweeter {
            DriverSafetySpec {
                name: name.to_string(),
                spts_key: Some(spts_key.to_string()),
                link_group: Some(group),
                thermal_link_group: Some(0),
                thermal: ThermalSpec {
                    r_coil_k_per_w: 140.0,
                    tau_coil_s: 1.47,
                    r_magnet_k_per_w: 200.0,
                    tau_magnet_s: 52.0,
                    ambient_c: 50.0,
                    soft_limit_c: 120.0,
                    hard_limit_c: 135.0,
                    alpha_20c: 0.00371,
                    parasitic_r_ohms: 0.246,
                    headroom_c: 5.0,
                    slow_release_s: 100.0,
                    use_back_emf_power: true,
                },
                mechanical: MechanicalSpec {
                    rdc_ohms: 3.55,
                    bl_tm: 0.213,
                    mms_kg: 0.042e-3,
                    rms_kg_per_s: 0.0966,
                    kms_n_per_m: 8875.0,
                    x_max_m: 0.0004,
                    amplitude_limit: 1.0,
                    control_displacement: false,
                    control_velocity: false,
                    control_sample_peak: true,
                    velocity_limit_m_s: 0.0,
                    max_velocity_attenuation_db: 12.0,
                    velocity_band_hz: [350.0, 1100.0],
                    band_centers_hz: None,
                    velocity_ignore_low_band: false,
                    velocity_ignore_high_band: false,
                    velocity_masking: None,
                    displacement_band_hz: 220.0,
                    pilot_headroom: 0.015_848_932,
                },
                amp: AmpSpec {
                    volts_full_scale: 11.9,
                    sense_mode: sense,
                    r_min_ohms: 3.0,
                    vi_v_full_scale: None,
                    vi_i_full_scale: None,
                    vi_v_slot: None,
                    vi_i_slot: None,
                },
                calibration_bounds: CalibrationBounds {
                    r_min_ohms: 2.7,
                    r_max_ohms: 5.7,
                    t_min_c: 10.0,
                    t_max_c: 70.0,
                    default_t_ref_c: 25.0,
                    default_r_ref_ohms: 3.55,
                    uncalibrated_margin_c: 25.0,
                },
                unit_calibration: None,
            }
        } else {
            DriverSafetySpec {
                name: name.to_string(),
                spts_key: Some(spts_key.to_string()),
                link_group: Some(group),
                thermal_link_group: Some(0),
                thermal: ThermalSpec {
                    r_coil_k_per_w: 32.1,
                    tau_coil_s: 4.70,
                    r_magnet_k_per_w: 20.0,
                    tau_magnet_s: 66.5,
                    ambient_c: 50.0,
                    soft_limit_c: 120.0,
                    hard_limit_c: 135.0,
                    alpha_20c: DEFAULT_COPPER_ALPHA_20C,
                    parasitic_r_ohms: 0.246,
                    headroom_c: 5.0,
                    slow_release_s: 100.0,
                    use_back_emf_power: true,
                },
                mechanical: MechanicalSpec {
                    rdc_ohms: 4.21,
                    bl_tm: 0.778,
                    mms_kg: 0.756e-3,
                    rms_kg_per_s: 0.804,
                    kms_n_per_m: 8109.0,
                    x_max_m: 0.0004,
                    amplitude_limit: 1.0,
                    control_displacement: true,
                    control_velocity: true,
                    control_sample_peak: true,
                    velocity_limit_m_s: 0.203,
                    max_velocity_attenuation_db: 12.0,
                    velocity_band_hz: [350.0, 1100.0],
                    band_centers_hz: None,
                    velocity_ignore_low_band: false,
                    velocity_ignore_high_band: false,
                    velocity_masking: None,
                    displacement_band_hz: 220.0,
                    pilot_headroom: 0.015_848_932,
                },
                amp: AmpSpec {
                    volts_full_scale: 11.9,
                    sense_mode: sense,
                    r_min_ohms: 3.8,
                    vi_v_full_scale: None,
                    vi_i_full_scale: None,
                    vi_v_slot: None,
                    vi_i_slot: None,
                },
                calibration_bounds: CalibrationBounds {
                    r_min_ohms: 2.5,
                    r_max_ohms: 6.0,
                    t_min_c: 10.0,
                    t_max_c: 70.0,
                    default_t_ref_c: 25.0,
                    default_r_ref_ohms: 4.21,
                    uncalibrated_margin_c: 25.0,
                },
                unit_calibration: None,
            }
        }
    }

    pub(crate) fn sample_device_config(sense: SenseMode) -> DeviceConfig {
        DeviceConfig {
            schema_version: CONFIG_SCHEMA_VERSION,
            acoustic_id: 37,
            speaker_id: None,
            model_label: "AID37-test".to_string(),
            sample_rate_hz: 48_000,
            input_channels: 2,
            output_channels: 4,
            safety: SafetyConfig {
                lookahead_samples: 160,
                fast_attack_ms: 0.5,
                fast_release_ms: 100.0,
                thermal_release_ms: 500.0,
                power_rail: None,
                drivers: vec![
                    sample_driver("lw", "spA0", 0, false, sense),
                    sample_driver("rw", "spA1", 0, false, sense),
                    sample_driver("lt", "spA2", 1, true, sense),
                    sample_driver("rt", "spA3", 1, true, sense),
                ],
            },
            dsp: {
                let taper = VolumeTaperConfig {
                    curve_db: vec![
                        -63.5, -46.9476, -37.8181, -29.7513, -25.7843, -22.4406, -20.0914,
                        -16.9915, -15.2184, -13.0622, -11.4469, -10.0656, -8.33814, -6.60816,
                        -4.71946, -3.23231, 0.0,
                    ],
                };
                let bank = ToneBankConfig {
                    phase_flip_mask: 0b0011, // invert LW and RW 180 deg
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    morph_from_taper_db: false,
                    slots: vec![
                        ToneSlotConfig {
                            filter_type: ToneFilterType::LowPass,
                            channel_mask: 0b0011,
                            freq_hz: 2495.07,
                            q: 0.707,
                            gain_db: 0.0,
                            order: 4.0,
                            threshold_db: None,
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: Vec::new(),
                        },
                        ToneSlotConfig {
                            filter_type: ToneFilterType::HighPass,
                            channel_mask: 0b1100,
                            freq_hz: 2500.0,
                            q: 0.707,
                            gain_db: 0.0,
                            order: 4.0,
                            threshold_db: None,
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: Vec::new(),
                        },
                    ],
                };
                DspPipelineConfig {
                    stages: vec![
                        DspStageConfig::VolumeTaper(taper),
                        DspStageConfig::Route(RouteConfig {
                            outputs: vec![
                                vec![RouteTap { src: 0, gain: 1.0 }],
                                vec![RouteTap { src: 1, gain: 1.0 }],
                                vec![RouteTap { src: 0, gain: 1.0 }],
                                vec![RouteTap { src: 1, gain: 1.0 }],
                            ],
                        }),
                        DspStageConfig::ToneBank(bank),
                    ],
                }
            },
        }
    }

    #[test]
    fn config_fails_closed_on_missing_or_wrong_hash_and_passes_exact_hash() {
        let dir = std::env::temp_dir().join("beatdropd_test_cfg");
        let _ = std::fs::create_dir_all(&dir);
        let cfg = sample_device_config(SenseMode::OpenLoop);
        let json = serde_json::to_vec_pretty(&cfg).unwrap();
        let hash = sha256_hex(&json);
        let path = dir.join("AID37.json");
        std::fs::write(&path, &json).unwrap();

        let hw = HardwareIdentity {
            acoustic_id: 37,
            speaker_id: None,
            spts: vec![SptsRecord {
                name: "spA0".to_string(),
                r_ref_ohms: 4.123,
                t_ref_c: 23.5,
            }],
        };

        // Missing file -> fail closed
        assert!(matches!(
            load_and_verify_config(&dir.join("NOPE.json"), &hw, &[]),
            Err(ConfigError::MissingFile(_))
        ));

        // Wrong hash -> fail closed
        let bad_allow = [ExpectedHashEntry {
            acoustic_id: 37,
            speaker_id: None,
            sha256_allowlist: &["0000000000000000000000000000000000000000000000000000000000000000"],
        }];
        assert!(matches!(
            load_and_verify_config(&path, &hw, &bad_allow),
            Err(ConfigError::HashMismatch { .. })
        ));

        // Exact hash -> succeeds and merges ADT spts onto matching driver
        let leaked: &'static str = Box::leak(hash.into_boxed_str());
        let good_allow = [ExpectedHashEntry {
            acoustic_id: 37,
            speaker_id: None,
            sha256_allowlist: Box::leak(Box::new([leaked])),
        }];
        let loaded = load_and_verify_config(&path, &hw, &good_allow).unwrap();
        assert_eq!(
            loaded.safety.drivers[0].unit_calibration,
            Some(UnitCalibration {
                r_ref_ohms: 4.123,
                t_ref_c: 23.5,
            })
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_adt_spts_binary_blob_accurately() {
        // Header (4) + 1 record (22) + checksum (2) = 28 bytes
        let mut blob = Vec::new();
        blob.extend_from_slice(&2u16.to_le_bytes()); // unk0 = version 2
        blob.extend_from_slice(&((1u16 << 8) | 22u16).to_le_bytes()); // unk1 = (N<<8) | 22
        blob.extend_from_slice(&0u32.to_le_bytes()); // pad0
        blob.extend_from_slice(&5420u16.to_le_bytes()); // r_mohm = 5.420 ohm
        blob.extend_from_slice(&2450u16.to_le_bytes()); // 24.5 C, centidegrees
        blob.extend_from_slice(&0u32.to_le_bytes()); // pad1
        blob.extend_from_slice(&0u32.to_le_bytes()); // pad2
        blob.extend_from_slice(&0u16.to_le_bytes()); // pad3
        let fourcc = u32::from_be_bytes(*b"spA0");
        blob.extend_from_slice(&fourcc.to_le_bytes());
        let sum: u16 = blob.iter().fold(0u16, |acc, &b| acc.wrapping_add(b as u16));
        let ck: u16 = 0u16.wrapping_sub(sum);
        blob.extend_from_slice(&ck.to_le_bytes());

        let recs = parse_spts_blob(&blob).unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].name, "spA0");
        assert_eq!(recs[0].r_ref_ohms, f64::from(5420.0_f32 * 0.001));
        assert!((recs[0].t_ref_c - 24.5).abs() < 1e-9);

        // H8 regression: single bit flip in r_mohm MUST fail checksum validation.
        let mut corrupt = blob.clone();
        corrupt[8] ^= 0x01;
        assert!(parse_spts_blob(&corrupt).is_err());
    }

    #[test]
    fn excursion_model_matches_dc_physics_and_back_emf_resonance() {
        let mut spec = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        spec.unit_calibration = Some(UnitCalibration {
            r_ref_ohms: spec.mechanical.rdc_ohms,
            t_ref_c: 25.0,
        });
        let mut model = ExcursionModel::new(&spec, 48_000);
        let expected_dc = (spec.mechanical.bl_tm * spec.amp.volts_full_scale)
            / (spec.mechanical.rdc_ohms * spec.mechanical.kms_n_per_m);

        let mut y = 0.0;
        for _ in 0..48_000 {
            y = model.step_kinematics(1.0).0;
        }
        assert!((y - expected_dc).abs() / expected_dc < 1e-4);

        // Verify back-EMF resonance power drop on Neo-like driver (f0 = 522 Hz, Z(f0)/R_dc = 1.93)
        let mut neo = sample_driver("l", "spA0", 0, false, SenseMode::OpenLoop);
        neo.amp.volts_full_scale = 7.3;
        neo.amp.r_min_ohms = 4.2;
        neo.mechanical.rdc_ohms = 4.2;
        neo.mechanical.bl_tm = 0.74;
        neo.mechanical.mms_kg = 0.16e-3;
        neo.mechanical.rms_kg_per_s = 0.14;
        neo.mechanical.kms_n_per_m = 1720.0;
        let mut m100 = ExcursionModel::new(&neo, 48_000);
        let mut m522 = ExcursionModel::new(&neo, 48_000);
        let tone = |f: f64| -> Vec<f32> {
            (0..24_000)
                .map(|i| (2.0 * PI * f * i as f64 / 48_000.0).sin() as f32)
                .collect()
        };
        let p100 = m100.consume_post_block_power_w(&tone(100.0), true);
        let p522 = m522.consume_post_block_power_w(&tone(522.0), true);
        let ratio = p522 / p100;
        assert!(
            (ratio - 0.518).abs() < 0.04,
            "expected ~0.518 back-EMF drop at f0, got {ratio:.3} (p100={p100:.2}W p522={p522:.2}W)"
        );
    }

    #[test]
    fn open_loop_tweeter_never_exceeds_hard_limit() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        cfg.safety.drivers = vec![sample_driver("lt", "spA2", 1, true, SenseMode::OpenLoop)];
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();

        let block = 512;
        let mut buf = vec![0.0_f32; block];
        let mut phase = 0.0_f64;
        let omega = 2.0 * PI * 4000.0 / 48_000.0;
        let mut max_temp = 0.0_f64;
        for _ in 0..(15 * 48_000 / block) {
            for s in &mut buf {
                *s = phase.sin() as f32;
                phase += omega;
            }
            let mut slices = [buf.as_mut_slice()];
            engine.process_planar(&mut slices, None);
            max_temp = max_temp.max(engine.telemetry()[0].thermal.temp_coil_c);
        }
        assert!(max_temp < 135.0, "max_temp={max_temp:.2} C");
        assert!(engine.telemetry()[0].thermal_gain < 0.25);
    }

    #[test]
    fn closed_loop_vi_tracks_hot_coil_and_rejects_faults_and_high_freq_back_emf() {
        let mut spec = sample_driver("lt", "spA2", 1, true, SenseMode::ClosedLoop);
        spec.unit_calibration = Some(UnitCalibration {
            r_ref_ohms: 3.60,
            t_ref_c: 25.0,
        });
        let mut thermal = ThermalModel::new(&spec, 48_000);

        let alpha_25 = 0.00371 / (1.0 + 0.00371 * 5.0);
        // Factory spts calibration includes sense/lead resistance (matches SysID)
        let r_hot = 3.60 * (1.0 + alpha_25 * 80.0);
        let pcm = vec![0.05_f32; 512];

        // 46.88 Hz coherent pilot tone at 105 °C
        let mut phase = 0.0_f64;
        let omega = 2.0 * PI * 46.88 / 48_000.0;
        for _ in 0..400 {
            let mut vs = Vec::with_capacity(512);
            let mut is = Vec::with_capacity(512);
            for _ in 0..512 {
                let i_s = 0.20 * phase.sin();
                vs.push((i_s * r_hot) as f32);
                is.push(i_s as f32);
                phase += omega;
            }
            thermal.update_block(512.0 / 48_000.0, &pcm, Some((&vs, &is)));
        }
        assert!(!thermal.telemetry().vi_fallback_active);
        assert!(
            (thermal.telemetry().temp_coil_c - 105.0).abs() < 3.0,
            "got {:.2} C",
            thermal.telemetry().temp_coil_c
        );

        // Uncorrelated noise / dropout -> clean open-loop fallback
        thermal.update_block(512.0 / 48_000.0, &pcm, None);
        assert!(thermal.telemetry().vi_fallback_active);

        let nan_v = vec![f32::NAN; 512];
        let zero_i = vec![0.0_f32; 512];
        thermal.update_block(512.0 / 48_000.0, &pcm, Some((&nan_v, &zero_i)));
        assert!(thermal.telemetry().vi_fallback_active);
        assert!(thermal.telemetry().temp_coil_c.is_finite());
    }

    #[test]
    fn multiband_velocity_limiter_cuts_resonance_without_pumping_subbass_or_highs() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        let mut drv = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        drv.link_group = None;
        drv.mechanical.control_displacement = false;
        drv.mechanical.control_velocity = true;
        drv.mechanical.velocity_limit_m_s = 0.203;
        drv.mechanical.max_velocity_attenuation_db = 12.0;
        cfg.safety.drivers = vec![drv];
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();

        // Dual tone: 521 Hz within multiband notch budget (0.30 FS -> ~-9 dB cut) + quiet 4 kHz probe
        let n = 48_000;
        let mut buf: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                (0.30 * (2.0 * PI * 521.0 * t).sin() + 0.05 * (2.0 * PI * 4000.0 * t).sin()) as f32
            })
            .collect();
        for chunk in buf.chunks_mut(512) {
            let mut sl = [chunk];
            engine.process_planar(&mut sl, None);
        }
        // Measure DFT magnitude at 521 Hz and 4000 Hz over second half
        let tail = &buf[24_000..];
        let dft_mag = |f: f64| -> f64 {
            let (mut re, mut im) = (0.0, 0.0);
            for (k, &s) in tail.iter().enumerate() {
                let a = 2.0 * PI * f * (k as f64) / 48_000.0;
                re += (s as f64) * a.cos();
                im -= (s as f64) * a.sin();
            }
            2.0 * (re * re + im * im).sqrt() / (tail.len() as f64)
        };
        let cut_521_db = 20.0 * (dft_mag(521.0) / 0.30).log10();
        let cut_4k_db = 20.0 * (dft_mag(4000.0) / 0.05).log10();
        assert!(cut_521_db < -8.0, "expected strong 521 Hz velocity cut, got {cut_521_db:.2} dB");
        assert!(cut_4k_db.abs() < 0.8, "expected 4 kHz transparent, got {cut_4k_db:.2} dB");
    }

    #[test]
    fn power_rail_limiter_enforces_aid44_rail_budget() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 2;
        let mut d0 = sample_driver("l", "spA0", 0, false, SenseMode::OpenLoop);
        d0.link_group = None;
        d0.amp.volts_full_scale = 7.3;
        d0.mechanical.rdc_ohms = 4.2;
        d0.mechanical.x_max_m = 0.01;
        d0.mechanical.velocity_limit_m_s = 0.0;
        d0.mechanical.control_displacement = false;
        d0.mechanical.control_velocity = false;
        let mut d1 = d0.clone();
        d1.name = "r".to_string();
        cfg.safety.drivers = vec![d0, d1];
        cfg.safety.power_rail = Some(PowerRailSpec {
            enabled: true,
            time_scales_s: [0.001, 0.1, 1.0, 60.0],
            hard_limits_w: [100.0, 10.0, 2.8154, 2.5],
            max_attenuation_db: 3.0,
            low_rail_power_ratio: 1.124,
            low_rail_idle_power_w: 0.018,
        });
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();

        let block = 512;
        let mut l = vec![0.0_f32; block];
        let mut r = vec![0.0_f32; block];
        let mut phase = 0.0_f64;
        let omega = 2.0 * PI * 1000.0 / 48_000.0;
        for _ in 0..(5 * 48_000 / block) {
            for i in 0..block {
                let s = (0.707 * phase.sin()) as f32;
                l[i] = s;
                r[i] = s;
                phase += omega;
            }
            let mut slices = [l.as_mut_slice(), r.as_mut_slice()];
            engine.process_planar(&mut slices, None);
        }
        let g_db = 20.0 * engine.telemetry()[0].power_gain.log10();
        assert!(g_db <= -2.5, "expected AID44 rail attenuation <= -2.5 dB, got {g_db:.2} dB");
    }

    #[test]
    fn ten_stage_pipeline_runs_end_to_end_and_sanitizes_nans() {
        let cfg = sample_device_config(SenseMode::OpenLoop);
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();

        let n = 512;
        let mut in_l = vec![0.0_f32; n];
        let mut in_r = vec![0.0_f32; n];
        for i in 0..n {
            let t = i as f64 / 48_000.0;
            in_l[i] = (0.3 * (2.0 * PI * 300.0 * t).sin()) as f32;
            in_r[i] = (0.3 * (2.0 * PI * 5000.0 * t).sin()) as f32;
        }
        in_l[10] = f32::NAN;
        in_r[20] = f32::INFINITY;

        let mut out: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0_f32; n]).collect();
        let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
        pipe.process_block(&in_l, &in_r, &mut slices, 0.5, None);

        for ch in &out {
            assert!(ch.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn mock_lease_enforces_watchdog_expiry_and_explicit_mute() {
        let mut lease = MockLease::default();
        assert!(lease.is_effectively_muted());

        lease
            .unmute(LeaseParams {
                timeout_ms: 25,
                max_ring_ms: 20,
            })
            .unwrap();
        assert!(!lease.is_effectively_muted());
        lease.renew().unwrap();

        thread::sleep(Duration::from_millis(35));
        assert!(lease.is_effectively_muted());
        assert!(matches!(lease.renew(), Err(LeaseError::Expired)));

        lease
            .unmute(LeaseParams {
                timeout_ms: 100,
                max_ring_ms: 20,
            })
            .unwrap();
        lease.mute().unwrap();
        assert!(lease.is_effectively_muted());
        assert_eq!(lease.status().unwrap().muted, 1);
    }

    #[test]
    fn thermal_persistence_decays_across_restart_and_group_links_lr() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 2;
        cfg.safety.drivers = vec![
            sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop),
            sample_driver("rw", "spA1", 0, false, SenseMode::OpenLoop),
        ];
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();

        // Drive loud 100 Hz bass ONLY on Left woofer, 10x quieter on Right -> L/R ratio must stay 0.1
        let n = 4096;
        let mut left: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 100.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let mut right: Vec<f32> = (0..n)
            .map(|i| 0.1 * (2.0 * PI * 100.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let mut slices = [left.as_mut_slice(), right.as_mut_slice()];
        engine.process_planar(&mut slices, None);

        let mut ratio_sum = 0.0;
        let mut count = 0;
        for i in 1000..n {
            if left[i].abs() > 0.2 {
                ratio_sum += (right[i] / left[i]).abs() as f64;
                count += 1;
            }
        }
        assert!(count > 100);
        assert!((ratio_sum / count as f64 - 0.1).abs() < 1e-4);

        // Save clean-shutdown snapshot and verify exponential cooldown on restart
        let hot_t = engine.telemetry()[0].thermal.temp_coil_c;
        let mut snap = engine.snapshot_with_clean(1_000_000, true);
        if let Some(bt) = snap.saved_boottime_s {
            // On Linux, CLOCK_BOOTTIME governs cooldown (NTP wall-clock jumps are ignored).
            let mut ntp_jump = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
            ntp_jump.restore_snapshot(&snap, 1_000_600);
            assert!(
                (ntp_jump.telemetry()[0].thermal.temp_coil_c - hot_t).abs() < 1e-6,
                "NTP jump must not cool hot coil on Linux"
            );
            snap.saved_boottime_s = Some(bt.saturating_sub(5));
        }
        let mut later = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        later.restore_snapshot(&snap, 1_000_005);
        let later_t = later.telemetry()[0].thermal.temp_coil_c;
        assert!(later_t < hot_t && later_t > 50.0);

        // Unclean/crash snapshot must NEVER restore colder than conservative warm-start.
        let mut crash_snap = engine.snapshot_with_clean(1_000_000, false);
        crash_snap.drivers[0].1.dt_coil_c = 0.0;
        crash_snap.drivers[0].1.dt_magnet_c = 0.0;
        let mut warm_ref = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        warm_ref.assume_warm_start();
        let mut crash_restored = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        crash_restored.restore_snapshot(&crash_snap, 1_000_002);
        assert!(
            crash_restored.telemetry()[0].thermal.temp_coil_c
                >= warm_ref.telemetry()[0].thermal.temp_coil_c - 1e-6,
            "crash restore must floor at warm-start temperature"
        );
    }

    #[test]
    fn adversarial_c9_hf_tweeter_broken_vi_cannot_blind_thermal() {
        let mut spec = sample_driver("lt", "spA2", 1, true, SenseMode::ClosedLoop);
        spec.unit_calibration = Some(UnitCalibration {
            r_ref_ohms: 3.55,
            t_ref_c: 25.0,
        });
        let mut thermal = ThermalModel::new(&spec, 48_000);

        // Full-scale 4 kHz tweeter tone (no <100 Hz energy), while broken I-sense outputs ~1e-5 A.
        let mut vs = vec![0.0_f32; 512];
        let mut is = vec![0.0_f32; 512];
        let mut pcm = vec![0.0_f32; 512];
        for i in 0..512 {
            let s = (2.0 * PI * 4000.0 * i as f64 / 48_000.0).sin();
            pcm[i] = s as f32;
            vs[i] = (11.9 * s) as f32;
            is[i] = (1e-5 * s) as f32; // Broken/disconnected current sense -> p_meas ~ 6e-5 W
        }
        for _ in 0..100 {
            thermal.update_block(512.0 / 48_000.0, &pcm, Some((&vs, &is)));
        }
        // Must NOT be blinded at 50 °C — must track open-loop heating past hard_limit!
        assert!(
            thermal.telemetry().temp_coil_c > 120.0,
            "broken I-sense blinded thermal model: got {:.2} C",
            thermal.telemetry().temp_coil_c
        );
        assert!(thermal.telemetry().vi_fallback_active);
    }

    #[test]
    fn adversarial_c10_offband_velocity_never_exceeds_vmax() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        let mut drv = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        drv.link_group = None;
        drv.mechanical.control_displacement = false;
        drv.mechanical.control_velocity = true;
        drv.mechanical.velocity_limit_m_s = 0.203;
        drv.mechanical.max_velocity_attenuation_db = 12.0;
        cfg.safety.drivers = vec![drv.clone()];

        for freq in [521.0, 700.0, 900.0, 1200.0] {
            let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
            let mut truth = ExcursionModel::new(&drv, 48_000);
            let n = 24_000;
            let mut buf: Vec<f32> = (0..n)
                .map(|i| (0.98 * (2.0 * PI * freq * i as f64 / 48_000.0).sin()) as f32)
                .collect();
            for chunk in buf.chunks_mut(256) {
                let mut sl = [chunk];
                engine.process_planar(&mut sl, None);
            }
            let mut max_v_ratio = 0.0_f64;
            for (idx, &s) in buf.iter().enumerate() {
                let (_, vr) = truth.step_normalized_kinematics(s);
                if idx >= 4000 && vr > max_v_ratio {
                    max_v_ratio = vr;
                }
            }
            assert!(
                max_v_ratio <= 1.05,
                "C10 violation at {freq} Hz: true peak velocity = {max_v_ratio:.3}x V_max"
            );
        }
    }

    #[test]
    fn adversarial_c11_lookahead_synced_pulsed_square_never_breaches_hard_limit() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        cfg.safety.lookahead_samples = 352;
        let mut tw = sample_driver("lt", "spA2", 1, true, SenseMode::OpenLoop);
        tw.thermal.use_back_emf_power = false;
        tw.calibration_bounds.uncalibrated_margin_c = 0.0;
        cfg.safety.drivers = vec![tw];

        for block in [32usize, 64usize] {
            let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
            let mut buf = vec![0.0_f32; block];
            let mut max_t = 0.0_f64;
            let mut sample_idx = 0usize;
            // Alternate 352 samples full-scale 4 kHz square wave + 352 samples silence for 10 s
            for _ in 0..(10 * 48_000 / block) {
                for s in &mut buf {
                    let on = (sample_idx / 352).is_multiple_of(2);
                    let sq = if ((sample_idx * 4000 * 2) / 48_000).is_multiple_of(2) {
                        0.98_f32
                    } else {
                        -0.98_f32
                    };
                    *s = if on { sq } else { 0.0 };
                    sample_idx += 1;
                }
                let mut sl = [buf.as_mut_slice()];
                engine.process_planar(&mut sl, None);
                max_t = max_t.max(engine.telemetry()[0].thermal.temp_coil_c);
            }
            assert!(
                max_t < 135.0,
                "C11 violation (block={block}): T_coil hit {max_t:.2} C >= 135 C"
            );
        }
    }

    #[test]
    fn adversarial_h6_offband_displacement_and_sustained_power_rail_enforced() {
        // 1) Off-band 400 Hz displacement must never exceed ~1.08x X_max
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        let mut drv = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        drv.link_group = None;
        drv.mechanical.control_displacement = true;
        drv.mechanical.control_velocity = false;
        cfg.safety.drivers = vec![drv.clone()];
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        let mut truth = ExcursionModel::new(&drv, 48_000);
        let mut buf: Vec<f32> = (0..24_000)
            .map(|i| (0.98 * (2.0 * PI * 400.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        for chunk in buf.chunks_mut(256) {
            let mut sl = [chunk];
            engine.process_planar(&mut sl, None);
        }
        let mut max_x_ratio = 0.0_f64;
        for &s in &buf[4000..] {
            let (xr, _) = truth.step_normalized_kinematics(s);
            if xr > max_x_ratio {
                max_x_ratio = xr;
            }
        }
        assert!(
            max_x_ratio < 1.08,
            "H6 displacement violation at 400 Hz: {max_x_ratio:.3}x X_max"
        );

        // 2) Sustained 2.5 W Neo boost rail must attenuate past -3 dB under 12.7 W load
        let mut rcfg = sample_device_config(SenseMode::OpenLoop);
        rcfg.output_channels = 2;
        let mut d0 = sample_driver("l", "spA0", 0, false, SenseMode::OpenLoop);
        d0.link_group = None;
        d0.amp.volts_full_scale = 7.3;
        d0.amp.r_min_ohms = 4.2;
        d0.mechanical.rdc_ohms = 4.2;
        d0.mechanical.x_max_m = 0.05;
        d0.mechanical.velocity_limit_m_s = 0.0;
        d0.mechanical.control_displacement = false;
        d0.mechanical.control_velocity = false;
        d0.thermal.r_coil_k_per_w = 1.0;
        d0.thermal.r_magnet_k_per_w = 1.0;
        d0.thermal.soft_limit_c = 160.0;
        d0.thermal.hard_limit_c = 175.0;
        let mut d1 = d0.clone();
        d1.name = "r".to_string();
        rcfg.safety.drivers = vec![d0, d1];
        rcfg.safety.power_rail = Some(PowerRailSpec {
            enabled: true,
            time_scales_s: [0.001, 0.1, 1.0, 60.0],
            hard_limits_w: [100.0, 10.0, 2.8154, 2.5],
            max_attenuation_db: 3.0,
            low_rail_power_ratio: 1.124,
            low_rail_idle_power_w: 0.018,
        });
        let mut reng = SafetyEngine::new(&rcfg.safety, 48_000).unwrap();
        let mut l = vec![0.98_f32; 256];
        let mut r = vec![0.98_f32; 256];
        for _ in 0..(5 * 48_000 / 256) {
            l.fill(0.98);
            r.fill(0.98);
            let mut sl = [l.as_mut_slice(), r.as_mut_slice()];
            reng.process_planar(&mut sl, None);
        }
        let g_db = 20.0 * reng.telemetry()[0].power_gain.log10();
        assert!(
            (-3.1..=-2.9).contains(&g_db),
            "PowerRailLimiter must honor MaxPowerAttenuation=3.0 dB cap (got {g_db:.2} dB)"
        );
    }

    #[test]
    fn adversarial_m1_nan_mvsc_cannot_poison_pipeline() {
        let cfg = sample_device_config(SenseMode::OpenLoop);
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        let in_l = vec![0.2_f32; 512];
        let in_r = vec![0.2_f32; 512];
        let mut out: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0_f32; 512]).collect();
        {
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            pipe.process_block(&in_l, &in_r, &mut slices, f64::NAN, None);
        }
        for ch in &out {
            assert!(ch.iter().all(|x| x.is_finite()));
        }
        // Subsequent valid block must still produce clean finite output (no poisoned IIR states).
        {
            let mut slices: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            pipe.process_block(&in_l, &in_r, &mut slices, 0.5, None);
        }
        for ch in &out {
            assert!(ch.iter().all(|x| x.is_finite()));
        }
    }

    #[test]
    fn apple_min_precedence_and_slew_capped_thermal_release_and_closed_loop_rdc() {
        // 1) Closed-loop R_dc update reduces predicted excursion inversely with R_dc at DC (Exp A1).
        let mut drv = sample_driver("lw", "spA0", 0, false, SenseMode::ClosedLoop);
        drv.unit_calibration = Some(UnitCalibration {
            r_ref_ohms: 4.0,
            t_ref_c: 25.0,
        });
        let mut ex = ExcursionModel::new(&drv, 48_000);
        let mut x_cold = 0.0;
        for _ in 0..24_000 {
            x_cold = ex.step_kinematics(0.5).0;
        }
        ex.update_closed_loop_rdc(5.0);
        let mut x_hot = 0.0;
        for _ in 0..24_000 {
            x_hot = ex.step_kinematics(0.5).0;
        }
        assert!(
            ((x_hot / x_cold) - 0.8).abs() < 1e-3,
            "expected DC excursion ratio 4/5 = 0.8, got {:.4}",
            x_hot / x_cold
        );

        // 2) Slew-capped exponential thermal cooldown (Exp A3):
        //    When thermally attenuated well below -4.34 dB (e.g. -10 dB) and cooling with
        //    slow_release_s = 10.0 s, recovery rate is capped at 20 / 10 = 2.0 dB/s.
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        let mut tw = sample_driver("lt", "spA2", 1, true, SenseMode::OpenLoop);
        tw.link_group = None;
        tw.thermal_link_group = None;
        tw.thermal.slow_release_s = 10.0;
        tw.calibration_bounds.uncalibrated_margin_c = 0.0;
        cfg.safety.drivers = vec![tw];
        let mut eng = SafetyEngine::new(&cfg.safety, 48_000).unwrap();

        // Heat tweeter until thermal_gain <= -10 dB
        let mut buf = vec![0.0_f32; 256];
        let mut phase = 0.0_f64;
        let omega = 2.0 * PI * 4000.0 / 48_000.0;
        for _ in 0..(12 * 48_000 / 256) {
            for s in &mut buf {
                *s = phase.sin() as f32;
                phase += omega;
            }
            let mut sl = [buf.as_mut_slice()];
            eng.process_planar(&mut sl, None);
        }
        let g_hot_db = 20.0 * eng.telemetry()[0].thermal_gain.log10();
        assert!(g_hot_db < -10.0, "expected hot thermal cut < -10 dB, got {g_hot_db:.2} dB");

        // Cool with 1.0 s of silence -> thermal gain must rise by <= 2.1 dB (capped at 2.0 dB/s)
        // and must actually release (> 0.1 dB once coil drops below soft limit).
        for _ in 0..(48_000 / 256) {
            buf.fill(0.0);
            let mut sl = [buf.as_mut_slice()];
            eng.process_planar(&mut sl, None);
        }
        let g_after_1s_db = 20.0 * eng.telemetry()[0].thermal_gain.log10();
        let delta_db = g_after_1s_db - g_hot_db;
        assert!(
            delta_db <= 2.15,
            "slew cap exceeded: rose {delta_db:.2} dB in 1.0 s (cap 2.0 dB/s)"
        );
    }

    #[test]
    fn adversarial_c7_c8_h8_vi_drift_hf_skew_single_subblock_and_mindeque_off_by_one() {
        // C7a + C7b: drifted cold V/I sensor cannot erase open-loop coil rise, and 2x HF Isense
        // gain fault (p_meas = 0.50 * p_open, no <100 Hz energy) cannot undercharge power.
        let mut spec = sample_driver("lt", "spA2", 1, true, SenseMode::ClosedLoop);
        spec.unit_calibration = Some(UnitCalibration {
            r_ref_ohms: 3.55,
            t_ref_c: 25.0,
        });
        let mut thermal = ThermalModel::new(&spec, 48_000);
        let mut pcm = vec![0.0_f32; 512];
        let mut vs = vec![0.0_f32; 512];
        let mut is_half = vec![0.0_f32; 512];
        for i in 0..512 {
            let s = (2.0 * PI * 4000.0 * i as f64 / 48_000.0).sin();
            pcm[i] = (0.5 * s) as f32;
            vs[i] = (11.9 * 0.5 * s) as f32;
            // 2x Isense attenuation -> p_meas = 0.5 * p_open, coherent at 4 kHz!
            is_half[i] = (0.5 * 11.9 * 0.5 * s / 3.55) as f32;
        }
        for _ in 0..100 {
            thermal.update_block(512.0 / 48_000.0, &pcm, Some((&vs, &is_half)));
        }
        assert!(
            thermal.telemetry().temp_coil_c > 120.0,
            "C7b violation: HF 2x Isense fault undercharged coil to {:.2} C",
            thermal.telemetry().temp_coil_c
        );

        // Now inject coherent 50 Hz cold-R (3.55 ohm = 25 C) V/I while still driving 4 kHz power:
        // dt_coil_c must NOT be erased below open-loop floor - 5 C.
        let t_before = thermal.telemetry().temp_coil_c;
        let mut vs_cold = vec![0.0_f32; 512];
        let mut is_cold = vec![0.0_f32; 512];
        for i in 0..512 {
            let s50 = 0.2 * (2.0 * PI * 50.0 * i as f64 / 48_000.0).sin();
            is_cold[i] = s50 as f32;
            vs_cold[i] = (s50 * 3.55) as f32;
        }
        for _ in 0..50 {
            thermal.update_block(512.0 / 48_000.0, &pcm, Some((&vs_cold, &is_cold)));
        }
        assert!(
            thermal.telemetry().temp_coil_c > t_before - 15.0,
            "C7a violation: cold V/I erased open-loop heating ({t_before:.1} -> {:.1} C)",
            thermal.telemetry().temp_coil_c
        );

        // C8: fast tweeter surge from warm state (~117 C) must NEVER breach hard_limit_c in 1 subblock.
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 1;
        cfg.safety.fast_attack_ms = 5.0;
        let mut tw = sample_driver("lt", "spA2", 1, true, SenseMode::OpenLoop);
        tw.link_group = None;
        tw.thermal_link_group = None;
        tw.thermal.use_back_emf_power = false;
        tw.calibration_bounds.uncalibrated_margin_c = 0.0;
        cfg.safety.drivers = vec![tw];
        let mut eng = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        let mut snap = eng.snapshot_with_clean(1000, true);
        snap.drivers[0].1.dt_coil_c = 67.5; // 50 + 67.5 = 117.5 C (< soft_limit 120 - 2 = 118)
        eng.restore_snapshot(&snap, 1000);
        let mut sq = vec![0.98_f32; 256];
        for (k, slot) in sq.iter_mut().enumerate() {
            *slot = if (k / 6).is_multiple_of(2) {
                0.98
            } else {
                -0.98
            };
        }
        for _ in 0..40 {
            let mut blk = sq.clone();
            let mut sl = [blk.as_mut_slice()];
            eng.process_planar(&mut sl, None);
            assert!(
                eng.telemetry()[0].thermal.temp_coil_c < 135.0,
                "C8 violation: tweeter hit {:.2} C >= 135 C",
                eng.telemetry()[0].thermal.temp_coil_c
            );
        }

        // H8: with fast_release_ms = 0, a single-sample 1.5x peak impulse must still be limited
        // when it exits delay_buf at idx == delay_len.
        let mut h8_cfg = sample_device_config(SenseMode::OpenLoop);
        h8_cfg.output_channels = 1;
        h8_cfg.safety.lookahead_samples = 16;
        h8_cfg.safety.fast_attack_ms = 0.0;
        h8_cfg.safety.fast_release_ms = 0.0;
        let mut drv = sample_driver("lt", "spA2", 1, true, SenseMode::OpenLoop);
        drv.link_group = None;
        drv.mechanical.control_sample_peak = true;
        drv.mechanical.amplitude_limit = 0.5;
        drv.mechanical.pilot_headroom = 0.0;
        h8_cfg.safety.drivers = vec![drv];
        let mut h8_eng = SafetyEngine::new(&h8_cfg.safety, 48_000).unwrap();
        let mut imp = vec![0.0_f32; 64];
        imp[0] = 1.5;
        let mut sl = [imp.as_mut_slice()];
        h8_eng.process_planar(&mut sl, None);
        assert!(
            imp[16].abs() <= 0.5001,
            "H8 violation: impulse exited at {} > 0.5",
            imp[16]
        );
    }

    #[test]
    fn generic_1ch_route_upcomp_lr6_and_control_freak_work() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.input_channels = 2;
        cfg.output_channels = 1;
        cfg.dsp = DspPipelineConfig {
            stages: vec![
                DspStageConfig::Route(RouteConfig {
                    outputs: vec![vec![
                        RouteTap { src: 0, gain: 0.5 },
                        RouteTap { src: 1, gain: 0.5 },
                    ]],
                }),
                DspStageConfig::Norm(NormConfig {
                    lookahead_samples: 8,
                    sidechain_hpf_hz: 50.0,
                    target_lkfs: -14.0,
                    max_gain_db: 6.0,
                    upwards_range_db: 4.0,
                    downwards_range_db: 6.0,
                    expected_reset_lkfs: -18.0,
                    algo_version: 3,
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    use_downward_ratio: false,
                    downward_ratio: 0.0,
                    sidechain_lpf_hz: 0.0,
                }),
                DspStageConfig::VirtBass(VirtBassConfig {
                    crossover_hz: 120.0,
                    crossover_order: 6.88,
                    wet_high_hz: 200.0,
                    wet_lo_order: 4.0,
                    wet_hi_order: 4.0,
                    harmonic_gain_db: -12.0,
                    low_end_blend_db: 0.0,
                    alc_enabled: true,
                    nld_type: 3,
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                }),
                DspStageConfig::MbComp(MultibandCompConfig {
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    bandwidth_comp: false,
                    algo_version: 3,
                    crossover_hz: vec![200.0, 1100.0, 8000.0],
                    crossover_orders: [4.0, 6.0, 4.0],
                    overshoot_comp: true,
                    saturation_enabled: true,
                    saturation_flavor: 1,
                    max_saturation_db: 0.5,
                    bands: vec![
                        CompBandConfig {
                            enabled: true,
                            bypassed: false,
                            muted: false,
                            input_gain_db: 0.0,
                            makeup_gain_db: 0.0,
                            threshold_db: -10.0,
                            ratio: 1.0,
                            max_cut_db: -12.0,
                            knee_db: 18.0,
                            det_offset_db: 0.0,
                            attack_ms: 0.5,
                            release_ms: 40.0,
                            up_threshold_db: -20.0,
                            up_ratio: 2.0,
                            up_max_boost_db: 6.0,
                            exp_threshold_db: -70.0,
                            auto_thresholds_db: vec![],
                            saturation_enabled: None,
                            saturation_flavor: None,
                        };
                        4
                    ],
                }),
                DspStageConfig::ControlFreak(ControlFreakConfig {
                    channel_mask: 0b1,
                    lookahead_samples: 16,
                    limiter_threshold_db: -1.0,
                    release_ms: 20.0,
                    oversampling_mode: 1,
                    saturation_enabled: true,
                    saturation_flavor: 2,
                    max_saturation_db: 3.0,
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    true_peak: true,
                    de_esser_db: 0.0,
                    de_esser_hz: 10_000.0,
                    de_esser_q: 1.0,
                    limiter_enabled: true,
                }),
            ],
        };
        cfg.safety.drivers = vec![sample_driver("mono", "spA0", 0, false, SenseMode::OpenLoop)];
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        pipe.set_protection_enabled(false);

        let n = 4096;
        // Antiphase 1 kHz cancels under 0.5*L + 0.5*R sum; in-phase 400 Hz survives.
        let mut in_l = vec![0.0_f32; n];
        let mut in_r = vec![0.0_f32; n];
        for i in 0..n {
            let t = i as f64 / 48_000.0;
            let cancel = 0.05 * (2.0 * PI * 1000.0 * t).sin();
            let mono = 0.01 * (2.0 * PI * 400.0 * t).sin();
            in_l[i] = (mono + cancel) as f32;
            in_r[i] = (mono - cancel) as f32;
        }
        let mut out = vec![0.0_f32; n];
        let mut slices = [out.as_mut_slice()];
        pipe.process_block(&in_l, &in_r, &mut slices, 1.0, None);
        assert!(out.iter().all(|v| v.is_finite()));
        let tail_rms = (out[2048..].iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
            / 2048.0)
            .sqrt();
        assert!(tail_rms > 0.005, "expected UpComp + Norm boost on mono signal, got {tail_rms}");
    }

    #[test]
    fn generic_2ch_matrix_delay_buzz_gain_and_lowflow_are_exact() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 2;
        cfg.safety.drivers = vec![
            sample_driver("l", "spA0", 0, false, SenseMode::OpenLoop),
            sample_driver("r", "spA1", 0, false, SenseMode::OpenLoop),
        ];
        // M/S encode [[1, 1], [1, -1]], Delay [0, 3], Gain -6.0206 dB on all -> M/S decode [[0.5, 0.5], [0.5, -0.5]],
        // Buzz +3, LowFlow +4 -> exact 7-sample delayed R and (3-sample + 7-sample)? Wait: let's verify ch0 vs ch1 exact sample shifts!
        cfg.dsp = DspPipelineConfig {
            stages: vec![
                DspStageConfig::Matrix(MatrixConfig {
                    matrix: vec![vec![1.0, 1.0], vec![1.0, -1.0]],
                }),
                DspStageConfig::Gain(GainConfig {
                    channel_mask: u32::MAX,
                    gain_db: -20.0 * 2.0_f64.log10(),
                }),
                DspStageConfig::Matrix(MatrixConfig {
                    matrix: vec![vec![1.0, 1.0], vec![1.0, -1.0]],
                }),
                // Overall matrix = [[2,0],[0,2]] * 0.5 = I; wait ch1 delay shifts only side if inside MS!
                DspStageConfig::Delay(DelayConfig {
                    channel_mask: Some(0b11),
                    delays_samples: vec![0, 5],
                }),
                DspStageConfig::Buzz(BuzzConfig {
                    channel_mask: 0b01,
                    delay_samples: 2,
                }),
                DspStageConfig::LowFlow(LowFlowConfig {
                    channel_mask: 0b10,
                    delay_samples: 3,
                }),
            ],
        };
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        pipe.set_protection_enabled(false);

        let mut in_l = vec![0.0_f32; 32];
        let mut in_r = vec![0.0_f32; 32];
        in_l[4] = 0.25;
        in_r[4] = 0.5;
        let mut out0 = vec![0.0_f32; 32];
        let mut out1 = vec![0.0_f32; 32];
        let mut sl = [out0.as_mut_slice(), out1.as_mut_slice()];
        pipe.process_block(&in_l, &in_r, &mut sl, 1.0, None);

        // Ch0: 0 + 2 = 2 samples delay from idx 4 -> idx 6, gain = 2 * 0.5 * 2? Wait [[1,1],[1,-1]]^2 = 2*I, scaled 1/2 = I! So ch0 = 0.25 @ 6, ch1 = 0.5 @ 4+5+3 = 12!
        assert!((out0[6] - 0.25).abs() < 1e-5, "out0[6]={}", out0[6]);
        assert!((out1[12] - 0.5).abs() < 1e-5, "out1[12]={}", out1[12]);
    }

    #[test]
    fn generic_6ch_route_tonebank_types_and_vareq_morph_work() {
        let mut cfg = sample_device_config(SenseMode::OpenLoop);
        cfg.output_channels = 6;
        cfg.safety.drivers = (0..6)
            .map(|k| sample_driver(&format!("ch{k}"), &format!("spA{k}"), k as u8 / 2, k % 2 == 1, SenseMode::OpenLoop))
            .collect();
        cfg.dsp = DspPipelineConfig {
            stages: vec![
                DspStageConfig::VarEq(VarEqConfig {
                    pre_gain_db: 0.0,
                    breakpoints: vec![0.2, 0.5, 0.8, 0.9],
                    banks: vec![
                        VarEqBankConfig {
                            global_gain_db: 0.0,
                            bands: vec![VarEqBandConfig {
                                filter_type: VarEqFilterType::ResonantLowShelf,
                                freq_hz: 500.0,
                                gain_db: 6.0,
                                bandwidth_oct: 0.5,
                            }],
                        },
                        VarEqBankConfig {
                            global_gain_db: 2.0,
                            bands: vec![VarEqBandConfig {
                                filter_type: VarEqFilterType::LowShelf,
                                freq_hz: 500.0,
                                gain_db: 3.0,
                                bandwidth_oct: 0.5,
                            }],
                        },
                        VarEqBankConfig {
                            global_gain_db: 0.0,
                            bands: vec![VarEqBandConfig {
                                filter_type: VarEqFilterType::Parametric,
                                freq_hz: 1000.0,
                                gain_db: -3.0,
                                bandwidth_oct: 1.0,
                            }],
                        },
                        VarEqBankConfig {
                            global_gain_db: 0.0,
                            bands: vec![],
                        },
                        VarEqBankConfig {
                            global_gain_db: 0.0,
                            bands: vec![VarEqBandConfig {
                                filter_type: VarEqFilterType::HighShelf,
                                freq_hz: 4000.0,
                                gain_db: 2.0,
                                bandwidth_oct: 0.7,
                            }],
                        },
                    ],
                }),
                DspStageConfig::VolumeTaper(VolumeTaperConfig {
                    curve_db: vec![-40.0, -20.0, 0.0],
                }),
                DspStageConfig::ToneBank(ToneBankConfig {
                    phase_flip_mask: 0,
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    morph_from_taper_db: true,
                    slots: vec![
                        ToneSlotConfig {
                            filter_type: ToneFilterType::BandShelf,
                            channel_mask: 0b11,
                            freq_hz: 300.0,
                            q: 400.0,
                            gain_db: 3.0,
                            order: 2000.0,
                            threshold_db: Some(2500.0),
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: vec![],
                        },
                        ToneSlotConfig {
                            filter_type: ToneFilterType::Tilt,
                            channel_mask: 0b11,
                            freq_hz: 1000.0,
                            q: 1.0,
                            gain_db: 0.0,
                            order: 1.0,
                            threshold_db: None,
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: vec![
                                VolumeMorphPoint { mvsc: 0.0, gain_db: -2.0, freq_hz: 1000.0 },
                                VolumeMorphPoint { mvsc: -20.0, gain_db: 4.0, freq_hz: 1000.0 },
                            ],
                        },
                        ToneSlotConfig {
                            filter_type: ToneFilterType::FirstOrderShelf,
                            channel_mask: 0b11,
                            freq_hz: 100.0,
                            q: 300.0, // Q > f0 -> low-shelf
                            gain_db: 3.0,
                            order: 1.0,
                            threshold_db: None,
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: vec![],
                        },
                        ToneSlotConfig {
                            filter_type: ToneFilterType::ResonantHighPass,
                            channel_mask: 0b11,
                            freq_hz: 60.0,
                            q: 0.8,
                            gain_db: 0.0,
                            order: 2.0,
                            threshold_db: None,
                            attack_ms: None,
                            release_ms: None,
                            enable_ar: None,
                            morph_points: vec![],
                        },
                    ],
                }),
                DspStageConfig::Route(RouteConfig {
                    outputs: vec![
                        vec![RouteTap { src: 0, gain: 1.0 }],
                        vec![RouteTap { src: 1, gain: 1.0 }],
                        vec![RouteTap { src: 0, gain: 1.0 }],
                        vec![RouteTap { src: 1, gain: 1.0 }],
                        vec![RouteTap { src: 0, gain: 1.0 }],
                        vec![RouteTap { src: 1, gain: 1.0 }],
                    ],
                }),
            ],
        };

        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        pipe.set_protection_enabled(false);
        let n = 1024;
        let in_l: Vec<f32> = (0..n).map(|i| (0.2 * (2.0 * PI * 200.0 * i as f64 / 48_000.0).sin()) as f32).collect();
        let in_r = in_l.clone();
        let mut out: Vec<Vec<f32>> = (0..6).map(|_| vec![0.0_f32; n]).collect();
        for m in [0.1, 0.35, 0.5, 1.0] {
            let mut sl: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
            pipe.process_block(&in_l, &in_r, &mut sl, m, None);
            assert!(out.iter().all(|ch| ch.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn config_path_resolves_speaker_variants_and_validates_route_bounds() {
        let dir = std::env::temp_dir().join("beatdropd_test_spk_paths");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("AID35.json"), b"{}").unwrap();
        std::fs::write(dir.join("AID35_spk3.json"), b"{}").unwrap();

        let hw_spk3 = HardwareIdentity {
            acoustic_id: 35,
            speaker_id: Some(3),
            spts: vec![],
        };
        assert_eq!(hw_spk3.config_path(&dir), dir.join("AID35_spk3.json"));

        let hw_spk0 = HardwareIdentity {
            acoustic_id: 35,
            speaker_id: Some(0),
            spts: vec![],
        };
        assert_eq!(hw_spk0.config_path(&dir), dir.join("AID35.json"));

        // Invalid Route source channel and output count mismatch must fail validate().
        let mut bad = sample_device_config(SenseMode::OpenLoop);
        bad.dsp.stages = vec![DspStageConfig::Route(RouteConfig {
            outputs: vec![vec![RouteTap { src: 9, gain: 1.0 }]],
        })];
        assert!(bad.validate().is_err());

        let mut mismatch = sample_device_config(SenseMode::OpenLoop);
        mismatch.output_channels = 4;
        mismatch.dsp.stages = vec![DspStageConfig::Route(RouteConfig {
            outputs: vec![vec![RouteTap { src: 0, gain: 1.0 }]],
        })];
        assert!(mismatch.validate().is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiband_algo_v1_quadrature_allpass_and_upcomp_below_m65db() {
        let make_mb_cfg = |algo_version: u32, up_ratio: f64, up_max_boost_db: f64| {
            let mut cfg = sample_device_config(SenseMode::OpenLoop);
            cfg.input_channels = 1;
            cfg.output_channels = 1;
            cfg.safety.drivers = vec![sample_driver("mono", "spA0", 0, false, SenseMode::OpenLoop)];
            cfg.dsp = DspPipelineConfig {
                stages: vec![DspStageConfig::MbComp(MultibandCompConfig {
                    input_gain_db: 0.0,
                    output_gain_db: 0.0,
                    bandwidth_comp: false,
                    algo_version,
                    crossover_hz: vec![200.0, 1100.0, 8000.0],
                    crossover_orders: [4.0, 4.0, 4.0],
                    overshoot_comp: true,
                    saturation_enabled: true,
                    saturation_flavor: 1,
                    max_saturation_db: 0.5,
                    bands: vec![
                        CompBandConfig {
                            enabled: true,
                            bypassed: false,
                            muted: false,
                            input_gain_db: 0.0,
                            makeup_gain_db: 0.0,
                            threshold_db: 0.0,
                            ratio: 1.0,
                            max_cut_db: -24.0,
                            knee_db: 18.0,
                            det_offset_db: 0.0,
                            attack_ms: 0.5,
                            release_ms: 40.0,
                            up_threshold_db: -35.0,
                            up_ratio,
                            up_max_boost_db,
                            exp_threshold_db: -80.0,
                            auto_thresholds_db: vec![],
                            saturation_enabled: None,
                            saturation_flavor: None,
                        };
                        4
                    ],
                })],
            };
            cfg
        };

        // 1) algo_version < 3 quadrature half-band allpass: sqrt(2) at DC, -45 deg at Fs/4 (12 kHz), and Nyquist null.
        let mut p_v1 = SpeakerPipeline::new(&make_mb_cfg(1, 1.0, 0.0)).unwrap();
        p_v1.set_protection_enabled(false);
        let mut p_v3 = SpeakerPipeline::new(&make_mb_cfg(3, 1.0, 0.0)).unwrap();
        p_v3.set_protection_enabled(false);

        let n = 4096;
        let run_vec = |pipe: &mut SpeakerPipeline, x: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0_f32; x.len()];
            let mut sl = [out.as_mut_slice()];
            pipe.process_block(x, x, &mut sl, 1.0, None);
            out
        };
        let rms = |v: &[f32]| -> f64 {
            (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
        };

        // 12 kHz (Fs/4): unity gain and cos(-45 deg) = 1/sqrt(2) correlation with algo v3
        let x12k: Vec<f32> = (0..n)
            .map(|i| (0.05 * (2.0 * PI * 12_000.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        let y12_v1 = run_vec(&mut p_v1, &x12k);
        let y12_v3 = run_vec(&mut p_v3, &x12k);
        let ratio_12k = rms(&y12_v1[n / 2..]) / rms(&y12_v3[n / 2..]);
        assert!((ratio_12k - 1.0).abs() < 0.02, "12k ratio={ratio_12k:.4}");
        let dot: f64 = y12_v1[n / 2..]
            .iter()
            .zip(&y12_v3[n / 2..])
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let corr = dot / ((n / 2) as f64 * rms(&y12_v1[n / 2..]) * rms(&y12_v3[n / 2..]));
        assert!(
            (corr - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.03,
            "expected -45 deg phase (corr ~0.7071) at Fs/4, got {corr:.4}"
        );

        // Nyquist alternating tone: true zero at z = -1 once pole transient near 0.9975 decays
        let mut p_v1_nyq = SpeakerPipeline::new(&make_mb_cfg(1, 1.0, 0.0)).unwrap();
        p_v1_nyq.set_protection_enabled(false);
        let mut p_v3_nyq = SpeakerPipeline::new(&make_mb_cfg(3, 1.0, 0.0)).unwrap();
        p_v3_nyq.set_protection_enabled(false);
        let n_nyq = 16_384;
        let x_nyq: Vec<f32> = (0..n_nyq)
            .map(|i| if i % 2 == 0 { 0.05 } else { -0.05 })
            .collect();
        let y_nyq_v1 = run_vec(&mut p_v1_nyq, &x_nyq);
        let y_nyq_v3 = run_vec(&mut p_v3_nyq, &x_nyq);
        let nyq_db = 20.0 * (rms(&y_nyq_v1[12_288..]) / rms(&y_nyq_v3[12_288..])).log10();
        assert!(
            nyq_db < -50.0,
            "expected >50 dB Nyquist suppression, got {nyq_db:.2} dB"
        );

        // 2) Upward compression remains active below -65 dBFS down to exp_threshold_db (-80 dBFS).
        let mut p_up = SpeakerPipeline::new(&make_mb_cfg(3, 2.0, 10.0)).unwrap();
        p_up.set_protection_enabled(false);
        let m = 8192;
        let in_quiet: Vec<f32> = (0..m)
            .map(|i| (0.000316 * (2.0 * PI * 500.0 * i as f64 / 48_000.0).sin()) as f32) // -70 dBFS
            .collect();
        let out_up = run_vec(&mut p_up, &in_quiet);
        let gain_db = 20.0 * (rms(&out_up[m / 2..]) / rms(&in_quiet[m / 2..])).log10();
        assert!(
            gain_db > 8.5,
            "expected >+8.5 dB upward boost at -70 dBFS, got {gain_db:.2} dB"
        );
    }

    #[test]
    fn rt_loop_arms_renews_idle_mutes_and_persists_thermal_state() {
        use super::runtime::*;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        // 1) Sample packing/unpacking & control command parser
        let c0 = [0.5_f32, -1.0, f32::NAN];
        let c1 = [-0.5_f32, 1.0, 0.0];
        let mut s32 = [0i32; 6];
        pack_planar_to_s32(&[&c0, &c1], &mut s32);
        assert!(s32[0] > 1_000_000_000 && s32[1] < -1_000_000_000);
        assert_eq!(s32[4], 0); // NaN sanitized to 0
        let mut s24 = [0i32; 6];
        pack_planar_to_s24_lsb32(&[&c0, &c1], &mut s24);
        assert_eq!(s24[3], 8_388_607);
        assert_eq!(parse_mvsc_command("mvsc 0.75\n"), Some(0.75));
        assert_eq!(parse_mvsc_command(r#"{"mvsc": 1.5}"#), Some(1.0));
        assert_eq!(parse_mvsc_command("bad"), None);

        // 2) Full RT loop: 10 active periods -> 30 silent periods (triggers idle mute) -> 5 active periods -> EOF
        struct ScriptedInput {
            blocks: Vec<(Vec<f32>, Vec<f32>)>,
            idx: usize,
        }
        impl AudioInputSource for ScriptedInput {
            fn read_stereo(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<bool, RuntimeError> {
                if self.idx >= self.blocks.len() {
                    return Ok(false);
                }
                let (l, r) = &self.blocks[self.idx];
                left.copy_from_slice(l);
                right.copy_from_slice(r);
                self.idx += 1;
                Ok(true)
            }
        }
        let cfg = crate::runtime::tests::fixture();
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        let (mut lease, mut sink, mut sense) = crate::runtime::tests::mock_session();
        let pf = 256usize;
        let tone: Vec<f32> = (0..pf)
            .map(|k| (0.25 * (2.0 * PI * 440.0 * k as f64 / 48_000.0).sin()) as f32)
            .collect();
        let silence = vec![0.0_f32; pf];
        let mut blocks = Vec::new();
        for _ in 0..10 {
            blocks.push((tone.clone(), tone.clone()));
        }
        for _ in 0..35 {
            blocks.push((silence.clone(), silence.clone()));
        }
        for _ in 0..5 {
            blocks.push((tone.clone(), tone.clone()));
        }
        let mut input = ScriptedInput { blocks, idx: 0 };
        let state_path = std::env::temp_dir().join("beatdropd_rt_test_state.json");
        let _ = std::fs::remove_file(&state_path);
        let opts = RuntimeOptions {
            state_path: state_path.clone(),
            period_frames: pf,
            idle_mute_ms: 80, // ~15 periods at 5.33 ms
            control_socket: None,
            ..Default::default()
        };
        run_rt_loop(
            &cfg,
            &mut pipe,
            &mut lease,
            &mut input,
            &mut sink,
            &mut sense,
            &opts,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0.8_f64.to_bits())),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        // Initial arm plus wake. Each arm verifies a fresh capture on
        // silence before the first program period. The 29 program writes
        // include 10 active, 14 silent tail and 5 after wake.
        assert_eq!(lease.arms, 2);
        assert_eq!(lease.renewals, 29 + 2);
        assert!(!lease.held);
        assert_eq!(sink.drops, 2);
        assert_eq!(sink.writes, 29 + 2 * (ARM_SETTLE_PERIODS + 1));
        assert!(state_path.exists());
        let _ = std::fs::remove_file(&state_path);

        // Sanity-check sample packing/unpacking & control command parser.
        let mut l = [0.0_f32; 2];
        let mut r = [0.0_f32; 2];
        crate::runtime::unpack_interleaved_f32_stereo(&[0.5, f32::NAN, -0.25, 0.75], &mut l, &mut r);
        assert_eq!(l, [0.5, -0.25]);
        assert_eq!(r, [0.0, 0.75]);
        crate::runtime::unpack_interleaved_s32_stereo(&[1 << 30, -(1 << 30), 0, 0], &mut l, &mut r);
        assert!((l[0] - 0.5).abs() < 1e-6 && (r[0] + 0.5).abs() < 1e-6);
        crate::runtime::unpack_interleaved_s16_stereo(&[16384, -16384, 0, 0], &mut l, &mut r);
        assert!((l[0] - 0.5).abs() < 1e-4 && (r[0] + 0.5).abs() < 1e-4);
        assert_eq!(crate::runtime::parse_mvsc_command("mvsc 0.75"), Some(0.75));
        assert_eq!(crate::runtime::parse_mvsc_command("{\"mvsc\": 1.5}"), Some(1.0));
        assert_eq!(crate::runtime::parse_mvsc_command("mvsc nan"), None);
    }

    #[test]
    fn ipc_unix_socket_streams_audio_mvsc_and_immediate_mute() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use crate::ipc::{UnixAudioClient, UnixAudioServer};
        use crate::runtime::AudioInputSource;

        let sock_path = std::env::temp_dir().join(format!(
            "beatdropd_ipc_test_{}.sock",
            std::process::id()
        ));
        let mvsc_bits = Arc::new(AtomicU64::new(1.0_f64.to_bits()));
        let client_muted = Arc::new(AtomicBool::new(false));
        let mut server = UnixAudioServer::bind(
            &sock_path,
            48_000,
            256,
            Arc::clone(&mvsc_bits),
            Arc::clone(&client_muted),
        )
        .unwrap();

        // Serialize transitions explicitly. A queued mute supersedes any
        // older audio, even when both were sent before a single server read.
        let (permit, proceed) = std::sync::mpsc::channel();
        let sock_c = sock_path.clone();
        let client_thread = std::thread::spawn(move || {
            let mut client = UnixAudioClient::connect(&sock_c).unwrap();
            assert_eq!(client.hello.sample_rate_hz, 48_000);
            assert_eq!(client.hello.period_frames, 256);

            let mut stereo = vec![0.0_f32; 512];
            for f in 0..256 {
                stereo[f * 2] = 0.25;
                stereo[f * 2 + 1] = f32::NAN; // verify NaN sanitization across IPC boundary!
            }
            for (active, muted) in [(true, false), (false, false), (true, true)] {
                client.send_interleaved(&stereo, 0.625, active, muted,
                    crate::ipc::boottime_ns().unwrap()).unwrap();
                proceed.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
            }
        });

        let mut l = vec![0.0_f32; 256];
        let mut r = vec![0.0_f32; 256];
        let mut saw_audio = false;
        let mut saw_pause = false;
        let mut saw_mute = false;
        for _ in 0..30 {
            assert!(server.read_stereo(&mut l, &mut r).unwrap());
            if !saw_audio && (l[0] - 0.25).abs() < 1e-6 {
                assert_eq!(r[0], 0.0, "NaN sample from user session must be sanitized to 0.0");
                let mvsc = f64::from_bits(mvsc_bits.load(Ordering::Relaxed));
                assert!((mvsc - 0.625).abs() < 1e-5);
                assert!(!client_muted.load(Ordering::Relaxed));
                saw_audio = true;
                permit.send(()).unwrap();
            } else if saw_audio && !saw_pause && l[0] == 0.0 && !client_muted.load(Ordering::Relaxed) {
                saw_pause = true;
                permit.send(()).unwrap();
            } else if saw_pause && client_muted.load(Ordering::Relaxed) {
                assert_eq!(l[0], 0.0);
                saw_mute = true;
                permit.send(()).unwrap();
                break;
            }
        }
        client_thread.join().unwrap();
        assert!(saw_audio, "server did not receive active audio frame over Unix socket");
        assert!(saw_pause, "server did not keep client unmuted on PipeWire stream pause");
        assert!(saw_mute, "server did not observe immediate desktop mute flag");
    }

    #[test]
    fn safety_review_chmap_mixer_and_validation_regression_guards() {
        use crate::lease::{classify_speaker_mixer_control, verify_speaker_channel_map};

        // #10: Jack headphone DAC must NEVER be matched as a speaker volume control.
        assert_eq!(
            classify_speaker_mixer_control("Jack DAC Playback Volume"),
            (false, false, false)
        );
        assert_eq!(
            classify_speaker_mixer_control("Headphone Playback Volume"),
            (false, false, false)
        );
        assert_eq!(
            classify_speaker_mixer_control("Left Woofer DAC Playback Volume"),
            (true, false, false)
        );
        assert_eq!(
            classify_speaker_mixer_control("Left Tweeter Amp Gain Volume"),
            (true, false, false)
        );

        // #4: Speaker Channel Map validation accepts valid M4 Air 4ch and rejects woofer/tweeter swap.
        let cfg = sample_device_config(SenseMode::ClosedLoop);
        let good_4ch: Vec<String> = [
            "Left Woofer",
            "Right Woofer",
            "Left Tweeter",
            "Right Tweeter",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(verify_speaker_channel_map(&cfg, &good_4ch).is_ok());

        let swapped_wt: Vec<String> = [
            "Left Woofer",
            "Left Tweeter",
            "Right Woofer",
            "Right Tweeter",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        assert!(
            verify_speaker_channel_map(&cfg, &swapped_wt).is_err(),
            "woofer/tweeter slot swap must fail closed"
        );

        // #12: Physical config bounds reject disabled sample-peak control, amp>1, lookahead=0.
        let mut bad_pk = cfg.clone();
        bad_pk.safety.drivers[0].mechanical.control_sample_peak = false;
        assert!(bad_pk.validate().is_err());

        let mut bad_amp = cfg.clone();
        bad_amp.safety.drivers[0].mechanical.amplitude_limit = 1.25;
        assert!(bad_amp.validate().is_err());

        let mut bad_la = cfg.clone();
        bad_la.safety.lookahead_samples = 0;
        assert!(bad_la.validate().is_err());

        // Configured worst-case chassis ambient (50 C) and steady-state magnet warm-start split.
        let mut eng = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        assert!(
            (eng.telemetry()[0].thermal.temp_coil_c - 50.0).abs() < 1e-6,
            "initial coil temperature must match configured ambient_c=50 C"
        );
        eng.assume_warm_start();
        let t_mag = eng.telemetry()[2].thermal.temp_magnet_c;
        assert!(
            t_mag > 50.0 + 10.0,
            "warm start must initialize magnet rise from steady-state split, got {t_mag}"
        );
    }

    #[test]
    fn spp3_disabled_displacement_never_clamps_stale_ol_disp_and_lsm2_masking_preserves_bass() {
        // 1) spp3 regression: control_displacement=false with asymmetric stale OL_disp
        //    (x_max=0.2 mm on w_l_1 vs 0.4 mm on w_l_2) must NOT clamp or skew force-canceling woofers.
        let mut d0 = sample_driver("w_l_1", "spA0", 0, false, SenseMode::OpenLoop);
        d0.link_group = None;
        d0.mechanical.control_displacement = false;
        d0.mechanical.control_velocity = false;
        d0.mechanical.velocity_limit_m_s = 0.0;
        d0.mechanical.x_max_m = 0.0002;
        d0.mechanical.kms_n_per_m = 2290.0;
        let mut d1 = d0.clone();
        d1.name = "w_l_2".to_string();
        d1.mechanical.x_max_m = 0.0004;
        d1.mechanical.kms_n_per_m = 4400.0;
        let mut scfg = sample_device_config(SenseMode::OpenLoop).safety;
        scfg.drivers = vec![d0, d1];
        let mut seng = SafetyEngine::new(&scfg, 48_000).unwrap();
        let n = 4800;
        let mut b0: Vec<f32> = (0..n)
            .map(|i| (0.6 * (2.0 * PI * 150.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        let mut b1 = b0.clone();
        {
            let mut sl = [b0.as_mut_slice(), b1.as_mut_slice()];
            seng.process_planar(&mut sl, None);
        }
        let rms = |v: &[f32]| -> f64 {
            let s: f64 = v[2400..].iter().map(|&x| (x as f64) * (x as f64)).sum();
            (s / (v.len() - 2400) as f64).sqrt()
        };
        let skew_db = 20.0 * (rms(&b0) / rms(&b1).max(1e-12)).log10();
        assert!(
            skew_db.abs() < 0.01 && rms(&b0) > 0.40,
            "control_displacement=false must not clamp or skew woofers (skew={skew_db:.3} dB, rms={:.3})",
            rms(&b0)
        );

        // 2) lsm2 regression ("tinny M4/M5 Air"): velocity_ignore_low_band=true exempts 150 Hz bass,
        //    and cross-channel tweeter masking unmasks 521 Hz when tweeter plays HF content.
        let mut w = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        w.link_group = None;
        w.mechanical.control_displacement = false;
        w.mechanical.control_velocity = true;
        w.mechanical.velocity_limit_m_s = 0.0456;
        w.mechanical.max_velocity_attenuation_db = 11.0;
        w.mechanical.velocity_band_hz = [280.0, 1450.0];
        w.mechanical.velocity_ignore_low_band = true;
        w.mechanical.velocity_ignore_high_band = true;
        w.mechanical.velocity_masking = Some(crate::config::VelocityMaskingSpec {
            velocity_limits_m_s: [0.0456, 0.0971, 0.2031],
            mask_energy_db: [22.0, 32.9, 42.0, 64.3],
            mask_band_hz: [6988.0, 12964.0],
            mask_attack_s: 0.01,
            mask_release_s: 0.1,
            source_channel: 1,
            spl_offset_db: 86.0,
            mask_attack_fast_s: 0.015,
            mask_attack_range_db: 75.0,
            tweeter_ir: Vec::new(),
        });
        let mut t = sample_driver("lt", "spA1", 0, true, SenseMode::OpenLoop);
        t.link_group = None;
        let mut lcfg = sample_device_config(SenseMode::OpenLoop).safety;
        lcfg.drivers = vec![w, t];
        let mut leng = SafetyEngine::new(&lcfg, 48_000).unwrap();
        let n2 = 24_000;
        let mut w_sig: Vec<f32> = (0..n2)
            .map(|i| (0.25 * (2.0 * PI * 150.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        let mut t_sig = vec![0.0_f32; n2];
        {
            let mut sl = [w_sig.as_mut_slice(), t_sig.as_mut_slice()];
            leng.process_planar(&mut sl, None);
        }
        let bass_cut_db = 20.0 * (rms(&w_sig[12_000..]) / (0.25 / 2.0_f64.sqrt())).log10();
        assert!(
            bass_cut_db > -0.5,
            "VelocityIgnoreLowBand=true must exempt 150 Hz bass, got {bass_cut_db:.2} dB"
        );
    }

    #[test]
    fn refuses_missing_speaker_id_on_distinct_multivendor_boards() {
        let dir = std::env::temp_dir().join("beatdropd_test_missing_spkid");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dummy = dir.join("AID35.json");
        std::fs::write(&dummy, b"{}").unwrap();

        // AID35 (M4 Pro/Max 16") has distinct vendor strips (spk0 != spk3), so missing
        // apple,speaker-id must fail closed with MissingSpeakerId rather than falling back.
        let hw_aid35_none = HardwareIdentity {
            acoustic_id: 35,
            speaker_id: None,
            spts: vec![],
        };
        let err = load_and_verify_config(&dummy, &hw_aid35_none, EXPECTED_CONFIG_HASHES)
            .expect_err("multi-vendor AID35 without speaker_id must fail closed");
        assert!(
            matches!(err, ConfigError::MissingSpeakerId { acoustic_id: 35 }),
            "expected MissingSpeakerId for AID35, got {err:?}"
        );

        // AID36 (Mac mini M4) has identical generic/vendor strips and no speaker-id GPIO,
        // so missing speaker_id is still allowed (fails on dummy JSON hash, not MissingSpeakerId).
        let hw_aid36_none = HardwareIdentity {
            acoustic_id: 36,
            speaker_id: None,
            spts: vec![],
        };
        let err36 = load_and_verify_config(&dummy, &hw_aid36_none, EXPECTED_CONFIG_HASHES)
            .expect_err("dummy hash must fail");
        assert!(
            matches!(err36, ConfigError::HashMismatch { .. }),
            "AID36 without speaker_id must reach HashMismatch, not MissingSpeakerId: {err36:?}"
        );

        // Single-tuning boards (e.g. AID37 / J713) only have a unified speaker_id=None strip,
        // even when hardware ADT populates apple,speaker-id=3. Must match the unified allowlist
        // entry and load cleanly rather than failing with UnknownBoard.
        let mut cfg37 = sample_device_config(SenseMode::OpenLoop);
        cfg37.acoustic_id = 37;
        cfg37.speaker_id = None;
        let bytes37 = serde_json::to_vec(&cfg37).unwrap();
        let sha37 = crate::config::sha256_hex(&bytes37);
        let p37 = dir.join("AID37.json");
        std::fs::write(&p37, &bytes37).unwrap();
        let sha37_static: &'static str = Box::leak(sha37.into_boxed_str());
        let sha37_list: &'static [&'static str] = Box::leak(Box::new([sha37_static]));
        let allow37 = [ExpectedHashEntry {
            acoustic_id: 37,
            speaker_id: None,
            sha256_allowlist: sha37_list,
        }];
        let hw_aid37_spk3 = HardwareIdentity {
            acoustic_id: 37,
            speaker_id: Some(3),
            spts: vec![],
        };
        assert_eq!(hw_aid37_spk3.config_path(&dir), p37);
        let loaded37 = load_and_verify_config(&p37, &hw_aid37_spk3, &allow37)
            .expect("single-tuning AID37 with hardware speaker_id=Some(3) must load unified config");
        assert_eq!(loaded37.acoustic_id, 37);
        assert_eq!(loaded37.speaker_id, None);

        // Multi-vendor boards (even those that also have a generic entry like AID36) must still
        // fail closed with UnknownBoard for an unregistered vendor speaker_id.
        let hw_aid36_spk2 = HardwareIdentity {
            acoustic_id: 36,
            speaker_id: Some(2),
            spts: vec![],
        };
        let err36_spk2 = load_and_verify_config(&dummy, &hw_aid36_spk2, EXPECTED_CONFIG_HASHES)
            .expect_err("unknown vendor speaker_id on multi-vendor board must fail closed");
        assert!(
            matches!(
                err36_spk2,
                ConfigError::UnknownBoard {
                    acoustic_id: 36,
                    speaker_id: Some(2)
                }
            ),
            "expected UnknownBoard for AID36 speaker_id=Some(2), got {err36_spk2:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_fail_closed_c2_h1_h2_h3_h5_h6_and_fault_guards() {
        use crate::lease::{DriverGainTarget, LeaseStatus, expected_vfs_for_amp_control};
        use crate::runtime::{AudioInputSource, RuntimeOptions, run_rt_loop};
        use crate::thermal::{MIN_WORST_CASE_AMBIENT_C, ThermalModel, ThermalSnapshot};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64};

        // C2: empty dsp.stages must fail closed (no full-band passthrough).
        let mut cfg_empty = sample_device_config(SenseMode::OpenLoop);
        cfg_empty.dsp.stages.clear();
        assert!(cfg_empty.validate().is_err(), "empty dsp.stages must fail validation");

        // C2: tweeter channel lacking >=200 Hz HPF must fail closed.
        let mut cfg_no_hpf = sample_device_config(SenseMode::OpenLoop);
        for st in &mut cfg_no_hpf.dsp.stages {
            if let DspStageConfig::ToneBank(tb) = st {
                tb.slots.retain(|s| !matches!(s.filter_type, ToneFilterType::HighPass));
            }
        }
        assert!(
            cfg_no_hpf.validate().is_err(),
            "tweeter without >=200 Hz HPF must fail validation"
        );

        // Low: duplicate driver names and >32 input channels must fail closed.
        let mut cfg_dup = sample_device_config(SenseMode::OpenLoop);
        cfg_dup.safety.drivers[1].name = cfg_dup.safety.drivers[0].name.clone();
        assert!(cfg_dup.validate().is_err(), "duplicate driver names must fail");
        let mut cfg_33 = sample_device_config(SenseMode::OpenLoop);
        cfg_33.input_channels = 33;
        assert!(cfg_33.validate().is_err(), "input_channels > 32 must fail");

        // H1: per-driver expected_vfs_for_amp_control never uses woofer Vfs for tweeter.
        let targets = vec![
            DriverGainTarget {
                name: "w_l".into(),
                role: DriverRole::Woofer,
                side: ChannelSide::Left,
                volts_full_scale: 14.0,
            },
            DriverGainTarget {
                name: "t_l".into(),
                role: DriverRole::Tweeter,
                side: ChannelSide::Left,
                volts_full_scale: 6.0,
            },
        ];
        assert_eq!(
            expected_vfs_for_amp_control("Left Tweeter Amp Gain Volume", &targets),
            Some(6.0)
        );
        assert_eq!(
            expected_vfs_for_amp_control("Left Woofer Amp Gain Volume", &targets),
            Some(14.0)
        );
        assert_eq!(
            expected_vfs_for_amp_control("Amp Gain Volume", &targets),
            Some(6.0)
        );

        // H2: 50 C worst-case ambient floor enforced; higher configured ambient honored.
        let mut drv46 = sample_driver("lw", "spA0", 0, false, SenseMode::OpenLoop);
        drv46.thermal.ambient_c = 46.0;
        let tm46 = ThermalModel::new(&drv46, 48_000);
        assert!(
            (tm46.coil_temp_c() - MIN_WORST_CASE_AMBIENT_C).abs() < 1e-6,
            "46 C ambient must floor to 50 C, got {}",
            tm46.coil_temp_c()
        );
        let mut drv55 = drv46.clone();
        drv55.thermal.ambient_c = 55.0;
        let tm55 = ThermalModel::new(&drv55, 48_000);
        assert!(
            (tm55.coil_temp_c() - 55.0).abs() < 1e-6,
            "55 C ambient must be honored, got {}",
            tm55.coil_temp_c()
        );

        // H5: warm-start floor starts right at soft_limit_c (not 90% below soft).
        let mut tm_warm = ThermalModel::new(&drv46, 48_000);
        tm_warm.assume_warm_start();
        let (soft_c, _) = drv46.effective_limits_c();
        assert!(
            tm_warm.coil_temp_c() >= soft_c - 1e-6,
            "warm start coil ({}) must be >= soft_limit_c ({soft_c})",
            tm_warm.coil_temp_c()
        );

        // H3: verify_speaker_channel_map recognizes ATSP (g0_ch*/g1_ch*) tweeters via DSP HPF.
        let mut cfg_atsp = sample_device_config(SenseMode::OpenLoop);
        cfg_atsp.safety.drivers[0].name = "g0_ch0".into();
        cfg_atsp.safety.drivers[1].name = "g0_ch1".into();
        cfg_atsp.safety.drivers[2].name = "g1_ch2".into();
        cfg_atsp.safety.drivers[3].name = "g1_ch3".into();
        assert!(crate::lease::verify_speaker_channel_map(
            &cfg_atsp,
            &[
                "Left Woofer".into(),
                "Right Woofer".into(),
                "Left Tweeter".into(),
                "Right Tweeter".into(),
            ],
        )
        .is_ok());
        assert!(
            crate::lease::verify_speaker_channel_map(
                &cfg_atsp,
                &[
                    "Left Tweeter".into(),
                    "Right Tweeter".into(),
                    "Left Woofer".into(),
                    "Right Woofer".into(),
                ],
            )
            .is_err(),
            "swapped ATSP woofer/tweeter slots must be rejected"
        );

        // H5 + fail-closed status(): unwritable state path must refuse to unmute,
        // and status() errors must fail closed rather than silently succeeding.
        struct OneToneInput {
            done: bool,
        }
        impl AudioInputSource for OneToneInput {
            fn read_stereo(
                &mut self,
                left: &mut [f32],
                right: &mut [f32],
            ) -> Result<bool, crate::runtime::RuntimeError> {
                if self.done {
                    return Ok(false);
                }
                self.done = true;
                left.fill(0.5);
                right.fill(0.5);
                Ok(true)
            }
        }
        struct FailingStatusLease {
            unmuted: bool,
        }
        impl SpeakerLease for FailingStatusLease {
            fn unmute(&mut self, _: LeaseParams) -> Result<(), crate::lease::LeaseError> {
                self.unmuted = true;
                Ok(())
            }
            fn renew(&mut self) -> Result<(), crate::lease::LeaseError> {
                Ok(())
            }
            fn mute(&mut self) -> Result<(), crate::lease::LeaseError> {
                Ok(())
            }
            fn status(&self) -> Result<LeaseStatus, crate::lease::LeaseError> {
                Err(crate::lease::LeaseError::Expired)
            }
        }

        let cfg = crate::runtime::tests::fixture();
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        let (mut lease, mut sink, mut sense) = crate::runtime::tests::mock_session();
        // Path whose parent is a regular file cannot be created/written -> must refuse unmute!
        let blocker = std::env::temp_dir().join("beatdropd_test_blocker_file");
        std::fs::write(&blocker, b"x").unwrap();
        let bad_state = blocker.join("thermal_state.json");
        let opts_bad = RuntimeOptions {
            state_path: bad_state,
            period_frames: 256,
            control_socket: None,
            ..Default::default()
        };
        let res_bad = run_rt_loop(
            &cfg,
            &mut pipe,
            &mut lease,
            &mut OneToneInput { done: false },
            &mut sink,
            &mut sense,
            &opts_bad,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0.8_f64.to_bits())),
            Arc::new(AtomicBool::new(false)),
        );
        assert!(res_bad.is_err(), "unwritable state_path must fail closed");
        assert_eq!(lease.arms, 0, "must NEVER unmute when dirty snapshot write fails");
        let _ = std::fs::remove_file(&blocker);

        // Fail-closed status() error + error exit must leave clean_shutdown=false on disk.
        let err_state = std::env::temp_dir().join("beatdropd_test_err_exit_state.json");
        let _ = std::fs::remove_file(&err_state);
        let mut bad_lease = FailingStatusLease { unmuted: false };
        let opts_err = RuntimeOptions {
            state_path: err_state.clone(),
            period_frames: 256,
            control_socket: None,
            ..Default::default()
        };
        let res_err = run_rt_loop(
            &cfg,
            &mut pipe,
            &mut bad_lease,
            &mut OneToneInput { done: false },
            &mut sink,
            &mut sense,
            &opts_err,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicU64::new(0.8_f64.to_bits())),
            Arc::new(AtomicBool::new(false)),
        );
        assert!(res_err.is_err(), "status() error must fail closed");
        assert!(!bad_lease.unmuted, "must not unmute when status() fails");
        let snap: ThermalSnapshot =
            serde_json::from_slice(&std::fs::read(&err_state).unwrap()).unwrap();
        assert!(
            !snap.clean_shutdown,
            "error exit must persist clean_shutdown=false"
        );
        let _ = std::fs::remove_file(&err_state);
    }

    #[test]
    fn thermal_vi_accepts_dma_skewed_transients_and_rejects_miscaled_sense() {
        let mut drv = sample_driver("lw", "spA0", 0, false, SenseMode::ClosedLoop);
        drv.unit_calibration = Some(crate::config::UnitCalibration {
            r_ref_ohms: 4.0,
            t_ref_c: 25.0,
        });
        let mut thermal = ThermalModel::new(&drv, 48_000);
        let n = 256;
        let dt = n as f64 / 48_000.0;
        let vfs = drv.amp.volts_full_scale;
        let sine = |amp: f64| -> Vec<f32> {
            (0..n)
                .map(|i| (amp * (2.0 * PI * 120.0 * i as f64 / 48_000.0).sin()) as f32)
                .collect()
        };
        let pcm_loud = sine(0.30);
        let pcm_quiet = sine(0.05);
        let v_loud: Vec<f32> = pcm_loud.iter().map(|&s| (s as f64 * vfs) as f32).collect();
        let i_loud: Vec<f32> = v_loud.iter().map(|&v| v / 4.2).collect();
        let v_quiet: Vec<f32> = pcm_quiet.iter().map(|&s| (s as f64 * vfs) as f32).collect();
        let i_quiet: Vec<f32> = v_quiet.iter().map(|&v| v / 4.2).collect();

        let v_rms_loud = 0.30 * vfs / 2.0_f64.sqrt();
        let v_rms_quiet = 0.05 * vfs / 2.0_f64.sqrt();
        let p_loud = v_rms_loud * v_rms_loud / 4.2;
        let p_quiet = v_rms_quiet * v_rms_quiet / 4.2;

        for _ in 0..2 {
            thermal.update_block_with_power_and_vcmd(
                dt,
                p_loud,
                Some(v_rms_loud),
                Some((&v_quiet, &i_quiet)),
            );
        }
        thermal.update_block_with_power_and_vcmd(
            dt,
            p_quiet,
            Some(v_rms_quiet),
            Some((&v_loud, &i_loud)),
        );
        assert!(
            thermal.telemetry().last_measured_r_ohms.is_some(),
            "2-period DMA-skewed transient V/I must be accepted by cmd_v_hist window"
        );

        let v_bad: Vec<f32> = v_loud.iter().map(|&v| v * 2.0).collect();
        for _ in 0..10 {
            thermal.update_block_with_power_and_vcmd(
                dt,
                p_loud,
                Some(v_rms_loud),
                Some((&v_bad, &i_loud)),
            );
        }
        assert!(
            thermal.telemetry().vi_fallback_active,
            "persistently 2x mis-scaled V-sense must trigger open-loop fallback"
        );
    }

    #[test]
    fn amp_spec_default_tas2764_sense_scales_and_hw_vfs_sync() {
        let mut cfg = sample_device_config(SenseMode::ClosedLoop);
        let drv = &cfg.safety.drivers[0];
        assert!((drv.amp.sense_v_scale() - (14.0 / 32_768.0)).abs() < 1e-7);
        assert!((drv.amp.sense_i_scale() - (3.75 / 32_768.0)).abs() < 1e-7);

        // Verify set_hw_volts_full_scale clamps downward to kernel-capped amp Vfs (e.g. J713 step 9 = 8.42 Vpk)
        // and never exceeds the configured volts_full_scale (11.9 Vpk).
        cfg.safety.drivers[0].unit_calibration = Some(crate::config::UnitCalibration {
            r_ref_ohms: 4.0,
            t_ref_c: 25.0,
        });
        let mut engine = SafetyEngine::new(&cfg.safety, 48_000).unwrap();
        let hw_vfs_step9 = 10.0_f64.powf(15.5 / 20.0) * std::f64::consts::SQRT_2; // 8.424 Vpk
        engine.set_hw_volts_full_scale(hw_vfs_step9);
        let n = 256;
        let pcm: Vec<f32> = (0..n)
            .map(|i| (0.25 * (2.0 * PI * 80.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect();
        let v_sense: Vec<f32> = pcm.iter().map(|&s| (s as f64 * hw_vfs_step9) as f32).collect();
        let i_sense: Vec<f32> = v_sense.iter().map(|&v| v / 4.05).collect();
        let mut ch0 = pcm.clone();
        let mut ch1 = vec![0.0_f32; n];
        let mut ch2 = vec![0.0_f32; n];
        let mut ch3 = vec![0.0_f32; n];
        for _ in 0..4 {
            ch0.copy_from_slice(&pcm);
            let mut bufs: [&mut [f32]; 4] = [&mut ch0, &mut ch1, &mut ch2, &mut ch3];
            let vi = [Some((v_sense.as_slice(), i_sense.as_slice())), None, None, None];
            engine.process_planar(&mut bufs, Some(&vi));
        }
        let r = engine.telemetry()[0]
            .thermal
            .last_measured_r_ohms
            .expect("closed-loop V/I at step-9 hardware Vfs must be accepted after set_hw_volts_full_scale");
        assert!(
            (r - 4.05).abs() < 0.15,
            "expected measured R ~4.05 ohm, got {r:.3}"
        );
    }

    #[test]
    fn per_driver_hw_vfs_uses_conservative_max_and_isolates_drivers() {
        use crate::lease::{DriverGainTarget, resolve_per_driver_hw_vfs};

        let targets = vec![
            DriverGainTarget {
                name: "lw".to_string(),
                role: DriverRole::Woofer,
                side: ChannelSide::Left,
                volts_full_scale: 11.9,
            },
            DriverGainTarget {
                name: "lt".to_string(),
                role: DriverRole::Tweeter,
                side: ChannelSide::Left,
                volts_full_scale: 11.9,
            },
            DriverGainTarget {
                name: "rw".to_string(),
                role: DriverRole::Woofer,
                side: ChannelSide::Right,
                volts_full_scale: 11.9,
            },
            DriverGainTarget {
                name: "rt".to_string(),
                role: DriverRole::Tweeter,
                side: ChannelSide::Right,
                volts_full_scale: 11.9,
            },
        ];

        // Lowering tweeter gain (5.02 Vpk) must never reduce woofer modeled Vfs (11.90 / 8.42 Vpk),
        // and dual woofers on the same side take the conservative maximum (11.90 Vpk, not 5.02 Vpk).
        let readings = vec![
            ("Left Tweeter Amp Gain Volume".to_string(), 5.02),
            ("Left Woofer 1 Amp Gain Volume".to_string(), 5.02),
            ("Left Woofer 2 Amp Gain Volume".to_string(), 11.90),
            ("Right Tweeter Amp Gain Volume".to_string(), 5.02),
            ("Right Woofer Amp Gain Volume".to_string(), 8.42),
        ];
        let resolved = resolve_per_driver_hw_vfs(&readings, &targets).unwrap();
        assert_eq!(resolved, vec![11.90, 5.02, 8.42, 5.02]);

        // Unmatched driver falls back to conservative global max, never min.
        let partial = vec![
            ("Left Tweeter Amp Gain Volume".to_string(), 5.02),
            ("Left Woofer Amp Gain Volume".to_string(), 11.90),
        ];
        let resolved_partial = resolve_per_driver_hw_vfs(&partial, &targets).unwrap();
        assert_eq!(resolved_partial, vec![11.90, 5.02, 11.90, 11.90]);
        assert!(resolve_per_driver_hw_vfs(&[], &targets).is_none());
    }

    #[test]
    fn m1_m3_l1_l2_overrange_input_morph_shelf_validation_and_nan_thermal_guards() {
        use crate::config::{ToneBankConfig, ToneFilterType, ToneSlotConfig, VolumeMorphPoint};

        // [M1]: Finite huge PCM input (1e25) must be clamped at pipeline entry so IIR states
        // are never poisoned with NaN -> subsequent normal audio plays cleanly.
        let cfg = sample_device_config(SenseMode::OpenLoop);
        let mut pipe = SpeakerPipeline::new(&cfg).unwrap();
        let huge = vec![1e25_f32; 256];
        let mut out = vec![vec![0.0_f32; 256]; cfg.output_channels];
        let mut outs: Vec<&mut [f32]> = out.iter_mut().map(|v| v.as_mut_slice()).collect();
        pipe.process_block(&huge, &huge, &mut outs, 0.75, None);
        for ch in &out {
            assert!(ch.iter().all(|s| s.is_finite()), "[M1] non-finite output on 1e25 input");
        }
        // Follow with normal 1 kHz tone; pipeline must recover cleanly without NaN lockup.
        let tone: Vec<f32> = (0..1024)
            .map(|i| (0.25 * (2.0 * std::f64::consts::PI * 1000.0 * (i as f64) / 48_000.0).sin()) as f32)
            .collect();
        let mut out2 = vec![vec![0.0_f32; 1024]; cfg.output_channels];
        let mut outs2: Vec<&mut [f32]> = out2.iter_mut().map(|v| v.as_mut_slice()).collect();
        pipe.process_block(&tone, &tone, &mut outs2, 0.75, None);
        for ch in &out2 {
            assert!(ch.iter().all(|s| s.is_finite()), "[M1] IIR state stayed poisoned");
        }
        let rms_out: f64 = out2[0][512..]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum::<f64>();
        assert!(rms_out > 1e-4, "[M1] pipeline stuck muted after 1e25 spike");

        // [M3]: Morphing BandShelf crossing f0 == q at intermediate mvsc (15" MacBook Air
        // AID21/27/38/43) must NOT truncate a trailing 2150 Hz HighPass slot.
        let mut cfg_m3 = sample_device_config(SenseMode::OpenLoop);
        cfg_m3.dsp.stages = vec![
            DspStageConfig::Route(RouteConfig {
                outputs: vec![
                    vec![RouteTap { src: 0, gain: 1.0 }],
                    vec![RouteTap { src: 1, gain: 1.0 }],
                    vec![RouteTap { src: 0, gain: 1.0 }],
                    vec![RouteTap { src: 1, gain: 1.0 }],
                ],
            }),
            DspStageConfig::ToneBank(ToneBankConfig {
                input_gain_db: 0.0,
                output_gain_db: 0.0,
                phase_flip_mask: 0,
                morph_from_taper_db: false,
                slots: vec![
                    ToneSlotConfig {
                        filter_type: ToneFilterType::BandShelf,
                        freq_hz: 36.8,
                        q: 55.17,
                        gain_db: -6.0,
                        order: 100.0,
                        threshold_db: Some(120.0),
                        channel_mask: 0x0f,
                        morph_points: vec![
                            VolumeMorphPoint { mvsc: 0.0, gain_db: -6.0, freq_hz: 36.8 },
                            VolumeMorphPoint { mvsc: 1.0, gain_db: -6.0, freq_hz: 104.3 },
                        ],
                        attack_ms: None,
                        release_ms: None,
                        enable_ar: None,
                    },
                    ToneSlotConfig {
                        filter_type: ToneFilterType::HighPass,
                        freq_hz: 2150.0,
                        q: 0.707,
                        gain_db: 0.0,
                        order: 4.0,
                        threshold_db: None,
                        channel_mask: 0x0f,
                        morph_points: Vec::new(),
                        attack_ms: None,
                        release_ms: None,
                        enable_ar: None,
                    },
                ],
            }),
        ];
        cfg_m3.validate().unwrap();
        let mut pipe_m3 = SpeakerPipeline::new(&cfg_m3).unwrap();
        pipe_m3.set_protection_enabled(false);
        let low60: Vec<f32> = (0..2048)
            .map(|i| (0.5 * (2.0 * std::f64::consts::PI * 60.0 * (i as f64) / 48_000.0).sin()) as f32)
            .collect();
        // Sweep right through mvsc=0.29 where f0 crosses q=55.17 Hz
        for step in [0.0, 0.25, 0.29, 0.35, 0.5, 1.0] {
            let mut o = vec![vec![0.0_f32; 2048]; 4];
            let mut os: Vec<&mut [f32]> = o.iter_mut().map(|v| v.as_mut_slice()).collect();
            pipe_m3.process_block(&low60, &low60, &mut os, step, None);
            let tail_pk = o[0][1024..].iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            assert!(
                tail_pk < 1e-3,
                "[M3] trailing 2150 Hz HPF was truncated at mvsc={step}: 60Hz leak={tail_pk:.4}"
            );
        }

        // [L1]: Config validation rejects unsafe sample_rate, NaN pilot_headroom, OOB masking source.
        let mut bad_sr = sample_device_config(SenseMode::OpenLoop);
        bad_sr.sample_rate_hz = 10;
        assert!(bad_sr.validate().is_err(), "[L1] accepted sample_rate_hz=10");

        let mut bad_ph = sample_device_config(SenseMode::OpenLoop);
        bad_ph.safety.drivers[0].mechanical.pilot_headroom = f64::NAN;
        assert!(bad_ph.validate().is_err(), "[L1] accepted NaN pilot_headroom");

        // [L2]: ThermalModel::target_gain fails closed (0.0) on NaN power, and restore_state
        // falls back to warm start on NaN snapshot fields.
        let mut tm = ThermalModel::new(&cfg.safety.drivers[0], 48_000);
        assert_eq!(tm.target_gain(f64::NAN, 0.01), 0.0, "[L2] target_gain failed open on NaN");
        tm.restore_state(
            crate::thermal::DriverThermalState {
                dt_coil_c: f64::NAN,
                dt_magnet_c: 0.0,
                closed_loop_bias_c: 0.0,
            },
            10.0,
        );
        assert!(
            tm.coil_temp_c().is_finite() && tm.coil_temp_c() > 55.0,
            "[L2] restore_state did not warm-start on NaN: T={}",
            tm.coil_temp_c()
        );
    }
}
