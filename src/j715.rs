// SPDX-License-Identifier: GPL-2.0-or-later
//! Omarchy's J715 port accepts one audited board, speaker variant and routing.
//! Verification has no way to enter the hardware path.
use crate::config::{
    ChannelSide, DeviceConfig, DriverRole, EXPECTED_CONFIG_HASHES, HardwareIdentity, SenseMode,
    load_and_verify_config,
};
use std::{fs, path::Path};

pub const BINDING: &str = "/run/omarchy-gravity/binding";
pub const SOCKET: &str = "/run/omarchy-gravity-audio/audio.sock";
#[cfg(feature = "silent-only")]
pub const STATE: &str = "/run/gravity-silent-state/thermal_state.json";
#[cfg(not(feature = "silent-only"))]
pub const STATE: &str = "/var/lib/omarchy-gravity/thermal_state.json";

pub fn verify(dt: &Path, configs: &Path) -> Result<DeviceConfig, &'static str> {
    let compat = fs::read(dt.join("compatible")).map_err(|_| "missing board identity")?;
    let mut items = compat.split(|b| *b == 0);
    if items.next() != Some(b"apple,j715".as_slice())
        || !items.any(|s| s == b"apple,t8132")
        || !compat.ends_with(&[0])
    {
        return Err("expected J715 on T8132");
    }
    let hw = HardwareIdentity::from_device_tree(dt).map_err(|_| "invalid factory identity")?;
    if (hw.acoustic_id, hw.speaker_id) != (38, Some(3)) {
        return Err("wrong hardware variant");
    }
    let mut cfg = load_and_verify_config(
        &configs.join("AID38_spk3.json"),
        &hw,
        EXPECTED_CONFIG_HASHES,
    )
    .map_err(|_| "tuning hash, schema or bounds")?;
    verify_drivers(&cfg, &hw)?;
    // Never edit or rehash the tuning file. Apply the more conservative
    // voltage before constructing any DSP, thermal or mechanical model.
    for driver in &mut cfg.safety.drivers {
        driver.amp.volts_full_scale = modeled_peak(driver.amp.volts_full_scale)?;
    }
    cfg.validate()
        .map_err(|_| "tuning hash, schema or bounds")?;
    Ok(cfg)
}

// Aurora uses a half-step tolerance for the SN012776 operating point
// (sgv2-supervisor/src/machine.rs). A lower calibrated value must never
// cause us to underestimate drive at the kernel's fixed register step 15.
fn modeled_peak(tuned: f64) -> Result<f64, &'static str> {
    let vpk = |db: f64| std::f64::consts::SQRT_2 * 10.0_f64.powf(db / 20.0);
    if !(vpk(18.25)..=vpk(18.75)).contains(&tuned) {
        return Err("amplifier reference voltage mismatch");
    }
    Ok(tuned.max(vpk(18.5)))
}

fn verify_drivers(cfg: &DeviceConfig, hw: &HardwareIdentity) -> Result<(), &'static str> {
    if cfg.acoustic_id != 38
        || cfg.speaker_id != Some(3)
        || (cfg.sample_rate_hz, cfg.input_channels, cfg.output_channels) != (48_000, 2, 6)
        || cfg.safety.drivers.len() != 6
        || hw.spts.len() != 6
    {
        return Err("expected six calibrated outputs and stereo at 48 kHz");
    }
    // This unit has one of each expected identifier, in non-numeric
    // order. Checking membership must never permute the calibration.
    for tag in ["spA0", "spA1", "spA2", "spA3", "spA4", "spA5"] {
        if !hw.spts.iter().any(|record| record.name == tag) {
            return Err("calibration order, binding or bounds");
        }
    }
    for (n, (d, record)) in cfg.safety.drivers.iter().zip(&hw.spts).enumerate() {
        // The hash-verified compiler generates dense unit indexes. Hardware
        // labels are provenance and need not equal those compiler indexes.
        if d.spts_key.as_deref() != Some(format!("spA{n}").as_str())
            || d.effective_calibration() != (record.r_ref_ohms, record.t_ref_c, true)
        {
            return Err("calibration order, binding or bounds");
        }
        let side = if n % 2 == 0 {
            ChannelSide::Left
        } else {
            ChannelSide::Right
        };
        let role = if matches!(n, 2 | 3) {
            DriverRole::Tweeter
        } else {
            DriverRole::Woofer
        };
        if d.role() != role || d.side() != side {
            return Err("tuning does not match the physical channel order");
        }
        // Gravity describes V then I. Only the Aurora capture adapter swaps them.
        if d.amp.sense_mode != SenseMode::ClosedLoop
            || d.amp.sense_slots(n) != (2 * n, 2 * n + 1)
            || ![d.amp.vi_v_full_scale, d.amp.vi_i_full_scale]
                .into_iter()
                .all(|s| s.is_some_and(|v| v.is_finite() && v > 0.0))
        {
            return Err("missing feedback or unsupported sense order");
        }
        // Compare the reviewed Aurora SN012776 gain 15 (18.5 dBV) with the
        // tuned Vpeak. Hardware readback is independently mandatory at grant.
        modeled_peak(d.amp.volts_full_scale)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SptsRecord;
    fn fixture() -> (DeviceConfig, HardwareIdentity) {
        let mut cfg = crate::tests::sample_device_config(SenseMode::ClosedLoop);
        cfg.acoustic_id = 38;
        cfg.speaker_id = Some(3);
        cfg.output_channels = 6;
        cfg.safety.drivers.extend_from_within(..2);
        let mut hw = HardwareIdentity {
            acoustic_id: 38,
            speaker_id: Some(3),
            spts: vec![],
        };
        for (n, d) in cfg.safety.drivers.iter_mut().enumerate() {
            let key = format!("spA{n}");
            d.spts_key = Some(key.clone());
            d.amp.vi_v_full_scale = Some(14.0);
            d.amp.vi_i_full_scale = Some(3.75);
            hw.spts.push(SptsRecord {
                name: key,
                r_ref_ohms: 4.0 + n as f64 * 0.01,
                t_ref_c: 25.0,
            });
        }
        cfg.apply_spts(&hw.spts);
        (cfg, hw)
    }
    #[test]
    fn never_derate_model_or_accept_an_adjacent_hardware_step() {
        let expected = 2.0_f64.sqrt() * 10.0_f64.powf(18.5 / 20.0);
        for i in -50_i32..=50 {
            let v = expected * 10.0_f64.powf(f64::from(i) / 2000.0);
            let peak = modeled_peak(v);
            if i.abs() < 25 {
                assert_eq!(peak.unwrap(), v.max(expected));
            } else if i.abs() > 25 {
                assert!(peak.is_err());
            }
        }
        for v in [f64::NAN, f64::INFINITY, 0.0, 8.0] {
            assert!(modeled_peak(v).is_err());
        }
    }

    #[test]
    fn factory_names_never_redirect_calibration() {
        let (mut cfg, mut hw) = fixture();
        for (i, name) in ["spA5", "spA4", "spA0", "spA3", "spA2", "spA1"]
            .iter()
            .enumerate()
        {
            hw.spts[i].name = name.to_string();
        }
        cfg.apply_spts(&hw.spts);
        verify_drivers(&cfg, &hw).unwrap();
        for tag in ["spA5", "spA8", ""] {
            let mut bad = hw.clone();
            bad.spts[1].name = tag.to_owned();
            assert!(verify_drivers(&cfg, &bad).is_err());
        }
        hw.spts.pop();
        cfg.apply_spts(&hw.spts);
        assert!(
            cfg.safety
                .drivers
                .iter()
                .all(|d| d.unit_calibration.is_none())
        );
        assert!(verify_drivers(&cfg, &hw).is_err());
    }

    #[test]
    fn require_every_mapping_and_calibration() {
        let (cfg, hw) = fixture();
        verify_drivers(&cfg, &hw).unwrap();
        for n in 0..6 {
            let reject = |bad: &DeviceConfig| assert!(verify_drivers(bad, &hw).is_err());
            let mut bad = cfg.clone();
            bad.safety.drivers[n].unit_calibration = None;
            reject(&bad);
            let mut bad = cfg.clone();
            bad.safety.drivers[n].amp.vi_i_slot = Some(2 * n);
            reject(&bad);
            let mut bad = cfg.clone();
            bad.safety.drivers[n].amp.vi_i_full_scale = None;
            reject(&bad);
            let mut bad = cfg.clone();
            bad.safety.drivers[n].amp.sense_mode = SenseMode::OpenLoop;
            reject(&bad);
            let mut bad = cfg.clone();
            bad.safety.drivers[n].amp.volts_full_scale = 11.4;
            reject(&bad);
            let mut bad = hw.clone();
            bad.spts.swap(n, (n + 1) % 6);
            assert!(verify_drivers(&cfg, &bad).is_err());
            let mut bad = cfg.clone();
            bad.safety.drivers[n].name = "unknown".into();
            reject(&bad);
        }
    }
}
#[cfg(target_os = "linux")]
const SESSION: &str = "/run/omarchy-gravity/session";

#[cfg(target_os = "linux")]
fn seat_uid(token: &str, seat: &str) -> Result<u32, &'static str> {
    let (uid, session) = token
        .trim_end()
        .split_once(' ')
        .ok_or("invalid lease owner")?;
    let account = uid.parse::<u32>().map_err(|_| "invalid account")?;
    if account < 1000
        || account == 65534
        || account == u32::MAX
        || session.is_empty()
        || !session.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return Err("invalid desktop identity");
    }
    for (field, expected) in [("ACTIVE_UID=", uid), ("ACTIVE=", session)] {
        let mut values = seat.lines().filter_map(|line| line.strip_prefix(field));
        if values.next() != Some(expected) || values.next().is_some() {
            return Err("desktop seat changed");
        }
    }
    Ok(account)
}

#[cfg(target_os = "linux")]
pub fn session_uid(silent: bool) -> Result<u32, &'static str> {
    use std::os::unix::fs::MetadataExt;
    let attrs = fs::symlink_metadata(SESSION).map_err(|_| "no managed J715 session")?;
    if attrs.uid() != 0 || !attrs.is_file() || attrs.nlink() != 1 || attrs.mode() & 0o7777 != 0o440
    {
        return Err("untrusted session record");
    }
    let read = |file| fs::read_to_string(file).map_err(|_| "missing session identity");
    let token = read(SESSION)?;
    authorize_token(&token, &read("/run/systemd/seats/seat0")?, silent)
}

#[cfg(target_os = "linux")]
fn authorize_token(token: &str, seat: &str, silent: bool) -> Result<u32, &'static str> {
    let mode = if silent { "silent " } else { "desktop " };
    seat_uid(token.strip_prefix(mode).ok_or("wrong session mode")?, seat)
}

// The stock driver and this trial share a release string. Only the reviewed
// module preserves the negotiated rate on the J715 capture front-end. The
// loader must independently verify the file digest. A build ID is a mix-up
// guard and is not a module signature.
#[cfg(target_os = "linux")]
fn reviewed_machine_driver(note: &[u8]) -> bool {
    note == b"\x04\0\0\0\x14\0\0\0\x03\0\0\0GNU\0\x8c\x5c\xd3\xa2\xdc\x08\xe3\x74\x3f\xb4\x0b\x8e\xf8\x8f\x6d\x2b\x4d\x6c\xca\x88"
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn reject_wrong_driver_even_on_matching_kernel() {
    let mut id = b"\x04\0\0\0\x14\0\0\0\x03\0\0\0GNU\0\x8c\x5c\xd3\xa2\xdc\x08\xe3\x74\x3f\xb4\x0b\x8e\xf8\x8f\x6d\x2b\x4d\x6c\xca\x88".to_vec();
    assert!(reviewed_machine_driver(&id));
    assert!(!reviewed_machine_driver(&id[..35]));
    id[35] ^= 1;
    assert!(!reviewed_machine_driver(&id));
}

#[cfg(all(target_os = "linux", not(feature = "verify-only")))]
pub fn authorize_session(silent: bool) -> Result<(), &'static str> {
    use std::os::unix::fs::MetadataExt;
    // The collector and session controller are separate from the sound
    // process. Never execute the sound process as the admin or desktop user.
    let uid = unsafe { libc::geteuid() };
    #[cfg(feature = "silent-only")]
    if !silent || !(61184..=65519).contains(&uid) {
        return Err("dedicated transient account required");
    }
    #[cfg(not(feature = "silent-only"))]
    if uid == 0 || uid >= 1000 {
        return Err("dedicated system account required");
    }
    for path in [
        "/run/omarchy-gravity",
        BINDING,
        "/run/omarchy-gravity/binding/dt",
        "/run/omarchy-gravity/binding/dt/chosen",
        "/run/omarchy-gravity/binding/config",
    ] {
        let attrs = fs::symlink_metadata(path).map_err(|_| "missing private staging directory")?;
        if !attrs.is_dir() || attrs.uid() != 0 || attrs.mode() & 0o027 != 0 {
            return Err("untrusted calibration directory");
        }
    }
    for rel in [
        "dt/compatible",
        "dt/chosen/apple,acoustic-id",
        "dt/chosen/apple,speaker-id",
        "dt/chosen/apple,speaker-thiele-small",
        "config/AID38_spk3.json",
    ] {
        let attrs = fs::symlink_metadata(Path::new(BINDING).join(rel))
            .map_err(|_| "missing private input")?;
        if !attrs.is_file()
            || attrs.uid() != 0
            || attrs.nlink() != 1
            || attrs.mode() & 0o7777 != 0o440
        {
            return Err("untrusted calibration input");
        }
    }
    if fs::read_to_string("/proc/sys/kernel/osrelease")
        .map_err(|_| "unknown kernel")?
        .trim()
        != "7.3.0-14-1-ARCH"
    {
        return Err("unverified kernel");
    }
    let driver = fs::read("/sys/module/snd_soc_macaudio/notes/.note.gnu.build-id")
        .map_err(|_| "unknown machine driver")?;
    if !reviewed_machine_driver(&driver) {
        return Err("J715 sense rate fix not verified");
    }
    session_uid(silent)?;
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn match_one_session_and_uid() {
    let seat = "ACTIVE=4\nACTIVE_UID=1001\n";
    assert_eq!(authorize_token("silent 1001 4\n", seat, true), Ok(1001));
    assert!(authorize_token("silent 1001 4\n", seat, false).is_err());
    assert!(authorize_token("desktop 1001 4\n", seat, true).is_err());
    assert_eq!(authorize_token("desktop 1001 4\n", seat, false), Ok(1001));
    assert_eq!(seat_uid("1001 4\n", seat), Ok(1001));
    for token in ["1001 5", "0 4", "1002 4", "1001 4 extra", "1001 4\n1001 4"] {
        assert!(seat_uid(token, seat).is_err());
    }
    assert!(seat_uid("1001 4", &format!("{seat}{seat}")).is_err());
}

// This build has no program audio entry point. Its systemd worker waits for
// one release byte from the root controller before opening the binding or
// the card. No socket, client data, retries or automatic activation.
#[cfg(all(
    target_os = "linux",
    feature = "silent-only",
    not(feature = "verify-only")
))]
pub fn await_controller() -> Result<(), &'static str> {
    use std::io::{Read, Write};
    use std::os::unix::fs::MetadataExt;
    let uid = unsafe { libc::geteuid() };
    let info =
        fs::symlink_metadata("/run/gravity-silent-state").map_err(|_| "no transient state")?;
    if !(61184..=65519).contains(&uid)
        || unsafe { libc::getegid() } != uid
        || info.uid() != uid
        || info.gid() != uid
        || !info.is_dir()
        || info.mode() & 0o7777 != 0o700
        || Path::new(STATE).exists()
    {
        return Err("untrusted transient worker");
    }
    println!("J715-ZERO-ONLY-READY");
    std::io::stdout().flush().map_err(|_| "no controller")?;
    let mut byte = [0; 1];
    std::io::stdin()
        .read_exact(&mut byte)
        .map_err(|_| "controller departed")?;
    if byte != [b'Z'] {
        return Err("no permission for silent check");
    }
    Ok(())
}

#[cfg(all(
    test,
    target_os = "linux",
    feature = "silent-only",
    not(feature = "verify-only")
))]
#[test]
fn pilot_has_no_program_mode() {
    assert!(crate::dispatch(&["--pilot-version".into()]).is_ok());
    for arg in [
        "--pipewire-sink",
        "--session",
        "--replay",
        "--protection-off",
    ] {
        assert!(
            crate::dispatch(&[arg.into()])
                .unwrap_err()
                .starts_with("expected --verify")
        );
    }
}
