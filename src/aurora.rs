// SPDX-License-Identifier: GPL-2.0-or-later
//! Stock Omarchy aurora14 control interface for the J715.
//!
//! The session manager owns reversible setup (interface, route, sense, PCM
//! access). This owner only writes the native "Speaker Protection" lease.
//! No volume unlock, gain adjustment, crossover declaration or retry. See
//! linux-aurora 508e6329 sound/soc/apple/macaudio.c and tas2764.c.

use crate::config::{ChannelSide, DriverRole};
use crate::lease::{DriverGainTarget, LeaseError, LeaseParams, LeaseStatus, SpeakerLease};
use std::cell::{Cell, RefCell};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, OpenOptionsExt};
use std::path::Path;

type Result<T> = std::result::Result<T, LeaseError>;
const MS: u32 = 30;
const GAIN: u8 = 15;
const DVC: i64 = 201;
const TWEETER_HPF: [&str; 7] = [
    "Disabled", "2 Hz", "50 Hz", "100 Hz", "200 Hz", "400 Hz", "800 Hz",
];
pub const CHANNELS: [&str; 6] = [
    "Left Woofer 1",
    "Right Woofer 1",
    "Left Tweeter",
    "Right Tweeter",
    "Left Woofer 2",
    "Right Woofer 2",
];
const ADDRESSES: [u32; 6] = [0x38, 0x3b, 0x39, 0x3c, 0x3a, 0x3d];

fn require(ok: bool, why: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(LeaseError::HardwareMismatch(why.into()))
    }
}

fn io_error(op: &'static str, source: io::Error) -> LeaseError {
    LeaseError::Ioctl { op, source }
}

fn read(path: impl AsRef<Path>) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| io_error("J715 device tree", e))
}

fn cells<const N: usize>(path: impl AsRef<Path>) -> Result<[u32; N]> {
    let raw = read(path)?;
    require(raw.len() == 4 * N, "unexpected device-tree cell count")?;
    Ok(std::array::from_fn(|i| {
        u32::from_be_bytes(raw[4 * i..4 * i + 4].try_into().unwrap())
    }))
}

fn compatible(path: &Path, name: &[u8]) -> Result<()> {
    let raw = read(path.join("compatible"))?;
    require(
        raw.ends_with(&[0]) && raw.split(|&b| b == 0).next() == Some(name),
        "wrong device-tree compatible",
    )
}

// Follow the codec phandles in playback order. I2C address order differs.
// Bootloader config is read for comparison only, never stored or logged.
fn verify_wiring(root: &Path, index: u32) -> Result<()> {
    compatible(&root.join("proc/device-tree"), b"apple,j715")?;
    let card = root.join(format!("sys/class/sound/card{index}/device/of_node"));
    compatible(&card, b"apple,j715-macaudio")?;
    let link = card.join("dai-link@0");
    require(
        read(link.join("link-name"))? == b"Speakers\0"
            && cells(link.join("reg"))? == [0]
            && read(link.join("dai-tdm-idle-mode-0"))? == b"zero\0"
            && read(link.join("dai-tdm-idle-mode-1"))? == b"zero\0"
            && cells(link.join("dai-tdm-slot-tx-idle-mask-0"))? == [0xf0f0f0]
            && cells(link.join("dai-tdm-slot-tx-idle-mask-1"))? == [0x0f0f0f],
        "wrong speaker link or feedback idle masks",
    )?;
    let [aop, dai] = cells(link.join("cpu/sound-dai"))?;
    let cpu = root.join("proc/device-tree/soc/aop@390600000/audio");
    compatible(&cpu, b"apple,t8132-aop-audio")?;
    require(
        aop != 0
            && dai == 3
            && cells(cpu.join("phandle"))? == [aop]
            && cells(cpu.join("#sound-dai-cells"))? == [1],
        "expected AOP speaker DAI 3",
    )?;
    // t8132-laptop.dtsi: playback and sense share the same AOP serializer
    // and base ADMAC. The microphone and headphone endpoints are separate.
    let dma = root.join("proc/device-tree/soc/dma-controller@393800000");
    compatible(&dma, b"apple,t8132-admac")?;
    let [base] = cells(dma.join("phandle"))?;
    let channels: [u32; 10] = cells(cpu.join("dmas"))?;
    require(
        !matches!(base, 0 | u32::MAX)
            && cells(dma.join("#dma-cells"))? == [1]
            && read(cpu.join("dma-names"))? == b"dma\0spkr\0sense\0cout\0cin\0"
            && channels[0] != base
            && channels[1..] == [1, base, 0, base, 1, base, 4, base, 5],
        "unexpected T8132 speaker or sense DMA routing",
    )?;
    let order: [u32; 6] = cells(link.join("codec/sound-dai"))?;
    let mut seen = [false; 6];
    let mut group = None;
    for entry in fs::read_dir(root.join("sys/bus/i2c/drivers/tas2764"))
        .map_err(|e| io_error("bound codecs", e))?
    {
        let entry = entry.map_err(|e| io_error("bound codec", e))?;
        let id = entry.file_name();
        let Some((bus, addr)) = id.to_str().and_then(|n| n.split_once('-')) else {
            continue;
        };
        let Ok(bus) = bus.parse::<u32>() else {
            continue;
        };
        let node = entry.path().join("of_node");
        let [handle] = cells(node.join("phandle"))?;
        let Some(i) = order.iter().position(|&h| h == handle) else {
            continue;
        };
        compatible(&node, b"ti,sn012776")?;
        require(
            !matches!(handle, 0 | u32::MAX)
                && handle != aop
                && !seen[i]
                && cells(node.join("#sound-dai-cells"))? == [0]
                && u32::from_str_radix(addr, 16).ok() == Some(ADDRESSES[i])
                && cells(node.join("reg"))? == [ADDRESSES[i]]
                && read(node.join("sound-name-prefix"))? == format!("{}\0", CHANNELS[i]).as_bytes(),
            "inconsistent J715 codec binding",
        )?;
        let [sdz] = cells(node.join("SDZ-supply"))?;
        let [gpio, pin, flags] = cells(node.join("interrupts-extended"))?;
        require(
            read(node.join("apple,sdz-group-fail-closed"))?.is_empty()
                && read(node.join("apple,deferred-shutdown"))?.is_empty()
                && sdz != 0
                && gpio != 0
                && pin == 14
                && flags == 8
                && *group.get_or_insert((bus, sdz, gpio)) == (bus, sdz, gpio),
            "inconsistent J715 shutdown group or fault interrupt",
        )?;
        let row = read(node.join("apple,speaker-config"))?;
        require(
            row.len() == 4
                && row[0] as usize == i
                && (row[1] & 31) == GAIN
                && row[2] as usize == i * 4
                && row[3] as usize == i * 4 + 2
                && cells(node.join("ti,imon-slot-no"))? == [u32::from(row[2])]
                && cells(node.join("ti,vmon-slot-no"))? == [u32::from(row[3])],
            "inconsistent J715 boot gain or I/V mapping",
        )?;
        seen[i] = true;
    }
    require(seen == [true; 6], "missing J715 codec")
}

// Native little-endian LP64 layouts from <sound/asound.h>.
// Only PROTECT can be written by this module.
const PROTECT: &str = "Speaker Protection";
const SELECT: &str = "Speaker Protection Interface";
const ROUTE: &str = "Speaker Playback Mux";
const LEGACY: &str = "Speaker Volume Unlock";
const SLEEPS: &str = "Speaker Protection Sleeps";
const CROSSOVER: &str = "Speaker Protection Crossover";
const SPEAKER: &str = "Speaker Switch";
const RATE: &str = "Speaker Sample Rate";
const WRITE: u32 = 1 << 1;
const VOLATILE: u32 = 1 << 2;
const INACTIVE: u32 = 1 << 8;
const OWNED_LOCK: u32 = (1 << 9) | (1 << 10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct Id {
    numid: u32,
    iface: i32,
    device: u32,
    subdevice: u32,
    name: [u8; 44],
    index: u32,
}

impl Id {
    fn mixer(name: &str) -> Self {
        let mut id = Self {
            numid: 0,
            iface: 2,
            device: 0,
            subdevice: 0,
            name: [0; 44],
            index: 0,
        };
        // Control names are exclusively internal constants.
        assert!(name.len() < id.name.len());
        id.name[..name.len()].copy_from_slice(name.as_bytes());
        id
    }
}

#[repr(C)]
struct Value {
    id: Id,
    indirect: u32,
    pad: u32,
    data: [i64; 128],
    reserved: [u8; 128],
}

#[repr(C)]
struct Info {
    id: Id,
    kind: i32,
    access: u32,
    count: u32,
    owner: i32,
    data: [u64; 16],
    reserved: [u8; 64],
}

#[repr(C)]
struct CardInfo {
    card: i32,
    pad: i32,
    id: [u8; 16],
    driver: [u8; 16],
    rest: [u8; 256 + 64 + 16],
}

const _: () = {
    assert!(cfg!(target_endian = "little") && size_of::<usize>() == 8);
    assert!(size_of::<Id>() == 64);
    assert!(size_of::<Value>() == 1224);
    assert!(std::mem::offset_of!(Value, data) == 72);
    assert!(size_of::<Info>() == 272);
    assert!(std::mem::offset_of!(Info, data) == 80);
    assert!(size_of::<CardInfo>() == 376);
};

fn ctl(
    file: &File,
    request: libc::c_ulong,
    arg: *mut libc::c_void,
    op: &'static str,
) -> Result<()> {
    // SAFETY: private callers pair the fixed Linux UAPI request with a live,
    // aligned, initialized buffer sized for the complete request.
    if unsafe { libc::ioctl(file.as_raw_fd(), request, arg) } < 0 {
        Err(io_error(op, io::Error::last_os_error()))
    } else {
        Ok(())
    }
}

trait Controls: Send {
    fn lock(&self, name: &str) -> Result<()>;
    fn read(&self, id: Id) -> Result<[i64; 3]>;
    fn write_lease(&self, ms: u32) -> Result<()>;
}

impl Controls for File {
    fn lock(&self, name: &str) -> Result<()> {
        let mut id = Id::mixer(name);
        ctl(self, 0x40405514, (&raw mut id).cast(), "ELEM_LOCK")?;
        require(
            info(self, name, 0)?.access & OWNED_LOCK == OWNED_LOCK,
            "could not verify ALSA lock ownership",
        )
    }
    fn read(&self, id: Id) -> Result<[i64; 3]> {
        let mut value = Value {
            id,
            indirect: 0,
            pad: 0,
            data: [0; 128],
            reserved: [0; 128],
        };
        ctl(self, 0xc4c85512, (&raw mut value).cast(), "ELEM_READ")?;
        require(
            value.id.numid != 0
                && (Id {
                    numid: 0,
                    ..value.id
                }) == id,
            "unexpected mixer readback identity",
        )?;
        Ok([value.data[0], value.data[1], value.data[2]])
    }
    fn write_lease(&self, ms: u32) -> Result<()> {
        let mut value = Value {
            id: Id::mixer(PROTECT),
            indirect: 0,
            pad: 0,
            data: [0; 128],
            reserved: [0; 128],
        };
        value.data[0] = i64::from(ms);
        ctl(
            self,
            0xc4c85513,
            (&raw mut value).cast(),
            "ELEM_WRITE(protection)",
        )
    }
}

fn info(file: &File, name: &str, item: u32) -> Result<Info> {
    let id = Id::mixer(name);
    let mut info = Info {
        id,
        kind: 0,
        access: 0,
        count: 0,
        owner: 0,
        data: [0; 16],
        reserved: [0; 64],
    };
    info.data[0] = u64::from(item) << 32;
    ctl(file, 0xc1105511, (&raw mut info).cast(), "ELEM_INFO")?;
    require(
        info.id.numid != 0
            && (Id {
                numid: 0,
                ..info.id
            }) == id
            && info.access & 1 != 0
            && info.access & (1 << 29) == 0,
        "unexpected ALSA mixer control",
    )?;
    Ok(info)
}

fn expect_control(file: &File, name: &str, kind: i32, count: u32) -> Result<Info> {
    let control = info(file, name, 0)?;
    require(
        control.kind == kind && control.count == count,
        "incorrect mixer type or count",
    )?;
    Ok(control)
}

fn check_enum(file: &File, name: &str, items: &[&str], writable: bool) -> Result<()> {
    for (i, expected) in items.iter().enumerate() {
        let info = info(file, name, i as u32)?;
        let raw: Vec<_> = info.data[1..9]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        require(
            info.kind == 3
                && info.count == 1
                && info.data[0] == (((i as u64) << 32) | items.len() as u64)
                && (info.access & WRITE != 0) == writable
                && raw.split(|&c| c == 0).next() == Some(expected.as_bytes()),
            "unexpected ALSA enum",
        )?;
    }
    Ok(())
}

fn check_scale(file: &File, name: &str, max: u64, db_min: i32, step: u32) -> Result<()> {
    let inf = expect_control(file, name, 2, 1)?;
    require(
        inf.data[0] == 0 && inf.data[1] == max,
        "unexpected amplifier limit",
    )?;
    // snd_ctl_tlv header followed by the fixed four-word DB_SCALE payload.
    let mut tlv = [inf.id.numid, 16, 0, 0, 0, 0];
    ctl(file, 0xc008551a, tlv.as_mut_ptr().cast(), "TLV_READ")?;
    require(
        tlv[2..] == [1, 8, db_min as u32, step],
        "unexpected amplifier dB scale",
    )
}

/// Cache only the identifiers. Read the actual values on every audit.
struct Amp {
    gain: Id,
    volume: Id,
    fault: Id,
    isense: Id,
    vsense: Id,
    tweeter_hpf: Option<Id>,
}

impl Amp {
    fn new(channel: &str) -> Self {
        let id = |suffix: &str| Id::mixer(&format!("{channel} {suffix}"));
        Self {
            gain: id("Amp Gain Volume"),
            volume: id("Speaker Volume"),
            fault: id("Amp Fault Status"),
            isense: id("ISENSE Switch"),
            vsense: id("VSENSE Switch"),
            tweeter_hpf: channel
                .ends_with("Tweeter")
                .then(|| id("HPF Corner Frequency")),
        }
    }

    fn no_faults(&self, ctl: &dyn Controls) -> Result<()> {
        // Refuse even historic events and soft faults. The driver counts
        // interrupts since probe and latches group shutdown independently.
        require(
            ctl.read(self.fault)? == [0; 3],
            "latched amplifier fault or event",
        )
    }

    fn audit(&self, ctl: &dyn Controls, held: bool) -> Result<()> {
        self.no_faults(ctl)?;
        require(
            ctl.read(self.isense)?[0] == 1 && ctl.read(self.vsense)?[0] == 1,
            "both amplifier sense paths must be enabled",
        )?;
        require(
            ctl.read(self.gain)?[0] == i64::from(GAIN)
                && ctl.read(self.volume)?[0] == if held { DVC } else { 0 },
            "unexpected amplifier gain or speaker volume",
        )?;
        if let Some(hpf) = self.tweeter_hpf {
            require(
                ctl.read(hpf)?[0] == 6,
                "kernel tweeter high-pass is not at 800 Hz",
            )?;
        }
        Ok(())
    }
}

fn check_contract(file: &File) -> Result<()> {
    let lease = expect_control(file, PROTECT, 2, 1)?;
    let owner = WRITE | VOLATILE | INACTIVE;
    require(
        lease.access & owner == owner && lease.data[..2] == [0, 100],
        "unexpected Aurora protection control",
    )?;
    let sleeps = expect_control(file, SLEEPS, 2, 1)?;
    require(
        sleeps.access & (WRITE | VOLATILE) == VOLATILE && sleeps.data[..2] == [0, i32::MAX as u64],
        "invalid sleep counter",
    )?;
    let rate = expect_control(file, RATE, 2, 1)?;
    require(
        rate.access & (WRITE | VOLATILE) == VOLATILE && rate.data[..2] == [0, 192_000],
        "invalid backend sample rate control",
    )?;
    check_enum(file, SELECT, &[LEGACY, PROTECT], true)?;
    check_enum(file, ROUTE, &["Primary", "Secondary"], true)?;
    expect_control(file, SPEAKER, 1, 1)?;
    require(
        expect_control(file, CROSSOVER, 1, 1)?.access & owner == owner,
        "unexpected protection crossover control",
    )?;

    // On a dual-interface J715, switching to the lease restores the 201
    // ceiling even while the actual volume is at the muted floor (0).
    for channel in CHANNELS {
        let fault = expect_control(file, &format!("{channel} Amp Fault Status"), 2, 3)?;
        require(
            fault.access & (WRITE | VOLATILE) == VOLATILE
                && fault.data[..2] == [0, u32::MAX as u64],
            "invalid amp fault control",
        )?;
        for sense in ["ISENSE", "VSENSE"] {
            expect_control(file, &format!("{channel} {sense} Switch"), 1, 1)?;
        }
        check_scale(
            file,
            &format!("{channel} Amp Gain Volume"),
            u64::from(GAIN),
            1100,
            50,
        )?;
        check_scale(
            file,
            &format!("{channel} Speaker Volume"),
            DVC as u64,
            -10050,
            50 | 0x1_0000,
        )?;
        if channel.ends_with("Tweeter") {
            check_enum(
                file,
                &format!("{channel} HPF Corner Frequency"),
                &TWEETER_HPF,
                false,
            )?;
        }
    }
    Ok(())
}

fn card_number(path: &Path) -> Result<u32> {
    let index = path
        .to_str()
        .and_then(|s| s.strip_prefix("/dev/snd/controlC"))
        .and_then(|s| s.parse::<u8>().ok())
        .ok_or_else(|| LeaseError::HardwareMismatch("invalid control path".into()))?;
    require(
        path.as_os_str() == format!("/dev/snd/controlC{index}").as_str(),
        "noncanonical control path",
    )?;
    Ok(u32::from(index))
}

fn validate_targets(targets: &[DriverGainTarget]) -> Result<Vec<f64>> {
    require(
        targets.len() == CHANNELS.len(),
        "wrong amplifier target count",
    )?;
    // SN012776 uses dBV RMS. Step 15 is 18.5 dBV, or 11.899124... Vpk.
    let dbv = 11.0 + 0.5 * f64::from(GAIN);
    let vpk = |db: f64| std::f64::consts::SQRT_2 * 10.0_f64.powf(db / 20.0);
    let range = vpk(dbv)..=vpk(dbv + 0.25);
    targets
        .iter()
        .zip(CHANNELS)
        .map(|(t, name)| {
            require(
                Some(t.role) == DriverRole::from_alsa_label(name)
                    && t.side == ChannelSide::from_alsa_label(name)
                    && range.contains(&t.volts_full_scale),
                "J715 gain target, role or side mismatch",
            )?;
            // Keep the conservative model voltage. Never round it down to the
            // register's nominal Vpk or use another channel as a fallback.
            Ok(t.volts_full_scale)
        })
        .collect()
}

pub struct AuroraLease {
    // A failure in a read-only trait method must also close the owner fd.
    controls: RefCell<Option<Box<dyn Controls>>>,
    amps: [Amp; 6],
    sleeps: i64,
    verified: Cell<bool>,
    active: Cell<bool>,
}

impl AuroraLease {
    pub fn open(path: &Path) -> Result<Self> {
        let index = card_number(path)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)
            .map_err(|source| LeaseError::Open {
                path: path.display().to_string(),
                source,
            })?;
        require(
            file.metadata()
                .map_err(|e| io_error("control metadata", e))?
                .file_type()
                .is_char_device(),
            "expected an ALSA character device",
        )?;
        let mut card = CardInfo {
            card: -1,
            pad: 0,
            id: [0; 16],
            driver: [0; 16],
            rest: [0; 336],
        };
        ctl(&file, 0x81785501, (&raw mut card).cast(), "CARD_INFO")?;
        require(
            card.card == index as i32
                && card.id.starts_with(b"AppleJ715\0")
                && card.driver.starts_with(b"macaudio\0"),
            "wrong J715 control card",
        )?;

        let sleeps = file.read(Id::mixer(SLEEPS))?[0];
        verify_wiring(Path::new("/"), index)?;
        check_contract(&file)?;
        Self::acquire(Box::new(file), sleeps)
    }

    fn acquire(ctl: Box<dyn Controls>, sleeps: i64) -> Result<Self> {
        require(
            (0..=i64::from(i32::MAX)).contains(&sleeps),
            "invalid sleep count",
        )?;
        // Hold every lock until fd close, including across clean idle. An
        // external selector write could otherwise leave the lease interface.
        // macaudio itself protects sense switches after the owner takes over.
        for name in [SELECT, ROUTE, SPEAKER] {
            ctl.lock(name)?;
            require(
                ctl.read(Id::mixer(name))?[0] == 1,
                "incorrect session routing",
            )?;
        }
        ctl.lock(PROTECT)?;
        let this = Self {
            controls: RefCell::new(Some(ctl)),
            amps: CHANNELS.map(Amp::new),
            sleeps,
            verified: Cell::new(false),
            active: Cell::new(false),
        };
        this.status()?;
        Ok(this)
    }

    fn require_backend_rate(ctl: &dyn Controls) -> Result<()> {
        require(
            ctl.read(Id::mixer(RATE))?[0] == 48_000,
            "expected the speaker backend at 48 kHz",
        )
    }

    /// Bracket capture setup with the independent playback backend rate.
    /// The sense front-end does not own a clock on this card.
    pub fn check_backend_rate(&self) -> Result<()> {
        self.checked(|ctl| {
            Self::require_backend_rate(ctl)?;
            self.check_gate(ctl)
        })
    }

    fn check_gate(&self, ctl: &dyn Controls) -> Result<()> {
        if self.active.get() {
            Self::require_backend_rate(ctl)?;
        }
        require(
            ctl.read(Id::mixer(SLEEPS))?[0] == self.sleeps,
            "system sleep invalidated this session",
        )?;
        require(
            ctl.read(Id::mixer(PROTECT))?[0] == i64::from(self.active.get()),
            "protection grant lost or unexpected",
        )?;
        Ok(())
    }

    fn audit(&self, ctl: &dyn Controls) -> Result<()> {
        for name in [SELECT, ROUTE, SPEAKER] {
            require(
                ctl.read(Id::mixer(name))?[0] == 1,
                "speaker interface or route changed",
            )?;
        }
        require(
            ctl.read(Id::mixer(CROSSOVER))?[0] == 0,
            "unexpected crossover declaration",
        )?;
        for amp in &self.amps {
            amp.audit(ctl, self.active.get())?;
        }
        self.check_gate(ctl)
    }

    fn withdraw(&self, ctl: &dyn Controls) -> Result<()> {
        self.verified.set(false);
        self.active.set(false);
        ctl.write_lease(0)?;
        require(
            ctl.read(Id::mixer(PROTECT))?[0] == 0,
            "speaker protection still granted",
        )?;
        for amp in &self.amps {
            require(
                ctl.read(amp.volume)?[0] == 0,
                "amplifier did not return to mute",
            )?;
        }
        Ok(())
    }

    // No error is retryable, including a refused first grant (EBUSY after
    // any external mux write), an interrupted ioctl, and a failed readback.
    // Take and drop the descriptor even if withdrawal itself fails. ALSA
    // file release calls macaudio_spk_unlock and drops all companion locks.
    fn checked<T>(&self, f: impl FnOnce(&dyn Controls) -> Result<T>) -> Result<T> {
        let result = {
            let owner = self.controls.borrow();
            let ctl = owner
                .as_deref()
                .ok_or_else(|| LeaseError::HardwareMismatch("speaker session is closed".into()))?;
            f(ctl)
        };
        if result.is_err()
            && let Some(ctl) = self.controls.take()
            && self.active.get()
        {
            self.withdraw(ctl.as_ref())?;
        }
        result
    }
}

impl SpeakerLease for AuroraLease {
    fn unmute(&mut self, params: LeaseParams) -> Result<()> {
        self.checked(|ctl| {
            require(
                params.timeout_ms == MS && params.max_ring_ms == 16,
                "expected a 30 ms protection lease and a 16 ms PCM ring",
            )?;
            require(
                self.verified.get() && !self.active.get(),
                "invalid first grant state",
            )?;
            // Set by macaudio_dpcm_hw_params for the playback backend.
            // A status check during initial discovery precedes PCM setup.
            Self::require_backend_rate(ctl)?;
            self.audit(ctl)?;
            // An ioctl can fail after the effect (copy_to_user). Treat even
            // an ambiguous grant as live until withdrawn and the fd closed.
            self.active.set(true);
            ctl.write_lease(MS)?;
            self.audit(ctl)
        })
    }

    fn renew(&mut self) -> Result<()> {
        self.checked(|ctl| {
            require(self.active.get(), "cannot renew a withdrawn lease")?;
            self.audit(ctl)?;
            ctl.write_lease(MS)?;
            // Kernel ownership fixes route, gain and sense switches across a
            // renewal. The fault latches and sleep counter can still change.
            for amp in &self.amps {
                amp.no_faults(ctl)?;
            }
            self.check_gate(ctl)
        })
    }

    fn mute(&mut self) -> Result<()> {
        self.checked(|ctl| {
            if self.active.get() {
                // A zero write clears the kernel lapse flag. Observe the gate
                // first so an unexpected loss cannot become a clean idle.
                self.check_gate(ctl)?;
                self.withdraw(ctl)?;
            }
            self.audit(ctl)
        })
    }

    fn status(&self) -> Result<LeaseStatus> {
        self.checked(|ctl| {
            self.audit(ctl)?;
            Ok(LeaseStatus {
                armed: u32::from(self.active.get()),
                muted: u32::from(!self.active.get()),
                timeout_ms: MS,
                fault_flags: 0, // Any nonzero fault report already failed the audit.
            })
        })
    }

    fn speaker_channel_map(&self) -> Result<Option<Vec<String>>> {
        self.status()?;
        Ok(Some(CHANNELS.map(str::to_owned).into()))
    }

    fn verify_amp_gain(&self, targets: &[DriverGainTarget]) -> Result<Option<Vec<f64>>> {
        self.checked(|ctl| {
            let levels = validate_targets(targets)?;
            self.audit(ctl)?;
            self.verified.set(true);
            Ok(Some(levels))
        })
    }
}

impl Drop for AuroraLease {
    fn drop(&mut self) {
        if self.active.get()
            && let Some(ctl) = self.controls.get_mut().as_deref()
        {
            let _ = ctl.write_lease(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const PARAMS: LeaseParams = LeaseParams {
        timeout_ms: 30,
        max_ring_ms: 16,
    };

    fn targets() -> [DriverGainTarget; 6] {
        CHANNELS.map(|name| DriverGainTarget {
            name: name.into(),
            role: DriverRole::from_alsa_label(name).unwrap(),
            side: ChannelSide::from_alsa_label(name),
            volts_full_scale: 11.9,
        })
    }

    #[derive(Default)]
    struct State {
        locks: Vec<String>,
        writes: Vec<u32>,
        closed: bool,
        granted: bool,
        busy: Option<&'static str>,
        read_error: Option<Id>,
        write_error: Option<i32>,
        bad_read: Option<(Id, [i64; 3])>,
        after_write: Option<(Id, [i64; 3])>,
    }

    type Log = Arc<Mutex<State>>;
    struct Fake(Log);

    impl Controls for Fake {
        fn lock(&self, name: &str) -> Result<()> {
            let mut s = self.0.lock().unwrap();
            s.locks.push(name.into());
            require(s.busy != Some(name), "already locked")
        }
        fn read(&self, id: Id) -> Result<[i64; 3]> {
            let s = self.0.lock().unwrap();
            if s.read_error == Some(id) {
                return Err(io_error(
                    "injected read",
                    io::Error::from_raw_os_error(libc::EIO),
                ));
            }
            if let Some((bad, value)) = s.bad_read
                && id == bad
            {
                return Ok(value);
            }
            let end = id.name.iter().position(|&b| b == 0).unwrap();
            let name = std::str::from_utf8(&id.name[..end]).unwrap();
            let n = match name {
                SELECT | ROUTE | SPEAKER => {
                    assert!(s.locks.iter().any(|n| n == name));
                    1
                }
                SLEEPS => 3,
                RATE => 48_000,
                PROTECT => i64::from(s.granted),
                CROSSOVER => 0,
                _ if name.ends_with(" Amp Gain Volume") => 15,
                _ if name.ends_with(" Speaker Volume") => {
                    if s.granted {
                        201
                    } else {
                        0
                    }
                }
                _ if name.ends_with(" Amp Fault Status") => 0,
                _ if name.ends_with(" Tweeter HPF Corner Frequency") => 6,
                _ if name.ends_with("SENSE Switch") => 1,
                _ => panic!("unrecognized control {name}"),
            };
            Ok([n, 0, 0])
        }
        fn write_lease(&self, ms: u32) -> Result<()> {
            let mut s = self.0.lock().unwrap();
            assert_eq!(s.locks, [SELECT, ROUTE, SPEAKER, PROTECT]);
            assert!(matches!(ms, 0 | 30));
            s.writes.push(ms);
            if let Some(errno) = s.write_error.take() {
                return Err(io_error("injected", io::Error::from_raw_os_error(errno)));
            }
            s.granted = ms != 0;
            if let Some(read) = s.after_write.take() {
                s.bad_read = Some(read);
            }
            Ok(())
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            let mut s = self.0.lock().unwrap();
            s.granted = false;
            s.closed = true;
        }
    }

    fn acquire(log: &Log) -> Result<AuroraLease> {
        AuroraLease::acquire(Box::new(Fake(log.clone())), 3)
    }

    fn ready() -> (AuroraLease, Log) {
        let log = Log::default();
        let lease = acquire(&log).unwrap();
        assert_eq!(
            lease.verify_amp_gain(&targets()).unwrap().unwrap(),
            [11.9; 6]
        );
        (lease, log)
    }

    fn terminal(lease: &mut AuroraLease, log: &Log, writes: &[u32]) {
        assert!(log.lock().unwrap().closed);
        assert!(lease.status().is_err());
        assert!(lease.renew().is_err());
        assert!(lease.unmute(PARAMS).is_err());
        assert_eq!(log.lock().unwrap().writes, writes);
    }

    #[test]
    fn locked_route_grant_idle_and_drop() {
        let (mut lease, log) = ready();
        assert_eq!(lease.speaker_channel_map().unwrap().unwrap(), CHANNELS);
        lease.mute().unwrap();
        assert!(log.lock().unwrap().writes.is_empty());
        lease.unmute(PARAMS).unwrap();
        let st = lease.status().unwrap();
        assert_eq!(
            (st.armed, st.muted, st.timeout_ms, st.fault_flags),
            (1, 0, 30, 0)
        );
        lease.renew().unwrap();
        lease.mute().unwrap();
        assert_eq!(lease.status().unwrap().muted, 1);
        assert!(!log.lock().unwrap().closed);
        lease.verify_amp_gain(&targets()).unwrap();
        lease.unmute(PARAMS).unwrap();
        drop(lease);
        let state = log.lock().unwrap();
        assert!(state.closed);
        assert_eq!(state.writes, [30, 30, 0, 30, 0]);
    }

    #[test]
    fn clean_idle_requires_verification_before_another_grant() {
        let (mut lease, log) = ready();
        lease.unmute(PARAMS).unwrap();
        lease.mute().unwrap();
        assert!(lease.unmute(PARAMS).is_err());
        terminal(&mut lease, &log, &[30, 0]);
    }

    #[test]
    fn fault_during_renewal_or_unreadable_control_ends_the_session() {
        for name in CHANNELS {
            let amp = Amp::new(name);
            let (mut lease, log) = ready();
            lease.unmute(PARAMS).unwrap();
            log.lock().unwrap().after_write = Some((amp.fault, [0, 1, 0]));
            assert!(lease.renew().is_err());
            terminal(&mut lease, &log, &[30, 30, 0]);

            let (mut lease, log) = ready();
            lease.unmute(PARAMS).unwrap();
            log.lock().unwrap().read_error = Some(amp.gain);
            assert!(lease.verify_amp_gain(&targets()).is_err());
            terminal(&mut lease, &log, &[30, 0]);
        }
    }

    #[test]
    fn every_lock_and_precondition_required() {
        for name in [PROTECT, SELECT, ROUTE, SPEAKER] {
            let log = Log::default();
            log.lock().unwrap().busy = Some(name);
            assert!(acquire(&log).is_err());
            let s = log.lock().unwrap();
            assert!(s.closed && s.writes.is_empty());
        }
        for (name, n) in [
            (PROTECT, 1),
            (SELECT, 0),
            (ROUTE, 0),
            (SPEAKER, 0),
            (CROSSOVER, 1),
            (SLEEPS, 4),
        ] {
            let log = Log::default();
            log.lock().unwrap().bad_read = Some((Id::mixer(name), [n, 0, 0]));
            assert!(acquire(&log).is_err());
            assert!(log.lock().unwrap().writes.is_empty());
        }
        let log = Log::default();
        let mut unverified = acquire(&log).unwrap();
        assert!(unverified.unmute(PARAMS).is_err());
        terminal(&mut unverified, &log, &[]);
        for params in [
            LeaseParams {
                timeout_ms: 50,
                ..PARAMS
            },
            LeaseParams {
                max_ring_ms: 20,
                ..PARAMS
            },
        ] {
            let (mut lease, log) = ready();
            assert!(lease.unmute(params).is_err());
            terminal(&mut lease, &log, &[]);
        }
    }

    #[test]
    fn backend_rate_is_required_for_capture_setup_and_grant() {
        for rate in [0, 44_100, 96_000] {
            let (mut lease, log) = ready();
            lease.check_backend_rate().unwrap();
            log.lock().unwrap().bad_read = Some((Id::mixer(RATE), [rate, 0, 0]));
            assert!(lease.check_backend_rate().is_err());
            terminal(&mut lease, &log, &[]);
            let (mut lease, log) = ready();
            log.lock().unwrap().bad_read = Some((Id::mixer(RATE), [rate, 0, 0]));
            assert!(lease.unmute(PARAMS).is_err());
            terminal(&mut lease, &log, &[]);
        }
    }

    #[test]
    fn never_grant_again_after_write_error_or_lost_gate() {
        for errno in [
            libc::EBUSY,
            libc::ETIMEDOUT,
            libc::EIO,
            libc::EPERM,
            libc::EINTR,
        ] {
            let (mut lease, log) = ready();
            log.lock().unwrap().write_error = Some(errno);
            assert!(lease.unmute(PARAMS).is_err());
            terminal(&mut lease, &log, &[30, 0]);
            let (mut lease, log) = ready();
            lease.unmute(PARAMS).unwrap();
            log.lock().unwrap().write_error = Some(errno);
            assert!(lease.renew().is_err());
            terminal(&mut lease, &log, &[30, 30, 0]);
        }
        for (name, n) in [
            (SLEEPS, 4),
            (RATE, 44_100),
            (PROTECT, 0),
            (ROUTE, 0),
            (SELECT, 0),
            (SPEAKER, 0),
            (CROSSOVER, 1),
        ] {
            let (mut lease, log) = ready();
            log.lock().unwrap().after_write = Some((Id::mixer(name), [n, 0, 0]));
            assert!(lease.unmute(PARAMS).is_err());
            terminal(&mut lease, &log, &[30, 0]);
            let (mut lease, log) = ready();
            lease.unmute(PARAMS).unwrap();
            log.lock().unwrap().bad_read = Some((Id::mixer(name), [n, 0, 0]));
            assert!(lease.renew().is_err());
            terminal(&mut lease, &log, &[30, 0]);
        }
    }

    #[test]
    fn every_amp_independently_blocks_or_revokes_a_grant() {
        for name in CHANNELS {
            let amp = Amp::new(name);
            let mut failures = vec![
                (amp.fault, [1, 0, 0]),
                (amp.fault, [128, 0, 0]),
                (amp.fault, [0, 1, 0]),
                (amp.fault, [0, 0, 1]),
                (amp.gain, [14, 0, 0]),
                (amp.gain, [16, 0, 0]),
                (amp.volume, [1, 0, 0]),
                (amp.isense, [0; 3]),
                (amp.vsense, [0; 3]),
            ];
            if let Some(id) = amp.tweeter_hpf {
                failures.push((id, [5, 0, 0]));
            }
            for bad in failures {
                let (mut lease, log) = ready();
                log.lock().unwrap().bad_read = Some(bad);
                assert!(lease.unmute(PARAMS).is_err());
                terminal(&mut lease, &log, &[]);
                let (mut lease, log) = ready();
                lease.unmute(PARAMS).unwrap();
                log.lock().unwrap().bad_read = Some(bad);
                assert!(lease.status().is_err());
                terminal(&mut lease, &log, &[30, 0]);
            }
        }
    }

    #[test]
    fn failed_or_ineffective_release_always_closes_the_owner() {
        let (mut lease, log) = ready();
        lease.unmute(PARAMS).unwrap();
        log.lock().unwrap().write_error = Some(libc::EIO);
        assert!(lease.mute().is_err());
        terminal(&mut lease, &log, &[30, 0]);
        for name in CHANNELS {
            let (mut lease, log) = ready();
            lease.unmute(PARAMS).unwrap();
            log.lock().unwrap().after_write = Some((Amp::new(name).volume, [201, 0, 0]));
            assert!(lease.mute().is_err());
            terminal(&mut lease, &log, &[30, 0]);
        }
    }

    #[test]
    fn strict_targets_and_control_path() {
        assert_eq!(card_number(Path::new("/dev/snd/controlC2")).unwrap(), 2);
        for path in [
            "/dev/snd/controlC02",
            "/tmp/controlC2",
            "/dev/snd/controlC1/../controlC2",
        ] {
            assert!(card_number(Path::new(path)).is_err());
        }
        assert!(validate_targets(&targets()[..5]).is_err());
        for i in 0..6 {
            for v in [f64::NAN, f64::INFINITY, 11.89, 11.899, 12.3] {
                let mut t = targets();
                t[i].volts_full_scale = v;
                assert!(validate_targets(&t).is_err());
            }
            let mut t = targets();
            t[i].side = ChannelSide::Unassigned;
            assert!(validate_targets(&t).is_err());
            let mut t = targets();
            t[i].role = if i == 2 || i == 3 {
                DriverRole::Woofer
            } else {
                DriverRole::Tweeter
            };
            assert!(validate_targets(&t).is_err());
        }
    }

    #[test]
    fn binds_six_distinct_codecs_to_the_aop_and_rejects_reversed_feedback() {
        // Only synthetic nodes in a new private directory. No live tree,
        // codec, file descriptor or service is needed to exercise the parser.
        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        fn put(path: &Path, value: impl AsRef<[u8]>) {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, value).unwrap();
        }
        let root = std::env::temp_dir().join(format!("beatdropd-wiring-{}", std::process::id()));
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
        let _fixture = Fixture(root.clone());
        let board = root.join("proc/device-tree");
        put(&board.join("compatible"), b"apple,j715\0apple,t8132\0");
        let cpu = board.join("soc/aop@390600000/audio");
        put(&cpu.join("compatible"), b"apple,t8132-aop-audio\0");
        put(&cpu.join("phandle"), 7u32.to_be_bytes());
        put(&cpu.join("#sound-dai-cells"), 1u32.to_be_bytes());
        let dma = board.join("soc/dma-controller@393800000");
        put(&dma.join("compatible"), b"apple,t8132-admac\0");
        put(&dma.join("phandle"), 22u32.to_be_bytes());
        put(&dma.join("#dma-cells"), 1u32.to_be_bytes());
        put(&cpu.join("dma-names"), b"dma\0spkr\0sense\0cout\0cin\0");
        let dma_routes = [21u32, 1, 22, 0, 22, 1, 22, 4, 22, 5];
        put(&cpu.join("dmas"), dma_routes.map(u32::to_be_bytes).concat());
        let card = root.join("sys/class/sound/card2/device/of_node");
        put(&card.join("compatible"), b"apple,j715-macaudio\0");
        let link = card.join("dai-link@0");
        put(&link.join("link-name"), b"Speakers\0");
        put(&link.join("reg"), 0u32.to_be_bytes());
        put(&link.join("dai-tdm-idle-mode-0"), b"zero\0");
        put(&link.join("dai-tdm-idle-mode-1"), b"zero\0");
        put(
            &link.join("dai-tdm-slot-tx-idle-mask-0"),
            0xf0f0f0u32.to_be_bytes(),
        );
        put(
            &link.join("dai-tdm-slot-tx-idle-mask-1"),
            0x0f0f0fu32.to_be_bytes(),
        );
        put(&link.join("cpu/sound-dai"), [0, 0, 0, 7, 0, 0, 0, 3]);
        let order = [33u32, 36, 34, 37, 35, 38];
        put(
            &link.join("codec/sound-dai"),
            order.map(u32::to_be_bytes).concat(),
        );
        let node = |i: usize| {
            root.join(format!(
                "sys/bus/i2c/drivers/tas2764/5-{:04x}/of_node",
                ADDRESSES[i]
            ))
        };
        for (i, handle) in order.iter().enumerate() {
            let n = node(i);
            put(&n.join("phandle"), handle.to_be_bytes());
            put(&n.join("compatible"), b"ti,sn012776\0ti,tas2764\0");
            put(&n.join("#sound-dai-cells"), 0u32.to_be_bytes());
            put(&n.join("reg"), ADDRESSES[i].to_be_bytes());
            put(&n.join("sound-name-prefix"), format!("{}\0", CHANNELS[i]));
            put(&n.join("SDZ-supply"), 9u32.to_be_bytes());
            put(
                &n.join("interrupts-extended"),
                [0, 0, 0, 10, 0, 0, 0, 14, 0, 0, 0, 8],
            );
            put(&n.join("apple,sdz-group-fail-closed"), []);
            put(&n.join("apple,deferred-shutdown"), []);
            let i = i as u8;
            put(&n.join("apple,speaker-config"), [i, 0x8f, 4 * i, 4 * i + 2]);
            put(&n.join("ti,imon-slot-no"), [0, 0, 0, 4 * i]);
            put(&n.join("ti,vmon-slot-no"), [0, 0, 0, 4 * i + 2]);
        }
        verify_wiring(&root, 2).unwrap();
        let reject = |path: &Path, value: &[u8]| {
            let initial = fs::read(path).unwrap();
            put(path, value);
            assert!(verify_wiring(&root, 2).is_err());
            put(path, initial);
        };
        reject(&cpu.join("phandle"), &8u32.to_be_bytes());
        reject(&cpu.join("dma-names"), b"dma\0sense\0spkr\0cout\0cin\0");
        let mut reversed = dma_routes;
        reversed.swap(3, 5);
        reject(&cpu.join("dmas"), &reversed.map(u32::to_be_bytes).concat());
        reject(&link.join("cpu/sound-dai"), &[0, 0, 0, 7, 0, 0, 0, 1]);
        reject(&link.join("dai-tdm-slot-tx-idle-mask-1"), &[0; 4]);
        for i in 0..6u8 {
            let n = node(i as usize);
            reject(
                &n.join("phandle"),
                &order[(i as usize + 1) % 6].to_be_bytes(),
            );
            reject(&n.join("reg"), &[0; 4]);
            reject(&n.join("SDZ-supply"), &10u32.to_be_bytes());
            reject(&n.join("sound-name-prefix"), b"unknown\0");
            reject(&n.join("apple,speaker-config"), &[i, 14, 4 * i, 4 * i + 2]);
            reject(&n.join("apple,speaker-config"), &[i, 15, 4 * i + 2, 4 * i]);
            reject(&n.join("ti,imon-slot-no"), &[0, 0, 0, 4 * i + 2]);
            reject(&n.join("ti,vmon-slot-no"), &[0, 0, 0, 4 * i]);
        }
        verify_wiring(&root, 2).unwrap();
    }
}
