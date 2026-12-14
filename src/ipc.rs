// SPDX-License-Identifier: GPL-2.0-or-later
//! Privilege-split Unix-socket audio IPC between the user-session PipeWire sink
//! (`beatdropd --pipewire-sink`) and the privileged hardware-safety daemon (`beatdropd`).
//!
//! IPC v2 carries one 256-frame period and its CLOCK_BOOTTIME timestamp.
//! The server sanitizes samples and enforces all physical protection locally.
//! Audio on this connection is disposable. Never continue a partial record,
//! block on an acknowledgment, or deliver a period superseded by mute.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use tracing::info;

use crate::runtime::{AudioInputSource, RuntimeError};

pub const HELLO_MAGIC: [u8; 4] = *b"BDRH";
pub const FRAME_MAGIC: [u8; 4] = *b"BDRF";
pub const PACE_MAGIC: [u8; 4] = *b"BDRP";
pub const PROTOCOL_VERSION: u32 = 2;

pub const FLAG_ACTIVE: u32 = 1 << 0;
pub const FLAG_MUTED: u32 = 1 << 1;

pub const HELLO_BYTES: usize = 16;
pub const FRAME_HEADER_BYTES: usize = 32;
pub const PACE_BYTES: usize = 16;
const PERIOD: usize = 256;
const PACKET_BYTES: usize = FRAME_HEADER_BYTES + PERIOD * 8;
// Bound each drain and each sender even during rapid control bursts.
// A burst can include controls and silence, but audio expires in 3 periods.
const MAX_PENDING: usize = 8;
const MAX_AGE_NS: u64 = 16_000_000;

pub fn boottime_ns() -> io::Result<u64> {
    #[cfg(target_os = "linux")]
    let clock = libc::CLOCK_BOOTTIME;
    #[cfg(not(target_os = "linux"))]
    let clock = libc::CLOCK_MONOTONIC;
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    if unsafe { libc::clock_gettime(clock, &mut ts) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioHello {
    pub version: u32,
    pub sample_rate_hz: u32,
    pub period_frames: u32,
}

impl AudioHello {
    pub fn to_bytes(self) -> [u8; HELLO_BYTES] {
        let mut buf = [0u8; HELLO_BYTES];
        buf[0..4].copy_from_slice(&HELLO_MAGIC);
        buf[4..8].copy_from_slice(&self.version.to_le_bytes());
        buf[8..12].copy_from_slice(&self.sample_rate_hz.to_le_bytes());
        buf[12..16].copy_from_slice(&self.period_frames.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; HELLO_BYTES]) -> io::Result<Self> {
        if buf[0..4] != HELLO_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad hello magic",
            ));
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != PROTOCOL_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported IPC version {version}"),
            ));
        }
        let sample_rate_hz = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let period_frames = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if sample_rate_hz != 48_000 || period_frames != 256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid hello stream parameters",
            ));
        }
        Ok(Self {
            version,
            sample_rate_hz,
            period_frames,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPacketHeader {
    pub flags: u32,
    pub mvsc: f32,
    pub frames: u32,
    pub seq: u64,
    pub captured_ns: u64,
}

impl AudioPacketHeader {
    pub fn to_bytes(self) -> [u8; FRAME_HEADER_BYTES] {
        let mut buf = [0u8; FRAME_HEADER_BYTES];
        buf[0..4].copy_from_slice(&FRAME_MAGIC);
        buf[4..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&self.mvsc.to_le_bytes());
        buf[12..16].copy_from_slice(&self.frames.to_le_bytes());
        buf[16..24].copy_from_slice(&self.seq.to_le_bytes());
        buf[24..32].copy_from_slice(&self.captured_ns.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; FRAME_HEADER_BYTES]) -> io::Result<Self> {
        if buf[0..4] != FRAME_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad frame magic",
            ));
        }
        let flags = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let mvsc = f32::from_le_bytes(buf[8..12].try_into().unwrap());
        let frames = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        if flags & !(FLAG_ACTIVE | FLAG_MUTED) != 0
            || frames as usize != PERIOD
            || !(0.0..=1.0).contains(&mvsc)
        {
            return Err(invalid("invalid period controls"));
        }
        let seq = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        Ok(Self {
            flags,
            mvsc,
            frames,
            seq,
            captured_ns: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioPace {
    pub flags: u32,
    pub seq: u64,
}

impl AudioPace {
    pub fn to_bytes(self) -> [u8; PACE_BYTES] {
        let mut buf = [0u8; PACE_BYTES];
        buf[0..4].copy_from_slice(&PACE_MAGIC);
        buf[4..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.seq.to_le_bytes());
        buf
    }
}

fn poll_readable(fd: i32, timeout_ms: i32) -> io::Result<bool> {
    let mut pfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    let ret = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if ret < 0 {
        let err = io::Error::last_os_error();
        return Err(err);
    }
    if pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
        return Err(invalid("audio peer hung up"));
    }
    Ok(ret > 0 && pfd.revents & libc::POLLIN != 0)
}

struct Packet {
    hdr: AudioPacketHeader,
    data: [u8; PACKET_BYTES],
}

/// System-daemon side of the audio IPC socket, implementing `AudioInputSource`.
pub struct UnixAudioServer {
    path: PathBuf,
    listener: UnixListener,
    client: Option<UnixStream>,
    hello: AudioHello,
    mvsc_bits: Arc<AtomicU64>,
    client_muted: Arc<AtomicBool>,
    poll_timeout_ms: i32,
    idle_poll_timeout_ms: i32,
    consecutive_timeouts: u32,
    armed: bool,
    stream_paused: bool,
    pending: VecDeque<Packet>,
    last: Option<AudioPacketHeader>,
    current_ns: Option<u64>,
    invalidated: bool,
    must_mute: bool,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl UnixAudioServer {
    pub fn bind(
        path: &Path,
        sample_rate_hz: u32,
        period_frames: usize,
        mvsc_bits: Arc<AtomicU64>,
        client_muted: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        if sample_rate_hz != 48_000 || period_frames != PERIOD {
            return Err(invalid("wrong IPC sample rate or period"));
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)?;
        // Only an authorized active-seat peer can complete the handshake.
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666))?;
        listener.set_nonblocking(true)?;
        info!(path = %path.display(), "listening for PipeWire sink audio IPC");
        Ok(Self {
            path: path.to_path_buf(),
            listener,
            client: None,
            hello: AudioHello {
                version: PROTOCOL_VERSION,
                sample_rate_hz,
                period_frames: period_frames as u32,
            },
            mvsc_bits,
            client_muted,
            poll_timeout_ms: 12,
            idle_poll_timeout_ms: 500,
            consecutive_timeouts: 0,
            armed: false,
            stream_paused: false,
            pending: VecDeque::with_capacity(MAX_PENDING),
            last: None,
            current_ns: None,
            invalidated: false,
            must_mute: false,
        })
    }

    fn try_accept(&mut self) {
        // Authorization touches logind metadata. It is never performed armed.
        if self.armed || self.client.is_some() {
            return;
        }
        if let Ok((mut stream, _)) = self.listener.accept()
            && peer_is_authorized(&stream)
            && stream.set_nonblocking(true).is_ok()
            && stream.write(&self.hello.to_bytes()).ok() == Some(HELLO_BYTES)
        {
            info!("accepted PipeWire audio sink client");
            self.client = Some(stream);
        }
    }

    fn mute(&self) {
        self.mvsc_bits.store(0, Ordering::Release);
        self.client_muted.store(true, Ordering::Release);
    }

    fn receive(&mut self, wait_ms: i32) -> io::Result<()> {
        let stream = self.client.as_mut().ok_or_else(|| invalid("no IPC peer"))?;
        for i in 0..=MAX_PENDING {
            let wait = if i == 0 && self.pending.is_empty() && !self.must_mute {
                wait_ms
            } else {
                0
            };
            if !poll_readable(stream.as_raw_fd(), wait)? {
                return Ok(());
            }
            if i == MAX_PENDING {
                return Err(invalid("audio IPC burst exceeded bound"));
            }
            // Each local peer writes a whole fixed-size record in one call.
            // A short read is a fault. Never wait on a partial frame.
            let mut data = [0; PACKET_BYTES];
            if stream.read(&mut data)? != PACKET_BYTES {
                return Err(invalid("partial audio IPC packet"));
            }
            let h = AudioPacketHeader::from_bytes(data[..FRAME_HEADER_BYTES].try_into().unwrap())?;
            let prev = self.last;
            if h.seq != prev.map_or(1, |p| p.seq.wrapping_add(1))
                || h.captured_ns > boottime_ns()?
                || prev.is_some_and(|p| h.captured_ns < p.captured_ns)
            {
                return Err(invalid("invalid IPC sequence or timestamp"));
            }
            self.last = Some(h);
            let muted = h.flags & FLAG_MUTED != 0 || h.mvsc == 0.;
            if muted
                || prev.is_some_and(|p| {
                    p.mvsc != h.mvsc || (p.flags & FLAG_ACTIVE != 0 && h.flags & FLAG_ACTIVE == 0)
                })
            {
                self.pending.clear();
                self.invalidated = true;
            }
            if muted {
                self.must_mute = true;
                self.mvsc_bits.store(0, Ordering::Release);
                self.client_muted.store(true, Ordering::Release);
            } else {
                if self.pending.len() == MAX_PENDING {
                    return Err(invalid("audio IPC queue exceeded bound"));
                }
                self.pending.push_back(Packet { hdr: h, data });
            }
            let pace = AudioPace {
                flags: 0,
                seq: h.seq,
            };
            if stream.write(&pace.to_bytes())? != PACE_BYTES {
                return Err(invalid("incomplete audio IPC acknowledgment"));
            }
        }
        Ok(())
    }

    fn drain(&mut self, wait_ms: i32) -> bool {
        if self.receive(wait_ms).is_err() {
            self.client = None;
            self.last = None;
            self.pending.clear();
            self.must_mute = false;
            self.stream_paused = false;
            self.mute();
            return false;
        }
        true
    }
}

impl Drop for UnixAudioServer {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl AudioInputSource for UnixAudioServer {
    fn set_armed(&mut self, armed: bool) {
        self.armed = armed;
    }

    fn period_current(&mut self) -> bool {
        // Called after the dirty-state commit and immediately before playback.
        // Discard a wake period if a control superseded it during either wait.
        self.drain(0)
            && !self.invalidated
            && self.current_ns.is_none_or(|captured| {
                boottime_ns().is_ok_and(|now| now.saturating_sub(captured) <= MAX_AGE_NS)
            })
    }

    fn read_stereo(&mut self, left: &mut [f32], right: &mut [f32]) -> Result<bool, RuntimeError> {
        left.fill(0.);
        right.fill(0.);
        self.current_ns = None;
        if left.len() != PERIOD || right.len() != PERIOD {
            return Err(RuntimeError::Safety("unexpected IPC read size"));
        }
        self.try_accept();
        if self.client.is_none() {
            self.mute();
            if !self.armed {
                let _ = poll_readable(self.listener.as_raw_fd(), self.idle_poll_timeout_ms);
            }
            return Ok(true);
        }
        let wait = if self.armed {
            if self.stream_paused { 0 } else { 4 }
        } else if self.consecutive_timeouts >= 40 {
            250
        } else {
            self.poll_timeout_ms
        };
        if !self.drain(wait) {
            return Ok(true);
        }
        self.invalidated = false;
        if std::mem::take(&mut self.must_mute) {
            self.mute();
            return Ok(true);
        }

        let now = boottime_ns().map_err(|_| RuntimeError::Safety("IPC clock failure"))?;
        // Discard expired periods even when the socket was idle for a long time.
        while self
            .pending
            .front()
            .is_some_and(|p| now.saturating_sub(p.hdr.captured_ns) > MAX_AGE_NS)
        {
            self.pending.pop_front();
        }
        let Some(packet) = self.pending.pop_front() else {
            self.consecutive_timeouts = self.consecutive_timeouts.saturating_add(1);
            return Ok(true);
        };
        self.consecutive_timeouts = 0;
        let h = packet.hdr;
        self.current_ns = Some(h.captured_ns);
        self.mvsc_bits
            .store(f64::from(h.mvsc).to_bits(), Ordering::Release);
        self.client_muted.store(false, Ordering::Release);
        self.stream_paused = h.flags & FLAG_ACTIVE == 0;
        if !self.stream_paused {
            let sample = |bytes: &[u8]| {
                let v = f32::from_le_bytes(bytes.try_into().unwrap());
                if v.is_finite() {
                    v.clamp(-16., 16.)
                } else {
                    0.
                }
            };
            for (i, frame) in packet.data[FRAME_HEADER_BYTES..]
                .chunks_exact(8)
                .enumerate()
            {
                left[i] = sample(&frame[..4]);
                right[i] = sample(&frame[4..]);
            }
        }
        Ok(true)
    }
}

#[cfg(target_os = "linux")]
fn peer_is_authorized(stream: &UnixStream) -> bool {
    let mut cred = libc::ucred {
        pid: 0,
        uid: u32::MAX,
        gid: u32::MAX,
    };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let ret = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut _ as *mut libc::c_void,
            &mut len,
        )
    };
    if ret != 0 {
        return false;
    }
    // In production the private admin-owned permit must agree with logind.
    // A lingering runtime directory alone is insufficient to own the sink.
    #[cfg(test)]
    if cred.uid == unsafe { libc::geteuid() } {
        return true;
    }
    crate::j715::session_uid(false) == Ok(cred.uid)
}

#[cfg(not(target_os = "linux"))]
fn peer_is_authorized(_stream: &UnixStream) -> bool {
    true
}

/// User-session PipeWire sink client. The bridge exits on loss of the daemon.
#[cfg_attr(not(all(target_os = "linux", feature = "pipewire")), allow(dead_code))]
pub struct UnixAudioClient {
    stream: UnixStream,
    pub hello: AudioHello,
    seq: u64,
    acknowledged: u64,
    tx_buf: Vec<u8>,
}

#[cfg_attr(not(all(target_os = "linux", feature = "pipewire")), allow(dead_code))]
impl UnixAudioClient {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let mut stream = UnixStream::connect(path)?;
        stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(std::time::Duration::from_millis(25)))?;
        let mut hbuf = [0u8; HELLO_BYTES];
        stream.read_exact(&mut hbuf)?;
        let hello = AudioHello::from_bytes(&hbuf)?;
        stream.set_nonblocking(true)?;
        Ok(Self {
            stream,
            hello,
            seq: 0,
            acknowledged: 0,
            tx_buf: Vec::with_capacity(FRAME_HEADER_BYTES + (hello.period_frames as usize) * 8),
        })
    }

    /// Send one interleaved stereo `f32` frame chunk (`interleaved.len() == frames * 2`).
    pub fn send_interleaved(
        &mut self,
        interleaved: &[f32],
        mvsc: f32,
        active: bool,
        muted: bool,
        captured_ns: u64,
    ) -> io::Result<()> {
        if interleaved.len() != PERIOD * 2 {
            return Err(invalid("wrong stereo packet size"));
        }
        while self.acknowledged != self.seq {
            let mut ack = [0u8; PACE_BYTES];
            let expected = AudioPace {
                flags: 0,
                seq: self.acknowledged.wrapping_add(1),
            };
            match self.stream.read(&mut ack) {
                Ok(PACE_BYTES) if ack == expected.to_bytes() => self.acknowledged = expected.seq,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                _ => return Err(invalid("lost audio IPC acknowledgment")),
            }
        }
        if self.seq.wrapping_sub(self.acknowledged) >= MAX_PENDING as u64 {
            return Err(invalid("daemon stopped consuming audio"));
        }
        let mut flags = 0u32;
        if active {
            flags |= FLAG_ACTIVE;
        }
        if muted {
            flags |= FLAG_MUTED;
        }
        self.seq = self.seq.wrapping_add(1);
        let hdr = AudioPacketHeader {
            flags,
            mvsc: if mvsc.is_finite() {
                mvsc.clamp(0.0, 1.0)
            } else {
                0.0
            },
            frames: PERIOD as u32,
            seq: self.seq,
            captured_ns,
        };
        self.tx_buf.clear();
        self.tx_buf.extend_from_slice(&hdr.to_bytes());
        for &s in interleaved {
            let clean = if s.is_finite() { s } else { 0.0 };
            self.tx_buf.extend_from_slice(&clean.to_le_bytes());
        }
        if self.stream.write(&self.tx_buf)? != PACKET_BYTES {
            return Err(invalid("incomplete IPC send"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn pair() -> (UnixAudioServer, UnixAudioClient) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "j715-ipc-{}-{}.sock",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut server = UnixAudioServer::bind(
            &path,
            48_000,
            PERIOD,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();
        let (rx, tx) = UnixStream::pair().unwrap();
        rx.set_nonblocking(true).unwrap();
        tx.set_nonblocking(true).unwrap();
        server.client = Some(rx);
        let client = UnixAudioClient {
            stream: tx,
            hello: server.hello,
            seq: 0,
            acknowledged: 0,
            tx_buf: Vec::with_capacity(PACKET_BYTES),
        };
        (server, client)
    }

    fn send(c: &mut UnixAudioClient, mvsc: f32, active: bool, muted: bool) {
        c.send_interleaved(
            &[0.5; PERIOD * 2],
            mvsc,
            active,
            muted,
            boottime_ns().unwrap(),
        )
        .unwrap();
    }

    fn silence(server: &mut UnixAudioServer) {
        let (mut l, mut r) = ([1.; PERIOD], [1.; PERIOD]);
        assert!(server.read_stereo(&mut l, &mut r).unwrap());
        assert_eq!((l, r), ([0.; PERIOD], [0.; PERIOD]));
    }

    #[test]
    fn mute_supersedes_backlog_including_unmute_in_same_read() {
        for volume_zero in [true, false] {
            let (mut server, mut client) = pair();
            for _ in 0..4 {
                send(&mut client, 1., true, false);
            }
            send(
                &mut client,
                if volume_zero { 0. } else { 1. },
                true,
                !volume_zero,
            );
            send(&mut client, 0.25, true, false);
            silence(&mut server);
            assert!(server.client_muted.load(Ordering::Acquire));
            assert_eq!(server.pending.len(), 1);
            assert_eq!(server.pending[0].hdr.mvsc, 0.25);
        }
    }

    #[test]
    fn age_limit_applies_to_stored_packets_and_pending_wake() {
        let (mut server, mut client) = pair();
        client
            .send_interleaved(&[1.; PERIOD * 2], 1., true, false, 0)
            .unwrap();
        silence(&mut server);
        assert!(server.pending.is_empty());
        server.current_ns = Some(0);
        assert!(!server.period_current());
        send(&mut client, 1., true, false);
        send(&mut client, 1., true, true);
        assert!(!server.period_current());
        assert!(server.client_muted.load(Ordering::Acquire));
        assert!(server.pending.is_empty());
    }

    #[test]
    fn queued_pause_or_gain_change_invalidates_a_previous_period() {
        for (active, gain) in [(true, 0.25), (false, 1.)] {
            let (mut server, mut client) = pair();
            send(&mut client, 1., true, false);
            assert!(server.drain(0));
            server.current_ns = Some(server.pending.pop_front().unwrap().hdr.captured_ns);
            send(&mut client, 1., true, false);
            send(&mut client, gain, active, false);
            assert!(!server.period_current());
            assert_eq!(server.pending.len(), 1);
            assert_eq!(server.pending[0].hdr.mvsc, gain);
        }
    }

    #[test]
    fn disconnect_or_invalid_record_discards_all_queued_audio() {
        for fault in 0..8 {
            let (mut server, mut client) = pair();
            send(&mut client, 1., true, false);
            let mut bytes = client.tx_buf.clone();
            bytes[16..24].copy_from_slice(&2u64.to_le_bytes());
            match fault {
                0 => client.stream.shutdown(std::net::Shutdown::Both).unwrap(),
                1 => bytes.truncate(5),
                2 => bytes.truncate(PACKET_BYTES - 1),
                3 => bytes[4] = 4,
                4 => bytes[12] = 5,
                5 => bytes[16] = 1,
                6 => bytes[24..32].fill(255),
                _ => bytes[8..12].copy_from_slice(&f32::NAN.to_le_bytes()),
            }
            if fault != 0 {
                client.stream.write_all(&bytes).unwrap();
            }
            silence(&mut server);
            assert!(server.client.is_none());
            assert!(server.pending.is_empty());
            assert!(server.client_muted.load(Ordering::Acquire));
        }
    }

    #[test]
    fn sender_and_receiver_both_bound_backlog_and_validate_acks() {
        let (mut server, mut client) = pair();
        for _ in 0..MAX_PENDING {
            send(&mut client, 1., true, false);
        }
        assert!(
            client
                .send_interleaved(&[1.; PERIOD * 2], 1., true, false, boottime_ns().unwrap())
                .is_err()
        );
        let mut overflow = client.tx_buf.clone();
        overflow[16..24].copy_from_slice(&(MAX_PENDING as u64 + 1).to_le_bytes());
        client.stream.write_all(&overflow).unwrap();
        silence(&mut server);
        assert!(server.client.is_none());
        let (mut server, mut client) = pair();
        send(&mut client, 1., true, false);
        let ack = AudioPace { flags: 0, seq: 90 };
        server
            .client
            .as_mut()
            .unwrap()
            .write_all(&ack.to_bytes())
            .unwrap();
        assert!(
            client
                .send_interleaved(&[0.; PERIOD * 2], 1., true, true, boottime_ns().unwrap())
                .is_err()
        );
        let obsolete = AudioHello {
            version: 1,
            ..server.hello
        };
        assert!(AudioHello::from_bytes(&obsolete.to_bytes()).is_err());
    }
}
