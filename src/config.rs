// SPDX-License-Identifier: GPL-2.0-or-later
//! Typed JSON tuning schema, embedded SHA-256 verification, and ADT/FDT hardware reader.
//!
//! `beatdropd` assumes the compiled per-model JSON config already exists on disk (placed by
//! the installer / packaging script). If the file is missing, invalid, targets the wrong
//! `acoustic_id`, or fails the embedded SHA-256 check, `beatdropd` fails closed and exits
//! without unmuting the speakers.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Default directory where the installer / dnf script places compiled per-model JSON configs.
pub const DEFAULT_CONFIG_DIR: &str = "/var/lib/beatdropd";
/// Default Linux Device Tree root.
pub const DEFAULT_DT_ROOT: &str = "/proc/device-tree";
/// Current supported JSON config schema version.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;
/// Default copper resistance temperature coefficient at 20 °C (1/°C).
#[cfg(test)]
pub const DEFAULT_COPPER_ALPHA_20C: f64 = 0.00393;

/// Embedded allowlist entry mapping a Mac `(acoustic_id, speaker_id)` to approved JSON SHA-256s.
#[derive(Debug, Clone, Copy)]
pub struct ExpectedHashEntry {
    pub acoustic_id: u32,
    pub speaker_id: Option<u32>,
    pub sha256_allowlist: &'static [&'static str],
}

/// Embedded expected SHA-256 hashes of compiled per-model JSON configs.
///
/// Populated as each board's deterministic JSON tuning compiler output is qualified.
/// Contains zero Apple tuning data — only 32-byte SHA-256 integrity digests.
pub const EXPECTED_CONFIG_HASHES: &[ExpectedHashEntry] = &[
    ExpectedHashEntry { acoustic_id: 3, speaker_id: None, sha256_allowlist: &["5527fddd69942dbfe87572a3fb0a3914148ba1909171c29c293dd2aa79d11576"] },
    ExpectedHashEntry { acoustic_id: 4, speaker_id: None, sha256_allowlist: &["10dbc79a6855bf0fdb0ffbb4e8d8a4a82197c84b3507a0aadfd8f0d80b157bd1"] },
    ExpectedHashEntry { acoustic_id: 5, speaker_id: None, sha256_allowlist: &["3e795f92b635c449b202ec75a42d483fcd20bab6e02cd2a16cafff270fdf37de"] },
    ExpectedHashEntry { acoustic_id: 6, speaker_id: None, sha256_allowlist: &["e309dc16b88e97a4721d05b1fd763e59c1b1a3d88e14598a99a3a6530da0dd45"] },
    ExpectedHashEntry { acoustic_id: 7, speaker_id: None, sha256_allowlist: &["c42a7015f827324289f6e82ef376167292ce86ee89093f27d00757c34eb5e5fd"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(0), sha256_allowlist: &["370fabf73846dec255d641e4433d9f41abc8739611cdbcd9496806841617a19b"] },
    ExpectedHashEntry { acoustic_id: 8, speaker_id: Some(3), sha256_allowlist: &["b0df9db4d92a4a5d4b122948201d4320023645deb6ce328fb121c32301a9ee4c"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(0), sha256_allowlist: &["c105ae5672ca0324771a5c8aa5c5a5fd831baf441ef7c1240c52f6114ce3680a"] },
    ExpectedHashEntry { acoustic_id: 9, speaker_id: Some(3), sha256_allowlist: &["b2510f90b84611ea0902bc1f08c1db85b1c0e70cd4bff6cd711fe2e521d4e06c"] },
    ExpectedHashEntry { acoustic_id: 10, speaker_id: None, sha256_allowlist: &["97cb0b8e23dd7fd2f9eae40ae2c5ecec6c197d485046f70357523bc3291be7db"] },
    ExpectedHashEntry { acoustic_id: 12, speaker_id: None, sha256_allowlist: &["bc24824156dca673b9ad60fee6691d8b83953a4fb69aadb2bcd875c7980faff9"] },
    ExpectedHashEntry { acoustic_id: 13, speaker_id: None, sha256_allowlist: &["91ce35b98961139d0228bcc76ffe2942eeb5456eb9bc8ae7b4d3c62066d388e1"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(0), sha256_allowlist: &["988a12b40ad743d7e2c91a266998e507f6e121bb5248321de42aad4ec8277d23"] },
    ExpectedHashEntry { acoustic_id: 14, speaker_id: Some(3), sha256_allowlist: &["bde579cccf982adb626cbf807f28afc264248d84e8a4b575401f965e42975063"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(0), sha256_allowlist: &["3769c73dc683e0d6402bdcf63784ba8916e7cf044ec43eab7eb9042c0c07ade8"] },
    ExpectedHashEntry { acoustic_id: 15, speaker_id: Some(3), sha256_allowlist: &["2c65b8a16c4db4af4ca475cf78758185adbef2e8c5ab5160c6eaa8f9094a3bbd"] },
    ExpectedHashEntry { acoustic_id: 18, speaker_id: None, sha256_allowlist: &["1681b22eedfda85f6e443a07d6c618743f6e92b96796a92304e32c50c5aabd2f"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: None, sha256_allowlist: &["62664241d3059da43b54604ffa932ff3dec5ad306aecbfdfb406a72f94a86965"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(0), sha256_allowlist: &["1ca2a420c921f8f5bb37ebb87cea3fcbeb8198a91f4ea83b30c1117b168e8f7c"] },
    ExpectedHashEntry { acoustic_id: 19, speaker_id: Some(3), sha256_allowlist: &["3905daa34702c1dbecc75eaafd03dad2724b50ea3ec3ad3557b1a3203880299a"] },
    ExpectedHashEntry { acoustic_id: 20, speaker_id: None, sha256_allowlist: &["dca2868d82a823d5e0be042ffcc488f70ab62b9e794e7928ac7148cf95f16ada"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(0), sha256_allowlist: &["cdfd7a7e1690d4087a1f83959511d84a61be6b074c4c7bdd2af46d616947bfcf"] },
    ExpectedHashEntry { acoustic_id: 21, speaker_id: Some(3), sha256_allowlist: &["106974187fe938fb4561c14520cf699ce8b855977a954d7022b00b15d094ad30"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: None, sha256_allowlist: &["5af71e054b04460162d27e95c8495047f71792b65ed424128846ae294dae490d"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(0), sha256_allowlist: &["2b46f35c852e45212f1c0e6a105afaed0e4080c30fd37c4633cfa547fc0e09e7"] },
    ExpectedHashEntry { acoustic_id: 22, speaker_id: Some(3), sha256_allowlist: &["346e4b91ff411379af882a1a33f2953604af89f342214b012702c7cd4162bcd4"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: None, sha256_allowlist: &["66f4a7ef89f0242cd73d01347fb7ae495ade439eb069c8cd7bd94965915eb518"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(0), sha256_allowlist: &["a78716536a2fb6794059d72670ee057a34c3e0da95368ecd9cc8ec123587dff8"] },
    ExpectedHashEntry { acoustic_id: 23, speaker_id: Some(3), sha256_allowlist: &["56deca1e1cecce0a702b5793bbfd8ba5e09a88d232eefc3803c62d72f5f06c22"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(0), sha256_allowlist: &["66f3cdefe39209cb1e2aa98947f0ad7f571959baf0e6552026a6e063eaf64f59"] },
    ExpectedHashEntry { acoustic_id: 24, speaker_id: Some(3), sha256_allowlist: &["da3b04b5d7765b4603fc9159c17015f2b0feec1358e83a7a72d820846f18cf0c"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: None, sha256_allowlist: &["60b543d6211b2936385af77acf2c544069fb56ae719dfd4b7e230a75a2689313"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(0), sha256_allowlist: &["f77e0136ac5264dbf20cd181355144715a5695d6a539eb73fdf1d078b6f261a5"] },
    ExpectedHashEntry { acoustic_id: 25, speaker_id: Some(3), sha256_allowlist: &["7440ff06e4cf248a23177fffe9601cebf721674badfcb0f71bb1eae5ea8a9833"] },
    ExpectedHashEntry { acoustic_id: 26, speaker_id: None, sha256_allowlist: &["f9651f14aca2c426255c0bd9cf760d72a8bcaecfbb432e4b37347e3c71ce637f"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(0), sha256_allowlist: &["5620fda94bb8266ff4439e6f3f430f14c8a3f4a23282d4e37383cdced05dd9c1"] },
    ExpectedHashEntry { acoustic_id: 27, speaker_id: Some(3), sha256_allowlist: &["205df889b372e26439151c9093349ab0059336248309aea110f564467142c203"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(0), sha256_allowlist: &["61490507c8f01028863516e0efa7c8b8b6978e7d541435e29de48a65cf8f7067"] },
    ExpectedHashEntry { acoustic_id: 28, speaker_id: Some(3), sha256_allowlist: &["5aae7a79307f52eb5109830dd68e9b912a628277d157cfa719b3f10c09b27ca3"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: None, sha256_allowlist: &["56c335b5548ed589b92ec7da97802457a4ec4043d7106b9bbfce631864e46f0c"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(0), sha256_allowlist: &["c17348e5df2a65e8cf25c56408d052f9fcd2f4b0be4f741c47c6846f056b439f"] },
    ExpectedHashEntry { acoustic_id: 29, speaker_id: Some(3), sha256_allowlist: &["38d926fb42a2b2687d8c3ee9da54ecdd05f7c7d17525f7c49b4c6ccaee62a2f9"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(0), sha256_allowlist: &["42020d822792eaa9b56da36de0f0962dba5a87de2292e8e171b5e7fa2a5a0329"] },
    ExpectedHashEntry { acoustic_id: 30, speaker_id: Some(3), sha256_allowlist: &["1e9abcf352cbefc41430fd559082c4dade4dc6d6bfc0b15a3ca305e9120f785b"] },
    ExpectedHashEntry { acoustic_id: 31, speaker_id: None, sha256_allowlist: &["20f66a8c55475095f742718348993476a9340f6b8dc276b9f193feaf57cda74f"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: None, sha256_allowlist: &["ebbd4890ef91ed195f588236685e9335b4f9f9692d68d43940b41910c2a40df5"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(0), sha256_allowlist: &["34dd88a3f80416c80cd15c2b9e45b745a82858645d1d621a835b803200426b7e"] },
    ExpectedHashEntry { acoustic_id: 32, speaker_id: Some(3), sha256_allowlist: &["c28d887e4ff11e13ec25d6f6f856cf0e873a545803e8c1eeff5e45189aa94c3c"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: None, sha256_allowlist: &["431038fe1a050542afad1a01f58afd909c7978509599e29686aa17edd2ba7b79"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(0), sha256_allowlist: &["a79fac17bcff1fe5f78ffb1df8e1b4f8f20823094b39ead96cd61e2f7d225005"] },
    ExpectedHashEntry { acoustic_id: 33, speaker_id: Some(3), sha256_allowlist: &["e3d9c2ab7dbcf741767945dce3033e95fe3ffea64d6dea678653ad06d9e6beab"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(0), sha256_allowlist: &["bebc620cd316fc5229a0607aef13721ccf5ab058e5cd40bbaf9b436b521988f3"] },
    ExpectedHashEntry { acoustic_id: 34, speaker_id: Some(3), sha256_allowlist: &["7971e969f4ea0dac48b83f31b4685f8e4d4b3e09cedc6a5352cd0b3266a33148"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(0), sha256_allowlist: &["0fd6a08e41fa0f4900fa5bb124f882e672a038ff14115e00039bae7761957022"] },
    ExpectedHashEntry { acoustic_id: 35, speaker_id: Some(3), sha256_allowlist: &["ac3e34bdf8016ebcf6148cdd764ccb3ec12789ac0bbe87d4467e2495c84e693c"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: None, sha256_allowlist: &["6f37faffb4c3ce4bedcc822a57c4b69d1e7450082091dfc2cc4687d11ba1a697"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(0), sha256_allowlist: &["e8bd399df7f1b912701d1169a6afd6440c6793fe6d7ec55707e89dea621a1556"] },
    ExpectedHashEntry { acoustic_id: 36, speaker_id: Some(3), sha256_allowlist: &["39384b7d428f63dfe56aca477c38ac8b480f872b67e88104a4b7769da32e1caf"] },
    ExpectedHashEntry { acoustic_id: 37, speaker_id: None, sha256_allowlist: &["179750bd6d24c8d7a33c2e6c5424e5e9fa410b3afad7fd33c5376ac09547c008"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(0), sha256_allowlist: &["a35679e06f9dce857b1882f97274b08497c7532b2f6092d942820fa64e504eec"] },
    ExpectedHashEntry { acoustic_id: 38, speaker_id: Some(3), sha256_allowlist: &["13d66283c9c4c412ea41f2b31883fd4fcebeb20a6f97b199d27577b2945ffd37"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(0), sha256_allowlist: &["3aa008dad627cd9d198a399b8a756aae517c8eee81e906553c06439f09f48275"] },
    ExpectedHashEntry { acoustic_id: 39, speaker_id: Some(3), sha256_allowlist: &["1c8ddcd2efd952cf7212a319a8669ce6c7690915242ef14001d7ce27d00bb660"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(0), sha256_allowlist: &["33da126678e66123f2ccc574254a326d9fcc310905138d29a28ff4e55d9ebc5d"] },
    ExpectedHashEntry { acoustic_id: 40, speaker_id: Some(3), sha256_allowlist: &["91c928daa64d6c901b0fa3b7106cf40e6bc899567bf2005902eccf8c915cd2bb"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(0), sha256_allowlist: &["139d148d397057296bd84d0c50288a61b60e45c070bf1e1541e7558bbe15e711"] },
    ExpectedHashEntry { acoustic_id: 41, speaker_id: Some(3), sha256_allowlist: &["e417b58bc7c1eb5ab3711525d708b672642c5fc2a84a0e980c59dab6f3a59f84"] },
    ExpectedHashEntry { acoustic_id: 42, speaker_id: None, sha256_allowlist: &["5ae16d7a6e01559c1c66cccb474c3b85f627478919dfcfb2c5cb379175742f38"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(0), sha256_allowlist: &["d17aa5e99cd89ba4302b7fd5e53ca46c8edbe655c31a90512b07a9c1c56b8f3f"] },
    ExpectedHashEntry { acoustic_id: 43, speaker_id: Some(3), sha256_allowlist: &["77b1a174b5639d26e93ce8634f2c48933fe065256d828a9e6f80eb38bd6315c5"] },
    ExpectedHashEntry { acoustic_id: 44, speaker_id: None, sha256_allowlist: &["4d1cae03616312f0a65e1f8ea8fc15d0f2e430eee15e98bf28c17e35d43bb5db"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: None, sha256_allowlist: &["d40a161aea3e01f3c23f1f72d073f3c79c4be2ebfdab41355b69a2041c75a0d5"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(0), sha256_allowlist: &["09c10005c58d78e40b4f25e9e41cc0d8c462c832f0b1396665b1ef1eb0c4e676"] },
    ExpectedHashEntry { acoustic_id: 47, speaker_id: Some(3), sha256_allowlist: &["7dd85a7f95757d616fd298b887c3f52b788751063c3f5e0cb4cacd7cded204fa"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: None, sha256_allowlist: &["5e85271a942dca1b3dda60d7b200de8fe8b802a760b145c01fa8ca9aadf69ec4"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(0), sha256_allowlist: &["8b6e1c6eb959729c275c01aa9ba4645bd5d0e8f39ca91415d3cb44bb29dc0dbe"] },
    ExpectedHashEntry { acoustic_id: 48, speaker_id: Some(3), sha256_allowlist: &["9482d830bbeeb5b8456e3621a183b0c4a64125f9d903c9fb76fb3f7d7b06adde"] },
];

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("config file not found at {0}")]
    MissingFile(PathBuf),
    #[error("failed to read {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("hardware device tree is missing apple,speaker-id required for multi-vendor acoustic_id={acoustic_id}; refusing generic fallback")]
    MissingSpeakerId { acoustic_id: u32 },
    #[error("no embedded expected hash registered for acoustic_id={acoustic_id} speaker_id={speaker_id:?}")]
    UnknownBoard {
        acoustic_id: u32,
        speaker_id: Option<u32>,
    },
    #[error("config SHA-256 mismatch for {path}: got {actual}, expected one of {expected:?}")]
    HashMismatch {
        path: PathBuf,
        actual: String,
        expected: Vec<String>,
    },
    #[error("failed to parse JSON config {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("unsupported config schema_version {0} (expected {CONFIG_SCHEMA_VERSION})")]
    UnsupportedSchema(u32),
    #[error("config acoustic_id {config_id} does not match hardware acoustic_id {hw_id}")]
    AcousticIdMismatch { config_id: u32, hw_id: u32 },
    #[error("invalid config parameter '{field}': {detail}")]
    InvalidParam { field: String, detail: String },
    #[error("invalid device-tree property '{prop}': {detail}")]
    InvalidDeviceTree { prop: String, detail: String },
}

// ---------------------------------------------------------------------------
// Hardware identity & per-unit ADT `spts` calibration
// ---------------------------------------------------------------------------

/// One speaker's factory calibration parsed from ADT `/product/audio/speaker-thiele-small`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SptsRecord {
    /// FourCC driver tag from ADT (e.g., `"spA0"`, `"spA1"`).
    pub name: String,
    /// Factory-measured voice-coil DC resistance in ohms (`r_mohm / 1000.0`).
    pub r_ref_ohms: f64,
    /// Voice-coil temperature during factory measurement in °C (`raw * 0.01`).
    pub t_ref_c: f64,
}

/// Hardware audio identity discovered from `/proc/device-tree`.
#[derive(Debug, Clone)]
pub struct HardwareIdentity {
    pub acoustic_id: u32,
    pub speaker_id: Option<u32>,
    pub spts: Vec<SptsRecord>,
}

impl HardwareIdentity {
    /// Read hardware identity (`acoustic-id`, optional `speaker-id`, optional `spts`) from FDT.
    pub fn from_device_tree(dt_root: &Path) -> Result<Self, ConfigError> {
        let acoustic_id = read_dt_u32_first(
            dt_root,
            &[
                "chosen/apple,acoustic-id",
                "audio/acoustic-id",
                "arm-io/mca-switch/acoustic-id",
                "arm-io/aop/aop-audio/acoustic-id",
                "product/audio/acoustic-id",
                "acoustic-id",
            ],
        )?
        .ok_or_else(|| ConfigError::InvalidDeviceTree {
            prop: "apple,acoustic-id".to_string(),
            detail: format!("not found under {}", dt_root.display()),
        })?;

        let speaker_id = read_dt_u32_first(
            dt_root,
            &[
                "chosen/apple,speaker-id",
                "audio/speaker-id",
                "product/audio/speaker-id",
                "speaker-id",
            ],
        )?;

        let spts = match read_dt_bytes_first(
            dt_root,
            &[
                "chosen/apple,speaker-thiele-small",
                "product/audio/speaker-thiele-small",
            ],
        )? {
            Some(bytes) => parse_spts_blob(&bytes)?,
            None => Vec::new(),
        };

        Ok(Self {
            acoustic_id,
            speaker_id,
            spts,
        })
    }

    /// Expected config filename under `config_dir` (e.g. `AID35_spk3.json`, `AID35-3.json`, or `AID37.json`).
    pub fn config_path(&self, config_dir: &Path) -> PathBuf {
        if let Some(sid) = self.speaker_id {
            let spk = config_dir.join(format!("AID{}_spk{}.json", self.acoustic_id, sid));
            if spk.exists() {
                return spk;
            }
            let dash = config_dir.join(format!("AID{}-{}.json", self.acoustic_id, sid));
            if dash.exists() {
                return dash;
            }
        }
        config_dir.join(format!("AID{}.json", self.acoustic_id))
    }
}

fn read_dt_u32_first(dt_root: &Path, candidates: &[&str]) -> Result<Option<u32>, ConfigError> {
    for rel in candidates {
        let p = dt_root.join(rel);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|source| ConfigError::Io {
                path: p.clone(),
                source,
            })?;
            if bytes.len() != 4 {
                return Err(ConfigError::InvalidDeviceTree {
                    prop: (*rel).to_string(),
                    detail: format!("expected 4-byte u32, got {} bytes", bytes.len()),
                });
            }
            // Linux FDT properties are big-endian u32.
            return Ok(Some(u32::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3],
            ])));
        }
    }
    Ok(None)
}

fn read_dt_bytes_first(
    dt_root: &Path,
    candidates: &[&str],
) -> Result<Option<Vec<u8>>, ConfigError> {
    for rel in candidates {
        let p = dt_root.join(rel);
        if p.exists() {
            let bytes = fs::read(&p).map_err(|source| ConfigError::Io {
                path: p.clone(),
                source,
            })?;
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

/// Parse Apple's `/product/audio/speaker-thiele-small` (`spts`) binary structure.
///
/// Layout (verified from ADT structure):
/// - 4-byte header: `unk0: u16le`, `unk1: u16le`
/// - N × 22-byte speaker records:
///   `pad0: u32le`, `r_mohm: u16le`, `temp_raw: u16le`, `pad1: u32le`,
///   `pad2: u32le`, `pad3: u16le`, `name_fourcc: u32le` (rendered big-endian ASCII)
/// - 2-byte trailing `checksum: u16le`
pub fn parse_spts_blob(bytes: &[u8]) -> Result<Vec<SptsRecord>, ConfigError> {
    const HEADER_LEN: usize = 4;
    const RECORD_LEN: usize = 22;
    const TRAILER_LEN: usize = 2;

    if bytes.len() < HEADER_LEN + TRAILER_LEN {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("blob too short: {} bytes", bytes.len()),
        });
    }
    let body_len = bytes.len() - HEADER_LEN - TRAILER_LEN;
    if !body_len.is_multiple_of(RECORD_LEN) {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("body length {body_len} is not a multiple of {RECORD_LEN}"),
        });
    }

    let n = body_len / RECORD_LEN;
    if n == 0 {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: "contains zero speaker records".to_string(),
        });
    }

    // Aurora 25e529438909bcc5, based on macOS SpTS decoding probes:
    // version 2 uses f32 decimal products for both R and T. The J715 port
    // deliberately accepts only the reviewed 22-byte stride header.
    if bytes[..2] != [2, 0] {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: "unsupported record version".to_string(),
        });
    }
    // Validate header record framing: unk1 = (n_records << 8) | 22, and reject all-zero blobs.
    let unk1 = u16::from_le_bytes([bytes[2], bytes[3]]);
    if (unk1 & 0xff) as usize != RECORD_LEN || (unk1 >> 8) as usize != n {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("invalid header framing unk1=0x{unk1:04x} for {n} records"),
        });
    }

    // Verify exact trailing 2-byte two's-complement byte-sum checksum (verified on J713 & J616c ADTs).
    let mut nonzero = false;
    let mut byte_sum: u16 = 0;
    for &b in &bytes[..bytes.len() - TRAILER_LEN] {
        if b != 0 {
            nonzero = true;
        }
        byte_sum = byte_sum.wrapping_add(b as u16);
    }
    if !nonzero {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: "blob is all-zero (uncalibrated module)".to_string(),
        });
    }
    let ck = u16::from_le_bytes([bytes[bytes.len() - 2], bytes[bytes.len() - 1]]);
    if byte_sum.wrapping_add(ck) != 0 {
        return Err(ConfigError::InvalidDeviceTree {
            prop: "speaker-thiele-small".to_string(),
            detail: format!("checksum mismatch (sum=0x{byte_sum:04x}, ck=0x{ck:04x})"),
        });
    }

    let mut records = Vec::with_capacity(n);
    for i in 0..n {
        let off = HEADER_LEN + i * RECORD_LEN;
        let rec = &bytes[off..off + RECORD_LEN];
        let r_mohm = u16::from_le_bytes([rec[4], rec[5]]);
        let temp_raw = u16::from_le_bytes([rec[6], rec[7]]);
        let fourcc = u32::from_le_bytes([rec[18], rec[19], rec[20], rec[21]]);
        let name_bytes = fourcc.to_be_bytes();
        let name = String::from_utf8_lossy(&name_bytes).into_owned();

        records.push(SptsRecord {
            name,
            r_ref_ohms: f64::from(f32::from(r_mohm) * 0.001),
            t_ref_c: f64::from(f32::from(temp_raw) * 0.01),
        });
    }
    Ok(records)
}

// ---------------------------------------------------------------------------
// Top-level typed JSON config schema
// ---------------------------------------------------------------------------

/// Complete verified per-model configuration loaded by `beatdropd`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceConfig {
    pub schema_version: u32,
    pub acoustic_id: u32,
    #[serde(default)]
    pub speaker_id: Option<u32>,
    pub model_label: String,
    pub sample_rate_hz: u32,
    pub input_channels: usize,
    pub output_channels: usize,
    pub safety: SafetyConfig,
    #[serde(default)]
    pub dsp: DspPipelineConfig,
}

// --- Safety config types ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SenseMode {
    /// Open-loop estimation strictly from output PCM waveform (e.g. Neo MAX98360, Mac Mini).
    OpenLoop,
    /// Closed-loop V/I sensing with open-loop fallback on fault (e.g. SN012776 / CS35L84 / TAS2764).
    ClosedLoop,
}

fn default_headroom_c() -> f64 {
    5.0
}
fn default_slow_release_s() -> f64 {
    20.0
}
fn default_pilot_headroom() -> f64 {
    0.015_848_932 // 10^(-36/20), matching macOS LSM ControlSamplePeak reservation
}
fn default_max_vel_atten_db() -> f64 {
    12.0
}
fn default_vel_band_hz() -> [f64; 2] {
    [350.0, 1100.0]
}
fn default_disp_band_hz() -> f64 {
    220.0
}
fn default_thermal_link_group() -> Option<u8> {
    Some(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalSpec {
    pub r_coil_k_per_w: f64,
    pub tau_coil_s: f64,
    pub r_magnet_k_per_w: f64,
    pub tau_magnet_s: f64,
    pub ambient_c: f64,
    pub soft_limit_c: f64,
    pub hard_limit_c: f64,
    pub alpha_20c: f64,
    pub parasitic_r_ohms: f64,
    /// Soft transient knee below `soft_limit_c` (°C, matches `TemperatureHeadroom`).
    #[serde(default = "default_headroom_c")]
    pub headroom_c: f64,
    /// Cooldown release time constant in seconds (matches `SlowReleaseTime`, e.g. 100 s AID37 / 20 s AID44).
    #[serde(default = "default_slow_release_s")]
    pub slow_release_s: f64,
    /// Use coupled Thiele-Small back-EMF electrical power `V * i` (matches macOS LSM).
    #[serde(default = "default_true")]
    pub use_back_emf_power: bool,
}

fn default_mask_attack_fast_s() -> f64 {
    0.015
}
fn default_mask_attack_range_db() -> f64 {
    75.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VelocityMaskingSpec {
    /// 3 cone-velocity limits in m/s (`VelocityLimit0..2`) interpolated across `mask_energy_db[0..3]`.
    pub velocity_limits_m_s: [f64; 3],
    /// 4 masking energy breakpoints in dB SPL (`MaskEnergy0..3`); above `[3]` velocity limiting is bypassed.
    pub mask_energy_db: [f64; 4],
    /// High-frequency masking detection band `[MaskBandMin, MaskBandMax]` in Hz.
    pub mask_band_hz: [f64; 2],
    /// Masking envelope attack time constant in seconds (`MaskAttack`).
    pub mask_attack_s: f64,
    /// Masking envelope release time constant in seconds (`MaskRelease`).
    pub mask_release_s: f64,
    /// Source driver channel index whose high-frequency acoustic output masks woofer rub-and-buzz
    /// (same-side tweeter via `SystemNumber`, or own channel for full-range drivers).
    pub source_channel: usize,
    /// Acoustic sensitivity offset (dB SPL at 0 dBFS RMS in `mask_band_hz`).
    pub spl_offset_db: f64,
    /// Fast adaptive masking attack time constant in seconds (`MaskAttackFast`, default `0.015` s).
    #[serde(default = "default_mask_attack_fast_s")]
    pub mask_attack_fast_s: f64,
    /// Dynamic range (dB) over which adaptive attack interpolates from slow to fast (`MaskAttackRange`, default `75.0` dB).
    #[serde(default = "default_mask_attack_range_db")]
    pub mask_attack_range_db: f64,
    /// Optional 1024-tap `TweeterResponse` IR from `aid37-aufx-flow-appl.plist`; when empty, uses flat `spl_offset_db`.
    #[serde(default)]
    pub tweeter_ir: Vec<f32>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MechanicalSpec {
    pub rdc_ohms: f64,
    pub bl_tm: f64,
    pub mms_kg: f64,
    pub rms_kg_per_s: f64,
    pub kms_n_per_m: f64,
    pub x_max_m: f64,
    pub amplitude_limit: f64,
    /// Enable multiband displacement limiter (`ControlDisplacement`: OFF on AID37, ON on AID44).
    #[serde(default = "default_true")]
    pub control_displacement: bool,
    /// Enable multiband cone-velocity limiter (`ControlVelocity`: ON on AID37 & AID44).
    #[serde(default = "default_true")]
    pub control_velocity: bool,
    /// Enable sample-peak limiter (`ControlSamplePeak`: ON on AID37 & AID44).
    #[serde(default = "default_true")]
    pub control_sample_peak: bool,
    /// Peak cone velocity limit in m/s (`0.0` disables velocity limiting).
    #[serde(default)]
    pub velocity_limit_m_s: f64,
    /// Soft multiband velocity attenuation cap in dB (`MaxVelocityAttenuation`, e.g. `11.0 dB` on AID37).
    #[serde(default = "default_max_vel_atten_db")]
    pub max_velocity_attenuation_db: f64,
    /// Multiband velocity protection band `[f_lo, f_hi]` Hz (resonance region, e.g. `[280, 1450]`).
    #[serde(default = "default_vel_band_hz")]
    pub velocity_band_hz: [f64; 2],
    /// Optional exact 5-band FIR center frequencies (Hz) from Apple `lsm2` (`Band0..4`).
    #[serde(default)]
    pub band_centers_hz: Option<[f64; 5]>,
    /// Exempt energy below `velocity_band_hz[0]` from velocity detection (`VelocityIgnoreLowBand`).
    #[serde(default)]
    pub velocity_ignore_low_band: bool,
    /// Exempt energy above `velocity_band_hz[1]` from velocity detection (`VelocityIgnoreHighBand`).
    #[serde(default)]
    pub velocity_ignore_high_band: bool,
    /// Optional psychoacoustic masking curve relaxing `velocity_limit_m_s` under broadband audio.
    #[serde(default)]
    pub velocity_masking: Option<VelocityMaskingSpec>,
    /// Multiband displacement low-pass crossover frequency Hz (e.g. `1140 Hz` on AID44).
    #[serde(default = "default_disp_band_hz")]
    pub displacement_band_hz: f64,
    /// Additive peak headroom reserved below `amplitude_limit` (`0.01585 = 10^(-36/20)`).
    #[serde(default = "default_pilot_headroom")]
    pub pilot_headroom: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerRailSpec {
    #[serde(default)]
    pub enabled: bool,
    /// 4 averaging timescales in seconds (e.g. `[0.001, 0.1, 1.0, 60.0]`).
    pub time_scales_s: [f64; 4],
    /// 4 amplifier total power hard limits in Watts (e.g. `[100.0, 10.0, 2.8154, 2.5]`).
    pub hard_limits_w: [f64; 4],
    /// Maximum broadband power-rail attenuation in dB (e.g. `3.0`).
    pub max_attenuation_db: f64,
    /// Boost/low-rail efficiency multiplier (`LowRailPowerRatio`, e.g. `1.124` on AID44).
    #[serde(default = "default_one")]
    pub low_rail_power_ratio: f64,
    /// Per-channel amplifier idle rail draw in Watts (`LowRailIdlePower`, e.g. `0.018` on AID44).
    #[serde(default)]
    pub low_rail_idle_power_w: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmpSpec {
    pub volts_full_scale: f64,
    pub sense_mode: SenseMode,
    pub r_min_ohms: f64,
    /// Optional 16-bit full-scale voltage of the amplifier V-sense ADC (default: 14.0 V for TAS2764/SN012776).
    #[serde(default)]
    pub vi_v_full_scale: Option<f64>,
    /// Optional 16-bit full-scale current of the amplifier I-sense ADC (default: 3.75 A for TAS2764/SN012776).
    #[serde(default)]
    pub vi_i_full_scale: Option<f64>,
    /// Optional 16-bit TDM slot index for V-sense on `"Speaker Sense"` capture (default: `ch * 2`).
    #[serde(default)]
    pub vi_v_slot: Option<usize>,
    /// Optional 16-bit TDM slot index for I-sense on `"Speaker Sense"` capture (default: `ch * 2 + 1`).
    #[serde(default)]
    pub vi_i_slot: Option<usize>,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl AmpSpec {
    pub fn sense_v_scale(&self) -> f32 {
        (self.vi_v_full_scale.unwrap_or(14.0) / 32_768.0) as f32
    }

    pub fn sense_i_scale(&self) -> f32 {
        (self.vi_i_full_scale.unwrap_or(3.75) / 32_768.0) as f32
    }

    pub fn sense_slots(&self, ch_idx: usize) -> (usize, usize) {
        (
            self.vi_v_slot.unwrap_or(ch_idx * 2),
            self.vi_i_slot.unwrap_or(ch_idx * 2 + 1),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalibrationBounds {
    pub r_min_ohms: f64,
    pub r_max_ohms: f64,
    pub t_min_c: f64,
    pub t_max_c: f64,
    pub default_t_ref_c: f64,
    pub default_r_ref_ohms: f64,
    pub uncalibrated_margin_c: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitCalibration {
    pub r_ref_ohms: f64,
    pub t_ref_c: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverSafetySpec {
    /// Human-readable driver label (e.g. `"lw"`, `"rw"`, `"lt"`, `"rt"`).
    pub name: String,
    /// Optional ADT `spts` key matching this channel (e.g. `"spA0"`).
    #[serde(default)]
    pub spts_key: Option<String>,
    /// Optional fast mechanical gain-link group (`None` = unlinked per channel, matching macOS LSM).
    #[serde(default)]
    pub link_group: Option<u8>,
    /// Slow thermal gain-link group (`Some(0)` = all channels linked, matching macOS `LinkSlowGains=1`).
    #[serde(default = "default_thermal_link_group")]
    pub thermal_link_group: Option<u8>,
    pub thermal: ThermalSpec,
    pub mechanical: MechanicalSpec,
    pub amp: AmpSpec,
    pub calibration_bounds: CalibrationBounds,
    /// Populated at runtime from ADT `spts` (skipped in JSON files).
    #[serde(skip)]
    pub unit_calibration: Option<UnitCalibration>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetyConfig {
    pub lookahead_samples: usize,
    pub fast_attack_ms: f64,
    pub fast_release_ms: f64,
    pub thermal_release_ms: f64,
    /// Optional 4-timescale Class-D boost-rail power limiter (active on AID44 Neo).
    #[serde(default)]
    pub power_rail: Option<PowerRailSpec>,
    pub drivers: Vec<DriverSafetySpec>,
}

// --- Tonal DSP pipeline config types ---

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DspPipelineConfig {
    /// Ordered `.dspg` execution stages.
    #[serde(default)]
    pub stages: Vec<DspStageConfig>,
}

fn default_all_channels_mask() -> u32 {
    u32::MAX
}

fn default_lowflow_delay() -> usize {
    256
}

fn default_xover_orders() -> [f64; 3] {
    [4.0, 4.0, 4.0]
}

fn default_up_thresh() -> f64 {
    -40.0
}

fn default_ratio_one() -> f64 {
    1.0
}

fn default_exp_thresh() -> f64 {
    -70.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteTap {
    pub src: usize,
    #[serde(default = "default_ratio_one")]
    pub gain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteConfig {
    pub outputs: Vec<Vec<RouteTap>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixConfig {
    pub matrix: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelayConfig {
    #[serde(default)]
    pub channel_mask: Option<u32>,
    pub delays_samples: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GainConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    pub gain_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuzzConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    pub delay_samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LowFlowConfig {
    #[serde(default = "default_all_channels_mask")]
    pub channel_mask: u32,
    #[serde(default = "default_lowflow_delay")]
    pub delay_samples: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarEqFilterType {
    Parametric,
    LowPass,
    HighPass,
    ResonantLowPass,
    ResonantHighPass,
    BandPass,
    BandStop,
    LowShelf,
    HighShelf,
    ResonantLowShelf,
    ResonantHighShelf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqBandConfig {
    pub filter_type: VarEqFilterType,
    pub freq_hz: f64,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default = "default_bw_half")]
    pub bandwidth_oct: f64,
}

fn default_bw_half() -> f64 {
    0.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqBankConfig {
    #[serde(default)]
    pub global_gain_db: f64,
    #[serde(default)]
    pub bands: Vec<VarEqBandConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VarEqConfig {
    #[serde(default)]
    pub pre_gain_db: f64,
    pub breakpoints: Vec<f64>,
    pub banks: Vec<VarEqBankConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DspStageConfig {
    Route(RouteConfig),
    Norm(NormConfig),
    VirtBass(VirtBassConfig),
    ToneBank(ToneBankConfig),
    Xtc(XtcConfig),
    VarEq(VarEqConfig),
    VolumeTaper(VolumeTaperConfig),
    MbComp(MultibandCompConfig),
    ControlFreak(ControlFreakConfig),
    Matrix(MatrixConfig),
    Delay(DelayConfig),
    Gain(GainConfig),
    Buzz(BuzzConfig),
    LowFlow(LowFlowConfig),
    LsmResonators {
        configs: Vec<ResonanceBiquadConfig>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormConfig {
    pub lookahead_samples: usize,
    pub sidechain_hpf_hz: f64,
    pub target_lkfs: f64,
    pub max_gain_db: f64,
    pub upwards_range_db: f64,
    pub downwards_range_db: f64,
    #[serde(default = "default_expected_reset")]
    pub expected_reset_lkfs: f64,
    #[serde(default = "default_algo_v3")]
    pub algo_version: u32,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
    #[serde(default)]
    pub use_downward_ratio: bool,
    #[serde(default)]
    pub downward_ratio: f64,
    #[serde(default)]
    pub sidechain_lpf_hz: f64,
}

fn default_expected_reset() -> f64 {
    -18.0
}

fn default_algo_v3() -> u32 {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VirtBassConfig {
    pub crossover_hz: f64,
    pub crossover_order: f64,
    pub wet_high_hz: f64,
    #[serde(default = "default_vb_ord")]
    pub wet_lo_order: f64,
    #[serde(default = "default_vb_ord")]
    pub wet_hi_order: f64,
    pub harmonic_gain_db: f64,
    pub low_end_blend_db: f64,
    pub alc_enabled: bool,
    pub nld_type: u32,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
}

fn default_vb_ord() -> f64 {
    4.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneFilterType {
    BandShelf,
    Peaking,
    FirstOrderShelf,
    HighShelf,
    LowShelf,
    LowPass,
    HighPass,
    ResonantHighPass,
    Tilt,
    ScalarGain,
    DynamicPeaking,
    DynamicLowShelf,
    DynamicHighShelf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeMorphPoint {
    pub mvsc: f64,
    pub gain_db: f64,
    pub freq_hz: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneSlotConfig {
    pub filter_type: ToneFilterType,
    pub channel_mask: u32,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
    pub order: f64,
    #[serde(default)]
    pub threshold_db: Option<f64>,
    #[serde(default)]
    pub attack_ms: Option<f64>,
    #[serde(default)]
    pub release_ms: Option<f64>,
    /// Explicit per-dynamic-slot attack/release detector enable (`AUToneMeister` param `618 + 3*k`).
    /// When `None`, defaults to `attack_ms.is_some()`.
    #[serde(default)]
    pub enable_ar: Option<bool>,
    #[serde(default)]
    pub morph_points: Vec<VolumeMorphPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToneBankConfig {
    #[serde(default)]
    pub phase_flip_mask: u32,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
    /// When true, slot `morph_points[*].mvsc` values are keyed in volume-taper dB rather than `[0, 1]`.
    #[serde(default)]
    pub morph_from_taper_db: bool,
    pub slots: Vec<ToneSlotConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct XtcConfig {
    pub speaker_spacing_cm: f64,
    pub listening_distance_cm: f64,
    pub opening_angle_deg: f64,
    pub group_delay_percent: f64,
    pub wet_mix_percent: f64,
    /// Optional symmetric 2x2 FIR taps (`h_same = H_LL = H_RR`, `h_cross = H_LR = H_RL`).
    #[serde(default)]
    pub h_same: Vec<f32>,
    #[serde(default)]
    pub h_cross: Vec<f32>,
    /// Optional initial-preset 95-tap FIRs for bit-exact macOS startup crossfade parity.
    #[serde(default)]
    pub h_same_old: Vec<f32>,
    #[serde(default)]
    pub h_cross_old: Vec<f32>,
    /// Startup crossfade duration in ms (`0.0` = steady-state only; `100.0` = macOS default).
    #[serde(default)]
    pub crossfade_ms: f32,
    /// When true, also emulate macOS's post-init BypassMode second crossfade.
    #[serde(default)]
    pub dual_crossfade: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeTaperConfig {
    /// Uniform grid points `i / (len - 1)` in dB (17 points on macOS).
    pub curve_db: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompBandConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub bypassed: bool,
    #[serde(default)]
    pub muted: bool,
    pub input_gain_db: f64,
    pub makeup_gain_db: f64,
    pub threshold_db: f64,
    pub ratio: f64,
    #[serde(default = "default_dn_range")]
    pub max_cut_db: f64,
    pub knee_db: f64,
    #[serde(default)]
    pub det_offset_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    #[serde(default = "default_up_thresh")]
    pub up_threshold_db: f64,
    #[serde(default = "default_ratio_one")]
    pub up_ratio: f64,
    #[serde(default)]
    pub up_max_boost_db: f64,
    #[serde(default = "default_exp_thresh")]
    pub exp_threshold_db: f64,
    /// Optional volume-automated downward threshold breakpoints `[taper_db, threshold_db]`.
    #[serde(default)]
    pub auto_thresholds_db: Vec<[f64; 2]>,
    /// Optional per-band saturation enable override (`mstk` PIDs `71, 73, 75, 77`).
    #[serde(default)]
    pub saturation_enabled: Option<bool>,
    /// Optional per-band saturation flavor override (`mstk` PIDs `72, 74, 76, 78`).
    #[serde(default)]
    pub saturation_flavor: Option<u32>,
}

fn default_dn_range() -> f64 {
    -24.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultibandCompConfig {
    pub input_gain_db: f64,
    pub output_gain_db: f64,
    #[serde(default = "default_true")]
    pub bandwidth_comp: bool,
    #[serde(default = "default_algo_v3")]
    pub algo_version: u32,
    pub crossover_hz: Vec<f64>,
    #[serde(default = "default_xover_orders")]
    pub crossover_orders: [f64; 3],
    /// Enable per-band sidechain overshoot peaking compensation (`ovs=1` on AID37).
    #[serde(default = "default_true")]
    pub overshoot_comp: bool,
    /// Enable output odd-cubic saturation stage (`sat=1` on AID37).
    #[serde(default = "default_true")]
    pub saturation_enabled: bool,
    #[serde(default = "default_sat_flavor")]
    pub saturation_flavor: u32,
    #[serde(default = "default_comp_max_sat")]
    pub max_saturation_db: f64,
    pub bands: Vec<CompBandConfig>,
}

fn default_comp_max_sat() -> f64 {
    0.5
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlFreakConfig {
    pub channel_mask: u32,
    pub lookahead_samples: usize,
    pub limiter_threshold_db: f64,
    pub release_ms: f64,
    pub oversampling_mode: u32,
    pub saturation_enabled: bool,
    #[serde(default = "default_sat_flavor")]
    pub saturation_flavor: u32,
    pub max_saturation_db: f64,
    #[serde(default)]
    pub input_gain_db: f64,
    #[serde(default)]
    pub output_gain_db: f64,
    /// Enable 4x polyphase true-peak detection (`TP=1` on AID37).
    #[serde(default = "default_true")]
    pub true_peak: bool,
    /// Pre/post saturator peaking de-esser boost/cut in dB (`12.0` on AID37 HF, `0.0` on LF).
    #[serde(default)]
    pub de_esser_db: f64,
    #[serde(default = "default_de_esser_hz")]
    pub de_esser_hz: f64,
    #[serde(default = "default_one")]
    pub de_esser_q: f64,
    #[serde(default = "default_true")]
    pub limiter_enabled: bool,
}

fn default_de_esser_hz() -> f64 {
    10_000.0
}

fn default_sat_flavor() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResonanceBiquadConfig {
    pub channel_mask: u32,
    pub delay_samples: usize,
    pub b: [f64; 3],
    pub a: [f64; 3],
}

// ---------------------------------------------------------------------------
// Driver classification & validation helpers
// ---------------------------------------------------------------------------

/// Acoustic transducer role derived from a driver or ALSA control name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverRole {
    Woofer,
    Tweeter,
}

impl DriverRole {
    /// Classify a configured driver name (`t_*`, `lt`, `rt`, `*tweeter*` -> `Tweeter`).
    pub fn from_name(name: &str) -> Self {
        let lc = name.to_ascii_lowercase();
        if lc.starts_with("t_") || lc == "lt" || lc == "rt" || lc.contains("tweeter") {
            Self::Tweeter
        } else {
            Self::Woofer
        }
    }

    /// Classify an ALSA kcontrol or `"Speaker Channel Map"` label (`None` if unlabelled).
    pub fn from_alsa_label(label: &str) -> Option<Self> {
        let lc = label.to_ascii_lowercase();
        if lc.contains("tweeter") {
            Some(Self::Tweeter)
        } else if lc.contains("woofer") {
            Some(Self::Woofer)
        } else {
            None
        }
    }
}

/// Stereo side derived from a driver or ALSA control name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelSide {
    Left,
    Right,
    Unassigned,
}

impl ChannelSide {
    /// Classify a configured driver name (`l`, `lw`, `lt`, `*_l*`, `*left*` vs right).
    pub fn from_name(name: &str) -> Self {
        let lc = name.to_ascii_lowercase();
        let left =
            lc == "l" || lc == "lw" || lc == "lt" || lc.contains("_l") || lc.contains("left");
        let right =
            lc == "r" || lc == "rw" || lc == "rt" || lc.contains("_r") || lc.contains("right");
        match (left, right) {
            (true, false) => Self::Left,
            (false, true) => Self::Right,
            _ => Self::Unassigned,
        }
    }

    /// Classify an ALSA kcontrol or `"Speaker Channel Map"` label.
    pub fn from_alsa_label(label: &str) -> Self {
        let lc = label.to_ascii_lowercase();
        match (lc.contains("left"), lc.contains("right")) {
            (true, false) => Self::Left,
            (false, true) => Self::Right,
            _ => Self::Unassigned,
        }
    }

    /// Returns true if both sides are assigned and opposite (`Left` vs `Right`).
    pub fn conflicts_with(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Left, Self::Right) | (Self::Right, Self::Left)
        )
    }
}

fn invalid_param(field: impl Into<String>, detail: impl Into<String>) -> ConfigError {
    ConfigError::InvalidParam {
        field: field.into(),
        detail: detail.into(),
    }
}

fn check_finite(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() {
        return Err(invalid_param(field, format!("must be finite, got {v}")));
    }
    Ok(())
}

fn check_finite_pos(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(invalid_param(
            field,
            format!("must be finite and > 0, got {v}"),
        ));
    }
    Ok(())
}

fn check_finite_nonneg(field: impl Into<String>, v: f64) -> Result<(), ConfigError> {
    if !v.is_finite() || v < 0.0 {
        return Err(invalid_param(
            field,
            format!("must be finite and >= 0, got {v}"),
        ));
    }
    Ok(())
}

fn check_finite_range(
    field: impl Into<String>,
    v: f64,
    lo: f64,
    hi: f64,
) -> Result<(), ConfigError> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(invalid_param(
            field,
            format!("must be finite in {lo}..={hi}, got {v}"),
        ));
    }
    Ok(())
}

fn check_usize_range(
    field: impl Into<String>,
    v: usize,
    lo: usize,
    hi: usize,
) -> Result<(), ConfigError> {
    if v < lo || v > hi {
        return Err(invalid_param(
            field,
            format!("must be in {lo}..={hi}, got {v}"),
        ));
    }
    Ok(())
}

impl DriverSafetySpec {
    pub fn role(&self) -> DriverRole {
        DriverRole::from_name(&self.name)
    }

    pub fn side(&self) -> ChannelSide {
        ChannelSide::from_name(&self.name)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let f = |sub: &str| format!("{}.{sub}", self.name);
        check_finite_pos(f("thermal.r_coil_k_per_w"), self.thermal.r_coil_k_per_w)?;
        check_finite_pos(f("thermal.tau_coil_s"), self.thermal.tau_coil_s)?;
        check_finite_pos(f("thermal.r_magnet_k_per_w"), self.thermal.r_magnet_k_per_w)?;
        check_finite_pos(f("thermal.tau_magnet_s"), self.thermal.tau_magnet_s)?;
        check_finite_pos(f("thermal.alpha_20c"), self.thermal.alpha_20c)?;
        check_finite_pos(f("mechanical.rdc_ohms"), self.mechanical.rdc_ohms)?;
        check_finite_pos(f("mechanical.bl_tm"), self.mechanical.bl_tm)?;
        check_finite_pos(f("mechanical.mms_kg"), self.mechanical.mms_kg)?;
        check_finite_pos(f("mechanical.rms_kg_per_s"), self.mechanical.rms_kg_per_s)?;
        check_finite_pos(f("mechanical.kms_n_per_m"), self.mechanical.kms_n_per_m)?;
        check_finite_pos(f("mechanical.x_max_m"), self.mechanical.x_max_m)?;
        check_finite_pos(f("mechanical.amplitude_limit"), self.mechanical.amplitude_limit)?;
        if self.mechanical.amplitude_limit > 1.0 {
            return Err(invalid_param(
                f("mechanical.amplitude_limit"),
                format!("must be <= 1.0, got {}", self.mechanical.amplitude_limit),
            ));
        }
        if !self.mechanical.control_sample_peak {
            return Err(invalid_param(
                f("mechanical.control_sample_peak"),
                "sample peak protection must be enabled",
            ));
        }
        check_finite_nonneg(
            f("mechanical.velocity_limit_m_s"),
            self.mechanical.velocity_limit_m_s,
        )?;
        if self.mechanical.control_velocity && self.mechanical.velocity_limit_m_s <= 0.0 {
            return Err(invalid_param(
                f("mechanical.velocity_limit_m_s"),
                format!(
                    "must be > 0 when control_velocity=true, got {}",
                    self.mechanical.velocity_limit_m_s
                ),
            ));
        }
        if let Some(mask) = &self.mechanical.velocity_masking {
            let valid = mask
                .velocity_limits_m_s
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
                && mask.mask_energy_db.iter().all(|e| e.is_finite())
                && mask.mask_energy_db.windows(2).all(|w| w[0] <= w[1])
                && mask.mask_band_hz[0].is_finite()
                && mask.mask_band_hz[1].is_finite()
                && mask.mask_band_hz[0] > 0.0
                && mask.mask_band_hz[1] > mask.mask_band_hz[0]
                && mask.mask_attack_s.is_finite()
                && mask.mask_attack_s > 0.0
                && mask.mask_release_s.is_finite()
                && mask.mask_release_s > 0.0
                && mask.spl_offset_db.is_finite()
                && mask.mask_attack_fast_s.is_finite()
                && mask.mask_attack_fast_s > 0.0
                && mask.mask_attack_range_db.is_finite()
                && mask.mask_attack_range_db > 0.0
                && mask.tweeter_ir.len() <= 1024
                && mask.tweeter_ir.iter().all(|v| v.is_finite());
            if !valid {
                return Err(invalid_param(
                    f("mechanical.velocity_masking"),
                    "invalid velocity_masking parameters",
                ));
            }
        }
        check_finite_nonneg(f("mechanical.pilot_headroom"), self.mechanical.pilot_headroom)?;
        check_finite_nonneg(
            f("mechanical.max_velocity_attenuation_db"),
            self.mechanical.max_velocity_attenuation_db,
        )?;
        for (k, &hz) in self.mechanical.velocity_band_hz.iter().enumerate() {
            check_finite_pos(format!("{}.mechanical.velocity_band_hz[{k}]", self.name), hz)?;
        }
        if self.mechanical.velocity_band_hz[0] >= self.mechanical.velocity_band_hz[1] {
            return Err(invalid_param(
                f("mechanical.velocity_band_hz"),
                "low edge must be < high edge",
            ));
        }
        check_finite_pos(
            f("mechanical.displacement_band_hz"),
            self.mechanical.displacement_band_hz,
        )?;
        if let Some(bc) = self.mechanical.band_centers_hz
            && (!bc.iter().all(|v| v.is_finite() && *v > 0.0)
                || !bc.windows(2).all(|w| w[0] < w[1]))
        {
            return Err(invalid_param(
                f("mechanical.band_centers_hz"),
                "must be strictly increasing positive finite frequencies",
            ));
        }
        check_finite_pos(f("amp.volts_full_scale"), self.amp.volts_full_scale)?;
        check_finite_pos(f("amp.r_min_ohms"), self.amp.r_min_ohms)?;
        if let Some(v) = self.amp.vi_v_full_scale {
            check_finite_pos(f("amp.vi_v_full_scale"), v)?;
        }
        if let Some(i) = self.amp.vi_i_full_scale {
            check_finite_pos(f("amp.vi_i_full_scale"), i)?;
        }

        check_finite_range(f("thermal.ambient_c"), self.thermal.ambient_c, 0.0, 85.0)?;
        check_finite(f("thermal.soft_limit_c"), self.thermal.soft_limit_c)?;
        check_finite_range(f("thermal.hard_limit_c"), self.thermal.hard_limit_c, 0.0, 180.0)?;
        if self.thermal.soft_limit_c <= self.thermal.ambient_c
            || self.thermal.hard_limit_c <= self.thermal.soft_limit_c
        {
            return Err(invalid_param(
                f("thermal.limits"),
                format!(
                    "must satisfy ambient ({}) < soft ({}) < hard ({})",
                    self.thermal.ambient_c, self.thermal.soft_limit_c, self.thermal.hard_limit_c
                ),
            ));
        }
        check_finite_nonneg(f("thermal.parasitic_r_ohms"), self.thermal.parasitic_r_ohms)?;
        let cb = &self.calibration_bounds;
        check_finite_pos(f("calibration_bounds.default_r_ref_ohms"), cb.default_r_ref_ohms)?;
        check_finite_pos(f("calibration_bounds.r_min_ohms"), cb.r_min_ohms)?;
        check_finite_pos(f("calibration_bounds.r_max_ohms"), cb.r_max_ohms)?;
        check_finite(f("calibration_bounds.t_min_c"), cb.t_min_c)?;
        check_finite(f("calibration_bounds.t_max_c"), cb.t_max_c)?;
        check_finite(f("calibration_bounds.default_t_ref_c"), cb.default_t_ref_c)?;
        check_finite_nonneg(
            f("calibration_bounds.uncalibrated_margin_c"),
            cb.uncalibrated_margin_c,
        )?;
        if cb.r_min_ohms > cb.r_max_ohms || cb.t_min_c > cb.t_max_c {
            return Err(invalid_param(
                f("calibration_bounds"),
                "r_min_ohms <= r_max_ohms and t_min_c <= t_max_c required",
            ));
        }
        if 1.0 + self.thermal.alpha_20c * (cb.t_min_c - 20.0) <= 0.1
            || 1.0 + self.thermal.alpha_20c * (cb.default_t_ref_c - 20.0) <= 0.1
        {
            return Err(invalid_param(
                f("calibration_bounds.t_min_c"),
                "alpha_20c temperature scaling must remain strictly positive",
            ));
        }
        Ok(())
    }

    /// Returns validated `(r_ref_ohms, t_ref_c, calibrated)` for this driver.
    pub fn effective_calibration(&self) -> (f64, f64, bool) {
        let b = &self.calibration_bounds;
        if let Some(cal) = self.unit_calibration
            && cal.r_ref_ohms.is_finite()
            && cal.t_ref_c.is_finite()
            && (b.r_min_ohms..=b.r_max_ohms).contains(&cal.r_ref_ohms)
            && (b.t_min_c..=b.t_max_c).contains(&cal.t_ref_c)
        {
            return (cal.r_ref_ohms, cal.t_ref_c, true);
        }
        (b.default_r_ref_ohms, b.default_t_ref_c, false)
    }

    /// Effective thermal limits accounting for uncalibrated safety margin.
    pub fn effective_limits_c(&self) -> (f64, f64) {
        let (_, _, calibrated) = self.effective_calibration();
        let margin = if !calibrated {
            match self.amp.sense_mode {
                SenseMode::ClosedLoop => self.calibration_bounds.uncalibrated_margin_c.max(0.0),
                // Open-loop boards without per-unit spts still keep conservative headroom
                // when the config expects spts calibration or specifies an uncalibrated margin.
                SenseMode::OpenLoop => {
                    if self.spts_key.is_some() {
                        (0.2 * self.calibration_bounds.uncalibrated_margin_c).clamp(0.0, 10.0)
                    } else {
                        0.0
                    }
                }
            }
        } else {
            0.0
        };
        let eff_ambient = self
            .thermal
            .ambient_c
            .max(crate::thermal::MIN_WORST_CASE_AMBIENT_C);
        let hard = (self.thermal.hard_limit_c - margin).max(eff_ambient + 5.0);
        let soft = (self.thermal.soft_limit_c - margin)
            .max(eff_ambient + 2.0)
            .min(hard - 1.0);
        (soft, hard)
    }
}

fn validate_biquad_poles(field: &str, a: [f64; 3]) -> Result<(), ConfigError> {
    let a0 = a[0];
    if !a0.is_finite() || a0.abs() < 1e-12 {
        return Err(ConfigError::InvalidParam {
            field: format!("{field}[0]"),
            detail: "must be finite and non-zero".to_string(),
        });
    }
    let a1 = a[1] / a0;
    let a2 = a[2] / a0;
    if !a1.is_finite() || !a2.is_finite() || a2.abs() >= 1.0 || a1.abs() >= 1.0 + a2 {
        return Err(ConfigError::InvalidParam {
            field: field.to_string(),
            detail: format!("unstable biquad poles (a1={a1}, a2={a2})"),
        });
    }
    Ok(())
}

impl DeviceConfig {
    /// Trace per-channel high-pass filter protection (`freq_hz >= min_hz`) through
    /// `dsp.stages` (propagating through `Route` and `Matrix` stages). An output channel
    /// is marked true iff every non-zero signal path feeding it has passed an active
    /// `HighPass` or `ResonantHighPass` slot at or above `min_hz`.
    pub fn dsp_hpf_channel_mask(&self, min_hz: f64) -> Vec<bool> {
        let mut hpf = vec![false; self.input_channels];
        for st in &self.dsp.stages {
            match st {
                DspStageConfig::Route(r) => {
                    let mut next = Vec::with_capacity(r.outputs.len());
                    for taps in &r.outputs {
                        let mut has_active = false;
                        let mut all_hpf = true;
                        for tap in taps {
                            if tap.gain.abs() > 1e-12 {
                                has_active = true;
                                if !hpf.get(tap.src).copied().unwrap_or(false) {
                                    all_hpf = false;
                                }
                            }
                        }
                        next.push(!has_active || all_hpf);
                    }
                    hpf = next;
                }
                DspStageConfig::Matrix(m) => {
                    let mut next = Vec::with_capacity(m.matrix.len());
                    for row in &m.matrix {
                        let mut has_active = false;
                        let mut all_hpf = true;
                        for (src, &g) in row.iter().enumerate() {
                            if g.abs() > 1e-12 {
                                has_active = true;
                                if !hpf.get(src).copied().unwrap_or(false) {
                                    all_hpf = false;
                                }
                            }
                        }
                        next.push(!has_active || all_hpf);
                    }
                    hpf = next;
                }
                DspStageConfig::ToneBank(tb) => {
                    for sl in &tb.slots {
                        if matches!(
                            sl.filter_type,
                            ToneFilterType::HighPass | ToneFilterType::ResonantHighPass
                        ) && sl.freq_hz.is_finite()
                            && sl.freq_hz >= min_hz
                        {
                            for (ch, flag) in hpf.iter_mut().enumerate() {
                                if ch < 32 && (sl.channel_mask & (1u32 << ch)) != 0 {
                                    *flag = true;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        hpf
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.schema_version != CONFIG_SCHEMA_VERSION {
            return Err(ConfigError::UnsupportedSchema(self.schema_version));
        }
        if !(8_000..=384_000).contains(&self.sample_rate_hz) {
            return Err(invalid_param(
                "sample_rate_hz",
                format!("must be in 8000..=384000, got {}", self.sample_rate_hz),
            ));
        }
        check_usize_range("input_channels", self.input_channels, 1, 32)?;
        check_usize_range("output_channels", self.output_channels, 1, 32)?;
        check_usize_range(
            "safety.lookahead_samples",
            self.safety.lookahead_samples,
            1,
            1024,
        )?;
        check_finite_range(
            "safety.fast_attack_ms",
            self.safety.fast_attack_ms,
            0.0,
            5.0,
        )?;
        check_finite_nonneg("safety.fast_release_ms", self.safety.fast_release_ms)?;
        check_finite_nonneg("safety.thermal_release_ms", self.safety.thermal_release_ms)?;

        if let Some(pr) = &self.safety.power_rail {
            check_finite_nonneg(
                "safety.power_rail.max_attenuation_db",
                pr.max_attenuation_db,
            )?;
            for k in 0..4 {
                check_finite_pos(format!("safety.power_rail[{k}].time_scales_s"), pr.time_scales_s[k])?;
                check_finite_pos(format!("safety.power_rail[{k}].hard_limits_w"), pr.hard_limits_w[k])?;
            }
            check_finite_pos(
                "safety.power_rail.low_rail_power_ratio",
                pr.low_rail_power_ratio,
            )?;
            check_finite_nonneg(
                "safety.power_rail.low_rail_idle_power_w",
                pr.low_rail_idle_power_w,
            )?;
        }
        if self.dsp.stages.is_empty() {
            return Err(invalid_param(
                "dsp.stages",
                "must not be empty (refusing full-band passthrough)",
            ));
        }
        let mut cur_ch = self.input_channels;
        for (idx, st) in self.dsp.stages.iter().enumerate() {
            match st {
                DspStageConfig::Route(r) => {
                    check_usize_range(format!("dsp.stages[{idx}].outputs"), r.outputs.len(), 1, 32)?;
                    for (oc, taps) in r.outputs.iter().enumerate() {
                        for tap in taps {
                            if tap.src >= cur_ch || !tap.gain.is_finite() {
                                return Err(invalid_param(
                                    format!("dsp.stages[{idx}].outputs[{oc}]"),
                                    format!(
                                        "invalid tap src={} (cur_ch={}) gain={}",
                                        tap.src, cur_ch, tap.gain
                                    ),
                                ));
                            }
                        }
                    }
                    cur_ch = r.outputs.len();
                }
                DspStageConfig::Matrix(m) => {
                    check_usize_range(format!("dsp.stages[{idx}].matrix"), m.matrix.len(), 1, 32)?;
                    for (r_idx, row) in m.matrix.iter().enumerate() {
                        if row.len() != cur_ch || row.iter().any(|v| !v.is_finite()) {
                            return Err(invalid_param(
                                format!("dsp.stages[{idx}].matrix[{r_idx}]"),
                                format!(
                                    "row length {} does not match cur_ch {} or has non-finite value",
                                    row.len(),
                                    cur_ch
                                ),
                            ));
                        }
                    }
                    cur_ch = m.matrix.len();
                }
                DspStageConfig::Xtc(_) if cur_ch != 2 => {
                    return Err(invalid_param(
                        format!("dsp.stages[{idx}]"),
                        format!("Xtc requires 2 channels, got {cur_ch}"),
                    ));
                }
                DspStageConfig::VarEq(v) => {
                    if v.banks.is_empty() || !v.pre_gain_db.is_finite() {
                        return Err(invalid_param(
                            format!("dsp.stages[{idx}]"),
                            "VarEq requires non-empty banks and finite pre_gain_db",
                        ));
                    }
                }
                DspStageConfig::Gain(g) => {
                    check_finite(format!("dsp.stages[{idx}].gain_db"), g.gain_db)?;
                }
                DspStageConfig::MbComp(mc) => {
                    let nyq = 0.49 * (self.sample_rate_hz as f64);
                    for (ci, &hz) in mc.crossover_hz.iter().enumerate() {
                        check_finite_range(
                            format!("dsp.stages[{idx}].crossover_hz[{ci}]"),
                            hz,
                            1.0,
                            nyq,
                        )?;
                    }
                }
                DspStageConfig::LsmResonators { configs } => {
                    for (r_idx, rc) in configs.iter().enumerate() {
                        if !rc.b.iter().all(|v| v.is_finite()) {
                            return Err(invalid_param(
                                format!("dsp.stages[{idx}].configs[{r_idx}].b"),
                                "numerator coefficients must be finite",
                            ));
                        }
                        validate_biquad_poles(
                            &format!("dsp.stages[{idx}].configs[{r_idx}].a"),
                            rc.a,
                        )?;
                    }
                }
                _ => {}
            }
        }
        if cur_ch != self.output_channels {
            return Err(invalid_param(
                "dsp.stages",
                format!(
                    "final stage channel count {cur_ch} does not match output_channels {}",
                    self.output_channels
                ),
            ));
        }
        if self.safety.drivers.len() != self.output_channels {
            return Err(invalid_param(
                "safety.drivers",
                format!(
                    "expected {} drivers matching output_channels, got {}",
                    self.output_channels,
                    self.safety.drivers.len()
                ),
            ));
        }
        let hpf200 = self.dsp_hpf_channel_mask(200.0);
        let mut seen_names = std::collections::HashSet::with_capacity(self.safety.drivers.len());
        for (idx, d) in self.safety.drivers.iter().enumerate() {
            if !seen_names.insert(d.name.as_str()) {
                return Err(invalid_param(
                    "safety.drivers",
                    format!("duplicate driver name '{}'", d.name),
                ));
            }
            d.validate()?;
            if let Some(mask) = &d.mechanical.velocity_masking
                && mask.source_channel >= self.output_channels
            {
                return Err(invalid_param(
                    format!("{}.mechanical.velocity_masking.source_channel", d.name),
                    format!(
                        "source_channel {} out of range (output_channels={})",
                        mask.source_channel, self.output_channels
                    ),
                ));
            }
            if d.role() == DriverRole::Tweeter && !hpf200.get(idx).copied().unwrap_or(false) {
                return Err(invalid_param(
                    format!("{}.dsp.hpf", d.name),
                    format!(
                        "tweeter channel {idx} lacks an active >=200 Hz high-pass filter in dsp.stages"
                    ),
                ));
            }
            check_finite_nonneg(format!("{}.thermal.headroom_c", d.name), d.thermal.headroom_c)?;
            check_finite_pos(
                format!("{}.thermal.slow_release_s", d.name),
                d.thermal.slow_release_s,
            )?;
        }
        Ok(())
    }

    /// Bind J715 SpTS by position and retain Gravity key lookup on other boards.
    pub fn apply_spts(&mut self, records: &[SptsRecord]) {
        // Aurora 25e529438909bcc5: SpTS record c describes unit c. The
        // factory FourCC describes provenance, never a channel permutation.
        // Discard the *whole* calibration on a count mismatch. J715 startup
        // rejects any driver with no valid on-unit calibration.
        if self.acoustic_id == 38 {
            let complete = self.safety.drivers.len() == 6 && records.len() == 6;
            for (index, driver) in self.safety.drivers.iter_mut().enumerate() {
                driver.unit_calibration = complete.then(|| UnitCalibration {
                    r_ref_ohms: records[index].r_ref_ohms,
                    t_ref_c: records[index].t_ref_c,
                });
            }
            return;
        }
        let by_name: HashMap<&str, &SptsRecord> =
            records.iter().map(|r| (r.name.as_str(), r)).collect();
        for d in &mut self.safety.drivers {
            if let Some(key) = d.spts_key.as_deref()
                && let Some(rec) = by_name.get(key)
            {
                d.unit_calibration = Some(UnitCalibration {
                    r_ref_ohms: rec.r_ref_ohms,
                    t_ref_c: rec.t_ref_c,
                });
            }
        }
    }
}

/// Compute lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Load a JSON config from `path`, strictly verify its SHA-256 against `allowlist`,
/// verify it matches `hw`, validate all parameters, and merge per-unit ADT `spts`.
pub fn load_and_verify_config(
    path: &Path,
    hw: &HardwareIdentity,
    allowlist: &[ExpectedHashEntry],
) -> Result<DeviceConfig, ConfigError> {
    let has_vendor_entries = allowlist
        .iter()
        .any(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_some());
    let has_generic_entry = allowlist
        .iter()
        .any(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_none());

    // Refuse silent generic fallback when an acoustic_id has distinct vendor-specific
    // configs and no generic (speaker_id: None) allowlist entry.
    if hw.speaker_id.is_none() && has_vendor_entries && !has_generic_entry {
        return Err(ConfigError::MissingSpeakerId {
            acoustic_id: hw.acoustic_id,
        });
    }

    if !path.exists() {
        return Err(ConfigError::MissingFile(path.to_path_buf()));
    }
    let bytes = fs::read(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;

    // Look up exact (acoustic_id, speaker_id). Never silently downgrade a known multi-vendor
    // speaker_id to a generic entry; only fall back to `speaker_id: None` when the board has
    // no vendor-specific allowlist entries at all (single-tuning boards such as AID37/J713
    // whose ADT still exposes a hardware `apple,speaker-id`).
    let entry = if hw.speaker_id.is_some() {
        allowlist
            .iter()
            .find(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id == hw.speaker_id)
            .or_else(|| {
                if !has_vendor_entries {
                    allowlist
                        .iter()
                        .find(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_none())
                } else {
                    None
                }
            })
    } else {
        allowlist
            .iter()
            .find(|e| e.acoustic_id == hw.acoustic_id && e.speaker_id.is_none())
    }
    .ok_or(ConfigError::UnknownBoard {
        acoustic_id: hw.acoustic_id,
        speaker_id: hw.speaker_id,
    })?;

    let actual = sha256_hex(&bytes);
    let matched = entry
        .sha256_allowlist
        .iter()
        .any(|exp| exp.eq_ignore_ascii_case(&actual));
    if !matched {
        return Err(ConfigError::HashMismatch {
            path: path.to_path_buf(),
            actual,
            expected: entry
                .sha256_allowlist
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        });
    }

    let mut cfg: DeviceConfig = serde_json::from_slice(&bytes).map_err(|source| ConfigError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    if cfg.acoustic_id != hw.acoustic_id {
        return Err(ConfigError::AcousticIdMismatch {
            config_id: cfg.acoustic_id,
            hw_id: hw.acoustic_id,
        });
    }
    if cfg.speaker_id != entry.speaker_id {
        return Err(ConfigError::InvalidParam {
            field: "speaker_id".to_string(),
            detail: format!(
                "config speaker_id {:?} does not match expected allowlist speaker_id {:?} (hardware speaker_id {:?})",
                cfg.speaker_id, entry.speaker_id, hw.speaker_id
            ),
        });
    }
    cfg.validate()?;
    cfg.apply_spts(&hw.spts);
    Ok(cfg)
}
