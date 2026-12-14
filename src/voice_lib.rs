// SPDX-License-Identifier: GPL-2.0-or-later
//! Only Gravity's upstream program filter. This target has no ALSA, IPC,
//! process, kernel lease, routing or service activation modules.
#![cfg(all(feature = "sgv2-voicing", not(test)))]
#![allow(dead_code)]
mod config;
mod dsp;
mod excursion;
mod lsm_mech;
mod primitives;
mod safety;
mod thermal;
mod voicing;
