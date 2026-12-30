// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Progressive High 10 Profile (ITU-T H.264 A.2.5 / A.2.8) decoder conformance tests.
//!
//! Covers:
//! - Committed `libx264`-encoded High 10 bitstreams verified bit-for-bit against
//!   `libavcodec`'s raw `yuv420p10le` output across PerNal, PerAu, NoDelay, and
//!   multithreaded (`threads = 1, 2, 4`) decoding.
//! - Synthetic High 10 edge-case bitstreams (verified against `libavcodec` + ITU-T H.264):
//!   9-bit (`videoFormatI009`), 10-bit monochrome (`chroma_format_idc = 0`) with even and
//!   odd cropping and weighted P-slice, 10-bit CAVLC & CABAC `I_PCM` with engine re-sync,
//!   normative Clause 8.7.2 `I_PCM` deblocking, split Cb/Cr QP offsets, CAVLC `level_prefix >= 18`
//!   and CABAC EG0 levels (`> u16::MAX`) at `SliceQPY = -12` (`QP'Y = 0`), explicit B-slice
//!   weighted biprediction (`weighted_bipred_idc = 1`) with odd offset sum, and High 10 Intra
//!   (`constraint_set3_flag = 1`).
//! - Clean rejection of out-of-scope High 10 SPS variants (asymmetric bit depths,
//!   >10-bit, 4:2:2/4:4:4, interlaced/MBAFF, and `qpprime_y_zero_transform_bypass_flag`).
//! - Optional `#[ignore]` ITU-T H.264.1 High 10 external conformance vectors.

#[path = "common/mod.rs"]
mod common;

use common::{FeedMode, Sha1Hasher, assert_stream_in_mode};
use openh264rs::api::codec_api::*;
use std::path::{Path, PathBuf};

#[derive(Copy, Clone)]
struct VectorRow {
    file: &'static str,
    frames: usize,
    sha1: &'static str,
}

/// Small `libx264`-encoded Progressive High 10 (`profile_idc == 110`, 10-bit 4:2:0)
/// bitstreams committed in `tests/data/`.
///
/// Reference SHA-1 digests are computed from `libavcodec` raw `yuv420p10le` output:
/// ```sh
/// ffmpeg -hide_banner -v error -f h264 -i <file> -fps_mode passthrough \
///   -f rawvideo -pix_fmt yuv420p10le - | sha1sum
/// ```
const COMMITTED_HIGH10_VECTORS: [VectorRow; 7] = [
    // High 10 CABAC, 8x8 transform, hierarchical B-pyramid, multi-ref L0/L1, spatial direct.
    VectorRow {
        file: "high10_cabac_bpyramid_176x144.264",
        frames: 16,
        sha1: "f2671b6e9be157f31df1efead8c049ae2414cce1",
    },
    // High 10 CABAC, JVT custom scaling matrices, QP=10 (negative SliceQPY = -2), strict B-pyramid
    // with MMCO, temporal direct B-slices, and open-GOP non-IDR I-slice.
    VectorRow {
        file: "high10_cabac_cqm_lowqp_128x96.264",
        frames: 8,
        sha1: "be731c2f26bfca1406ecd1548042212f770b2cd3",
    },
    // High 10 CABAC, QP=1 (SliceQPY = -11, deep negative QP), B-frames, temporal direct.
    VectorRow {
        file: "high10_cabac_verylowqp_96x80.264",
        frames: 6,
        sha1: "e4619ccea7d4c7a2311dba0ba04e03f10d807c0f",
    },
    // High 10 CABAC, explicit P-slice weighted prediction (weightp=2) and implicit B-slice
    // weighted biprediction (weightb=1) on fade-in/fade-out, custom deblock (-3, 3),
    // chroma_qp_index_offset=+6, constrained_intra=1, AUD.
    VectorRow {
        file: "high10_cabac_weight_fade_176x144.264",
        frames: 16,
        sha1: "83c25bbc77eea8fd09e2d343929b9ad78a7ea277",
    },
    // High 10 CAVLC, QP=2 (SliceQPY = -10) exercising large CAVLC level_prefix values and
    // negative-QP deblocking.
    VectorRow {
        file: "high10_cavlc_lowqp_96x80.264",
        frames: 6,
        sha1: "180a722968d8fcda8503164323c78d8e5a0926d7",
    },
    // High 10 CAVLC, 8x8 transform, JVT scaling matrices, explicit weighted P + implicit weighted
    // B on fade, 4 slices/frame, all MB/sub-MB partitions, B-pyramid.
    VectorRow {
        file: "high10_cavlc_weight_cqm_176x144.264",
        frames: 16,
        sha1: "b84673f53b54d9e9a893f81253320c96da6eb3da",
    },
    // High 10 CABAC, non-mod16 cropping (176x144 -> 174x142), partitions=all, mixed-refs=1,
    // high QP=38 (exercising QPc clamping at upper QP range).
    VectorRow {
        file: "high10_crop_174x142.264",
        frames: 16,
        sha1: "2dbe92b1a328045355785933ffeccd9095b702ed",
    },
];

fn check_committed(idx: usize, mode: FeedMode) {
    let row = &COMMITTED_HIGH10_VECTORS[idx];
    let data = common::read_stream(row.file);
    assert_stream_in_mode(row.file, row.frames, row.sha1, &data, mode);
}

macro_rules! committed_high10_tests {
    ($idx:expr, $per_nal:ident, $per_au:ident, $no_delay:ident) => {
        #[test]
        #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
        pub(crate) fn $per_nal() {
            check_committed($idx, FeedMode::PerNal);
        }

        #[test]
        #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
        pub(crate) fn $per_au() {
            check_committed($idx, FeedMode::PerAu);
        }

        #[test]
        #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
        pub(crate) fn $no_delay() {
            check_committed($idx, FeedMode::NoDelay);
        }
    };
}

committed_high10_tests!(
    0,
    test_h10_cabac_bpyramid_per_nal,
    test_h10_cabac_bpyramid_per_au,
    test_h10_cabac_bpyramid_no_delay
);
committed_high10_tests!(
    1,
    test_h10_cabac_cqm_lowqp_per_nal,
    test_h10_cabac_cqm_lowqp_per_au,
    test_h10_cabac_cqm_lowqp_no_delay
);
committed_high10_tests!(
    2,
    test_h10_cabac_verylowqp_per_nal,
    test_h10_cabac_verylowqp_per_au,
    test_h10_cabac_verylowqp_no_delay
);
committed_high10_tests!(
    3,
    test_h10_cabac_weight_fade_per_nal,
    test_h10_cabac_weight_fade_per_au,
    test_h10_cabac_weight_fade_no_delay
);
committed_high10_tests!(
    4,
    test_h10_cavlc_lowqp_per_nal,
    test_h10_cavlc_lowqp_per_au,
    test_h10_cavlc_lowqp_no_delay
);
committed_high10_tests!(
    5,
    test_h10_cavlc_weight_cqm_per_nal,
    test_h10_cavlc_weight_cqm_per_au,
    test_h10_cavlc_weight_cqm_no_delay
);
committed_high10_tests!(
    6,
    test_h10_crop_174x142_per_nal,
    test_h10_crop_174x142_per_au,
    test_h10_crop_174x142_no_delay
);

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_h10_multithreaded_bit_exact_parity() {
    for row in &COMMITTED_HIGH10_VECTORS {
        let data = common::read_stream(row.file);
        let aus = common::split_access_units(&data);
        assert_eq!(aus.len(), row.frames, "{}: AU split mismatch", row.file);

        for threads in [1, 2, 4] {
            for no_delay in [false, true] {
                let mut dec = Decoder::new();
                assert_eq!(dec.set_num_of_threads(threads), CM_RESULT_SUCCESS);
                let mut param = SDecodingParam::default();
                param.uiTargetDqLayer = u8::MAX;
                param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
                param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
                assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

                let mut hasher = Sha1Hasher::new();
                let mut frames = 0usize;
                let mut collect = |dec: &Decoder, st: DECODING_STATE, info: &SBufferInfo| {
                    assert_eq!(
                        st,
                        DECODING_STATE::dsErrorFree,
                        "{} (threads={threads}, no_delay={no_delay}): unexpected state {st:?}",
                        row.file
                    );
                    if info.iBufferStatus == 1 {
                        let sys = info.UsrData.sys();
                        assert_eq!(sys.iFormat, EVideoFormatType::videoFormatI010 as i32);
                        assert!(info.yuv_planes(dec).is_none());
                        assert!(info.yuv_planes_u16(dec).is_some());
                        common::update_hash_from_frame(&mut hasher, dec, info);
                        frames += 1;
                    }
                };

                for au in &aus {
                    let mut info = SBufferInfo::default();
                    let st = if no_delay {
                        dec.decode_no_delay(Some(au), &mut info)
                    } else {
                        dec.decode(Some(au), &mut info)
                    };
                    collect(&dec, st, &info);
                }
                dec.set_end_of_stream(true);
                let mut info = SBufferInfo::default();
                let st = if no_delay {
                    dec.decode_no_delay(None, &mut info)
                } else {
                    dec.decode(None, &mut info)
                };
                collect(&dec, st, &info);
                for _ in 0..dec.frames_remaining() {
                    let mut finfo = SBufferInfo::default();
                    let st = dec.flush(&mut finfo);
                    collect(&dec, st, &finfo);
                }
                dec.uninitialize();

                assert_eq!(
                    frames, row.frames,
                    "{} (threads={threads}, no_delay={no_delay}): frame count mismatch",
                    row.file
                );
                assert_eq!(
                    hasher.digest(),
                    row.sha1,
                    "{} (threads={threads}, no_delay={no_delay}): SHA-1 mismatch",
                    row.file
                );
            }
        }
    }
}

// ============================================================================
// Minimal Annex B / RBSP Bitstream Writer for Synthetic High 10 Edge-Case Tests
// ============================================================================

struct BitWriter {
    buf: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, n: u32, val: u32) {
        for i in (0..n).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.bits += 1;
            if self.bits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code = val + 1;
        let len = 32 - code.leading_zeros();
        self.write_bits(len - 1, 0);
        self.write_bits(len, code);
    }

    fn write_se(&mut self, val: i32) {
        let code = if val > 0 {
            (val as u32) * 2 - 1
        } else {
            ((-val) as u32) * 2
        };
        self.write_ue(code);
    }

    fn byte_align_zero(&mut self) {
        if self.bits != 0 {
            self.write_bits(u32::from(8 - self.bits), 0);
        }
    }

    fn byte_align_one(&mut self) {
        if self.bits != 0 {
            let rem = u32::from(8 - self.bits);
            self.write_bits(rem, (1u32 << rem) - 1);
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        assert_eq!(self.bits, 0, "write_bytes requires byte alignment");
        self.buf.extend_from_slice(bytes);
    }

    fn into_annexb_raw(self, nal_hdr: u8) -> Vec<u8> {
        assert_eq!(self.bits, 0, "into_annexb_raw requires byte alignment");
        let mut out = Vec::with_capacity(self.buf.len() + 16);
        out.extend_from_slice(&[0, 0, 0, 1, nal_hdr]);
        let mut zeros = 0u32;
        for b in self.buf {
            if zeros >= 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            if b == 0 {
                zeros += 1;
            } else {
                zeros = 0;
            }
        }
        out
    }

    fn into_annexb(mut self, nal_hdr: u8) -> Vec<u8> {
        // RBSP trailing bits: rbsp_stop_one_bit + alignment zeros.
        self.write_bits(1, 1);
        self.byte_align_zero();
        self.into_annexb_raw(nal_hdr)
    }
}

fn concat_nals(parts: &[&[u8]]) -> Vec<u8> {
    parts.iter().copied().flatten().copied().collect()
}

struct High10SpsCfg {
    profile_idc: u8,
    sps_id: u32,
    constraint_flags: u8,
    chroma_format_idc: u32,
    bd_luma_minus8: u32,
    bd_chroma_minus8: u32,
    qpprime_bypass: bool,
    poc_type: u32,
    max_num_ref_frames: u32,
    mb_w: u32,
    mb_h: u32,
    frame_mbs_only: bool,
    crop: Option<(u32, u32, u32, u32)>,
}

impl Default for High10SpsCfg {
    fn default() -> Self {
        Self {
            profile_idc: 110,
            sps_id: 0,
            constraint_flags: 0,
            chroma_format_idc: 1,
            bd_luma_minus8: 2,
            bd_chroma_minus8: 2,
            qpprime_bypass: false,
            poc_type: 2,
            max_num_ref_frames: 1,
            mb_w: 2,
            mb_h: 1,
            frame_mbs_only: true,
            crop: None,
        }
    }
}

fn make_high10_sps(cfg: &High10SpsCfg) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_bits(8, u32::from(cfg.profile_idc)); // profile_idc (default High 10 = 110)
    w.write_bits(8, u32::from(cfg.constraint_flags));
    w.write_bits(8, 31); // level_idc = 3.1
    w.write_ue(cfg.sps_id);
    w.write_ue(cfg.chroma_format_idc);
    if cfg.chroma_format_idc == 3 {
        w.write_bits(1, 0); // separate_colour_plane_flag
    }
    w.write_ue(cfg.bd_luma_minus8);
    w.write_ue(cfg.bd_chroma_minus8);
    w.write_bits(1, u32::from(cfg.qpprime_bypass));
    w.write_bits(1, 0); // seq_scaling_matrix_present_flag
    w.write_ue(0); // log2_max_frame_num_minus4 (4 bits)
    w.write_ue(cfg.poc_type);
    if cfg.poc_type == 0 {
        w.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4 (4 bits)
    }
    w.write_ue(cfg.max_num_ref_frames);
    w.write_bits(1, 0); // gaps_in_frame_num_value_allowed_flag
    w.write_ue(cfg.mb_w - 1);
    w.write_ue(cfg.mb_h - 1);
    w.write_bits(1, u32::from(cfg.frame_mbs_only));
    if !cfg.frame_mbs_only {
        w.write_bits(1, 0); // mb_adaptive_frame_field_flag
    }
    w.write_bits(1, 1); // direct_8x8_inference_flag
    if let Some((l, r, t, b)) = cfg.crop {
        w.write_bits(1, 1);
        w.write_ue(l);
        w.write_ue(r);
        w.write_ue(t);
        w.write_ue(b);
    } else {
        w.write_bits(1, 0);
    }
    w.write_bits(1, 0); // vui_parameters_present_flag
    w.into_annexb(0x67)
}

#[derive(Default)]
struct High10PpsCfg {
    pps_id: u32,
    sps_id: u32,
    cabac: bool,
    weighted_pred: bool,
    weighted_bipred_idc: u32,
    pic_init_qp_minus26: i32,
    chroma_qp_offset: i32,
    second_chroma_qp_offset: Option<i32>,
    deblocking_control: bool,
}

fn make_high10_pps(cfg: &High10PpsCfg) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.write_ue(cfg.pps_id);
    w.write_ue(cfg.sps_id);
    w.write_bits(1, u32::from(cfg.cabac));
    w.write_bits(1, 0); // bottom_field_pic_order_in_frame_present_flag
    w.write_ue(0); // num_slice_groups_minus1
    w.write_ue(0); // num_ref_idx_l0_default_active_minus1
    w.write_ue(0); // num_ref_idx_l1_default_active_minus1
    w.write_bits(1, u32::from(cfg.weighted_pred));
    w.write_bits(2, cfg.weighted_bipred_idc);
    w.write_se(cfg.pic_init_qp_minus26);
    w.write_se(0); // pic_init_qs_minus26
    w.write_se(cfg.chroma_qp_offset);
    w.write_bits(1, u32::from(cfg.deblocking_control));
    w.write_bits(1, 0); // constrained_intra_pred_flag
    w.write_bits(1, 0); // redundant_pic_cnt_present_flag
    if let Some(second_off) = cfg.second_chroma_qp_offset {
        w.write_bits(1, 0); // transform_8x8_mode_flag
        w.write_bits(1, 0); // pic_scaling_matrix_present_flag
        w.write_se(second_off);
    }
    w.into_annexb(0x68)
}

/// Writes a CAVLC residual block with `nC in 0..2` containing 1 non-zero coefficient at
/// index 0 with magnitude `abs_val >= 1` (`positive` sets sign). Supports arbitrarily large
/// High 10 levels via `level_prefix >= 15` (Clause 9.2.2.1).
fn write_cavlc_single_coeff_nc0(w: &mut BitWriter, abs_val: u32, positive: bool) {
    assert!(abs_val >= 1);
    if abs_val == 1 {
        // TotalCoeff = 1, TrailingOnes = 1 -> `01` (nC in 0..2, Table 9-5).
        w.write_bits(2, 0b01);
        w.write_bits(1, u32::from(!positive)); // trailing_ones_sign_flag
    } else {
        // TotalCoeff = 1, TrailingOnes = 0 -> `000101` (nC in 0..2, Table 9-5).
        w.write_bits(6, 0b000101);
        // suffixLength starts at 0. For TrailingOnes < 3, levelCode is NOT biased by 2.
        let level_code = if positive {
            (abs_val - 1) * 2
        } else {
            (abs_val - 1) * 2 + 1
        };
        if level_code < 14 {
            w.write_bits(level_code, 0);
            w.write_bits(1, 1);
        } else if level_code < 30 {
            // level_prefix = 14, 4-bit suffix.
            w.write_bits(14, 0);
            w.write_bits(1, 1);
            w.write_bits(4, level_code - 14);
        } else if level_code < 4126 {
            // level_prefix = 15, 12-bit suffix.
            w.write_bits(15, 0);
            w.write_bits(1, 1);
            w.write_bits(12, level_code - 30);
        } else {
            // High 10 escape: level_prefix >= 16, levelSuffixSize = level_prefix - 3.
            // Base for prefix p >= 16 with suffixLength=0: 30 + (1 << (p - 3)) - 4096.
            let mut p = 16u32;
            loop {
                let sz = p - 3;
                let base = 30u32 + (1u32 << sz) - 4096;
                let span = 1u32 << sz;
                if level_code >= base && level_code < base + span {
                    w.write_bits(p, 0);
                    w.write_bits(1, 1);
                    w.write_bits(sz, level_code - base);
                    break;
                }
                p += 1;
                assert!(p <= 27, "level_code {level_code} too large");
            }
        }
    }
    // total_zeros = 0 for TotalCoeff = 1, maxNumCoeff = 16 -> `1` (Table 9-7).
    w.write_bits(1, 1);
    // run_before omitted when TotalCoeff == 1.
}

/// Writes a CAVLC residual block with `nC in 0..2` containing 2 non-zero coefficients at
/// scan indices 0 and 1 (`c0` at index 0, `c1` at index 1), both with `|val| >= 2` (TrailingOnes=0).
fn write_cavlc_two_large_coeffs_nc0(w: &mut BitWriter, c0: i32, c1: i32) {
    assert!(c0.abs() >= 2 && c1.abs() >= 2);
    // TotalCoeff = 2, TrailingOnes = 0 -> `0000111` (7 bits, nC in 0..2, Table 9-5).
    w.write_bits(7, 0b0000111);
    // CAVLC encodes levels in reverse scan order: c1 first (i=0), then c0 (i=1).
    let mut suffix_len = 0u32;
    for (idx, val) in [c1, c0].into_iter().enumerate() {
        let abs_val = val.unsigned_abs();
        let positive = val > 0;
        let mut level_code = if positive {
            (abs_val - 1) * 2
        } else {
            (abs_val - 1) * 2 + 1
        };
        // Note: TrailingOnes == 0 < 3, so no `-2` adjustment at idx == 0.
        let _ = idx;
        if suffix_len == 0 {
            if level_code < 14 {
                w.write_bits(level_code, 0);
                w.write_bits(1, 1);
            } else if level_code < 30 {
                w.write_bits(14, 0);
                w.write_bits(1, 1);
                w.write_bits(4, level_code - 14);
            } else if level_code < 4126 {
                w.write_bits(15, 0);
                w.write_bits(1, 1);
                w.write_bits(12, level_code - 30);
            } else {
                let mut p = 16u32;
                loop {
                    let sz = p - 3;
                    let base = 30u32 + (1u32 << sz) - 4096;
                    let span = 1u32 << sz;
                    if level_code >= base && level_code < base + span {
                        w.write_bits(p, 0);
                        w.write_bits(1, 1);
                        w.write_bits(sz, level_code - base);
                        break;
                    }
                    p += 1;
                    assert!(p <= 27);
                }
            }
        } else {
            let max_prefix14_end = 15u32 << suffix_len;
            if level_code < max_prefix14_end {
                let prefix = level_code >> suffix_len;
                let suffix = level_code & ((1u32 << suffix_len) - 1);
                w.write_bits(prefix, 0);
                w.write_bits(1, 1);
                w.write_bits(suffix_len, suffix);
            } else if level_code < max_prefix14_end + 4096 {
                w.write_bits(15, 0);
                w.write_bits(1, 1);
                w.write_bits(12, level_code - max_prefix14_end);
            } else {
                // High 10 escape with suffixLength > 0:
                // levelCode = (15 << suffixLength) + levelSuffix + (1 << (p - 3)) - 4096.
                let mut p = 16u32;
                loop {
                    let sz = p - 3;
                    let base = max_prefix14_end + (1u32 << sz) - 4096;
                    let span = 1u32 << sz;
                    if level_code >= base && level_code < base + span {
                        w.write_bits(p, 0);
                        w.write_bits(1, 1);
                        w.write_bits(sz, level_code - base);
                        break;
                    }
                    p += 1;
                    assert!(p <= 27);
                }
            }
        }
        // Update suffixLength per Clause 9.2.2.1.
        if suffix_len == 0 {
            suffix_len = 1;
        }
        if abs_val > (3u32 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
        let _ = &mut level_code;
    }
    // total_zeros = 0 for TotalCoeff = 2, maxNumCoeff = 16 -> `111` (Table 9-7).
    w.write_bits(3, 0b111);
    // zerosLeft == 0, so run_before is omitted for all coefficients.
}

/// Writes a CAVLC ChromaDC block (4 coeffs) with 1 non-zero coefficient (`+1` or `-1`) at DC[0].
fn write_cavlc_chroma_dc_one(w: &mut BitWriter, positive: bool) {
    // Table 9-5 ChromaDC (2x2): TotalCoeff=1, TrailingOnes=1 -> `1` (1 bit!).
    w.write_bits(1, 1);
    w.write_bits(1, u32::from(!positive));
    // Table 9-9a ChromaDC 2x2: TotalCoeff=1, total_zeros=0 -> `1` (1 bit!).
    w.write_bits(1, 1);
}

fn write_ipcm_mb_cavlc(
    w: &mut BitWriter,
    mb_type: u32,
    bit_depth: u32,
    chroma_format_idc: u32,
    y_val: u16,
    u_val: u16,
    v_val: u16,
) {
    w.write_ue(mb_type);
    w.byte_align_zero();
    for _ in 0..256 {
        w.write_bits(bit_depth, u32::from(y_val));
    }
    if chroma_format_idc != 0 {
        for _ in 0..64 {
            w.write_bits(bit_depth, u32::from(u_val));
        }
        for _ in 0..64 {
            w.write_bits(bit_depth, u32::from(v_val));
        }
    }
}

/// Minimal ITU-T H.264 Clause 9.3.4 CABAC arithmetic encoder for synthetic High 10 tests.
struct SynthCabacCtx {
    state: u8,
    mps: u8,
}

impl SynthCabacCtx {
    fn init(m: i32, n: i32, slice_qp: i32) -> Self {
        // Clause 9.3.1.1 Eq. 9-1: SliceQPY is clamped to [0, 51].
        let qp = slice_qp.clamp(0, 51);
        let pre = (((m * qp) >> 4) + n).clamp(1, 126);
        if pre <= 63 {
            Self {
                state: (63 - pre) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre - 64) as u8,
                mps: 1,
            }
        }
    }
}

const CABAC_RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158],  [90, 110, 130, 150],  [85, 104, 123, 142],  [81, 99, 117, 135],
    [77, 94, 111, 128],   [73, 89, 105, 122],   [69, 85, 100, 116],   [66, 80, 95, 110],
    [62, 76, 90, 104],    [59, 72, 86, 99],     [56, 69, 81, 94],     [53, 65, 77, 89],
    [51, 62, 73, 85],     [48, 59, 69, 80],     [46, 56, 66, 76],     [43, 53, 63, 72],
    [41, 50, 59, 69],     [39, 48, 56, 65],     [37, 45, 54, 62],     [35, 43, 51, 59],
    [33, 41, 48, 56],     [32, 39, 46, 53],     [30, 37, 43, 50],     [29, 35, 41, 48],
    [27, 33, 39, 45],     [26, 31, 37, 43],     [24, 30, 35, 41],     [23, 28, 33, 39],
    [22, 27, 32, 37],     [21, 26, 30, 35],     [20, 24, 29, 33],     [19, 23, 27, 31],
    [18, 22, 26, 30],     [17, 21, 25, 28],     [16, 20, 23, 27],     [15, 19, 22, 25],
    [14, 18, 21, 24],     [14, 17, 20, 23],     [13, 16, 19, 22],     [12, 15, 18, 21],
    [12, 14, 17, 20],     [11, 14, 16, 19],     [11, 13, 15, 18],     [10, 12, 15, 17],
    [10, 12, 14, 16],     [9, 11, 13, 15],      [9, 11, 12, 14],      [8, 10, 12, 14],
    [8, 9, 11, 13],       [7, 9, 11, 12],       [7, 9, 10, 12],       [7, 8, 10, 11],
    [6, 8, 9, 11],        [6, 7, 9, 10],        [6, 7, 8, 9],         [2, 2, 2, 2],
];

const CABAC_TRANS_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19,
    21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33,
    33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

const CABAC_TRANS_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

struct SynthCabacEnc {
    range: u32,
    low: u32,
    bits_outstanding: u32,
    first_bit: bool,
    bits: Vec<u8>,
}

impl SynthCabacEnc {
    fn new() -> Self {
        Self {
            range: 510,
            low: 0,
            bits_outstanding: 0,
            first_bit: true,
            bits: Vec::new(),
        }
    }

    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.bits.push(bit);
        }
        while self.bits_outstanding > 0 {
            self.bits.push(1 - bit);
            self.bits_outstanding -= 1;
        }
    }

    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.put_bit(1);
                self.low -= 512;
            } else {
                self.bits_outstanding += 1;
                self.low -= 256;
            }
            self.low <<= 1;
            self.range <<= 1;
        }
    }

    fn encode_bin(&mut self, ctx: &mut SynthCabacCtx, bin: u8) {
        let q = ((self.range >> 6) & 3) as usize;
        let r_lps = u32::from(CABAC_RANGE_LPS[ctx.state as usize][q]);
        self.range -= r_lps;
        if bin != ctx.mps {
            self.low += self.range;
            self.range = r_lps;
            if ctx.state == 0 {
                ctx.mps ^= 1;
            }
            ctx.state = CABAC_TRANS_LPS[ctx.state as usize];
        } else {
            ctx.state = CABAC_TRANS_MPS[ctx.state as usize];
        }
        self.renorm();
    }

    fn encode_bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.bits_outstanding += 1;
            self.low -= 512;
        }
    }

    fn encode_terminate_zero(&mut self) {
        self.range -= 2;
        self.renorm();
    }

    fn encode_terminate_flush(mut self) -> Vec<u8> {
        self.range -= 2;
        self.low += self.range;
        self.range = 2;
        self.renorm();
        self.put_bit(((self.low >> 9) & 1) as u8);
        self.bits.push(((self.low >> 8) & 1) as u8);
        self.bits.push(1);
        while !self.bits.len().is_multiple_of(8) {
            self.bits.push(0);
        }
        let mut bytes = Vec::with_capacity(self.bits.len() / 8);
        for chunk in self.bits.as_chunks::<8>().0 {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            bytes.push(b);
        }
        bytes
    }

    fn encode_level(&mut self, one_ctx: &mut SynthCabacCtx, abs_ctx: &mut SynthCabacCtx, val: i32) {
        let mag = val.unsigned_abs();
        assert!(mag >= 1);
        if mag == 1 {
            self.encode_bin(one_ctx, 0);
        } else {
            self.encode_bin(one_ctx, 1);
            let extra = mag - 2;
            if extra < 13 {
                for _ in 0..extra {
                    self.encode_bin(abs_ctx, 1);
                }
                self.encode_bin(abs_ctx, 0);
            } else {
                for _ in 0..13 {
                    self.encode_bin(abs_ctx, 1);
                }
                let rem_val = extra - 13;
                let k = 31 - (rem_val + 1).leading_zeros();
                for _ in 0..k {
                    self.encode_bypass(1);
                }
                self.encode_bypass(0);
                let suffix = rem_val - ((1u32 << k) - 1);
                for shift in (0..k).rev() {
                    self.encode_bypass(((suffix >> shift) & 1) as u8);
                }
            }
        }
        self.encode_bypass(u8::from(val < 0));
    }
}

fn sha1_hex(bytes: &[u8]) -> String {
    let mut h = Sha1Hasher::new();
    h.update(bytes);
    h.digest()
}

/// Optionally verifies a synthetic bitstream byte-for-byte against `ffmpeg` (`libavcodec`)
/// when `OPENH264_CHECK_FFMPEG=1` is set in the environment.
fn maybe_check_against_ffmpeg(label: &str, bs: &[u8], pix_fmt: &str, got_bytes: &[u8]) {
    if std::env::var_os("OPENH264_CHECK_FFMPEG").is_none() {
        return;
    }
    let ff = Path::new(r"C:\Program Files\bin\ffmpeg.exe");
    let ff_bin = if ff.exists() {
        ff.as_os_str()
    } else {
        std::ffi::OsStr::new("ffmpeg")
    };
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let in_path = tmp_dir.join(format!("openh264rs_synth_{pid}_{label}.264"));
    let out_path = tmp_dir.join(format!("openh264rs_synth_{pid}_{label}.yuv"));
    std::fs::write(&in_path, bs).unwrap();
    let status = std::process::Command::new(ff_bin)
        .args([
            "-hide_banner",
            "-v",
            "error",
            "-flags",
            "+unaligned",
            "-f",
            "h264",
            "-i",
        ])
        .arg(&in_path)
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-y"])
        .arg(&out_path)
        .status()
        .expect("run ffmpeg");
    assert!(status.success(), "{label}: ffmpeg failed to decode synthetic stream");
    let want_bytes = std::fs::read(&out_path).unwrap();
    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);

    let mut wh = Sha1Hasher::new();
    wh.update(&want_bytes);
    let mut gh = Sha1Hasher::new();
    gh.update(got_bytes);
    assert_eq!(
        got_bytes.len(),
        want_bytes.len(),
        "{label}: byte length mismatch (got {}, ffmpeg {})",
        got_bytes.len(),
        want_bytes.len()
    );
    if got_bytes != want_bytes {
        let first_diff = got_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(want_bytes.as_chunks::<2>().0.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        let g = u16::from_le_bytes([got_bytes[first_diff * 2], got_bytes[first_diff * 2 + 1]]);
        let w = u16::from_le_bytes([want_bytes[first_diff * 2], want_bytes[first_diff * 2 + 1]]);
        let lo = first_diff.saturating_sub(4);
        let hi = (lo + 32).min(got_bytes.len() / 2);
        let got_win: Vec<u16> = (lo..hi)
            .map(|i| u16::from_le_bytes([got_bytes[i * 2], got_bytes[i * 2 + 1]]))
            .collect();
        let want_win: Vec<u16> = (lo..hi)
            .map(|i| u16::from_le_bytes([want_bytes[i * 2], want_bytes[i * 2 + 1]]))
            .collect();
        panic!(
            "{label}: pixel mismatch vs ffmpeg! first differing u16 sample idx={first_diff}: got={g}, ffmpeg={w}\n  got [{lo}..{hi}]={got_win:?}\n  ffm [{lo}..{hi}]={want_win:?}\n  (got sha1={}, ffmpeg sha1={})",
            gh.digest(),
            wh.digest()
        );
    }
    eprintln!("[ffmpeg-parity OK] {label}: {} bytes, sha1={}", got_bytes.len(), gh.digest());
}

fn decode_synth_u16_bytes(
    bs: &[u8],
    expected_fmt: EVideoFormatType,
    y_only: bool,
) -> (usize, Vec<u8>, Vec<(i32, i32)>) {
    let mut dec = Decoder::new();
    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
    assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

    let mut out = Vec::new();
    let mut dims = Vec::new();
    let mut frames = 0usize;
    let mut collect = |dec: &Decoder, st: DECODING_STATE, info: &SBufferInfo| {
        assert_eq!(st, DECODING_STATE::dsErrorFree, "unexpected decode state {st:?}");
        if info.iBufferStatus == 1 {
            let sys = *info.UsrData.sys();
            assert_eq!(sys.iFormat, expected_fmt as i32);
            assert!(info.yuv_planes(dec).is_none());
            assert!(info.yuv_planes_u16(dec).is_some());
            dims.push((sys.iWidth, sys.iHeight));
            for row in info.y_rows_u16(dec) {
                for &s in row {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            if !y_only {
                for row in info.u_rows_u16(dec).chain(info.v_rows_u16(dec)) {
                    for &s in row {
                        out.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            frames += 1;
        }
    };

    for au in common::split_access_units(bs) {
        let mut info = SBufferInfo::default();
        let st = dec.decode(Some(au), &mut info);
        collect(&dec, st, &info);
    }
    dec.set_end_of_stream(true);
    let mut info = SBufferInfo::default();
    let st = dec.decode(None, &mut info);
    collect(&dec, st, &info);
    for _ in 0..dec.frames_remaining() {
        let mut finfo = SBufferInfo::default();
        let st = dec.flush(&mut finfo);
        collect(&dec, st, &finfo);
    }
    dec.uninitialize();
    (frames, out, dims)
}

#[test]
pub(crate) fn test_h10_synth_9bit_intra_inter_mc_deblock() {
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 1,
        bd_chroma_minus8: 1,
        mb_w: 2,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: -6, // SliceQP_Y = 20 (QP'_Y = 26 for 9-bit)
        ..Default::default()
    });

    // Frame 0 (IDR I-slice): MB0 = I_16x16 DC (+3 DC coeff), MB1 = I_16x16 DC (-3 DC coeff)
    // -> strong step edge across MB boundary (x = 15|16) exercising 9-bit deblocking.
    let mut idr = BitWriter::new();
    idr.write_ue(0); // first_mb_in_slice
    idr.write_ue(2); // I_SLICE
    idr.write_ue(0); // pps_id
    idr.write_bits(4, 0); // frame_num = 0
    idr.write_ue(0); // idr_pic_id
    idr.write_bits(2, 0); // dec_ref_pic_marking
    idr.write_se(0); // slice_qp_delta
    // MB 0: I_16x16_2_0_0 (mb_type = 3)
    idr.write_ue(3);
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta
    write_cavlc_single_coeff_nc0(&mut idr, 6, true);
    // MB 1: I_16x16_2_0_0 (mb_type = 3)
    idr.write_ue(3);
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta
    write_cavlc_single_coeff_nc0(&mut idr, 6, false);
    let idr_nal = idr.into_annexb(0x65);

    // Frame 1 (P-slice): MB0 = P_L0_16x16 with quarter-pel MV (5, 3), MB1 = P_Skip.
    let mut p = BitWriter::new();
    p.write_ue(0); // first_mb_in_slice
    p.write_ue(0); // P_SLICE
    p.write_ue(0); // pps_id
    p.write_bits(4, 1); // frame_num = 1
    p.write_bits(1, 0); // num_ref_idx_active_override_flag
    p.write_bits(1, 0); // ref_pic_list_modification_flag_l0
    p.write_bits(1, 0); // adaptive_ref_pic_marking_mode_flag
    p.write_se(0); // slice_qp_delta
    p.write_ue(0); // mb_skip_run = 0
    p.write_ue(0); // mb_type = P_L0_16x16
    p.write_se(5); // mvd_l0 x (quarter-pel)
    p.write_se(3); // mvd_l0 y (quarter-pel)
    p.write_ue(0); // coded_block_pattern (me(v): codeNum=0 -> inter cbp=0)
    p.write_ue(1); // mb_skip_run = 1 (MB 1 is P_Skip)
    let p_nal = p.into_annexb(0x61);

    let bs = concat_nals(&[&sps, &pps, &idr_nal, &p_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI009, false);
    assert_eq!(frames, 2);
    assert_eq!(dims, vec![(32, 16), (32, 16)]);
    // Verify all 9-bit samples stay within [0, 511].
    for &chunk in bytes.as_chunks::<2>().0 {
        let v = u16::from_le_bytes(chunk);
        assert!(v <= 511, "9-bit sample out of range: {v}");
    }
    assert_eq!(
        sha1_hex(&bytes),
        "3dc97941dc35b1516b1dc6a868f9763c1a127509"
    );
    maybe_check_against_ffmpeg("9bit_intra_inter", &bs, "yuv420p9le", &bytes);
}

/// Helper building a 2-frame 10-bit 4:0:0 monochrome stream (IDR I_16x16 + weighted P-slice)
/// with configurable `frame_crop_*_offset` (CropUnit = (1, 1) for 4:0:0).
fn build_monochrome_weighted_stream(crop: Option<(u32, u32, u32, u32)>) -> Vec<u8> {
    let sps = make_high10_sps(&High10SpsCfg {
        chroma_format_idc: 0, // 4:0:0 monochrome
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 2,
        mb_h: 1,
        crop,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        weighted_pred: true,
        pic_init_qp_minus26: -6, // SliceQP_Y = 20
        ..Default::default()
    });

    // Frame 0 (IDR I-slice): MB0 = I_16x16 DC (+8), MB1 = I_16x16 DC (-8).
    // Note: intra_chroma_pred_mode is OMITTED in 4:0:0 monochrome!
    let mut idr = BitWriter::new();
    idr.write_ue(0);
    idr.write_ue(2); // I_SLICE
    idr.write_ue(0); // pps_id
    idr.write_bits(4, 0); // frame_num
    idr.write_ue(0); // idr_pic_id
    idr.write_bits(2, 0); // dec_ref_pic_marking
    idr.write_se(0); // slice_qp_delta
    idr.write_ue(3); // MB 0: I_16x16_2_0_0
    idr.write_se(0); // mb_qp_delta (NO intra_chroma_pred_mode!)
    write_cavlc_single_coeff_nc0(&mut idr, 8, true);
    idr.write_ue(3); // MB 1: I_16x16_2_0_0
    idr.write_se(0); // mb_qp_delta
    write_cavlc_single_coeff_nc0(&mut idr, 8, false);
    let idr_nal = idr.into_annexb(0x65);

    // Frame 1 (weighted P-slice): pred_weight_table has ONLY luma fields in 4:0:0!
    let mut p = BitWriter::new();
    p.write_ue(0);
    p.write_ue(0); // P_SLICE
    p.write_ue(0); // pps_id
    p.write_bits(4, 1); // frame_num = 1
    p.write_bits(1, 0); // num_ref_idx_active_override_flag
    p.write_bits(1, 0); // ref_pic_list_modification_flag_l0
    // pred_weight_table (ChromaArrayType == 0 => no chroma_log2_weight_denom or chroma weights!)
    p.write_ue(3); // luma_log2_weight_denom = 3 (denom = 8)
    p.write_bits(1, 1); // luma_weight_l0_flag[0] = 1
    p.write_se(6); // luma_weight_l0[0] = 6 (0.75x)
    p.write_se(25); // luma_offset_l0[0] = +25 (scaled by <<2 => +100 in 10-bit!)
    p.write_bits(1, 0); // adaptive_ref_pic_marking_mode_flag
    p.write_se(0); // slice_qp_delta
    p.write_ue(0); // mb_skip_run = 0
    p.write_ue(0); // P_L0_16x16
    p.write_se(2); // mvd_l0 x (half-pel)
    p.write_se(1); // mvd_l0 y (quarter-pel)
    p.write_ue(0); // cbp = 0
    p.write_ue(1); // mb_skip_run = 1 (MB 1 is P_Skip)
    let p_nal = p.into_annexb(0x61);

    concat_nals(&[&sps, &pps, &idr_nal, &p_nal])
}

#[test]
pub(crate) fn test_h10_synth_monochrome_even_crop_and_weighted_p() {
    // 4:0:0 CropUnit=(1,1): crop (2, 2, 0, 2) => 28x14 (even crop offsets accepted by ffmpeg's
    // yuv420p10le monochrome output without TV->PC range scaling).
    let bs = build_monochrome_weighted_stream(Some((2, 2, 0, 2)));
    let (frames, full_bytes, dims) =
        decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 2);
    assert_eq!(dims, vec![(28, 14), (28, 14)]);

    // Verify U and V planes are pre-filled with neutral 512 on every frame.
    let y_frame_bytes = 28 * 14 * 2;
    let uv_frame_bytes = (28 / 2) * (14 / 2) * 2 * 2;
    let frame_stride = y_frame_bytes + uv_frame_bytes;
    assert_eq!(full_bytes.len(), frame_stride * 2);
    for f in 0..2 {
        let uv_slice = &full_bytes[f * frame_stride + y_frame_bytes..(f + 1) * frame_stride];
        for &chunk in uv_slice.as_chunks::<2>().0 {
            assert_eq!(u16::from_le_bytes(chunk), 512);
        }
    }
    assert_eq!(
        sha1_hex(&full_bytes),
        "92074062400b1e7dc3296d28f99b6225e6289ab6"
    );
    maybe_check_against_ffmpeg("mono_even_crop_weightp", &bs, "yuv420p10le", &full_bytes);
}

#[test]
pub(crate) fn test_h10_synth_monochrome_odd_crop() {
    // 4:0:0 CropUnit=(1,1) permits odd crop offsets and odd output dimensions (30x15).
    // Decode the uncropped 32x16 stream (verified bit-exact vs ffmpeg yuv420p10le) and verify
    // 30x15 matches its exact [x=1..31, y=0..15] luma sub-rectangle with neutral 512 chroma.
    let bs_full = build_monochrome_weighted_stream(None);
    let (f_full, full_yuv, dims_full) =
        decode_synth_u16_bytes(&bs_full, EVideoFormatType::videoFormatI010, false);
    assert_eq!(f_full, 2);
    assert_eq!(dims_full, vec![(32, 16), (32, 16)]);
    assert_eq!(
        sha1_hex(&full_yuv),
        "d13960dd05e5877ddb70160f748b78148de271b5"
    );
    maybe_check_against_ffmpeg("mono_uncropped_weightp", &bs_full, "yuv420p10le", &full_yuv);

    let (_, y_full, _) = decode_synth_u16_bytes(&bs_full, EVideoFormatType::videoFormatI010, true);
    let bs_odd = build_monochrome_weighted_stream(Some((1, 1, 0, 1)));
    let (f_odd, y_odd, dims_odd) =
        decode_synth_u16_bytes(&bs_odd, EVideoFormatType::videoFormatI010, true);
    assert_eq!(f_odd, 2);
    assert_eq!(dims_odd, vec![(30, 15), (30, 15)]);

    let mut expected_crop = Vec::with_capacity(2 * 30 * 15 * 2);
    for f in 0..2 {
        let frame_base = f * 32 * 16 * 2;
        for row in 0..15 {
            let row_base = frame_base + row * 32 * 2;
            expected_crop.extend_from_slice(&y_full[row_base + 2..row_base + 62]);
        }
    }
    assert_eq!(y_odd, expected_crop);

    let (_, full_bytes, _) = decode_synth_u16_bytes(&bs_odd, EVideoFormatType::videoFormatI010, false);
    let y_frame_bytes = 30 * 15 * 2;
    let uv_frame_bytes = 30usize.div_ceil(2) * 15usize.div_ceil(2) * 2 * 2;
    let frame_stride = y_frame_bytes + uv_frame_bytes;
    assert_eq!(full_bytes.len(), frame_stride * 2);
    for f in 0..2 {
        let uv_slice = &full_bytes[f * frame_stride + y_frame_bytes..(f + 1) * frame_stride];
        for &chunk in uv_slice.as_chunks::<2>().0 {
            assert_eq!(u16::from_le_bytes(chunk), 512);
        }
    }
}

#[test]
pub(crate) fn test_h10_synth_monochrome_1px_crop_st_and_mt() {
    // 4:0:0 monochrome (`CropUnit = (1, 1)`) permits 1xN, Nx1, and 1x1 cropped frames.
    // Both ST and MT must emit the frame with `dsErrorFree` and `div_ceil(2)` neutral chroma
    // (never dropping it or falsely flagging `dsBitstreamError`).
    for (crop, want_w, want_h) in [
        ((15u32, 0u32, 0u32, 0u32), 1i32, 16i32),
        ((0, 0, 15, 0), 16, 1),
        ((15, 0, 15, 0), 1, 1),
    ] {
        let sps = make_high10_sps(&High10SpsCfg {
            chroma_format_idc: 0,
            bd_luma_minus8: 2,
            bd_chroma_minus8: 0,
            mb_w: 1,
            mb_h: 1,
            crop: Some(crop),
            ..Default::default()
        });
        let pps = make_high10_pps(&High10PpsCfg::default());
        let mut idr = BitWriter::new();
        idr.write_ue(0);
        idr.write_ue(2); // I_SLICE
        idr.write_ue(0);
        idr.write_bits(4, 0);
        idr.write_ue(0);
        idr.write_bits(2, 0);
        idr.write_se(0);
        // Monochrome I_PCM: 256 luma samples only (chroma_format_idc == 0).
        idr.write_ue(25);
        idr.byte_align_zero();
        for idx in 0..256u32 {
            idr.write_bits(10, 200 + idx);
        }
        let idr_nal = idr.into_annexb(0x65);
        let bs = concat_nals(&[&sps, &pps, &idr_nal]);

        for threads in [1i32, 2i32] {
            let mut dec = Decoder::new();
            assert_eq!(dec.set_num_of_threads(threads), CM_RESULT_SUCCESS);
            let mut param = SDecodingParam::default();
            param.uiTargetDqLayer = u8::MAX;
            param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
            param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

            let mut frames = 0usize;
            let mut check_frame = |dec: &Decoder, st: DECODING_STATE, info: &SBufferInfo| {
                assert_eq!(
                    st,
                    DECODING_STATE::dsErrorFree,
                    "crop {crop:?}, threads={threads}: unexpected state {st:?}"
                );
                if info.iBufferStatus == 1 {
                    let sys = *info.UsrData.sys();
                    assert_eq!(sys.iFormat, EVideoFormatType::videoFormatI010 as i32);
                    assert_eq!((sys.iWidth, sys.iHeight), (want_w, want_h));
                    let y_rows: Vec<&[u16]> = info.y_rows_u16(dec).collect();
                    let u_rows: Vec<&[u16]> = info.u_rows_u16(dec).collect();
                    let v_rows: Vec<&[u16]> = info.v_rows_u16(dec).collect();
                    assert_eq!(y_rows.len(), want_h as usize);
                    assert_eq!(u_rows.len(), (want_h as usize).div_ceil(2));
                    assert_eq!(v_rows.len(), (want_h as usize).div_ceil(2));
                    for (ry, row) in y_rows.iter().enumerate() {
                        assert_eq!(row.len(), want_w as usize);
                        for (rx, &px) in row.iter().enumerate() {
                            let src_y = crop.2 as usize + ry;
                            let src_x = crop.0 as usize + rx;
                            assert_eq!(px, (200 + src_y * 16 + src_x) as u16);
                        }
                    }
                    for row in u_rows.iter().chain(v_rows.iter()) {
                        assert_eq!(row.len(), (want_w as usize).div_ceil(2));
                        assert!(row.iter().all(|&s| s == 512));
                    }
                    frames += 1;
                }
            };

            let mut info = SBufferInfo::default();
            let st = dec.decode_no_delay(Some(&bs), &mut info);
            check_frame(&dec, st, &info);
            dec.set_end_of_stream(true);
            let mut info2 = SBufferInfo::default();
            let st2 = dec.decode_no_delay(None, &mut info2);
            check_frame(&dec, st2, &info2);
            for _ in 0..dec.frames_remaining() {
                let mut finfo = SBufferInfo::default();
                let stf = dec.flush(&mut finfo);
                check_frame(&dec, stf, &finfo);
            }
            assert_eq!(
                frames, 1,
                "crop {crop:?}, threads={threads}: frame must not be dropped"
            );
            dec.uninitialize();
        }
    }
}

#[test]
pub(crate) fn test_h10_synth_qp63_4x4_ac_dequant_positions_6_and_14() {
    // Regression test for `g_kuiDequantCoeff[63][6]` (`QP'Y = 63` / 10-bit `QPY = 51`).
    // Encodes an I_4x4 MB with non-zero 4x4 AC coefficients at raster indices 6 `(1, 2)`
    // (zigzag 7) in block 0 and 14 `(3, 2)` (zigzag 14) in block 1 — both have `x & 7 == 6`.
    // Tests both flat scaling (`seq_scaling_matrix_present_flag = 0`) and a custom 4x4
    // scaling list (`scale = 17` via `WorkerState::ensure_dequant_tables`).
    let build_stream = |custom_scaling: bool| -> Vec<u8> {
        let mut sps_w = BitWriter::new();
        sps_w.write_bits(8, 110); // High 10
        sps_w.write_bits(8, 0);
        sps_w.write_bits(8, 31);
        sps_w.write_ue(0); // sps_id
        sps_w.write_ue(1); // chroma_format_idc = 4:2:0
        sps_w.write_ue(2); // bd_luma_minus8 = 2 (10-bit)
        sps_w.write_ue(2); // bd_chroma_minus8 = 2 (10-bit)
        sps_w.write_bits(1, 0); // qpprime_y_zero_transform_bypass
        if custom_scaling {
            sps_w.write_bits(1, 1); // seq_scaling_matrix_present_flag = 1
            // List 0 (Intra 4x4 Y): present = 1, delta_scale = +9 (8 + 9 = 17) then 15x 0.
            sps_w.write_bits(1, 1);
            sps_w.write_se(9);
            for _ in 1..16 {
                sps_w.write_se(0);
            }
            // Lists 1..8: not present.
            for _ in 1..8 {
                sps_w.write_bits(1, 0);
            }
        } else {
            sps_w.write_bits(1, 0);
        }
        sps_w.write_ue(0); // log2_max_frame_num_minus4
        sps_w.write_ue(2); // poc_type = 2
        sps_w.write_ue(1); // max_num_ref_frames
        sps_w.write_bits(1, 0); // gaps
        sps_w.write_ue(0); // 1 MB wide
        sps_w.write_ue(0); // 1 MB tall
        sps_w.write_bits(1, 1); // frame_mbs_only_flag
        sps_w.write_bits(1, 1); // direct_8x8_inference_flag
        sps_w.write_bits(1, 0); // frame_cropping_flag
        sps_w.write_bits(1, 0); // vui_parameters_present_flag
        let sps = sps_w.into_annexb(0x67);

        let pps = make_high10_pps(&High10PpsCfg {
            pic_init_qp_minus26: 25, // SliceQP_Y = 51 -> QP'_Y = 63
            ..Default::default()
        });

        let mut idr = BitWriter::new();
        idr.write_ue(0); // first_mb_in_slice
        idr.write_ue(2); // I_SLICE
        idr.write_ue(0); // pps_id
        idr.write_bits(4, 0); // frame_num
        idr.write_ue(0); // idr_pic_id
        idr.write_bits(2, 0); // dec_ref_pic_marking
        idr.write_se(0); // slice_qp_delta = 0 -> QPY = 51, QP'Y = 63
        // MB 0: I_4x4 (mb_type = 0)
        idr.write_ue(0);
        // 16x prev_intra4x4_pred_mode_flag = 1 -> DC mode on all 16 4x4 blocks.
        idr.write_bits(16, 0xFFFF);
        idr.write_ue(0); // intra_chroma_pred_mode = DC
        idr.write_ue(29); // g_kuiIntra4x4CbpTable[29] == 1 (only top-left 8x8 luma coded)
        idr.write_se(0); // mb_qp_delta = 0
        // Block 0 (nC = 0): TotalCoeff=1, T1=1 (`01`), sign=+1 (`0`), total_zeros=7 (`000011`)
        // -> zigzag index 7 == raster index 6 `(row 1, col 2)`.
        idr.write_bits(2, 0b01);
        idr.write_bits(1, 0);
        idr.write_bits(6, 0b000011);
        // Block 1 (nA=1, nB=unavail -> nC=1 in 0..2): TotalCoeff=1, T1=1 (`01`), sign=-1 (`1`),
        // total_zeros=14 (`000000010`) -> zigzag index 14 == raster index 14 `(row 3, col 2)`.
        idr.write_bits(2, 0b01);
        idr.write_bits(1, 1);
        idr.write_bits(9, 0b000000010);
        // Block 2 (nC=1): TotalCoeff=0 (`1`). Block 3 (nC=1): TotalCoeff=0 (`1`).
        idr.write_bits(2, 0b11);
        let idr_nal = idr.into_annexb(0x65);

        concat_nals(&[&sps, &pps, &idr_nal])
    };

    for (label, custom_scaling, expected_sha1) in [
        (
            "qp63_4x4_ac_flat",
            false,
            "a4a709305fccb621c72faa7e0838633ecc54e085",
        ),
        (
            "qp63_4x4_ac_custom_cqm",
            true,
            "6811076b82bcbfc4c9e8e26698213a87555aa027",
        ),
    ] {
        let bs = build_stream(custom_scaling);
        let (frames, bytes, dims) =
            decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
        assert_eq!(frames, 1, "{label}");
        assert_eq!(dims, vec![(16, 16)], "{label}");
        let y00 = u16::from_le_bytes([bytes[0], bytes[1]]);
        assert_ne!(y00, 512, "{label}: expected non-zero residual in block 0");
        assert_eq!(sha1_hex(&bytes), expected_sha1, "{label}");
        maybe_check_against_ffmpeg(label, &bs, "yuv420p10le", &bytes);
    }
}

#[test]
pub(crate) fn test_h10_synth_out_of_order_pps_before_sps_reused_id() {
    // Mid-stream switch from 8-bit (`sps_id = 0`) to 10-bit (`sps_id = 0`) where the new
    // 10-bit PPS (`pic_init_qp = -12`) arrives BEFORE the new 10-bit SPS.
    let sps8 = make_high10_sps(&High10SpsCfg {
        profile_idc: 100, // 8-bit High
        bd_luma_minus8: 0,
        bd_chroma_minus8: 0,
        mb_w: 1,
        mb_h: 1,
        ..Default::default()
    });
    let pps8 = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: 0, // iPicInitQp = 26
        ..Default::default()
    });
    let mut idr8 = BitWriter::new();
    idr8.write_ue(0);
    idr8.write_ue(2);
    idr8.write_ue(0);
    idr8.write_bits(4, 0);
    idr8.write_ue(0);
    idr8.write_bits(2, 0);
    idr8.write_se(0);
    write_ipcm_mb_cavlc(&mut idr8, 25, 8, 1, 140, 110, 160);
    let idr8_nal = idr8.into_annexb(0x65);

    let pps10 = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: -38, // iPicInitQp = -12 (invalid for 8-bit, valid for 10-bit)
        ..Default::default()
    });
    let sps10 = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 1,
        mb_h: 1,
        ..Default::default()
    });
    let mut idr10 = BitWriter::new();
    idr10.write_ue(0);
    idr10.write_ue(2);
    idr10.write_ue(0);
    idr10.write_bits(4, 0);
    idr10.write_ue(1);
    idr10.write_bits(2, 0);
    idr10.write_se(0);
    write_ipcm_mb_cavlc(&mut idr10, 25, 10, 1, 700, 400, 600);
    let idr10_nal = idr10.into_annexb(0x65);

    let mut dec = Decoder::new();
    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
    assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

    let au0 = concat_nals(&[&sps8, &pps8, &idr8_nal]);
    let mut info0 = SBufferInfo::default();
    assert_eq!(
        dec.decode_no_delay(Some(&au0), &mut info0),
        DECODING_STATE::dsErrorFree
    );
    assert_eq!(info0.iBufferStatus, 1);
    assert_eq!(
        info0.UsrData.sys().iFormat,
        EVideoFormatType::videoFormatI420 as i32
    );
    assert_eq!(info0.y_rows(&dec).next().unwrap()[0], 140);

    // Out-of-order: 10-bit PPS arrives BEFORE 10-bit SPS while stale 8-bit SPS 0 is loaded.
    let au1 = concat_nals(&[&pps10, &sps10, &idr10_nal]);
    let mut info1 = SBufferInfo::default();
    assert_eq!(
        dec.decode_no_delay(Some(&au1), &mut info1),
        DECODING_STATE::dsErrorFree
    );
    assert_eq!(info1.iBufferStatus, 1);
    assert_eq!(
        info1.UsrData.sys().iFormat,
        EVideoFormatType::videoFormatI010 as i32
    );
    assert_eq!(info1.y_rows_u16(&dec).next().unwrap()[0], 700);
    dec.uninitialize();
}

#[test]
pub(crate) fn test_h10_synth_cavlc_ipcm_and_split_chroma_qp() {
    // 4-MB (64x16) 10-bit CAVLC IDR with split Cb/Cr QP offsets (+6 / -12):
    //   MB 0: I_PCM (Y=300, U=400, V=600)
    //   MB 1: I_16x16_2_1_0 at SliceQPY = 18 (mb_qp_delta = 0, verifies QPY_prev preserved
    //         across I_PCM and left nC = 16 fixed 6-bit coeff_token; MB 0|1 qPav_Y = 9,
    //         qPav_Cb = 15, qPav_Cr = 0 -> unfiltered under both H.264 8.7.2 & ffmpeg).
    //   MB 2: I_16x16_2_1_0 with mb_qp_delta = +8 -> QPY = 26, QPCb = 31 (filtered),
    //         QPCr = 14 (unfiltered!), luma DC +3, Cb DC +1, Cr DC +1.
    //   MB 3: I_16x16_2_1_0 with mb_qp_delta = 0 -> QPY = 26, QPCb = 31, QPCr = 14,
    //         luma DC -3, Cb DC -1, Cr DC -1 (active split-QP chroma deblocking on MB 2|3!).
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 4,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: -8, // SliceQP_Y = 18
        chroma_qp_offset: 6,
        second_chroma_qp_offset: Some(-12),
        ..Default::default()
    });

    let mut idr = BitWriter::new();
    idr.write_ue(0);
    idr.write_ue(2); // I_SLICE
    idr.write_ue(0); // pps_id
    idr.write_bits(4, 0); // frame_num
    idr.write_ue(0); // idr_pic_id
    idr.write_bits(2, 0); // dec_ref_pic_marking
    idr.write_se(0); // slice_qp_delta
    // MB 0: I_PCM
    write_ipcm_mb_cavlc(&mut idr, 25, 10, 1, 300, 400, 600);
    // MB 1: I_16x16_2_1_0 (mb_type = 7), left is I_PCM => nC = 16 (>= 8) -> 6-bit coeff_token `000001`.
    idr.write_ue(7);
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta = 0
    idr.write_bits(6, 0b000001); // TotalCoeff=1, TrailingOnes=1 (nC >= 8)
    idr.write_bits(1, 0); // sign = +1
    idr.write_bits(1, 1); // total_zeros = 0
    write_cavlc_chroma_dc_one(&mut idr, true);
    write_cavlc_chroma_dc_one(&mut idr, false);
    // MB 2: I_16x16_2_1_0, left MB 1 has cbp_luma = 0 => nC = 0.
    idr.write_ue(7);
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(8); // mb_qp_delta = +8 => QPY = 26, QPCb = 31, QPCr = 14
    write_cavlc_single_coeff_nc0(&mut idr, 3, true);
    write_cavlc_chroma_dc_one(&mut idr, true);
    write_cavlc_chroma_dc_one(&mut idr, true);
    // MB 3: I_16x16_2_1_0, left MB 2 has cbp_luma = 0 => nC = 0.
    idr.write_ue(7);
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta = 0 => QPY = 26, QPCb = 31, QPCr = 14
    write_cavlc_single_coeff_nc0(&mut idr, 3, false);
    write_cavlc_chroma_dc_one(&mut idr, false);
    write_cavlc_chroma_dc_one(&mut idr, false);
    let idr_nal = idr.into_annexb(0x65);

    let bs = concat_nals(&[&sps, &pps, &idr_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 1);
    assert_eq!(dims, vec![(64, 16)]);
    assert_eq!(
        sha1_hex(&bytes),
        "50d3c65ab5e228b124d68467485a6ff65fac94f8"
    );
    maybe_check_against_ffmpeg("cavlc_ipcm_split_cqp", &bs, "yuv420p10le", &bytes);
}

#[test]
pub(crate) fn test_h10_synth_ipcm_clause_8_7_2_deblocking() {
    // Normative ITU-T H.264 Clause 8.7.2 verification for 10-bit I_PCM cross-boundary deblocking:
    //   qPp_Y = 0 (NOT -QpBdOffsetY = -12; FFmpeg 6.0's libavcodec sets qscale_table[mb_xy] = 0
    //   without adding qp_bd_offset, causing it to under-filter 10-bit I_PCM edges).
    //   qPp_Cb = QPC(0 + 6) = 6, qPp_Cr = QPC(0 - 6) = -6.
    // With SliceQPY = 38 (QPCb = 37, QPCr = 31), MB 0 = I_PCM (300, 400, 600), MB 1 = I_16x16_2_1_0
    // (+1, +1, -1) reconstructing (313, 422, 589):
    //   Luma: qPav = (0 + 38 + 1) >> 1 = 19 -> alpha=24, beta=12; |300-313|=13 < 24 -> weak bS=4
    //         Eq. (8-480): p'0 = (2*300 + 300 + 313 + 2) >> 2 = 303, q'0 = 310.
    //   Cb:   qPav = (6 + 37 + 1) >> 1 = 22 -> alpha=36, beta=16; |400-422|=22 < 36 ->
    //         Eq. (8-480): p'0 = (2*400 + 400 + 422 + 2) >> 2 = 406, q'0 = 417.
    //   Cr:   qPav = (-6 + 31 + 1) >> 1 = 13 -> alpha=0 -> unfiltered (600, 589).
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 2,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: 12, // SliceQP_Y = 38
        chroma_qp_offset: 6,
        second_chroma_qp_offset: Some(-6),
        ..Default::default()
    });

    let mut idr = BitWriter::new();
    idr.write_ue(0);
    idr.write_ue(2); // I_SLICE
    idr.write_ue(0); // pps_id
    idr.write_bits(4, 0); // frame_num
    idr.write_ue(0); // idr_pic_id
    idr.write_bits(2, 0); // dec_ref_pic_marking
    idr.write_se(0); // slice_qp_delta
    write_ipcm_mb_cavlc(&mut idr, 25, 10, 1, 300, 400, 600);
    idr.write_ue(7); // MB 1: I_16x16_2_1_0 (left I_PCM => nC = 16)
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta = 0
    idr.write_bits(6, 0b000001); // TotalCoeff=1, TrailingOnes=1 (nC >= 8)
    idr.write_bits(1, 0); // sign = +1
    idr.write_bits(1, 1); // total_zeros = 0
    write_cavlc_chroma_dc_one(&mut idr, true);
    write_cavlc_chroma_dc_one(&mut idr, false);
    let idr_nal = idr.into_annexb(0x65);

    let bs = concat_nals(&[&sps, &pps, &idr_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 1);
    assert_eq!(dims, vec![(32, 16)]);
    let samples: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    // Row 0 luma boundary at x = 15 | 16.
    assert_eq!((samples[14], samples[15], samples[16], samples[17]), (300, 303, 310, 313));
    // Row 0 Cb boundary at x = 7 | 8 (offset 32*16 = 512).
    let u_off = 32 * 16;
    assert_eq!(
        (samples[u_off + 6], samples[u_off + 7], samples[u_off + 8], samples[u_off + 9]),
        (400, 406, 417, 422)
    );
    // Row 0 Cr boundary at x = 7 | 8 (offset 512 + 16*8 = 640): unfiltered.
    let v_off = u_off + 16 * 8;
    assert_eq!(
        (samples[v_off + 6], samples[v_off + 7], samples[v_off + 8], samples[v_off + 9]),
        (600, 600, 589, 589)
    );
    assert_eq!(
        sha1_hex(&bytes),
        "cc64454cbf0e35e31e777172f6a1d5fea9c78e4b"
    );
}

#[test]
pub(crate) fn test_h10_synth_cabac_ipcm_and_large_level() {
    // 2-MB (32x16) 10-bit CABAC IDR at SliceQPY = -12 (QP'Y = 0):
    //   - Exercises Clause 9.3.1.1 Eq. (9-1) CABAC context init clamping (-12 -> 0).
    //   - MB 0: CABAC I_PCM (480 bytes of bit-packed 10-bit samples + CABAC engine re-init).
    //   - MB 1: CABAC I_16x16_2_0_0 with huge EG0-escaped DC levels (+70_000, -69_980)
    //           exceeding u16::MAX / i16 bounds.
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 2,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        cabac: true,
        pic_init_qp_minus26: -38, // SliceQP_Y = -12, QP'Y = 0
        ..Default::default()
    });

    // Slice header + cabac_alignment_one_bit to byte boundary.
    let mut hdr = BitWriter::new();
    hdr.write_ue(0); // first_mb_in_slice
    hdr.write_ue(2); // I_SLICE
    hdr.write_ue(0); // pps_id
    hdr.write_bits(4, 0); // frame_num
    hdr.write_ue(0); // idr_pic_id
    hdr.write_bits(2, 0); // dec_ref_pic_marking
    hdr.write_se(0); // slice_qp_delta
    hdr.byte_align_one();

    // Initialize only the I-slice CABAC contexts touched by MB 0 and MB 1 (SliceQPY = -12 -> 0).
    let qp = -12;
    let mut ctx_mb_i0 = SynthCabacCtx::init(20, -15, qp); // ctx 3
    let mut ctx_mb_i1 = SynthCabacCtx::init(2, 54, qp); // ctx 4
    let mut ctx_mb_cbp_y = SynthCabacCtx::init(-28, 127, qp); // ctx 6
    let mut ctx_mb_cbp_c = SynthCabacCtx::init(-23, 104, qp); // ctx 7
    let mut ctx_mb_pred_hi = SynthCabacCtx::init(-1, 54, qp); // ctx 9
    let mut ctx_mb_pred_lo = SynthCabacCtx::init(7, 51, qp); // ctx 10
    let mut ctx_dqp0 = SynthCabacCtx::init(0, 41, qp); // ctx 60
    let mut ctx_cipr0 = SynthCabacCtx::init(-9, 83, qp); // ctx 64
    let mut ctx_cbf_dc3 = SynthCabacCtx::init(-11, 115, qp); // ctx 88
    let mut ctx_map0 = SynthCabacCtx::init(-7, 93, qp); // ctx 105
    let mut ctx_map1 = SynthCabacCtx::init(-11, 87, qp); // ctx 106
    let mut ctx_last0 = SynthCabacCtx::init(24, 0, qp); // ctx 166
    let mut ctx_last1 = SynthCabacCtx::init(15, 9, qp); // ctx 167
    let mut ctx_one0 = SynthCabacCtx::init(-3, 71, qp); // ctx 227
    let mut ctx_one1 = SynthCabacCtx::init(-6, 42, qp); // ctx 228
    let mut ctx_abs0 = SynthCabacCtx::init(0, 58, qp); // ctx 232
    let mut ctx_abs1 = SynthCabacCtx::init(1, 63, qp); // ctx 233

    // CABAC segment 1: MB 0 = I_PCM (ctx 3 -> 1, terminate(1) + flush to byte boundary).
    let mut enc1 = SynthCabacEnc::new();
    enc1.encode_bin(&mut ctx_mb_i0, 1);
    let seg1 = enc1.encode_terminate_flush();
    hdr.write_bytes(&seg1);

    // Raw bit-packed 10-bit I_PCM samples: 256 Y + 64 U + 64 V = 3840 bits = 480 bytes.
    for _ in 0..256 {
        hdr.write_bits(10, 450);
    }
    for _ in 0..64 {
        hdr.write_bits(10, 310);
    }
    for _ in 0..64 {
        hdr.write_bits(10, 720);
    }

    // CABAC segment 2: engine re-initialized after I_PCM payload (contexts retained).
    let mut enc2 = SynthCabacEnc::new();
    // end_of_slice_flag for MB 0 = 0.
    enc2.encode_terminate_zero();
    // MB 1: I_16x16_2_0_0 (mb_type = 3; left neighbor is I_PCM => iIdxA = 1 -> ctx 4).
    enc2.encode_bin(&mut ctx_mb_i1, 1);
    enc2.encode_terminate_zero(); // not I_PCM
    enc2.encode_bin(&mut ctx_mb_cbp_y, 0); // cbp_luma = 0
    enc2.encode_bin(&mut ctx_mb_cbp_c, 0); // cbp_chroma = 0
    enc2.encode_bin(&mut ctx_mb_pred_hi, 1); // mode = 2 (DC)
    enc2.encode_bin(&mut ctx_mb_pred_lo, 0);
    // intra_chroma_pred_mode = 0 (left is I_PCM => ctx 64).
    enc2.encode_bin(&mut ctx_cipr0, 0);
    // mb_qp_delta = 0 (iLastDeltaQp = 0 => ctx 60).
    enc2.encode_bin(&mut ctx_dqp0, 0);
    // I16_LUMA_DC residual: coded_block_flag = 1 (left I_PCM -> nA=1, top unavail intra -> nB=1 -> ctx 88).
    enc2.encode_bin(&mut ctx_cbf_dc3, 1);
    // Significance map: scan indices 0 and 1 are non-zero, 1 is last.
    enc2.encode_bin(&mut ctx_map0, 1);
    enc2.encode_bin(&mut ctx_last0, 0);
    enc2.encode_bin(&mut ctx_map1, 1);
    enc2.encode_bin(&mut ctx_last1, 1);
    // Levels in reverse scan order: c1 = -69_980 (c1=1, c2=0), then c0 = +70_000 (c1=0, c2=1).
    enc2.encode_level(&mut ctx_one1, &mut ctx_abs0, -69_980);
    enc2.encode_level(&mut ctx_one0, &mut ctx_abs1, 70_000);
    // end_of_slice_flag for MB 1 = 1 + flush.
    let seg2 = enc2.encode_terminate_flush();
    hdr.write_bytes(&seg2);

    let idr_nal = hdr.into_annexb_raw(0x65);
    let bs = concat_nals(&[&sps, &pps, &idr_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 1);
    assert_eq!(dims, vec![(32, 16)]);
    // Verify MB 0 I_PCM pixels stayed exact (SliceQPY = -12 => deblocking alpha = 0).
    assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 450);
    assert_eq!(
        sha1_hex(&bytes),
        "74f2cb6a2f7e5eda92564eac6300f8177fb0f761"
    );
    maybe_check_against_ffmpeg("cabac_ipcm_large_level", &bs, "yuv420p10le", &bytes);
}

#[test]
pub(crate) fn test_h10_synth_cavlc_large_level_and_negative_qp_minus12() {
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        mb_w: 1,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        pic_init_qp_minus26: -38, // PicInitQp = 26 - 38 = -12 => SliceQP_Y = -12, QP'_Y = 0!
        ..Default::default()
    });

    // MB 0: I_16x16_2_0_0 (mb_type = 3) with two HUGE DC coefficients:
    //   c0 = +70000 (> u16::MAX!), c1 = -69980 (exceeds i16 range in both directions!).
    //   Hadamard (c0 + c1) = +20 gives non-saturated mid-range pixels, while (c0 - c1) = +139980
    //   saturates to 1023 (any i16 truncation would wrap signs and invert 1023 <-> 0!).
    let mut idr = BitWriter::new();
    idr.write_ue(0);
    idr.write_ue(2); // I_SLICE
    idr.write_ue(0); // pps_id
    idr.write_bits(4, 0); // frame_num
    idr.write_ue(0); // idr_pic_id
    idr.write_bits(2, 0); // dec_ref_pic_marking
    idr.write_se(0); // slice_qp_delta => SliceQP_Y = -12, QP'_Y = 0
    idr.write_ue(3); // I_16x16_2_0_0
    idr.write_ue(0); // intra_chroma_pred_mode = DC
    idr.write_se(0); // mb_qp_delta = 0
    write_cavlc_two_large_coeffs_nc0(&mut idr, 70_000, -69_980);
    let idr_nal = idr.into_annexb(0x65);

    let bs = concat_nals(&[&sps, &pps, &idr_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 1);
    assert_eq!(dims, vec![(16, 16)]);
    assert_eq!(
        sha1_hex(&bytes),
        "f1f2456e3dea03b0a52f1b386717523dbde24883"
    );
    maybe_check_against_ffmpeg("cavlc_large_level_qp_m12", &bs, "yuv420p10le", &bytes);
}

#[test]
pub(crate) fn test_h10_synth_explicit_bipred_odd_offset() {
    let sps = make_high10_sps(&High10SpsCfg {
        bd_luma_minus8: 2,
        bd_chroma_minus8: 2,
        poc_type: 0,
        max_num_ref_frames: 2,
        mb_w: 1,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg {
        weighted_bipred_idc: 1, // explicit B-slice weighted biprediction!
        ..Default::default()
    });

    // Frame 0 (IDR ref, POC = 0): I_PCM (Y=400, U=300, V=700).
    let mut f0 = BitWriter::new();
    f0.write_ue(0);
    f0.write_ue(2); // I_SLICE
    f0.write_ue(0); // pps_id
    f0.write_bits(4, 0); // frame_num = 0
    f0.write_ue(0); // idr_pic_id
    f0.write_bits(4, 0); // pic_order_cnt_lsb = 0
    f0.write_bits(2, 0); // dec_ref_pic_marking
    f0.write_se(0); // slice_qp_delta
    write_ipcm_mb_cavlc(&mut f0, 25, 10, 1, 400, 300, 700);
    let nal0 = f0.into_annexb(0x65);

    // Frame 1 (P ref, POC = 4): I_PCM (Y=600, U=500, V=200).
    let mut f1 = BitWriter::new();
    f1.write_ue(0);
    f1.write_ue(0); // P_SLICE
    f1.write_ue(0); // pps_id
    f1.write_bits(4, 1); // frame_num = 1
    f1.write_bits(4, 4); // pic_order_cnt_lsb = 4
    f1.write_bits(1, 0); // num_ref_idx_active_override_flag
    f1.write_bits(1, 0); // rplr_l0
    f1.write_bits(1, 0); // adaptive_ref_pic_marking
    f1.write_se(0); // slice_qp_delta
    f1.write_ue(0); // mb_skip_run = 0
    write_ipcm_mb_cavlc(&mut f1, 30, 10, 1, 600, 500, 200);
    let nal1 = f1.into_annexb(0x61);

    // Frame 2 (B non-ref, POC = 2): explicit pred_weight_table with odd offset sum (5 + 4 = 9)
    // to verify scaling by <<(bd-8) BEFORE ((o0 + o1 + 1) >> 1) per H.264 Eq. (8-296)/(8-297).
    let mut f2 = BitWriter::new();
    f2.write_ue(0);
    f2.write_ue(1); // B_SLICE
    f2.write_ue(0); // pps_id
    f2.write_bits(4, 2); // frame_num = 2
    f2.write_bits(4, 2); // pic_order_cnt_lsb = 2
    f2.write_bits(1, 1); // direct_spatial_mv_pred_flag = 1
    f2.write_bits(1, 0); // num_ref_idx_active_override_flag (L0=1, L1=1)
    f2.write_bits(1, 0); // rplr_l0
    f2.write_bits(1, 0); // rplr_l1
    // pred_weight_table:
    f2.write_ue(3); // luma_log2_weight_denom = 3 (denom = 8)
    f2.write_ue(3); // chroma_log2_weight_denom = 3 (denom = 8)
    // L0[0]: luma w=5, o=5; chroma Cb w=6, o=3; Cr w=4, o=-7
    f2.write_bits(1, 1);
    f2.write_se(5);
    f2.write_se(5);
    f2.write_bits(1, 1);
    f2.write_se(6);
    f2.write_se(3);
    f2.write_se(4);
    f2.write_se(-7);
    // L1[0]: luma w=3, o=4 (5+4=9 odd!); chroma Cb w=2, o=4 (3+4=7 odd!); Cr w=4, o=2 (-7+2=-5 odd!)
    f2.write_bits(1, 1);
    f2.write_se(3);
    f2.write_se(4);
    f2.write_bits(1, 1);
    f2.write_se(2);
    f2.write_se(4);
    f2.write_se(4);
    f2.write_se(2);
    f2.write_se(0); // slice_qp_delta
    // MB 0: B_Bi_16x16 (mb_type = 3), zero MVs, cbp = 0.
    f2.write_ue(0); // mb_skip_run = 0
    f2.write_ue(3); // B_Bi_16x16
    f2.write_se(0); // mvd_l0 x
    f2.write_se(0); // mvd_l0 y
    f2.write_se(0); // mvd_l1 x
    f2.write_se(0); // mvd_l1 y
    f2.write_ue(0); // cbp = 0
    let nal2 = f2.into_annexb(0x01); // non-ref B slice (nal_ref_idc = 0)

    let bs = concat_nals(&[&sps, &pps, &nal0, &nal1, &nal2]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 3);
    assert_eq!(dims, vec![(16, 16), (16, 16), (16, 16)]);
    // Frame 1 in display order is POC=2 (the B-slice)!
    // Expected luma: ((400*5 + 600*3 + 8) >> 4) + ((20 + 16 + 1) >> 1) = (3808 >> 4) + 18 = 238 + 18 = 256.
    // Expected Cb:   ((300*6 + 500*2 + 8) >> 4) + ((12 + 16 + 1) >> 1) = (2808 >> 4) + 14 = 175 + 14 = 189.
    // Expected Cr:   ((700*4 + 200*4 + 8) >> 4) + ((-28 + 8 + 1) >> 1) = (3608 >> 4) + (-10) = 225 - 10 = 215.
    let frame_bytes = (16 * 16 + 8 * 8 * 2) * 2;
    let b_frame = &bytes[frame_bytes..2 * frame_bytes];
    let y0 = u16::from_le_bytes([b_frame[0], b_frame[1]]);
    let u0 = u16::from_le_bytes([b_frame[16 * 16 * 2], b_frame[16 * 16 * 2 + 1]]);
    let v0 = u16::from_le_bytes([
        b_frame[(16 * 16 + 8 * 8) * 2],
        b_frame[(16 * 16 + 8 * 8) * 2 + 1],
    ]);
    assert_eq!((y0, u0, v0), (256, 189, 215));
    assert_eq!(
        sha1_hex(&bytes),
        "e4c464043cc8ad38a1ef661b7e40e0d3be38acc1"
    );
    maybe_check_against_ffmpeg("explicit_bipred_odd_offset", &bs, "yuv420p10le", &bytes);
}

#[test]
pub(crate) fn test_h10_synth_high10_intra_profile() {
    // High 10 Intra: profile_idc = 110, constraint_set3_flag = 1 (0x10).
    let sps = make_high10_sps(&High10SpsCfg {
        constraint_flags: 0x10,
        mb_w: 1,
        mb_h: 1,
        ..Default::default()
    });
    let pps = make_high10_pps(&High10PpsCfg::default());
    let mut idr = BitWriter::new();
    idr.write_ue(0);
    idr.write_ue(2);
    idr.write_ue(0);
    idr.write_bits(4, 0);
    idr.write_ue(0);
    idr.write_bits(2, 0);
    idr.write_se(0);
    write_ipcm_mb_cavlc(&mut idr, 25, 10, 1, 777, 333, 666);
    let idr_nal = idr.into_annexb(0x65);

    let bs = concat_nals(&[&sps, &pps, &idr_nal]);
    let (frames, bytes, dims) = decode_synth_u16_bytes(&bs, EVideoFormatType::videoFormatI010, false);
    assert_eq!(frames, 1);
    assert_eq!(dims, vec![(16, 16)]);
    assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 777);
    assert_eq!(
        sha1_hex(&bytes),
        "ce588efc0905bf1dc66b104d5701050bef420fdb"
    );
    maybe_check_against_ffmpeg("high10_intra_profile", &bs, "yuv420p10le", &bytes);
}

#[test]
pub(crate) fn test_h10_out_of_scope_sps_rejected_cleanly() {
    let cases: [(&str, High10SpsCfg); 6] = [
        (
            "asymmetric_bd_10_8",
            High10SpsCfg {
                bd_luma_minus8: 2,
                bd_chroma_minus8: 0,
                ..Default::default()
            },
        ),
        (
            "bit_depth_11",
            High10SpsCfg {
                bd_luma_minus8: 3,
                bd_chroma_minus8: 3,
                ..Default::default()
            },
        ),
        (
            "chroma_422",
            High10SpsCfg {
                chroma_format_idc: 2,
                ..Default::default()
            },
        ),
        (
            "chroma_444",
            High10SpsCfg {
                chroma_format_idc: 3,
                ..Default::default()
            },
        ),
        (
            "interlaced_frame_mbs_only_0",
            High10SpsCfg {
                frame_mbs_only: false,
                ..Default::default()
            },
        ),
        (
            "qpprime_y_zero_transform_bypass",
            High10SpsCfg {
                qpprime_bypass: true,
                ..Default::default()
            },
        ),
    ];

    for (label, cfg) in cases {
        let sps = make_high10_sps(&cfg);
        let pps = make_high10_pps(&High10PpsCfg::default());
        let bs = concat_nals(&[&sps, &pps]);
        let res = common::decode_bytes_per_nal(&bs, label, false);
        assert_eq!(res.frames, 0, "{label}: rejected SPS must produce 0 frames");
        assert_ne!(
            res.state_union.0 & (DECODING_STATE::dsBitstreamError.0 | DECODING_STATE::dsNoParamSets.0),
            0,
            "{label}: expected dsBitstreamError or dsNoParamSets, got {:?}",
            res.state_union
        );
    }
}

/// Optional external ITU-T H.264.1 High 10 conformance vectors (`FREH10-1`, `FREH10-2`,
/// `PPH10I1..3`, plus rejection checks on interlaced `PPH10I4..7`), gated on
/// `OPENH264_HIGH10_CONFORMANCE_DIR`.
#[test]
#[ignore = "requires OPENH264_HIGH10_CONFORMANCE_DIR pointing to ITU-T H.264.1 High 10 vectors"]
pub(crate) fn test_external_itu_high10_vectors() {
    let dir = PathBuf::from(
        std::env::var_os("OPENH264_HIGH10_CONFORMANCE_DIR")
            .expect("OPENH264_HIGH10_CONFORMANCE_DIR must be set"),
    );

    let find_stream = |stem: &str| -> Option<PathBuf> {
        for ext in ["264", "h264", "bit", "jsv"] {
            let direct = dir.join(format!("{stem}.{ext}"));
            if direct.exists() {
                return Some(direct);
            }
            let sub = dir.join(stem).join(format!("{stem}.{ext}"));
            if sub.exists() {
                return Some(sub);
            }
        }
        None
    };

    // Progressive High 10 vectors must decode error-free and produce at least one I010 frame
    // with identical SHA-1 across PerNal, PerAu, and NoDelay modes.
    let progressive_stems = [
        "FREH10-1",
        "FREH10-2",
        "PPH10I1_Panasonic_A",
        "PPH10I2_Panasonic_A",
        "PPH10I3_Panasonic_A",
    ];
    let mut found_any = false;
    for stem in progressive_stems {
        if let Some(path) = find_stream(stem) {
            found_any = true;
            let data = std::fs::read(&path).unwrap();
            let aus = common::split_access_units(&data);
            let r_nal = common::decode_bytes_per_nal(&data, stem, false);
            let r_au = common::decode_access_units(&aus, stem, false);
            let r_nd = common::decode_access_units_no_delay(&aus, stem, false);
            assert_eq!(r_nal.state_union, DECODING_STATE::dsErrorFree, "{stem} PerNal");
            assert_eq!(r_au.state_union, DECODING_STATE::dsErrorFree, "{stem} PerAu");
            assert_eq!(r_nd.state_union, DECODING_STATE::dsErrorFree, "{stem} NoDelay");
            assert!(r_nal.frames > 0, "{stem}: expected >0 frames");
            assert_eq!(r_nal.frames, r_au.frames, "{stem}: PerNal vs PerAu count");
            assert_eq!(r_nal.frames, r_nd.frames, "{stem}: PerNal vs NoDelay count");
            assert_eq!(r_nal.sha1, r_au.sha1, "{stem}: PerNal vs PerAu SHA-1");
            assert_eq!(r_nal.sha1, r_nd.sha1, "{stem}: PerNal vs NoDelay SHA-1");
        }
    }

    // Interlaced/MBAFF High 10 vectors (`PPH10I4..7`) are out of progressive scope and must be
    // rejected cleanly with zero panics and zero output frames.
    let interlaced_stems = [
        "PPH10I4_Panasonic_A",
        "PPH10I5_Panasonic_A",
        "PPH10I6_Panasonic_A",
        "PPH10I7_Panasonic_A",
    ];
    for stem in interlaced_stems {
        if let Some(path) = find_stream(stem) {
            found_any = true;
            let data = std::fs::read(&path).unwrap();
            let res = common::decode_bytes_per_nal(&data, stem, false);
            assert_eq!(res.frames, 0, "{stem}: interlaced High 10 must emit 0 frames");
            assert_ne!(
                res.state_union,
                DECODING_STATE::dsErrorFree,
                "{stem}: interlaced High 10 must report error state"
            );
        }
    }

    assert!(
        found_any,
        "no ITU-T High 10 vectors found under {}",
        Path::new(&dir).display()
    );
}
