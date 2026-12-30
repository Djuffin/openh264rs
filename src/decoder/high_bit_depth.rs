// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Safe scalar `u16` / `i32` reconstruction, motion compensation, intra prediction,
//! inverse transform, in-loop deblocking, border expansion, and `I_PCM` unpacking
//! kernels for H.264 high-bit-depth (>8-bit, e.g. High 10) profiles.
//!
//! All arithmetic follows ITU-T H.264 Clauses 7.3.5, 8.3, 8.4.2, 8.4.3, 8.5.12,
//! 8.5.13, and 8.7 verbatim, with stride-parameterized cursors and explicit
//! `PicFormat` metadata so future interlaced, monochrome (4:0:0), and 4:4:4
//! extensions slot in cleanly.

#![forbid(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]

use crate::common::deblocking_common::{alpha_table, beta_table, tc0_table};
use crate::common::macros::WELS_CLIP3;
use crate::decoder::deblocking::{LEFT_FLAG_MASK, TOP_FLAG_MASK};
use crate::decoder::decoder_context::SDeblockingFilter;
use crate::decoder::decoder_core::DqLayerState;
use crate::decoder::progressive_pic::{
    PAD_CHROMA, PAD_LUMA, PicFormat, PicPlanesMut, ROW_PX_CHROMA, ROW_PX_LUMA,
};
use crate::safe::plane::{PlaneBandMut, PlaneBandMut16, PlaneCursor16, PlaneCursorMut16};

// ============================================================================
// Sample Clipping
// ============================================================================

#[inline(always)]
pub(crate) fn clip_sample(v: i32, max_val: u16) -> u16 {
    v.clamp(0, max_val as i32) as u16
}

#[inline(always)]
pub(crate) fn clip_sample_i64(v: i64, max_val: u16) -> u16 {
    v.clamp(0, max_val as i64) as u16
}

// ============================================================================
// Inverse Integer Transforms (H.264 Clauses 8.5.12.2 & 8.5.13.2)
// ============================================================================

/// 4x4 inverse integer DCT of `rs` (`i32` scaled coefficients) in `i64`
/// precision, added to `pred` and saturated to `[0, max_val]`.
pub(crate) fn idct_4x4_add_u16(pred: &mut PlaneCursorMut16<'_>, rs: &[i32; 16], max_val: u16) {
    let mut tmp = [0i64; 16];
    for i in 0..4 {
        let y = i << 2;
        let r0 = rs[y] as i64;
        let r1 = rs[y + 1] as i64;
        let r2 = rs[y + 2] as i64;
        let r3 = rs[y + 3] as i64;

        let t0 = r0 + r2;
        let t1 = r0 - r2;
        let t2 = (r1 >> 1) - r3;
        let t3 = r1 + (r3 >> 1);

        tmp[y] = t0 + t3;
        tmp[y + 1] = t1 + t2;
        tmp[y + 2] = t1 - t2;
        tmp[y + 3] = t0 - t3;
    }

    let mut res = [[0i64; 4]; 4];
    for i in 0..4 {
        let s0 = tmp[i];
        let s4 = tmp[i + 4];
        let s8 = tmp[i + 8];
        let s12 = tmp[i + 12];

        let t1 = s0 + s8;
        let t2 = s4 + (s12 >> 1);
        res[0][i] = (32 + t1 + t2) >> 6;
        res[3][i] = (32 + t1 - t2) >> 6;

        let t1 = s0 - s8;
        let t2 = (s4 >> 1) - s12;
        res[1][i] = (32 + t1 + t2) >> 6;
        res[2][i] = (32 + t1 - t2) >> 6;
    }

    for (dy, r) in res.iter().enumerate() {
        let row = pred.row_mut(dy as isize, 0, 4);
        for (p, &v) in row.iter_mut().zip(r.iter()) {
            *p = clip_sample_i64(v + *p as i64, max_val);
        }
    }
}

/// Four-block 4x4 inverse integer DCT over one 8x8 quadrant for >8-bit planes.
pub(crate) fn idct_four_4x4_add_u16(
    pred: &mut PlaneCursorMut16<'_>,
    rs: &[i32; 64],
    nzc: &[i8; 6],
    max_val: u16,
) {
    const SUBS: [(isize, isize, usize); 4] = [(0, 0, 0), (4, 0, 1), (0, 4, 4), (4, 4, 5)];
    for (k, &(dx, dy, n)) in SUBS.iter().enumerate() {
        let start = k << 4;
        if nzc[n] != 0 || rs[start] != 0 {
            if let Some(block) = rs.get(start..start + 16).and_then(|s| s.try_into().ok()) {
                idct_4x4_add_u16(&mut pred.reborrow(dx, dy), block, max_val);
            }
        }
    }
}

/// 8x8 inverse integer DCT (FRExt / High 10, Clause 8.5.13.2) in `i64`
/// precision, added to `pred` and saturated to `[0, max_val]`.
pub(crate) fn idct_8x8_add_u16(pred: &mut PlaneCursorMut16<'_>, rs: &[i32; 64], max_val: u16) {
    let mut tmp = [0i64; 64];
    let mut res = [0i64; 64];

    // Horizontal 1D 8-point inverse transform.
    for i in 0..8 {
        let base = i << 3;
        let p: [i64; 8] = core::array::from_fn(|j| rs[base + j] as i64);

        let a0 = p[0] + p[4];
        let a1 = p[0] - p[4];
        let a2 = p[6] - (p[2] >> 1);
        let a3 = p[2] + (p[6] >> 1);

        let b0 = a0 + a3;
        let b2 = a1 - a2;
        let b4 = a1 + a2;
        let b6 = a0 - a3;

        let e0 = -p[3] + p[5] - p[7] - (p[7] >> 1);
        let e1 = p[1] + p[7] - p[3] - (p[3] >> 1);
        let e2 = -p[1] + p[7] + p[5] + (p[5] >> 1);
        let e3 = p[3] + p[5] + p[1] + (p[1] >> 1);

        let b1 = e0 + (e3 >> 2);
        let b3 = e1 + (e2 >> 2);
        let b5 = e2 - (e1 >> 2);
        let b7 = e3 - (e0 >> 2);

        tmp[base] = b0 + b7;
        tmp[base + 1] = b2 - b5;
        tmp[base + 2] = b4 + b3;
        tmp[base + 3] = b6 + b1;
        tmp[base + 4] = b6 - b1;
        tmp[base + 5] = b4 - b3;
        tmp[base + 6] = b2 + b5;
        tmp[base + 7] = b0 - b7;
    }

    // Vertical 1D 8-point inverse transform.
    for i in 0..8 {
        let p: [i64; 8] = core::array::from_fn(|j| tmp[i + (j << 3)]);

        let a0 = p[0] + p[4];
        let a1 = p[0] - p[4];
        let a2 = p[6] - (p[2] >> 1);
        let a3 = p[2] + (p[6] >> 1);

        let b0 = a0 + a3;
        let b2 = a1 - a2;
        let b4 = a1 + a2;
        let b6 = a0 - a3;

        let e0 = -p[3] + p[5] - p[7] - (p[7] >> 1);
        let e1 = p[1] + p[7] - p[3] - (p[3] >> 1);
        let e2 = -p[1] + p[7] + p[5] + (p[5] >> 1);
        let e3 = p[3] + p[5] + p[1] + (p[1] >> 1);

        let b1 = e0 + (e3 >> 2);
        let b3 = e1 + (e2 >> 2);
        let b5 = e2 - (e1 >> 2);
        let b7 = e3 - (e0 >> 2);

        res[i] = b0 + b7;
        res[8 + i] = b2 - b5;
        res[16 + i] = b4 + b3;
        res[24 + i] = b6 + b1;
        res[32 + i] = b6 - b1;
        res[40 + i] = b4 - b3;
        res[48 + i] = b2 + b5;
        res[56 + i] = b0 - b7;
    }

    for i in 0..8 {
        let row = pred.row_mut(i as isize, 0, 8);
        for (j, dst) in row.iter_mut().enumerate() {
            let delta = (32 + res[(i << 3) + j]) >> 6;
            *dst = clip_sample_i64(delta + *dst as i64, max_val);
        }
    }
}

// ============================================================================
// Spatial Intra Prediction (H.264 Clause 8.3)
// ============================================================================

#[inline(always)]
fn tap3_u16(a: u16, b: u16, c: u16) -> u16 {
    ((a as u32 + ((b as u32) << 1) + c as u32 + 2) >> 2) as u16
}

#[inline(always)]
fn tap3_edge_u16(a: u16, b: u16) -> u16 {
    ((a as u32 * 3 + b as u32 + 2) >> 2) as u16
}

#[inline(always)]
fn tap2_u16(a: u16, b: u16) -> u16 {
    ((a as u32 + b as u32 + 1) >> 1) as u16
}

/// 4x4 luma intra prediction for >8-bit planes.
///
/// Mode index matches `pGetI4x4LumaPredFunc[0..14]`:
/// `0:V, 1:H, 2:DC, 3:DDL, 4:DDR, 5:VR, 6:HD, 7:VL, 8:HU,
///  9:DC_Left, 10:DC_Top, 11:DC_NA, 12:DDL_Top, 13:VL_Top`.
pub(crate) fn intra_4x4_u16(pred: &mut PlaneCursorMut16<'_>, mode: usize, bit_depth: u8) {
    let neutral = 1u16 << (bit_depth - 1);
    match mode {
        0 => {
            // Vertical
            let top: [u16; 4] = pred.row_n(-1, 0);
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 4).copy_from_slice(&top);
            }
        }
        1 => {
            // Horizontal
            let left: [u16; 4] = core::array::from_fn(|i| pred.at(-1, i as isize));
            for (dy, &v) in left.iter().enumerate() {
                pred.row_mut(dy as isize, 0, 4).fill(v);
            }
        }
        2 => {
            // DC (top + left)
            let top: [u16; 4] = pred.row_n(-1, 0);
            let mut sum: u32 = top.iter().map(|&v| v as u32).sum();
            for i in 0..4isize {
                sum += pred.at(-1, i) as u32;
            }
            let mean = ((sum + 4) >> 3) as u16;
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 4).fill(mean);
            }
        }
        3 => {
            // DDL
            let t: [u16; 8] = pred.row_n(-1, 0);
            let d = |i: usize| t[i] as u32;
            let list = [
                ((2 + d(0) + d(2) + (d(1) << 1)) >> 2) as u16,
                ((2 + d(1) + d(3) + (d(2) << 1)) >> 2) as u16,
                ((2 + d(2) + d(4) + (d(3) << 1)) >> 2) as u16,
                ((2 + d(3) + d(5) + (d(4) << 1)) >> 2) as u16,
                ((2 + d(4) + d(6) + (d(5) << 1)) >> 2) as u16,
                ((2 + d(5) + d(7) + (d(6) << 1)) >> 2) as u16,
                ((2 + d(6) + d(7) + (d(7) << 1)) >> 2) as u16,
            ];
            for dy in 0..4usize {
                pred.row_mut(dy as isize, 0, 4)
                    .copy_from_slice(&list[dy..dy + 4]);
            }
        }
        4 => {
            // DDR
            let lt = pred.at(-1, -1) as u32;
            let l0 = pred.at(-1, 0) as u32;
            let l1 = pred.at(-1, 1) as u32;
            let l2 = pred.at(-1, 2) as u32;
            let l3 = pred.at(-1, 3) as u32;
            let top: [u16; 4] = pred.row_n(-1, 0);
            let (t0, t1, t2, t3) = (top[0] as u32, top[1] as u32, top[2] as u32, top[3] as u32);
            let tl0 = 1 + lt + l0;
            let lt0 = 1 + lt + t0;
            let t01 = 1 + t0 + t1;
            let t12 = 1 + t1 + t2;
            let t23 = 1 + t2 + t3;
            let l01 = 1 + l0 + l1;
            let l12 = 1 + l1 + l2;
            let l23 = 1 + l2 + l3;
            let ddr0 = ((tl0 + lt0) >> 2) as u16;
            let ddr1 = ((lt0 + t01) >> 2) as u16;
            let ddr2 = ((t01 + t12) >> 2) as u16;
            let ddr3 = ((t12 + t23) >> 2) as u16;
            let ddr4 = ((tl0 + l01) >> 2) as u16;
            let ddr5 = ((l01 + l12) >> 2) as u16;
            let ddr6 = ((l12 + l23) >> 2) as u16;
            pred.row_mut(0, 0, 4)
                .copy_from_slice(&[ddr0, ddr1, ddr2, ddr3]);
            pred.row_mut(1, 0, 4)
                .copy_from_slice(&[ddr4, ddr0, ddr1, ddr2]);
            pred.row_mut(2, 0, 4)
                .copy_from_slice(&[ddr5, ddr4, ddr0, ddr1]);
            pred.row_mut(3, 0, 4)
                .copy_from_slice(&[ddr6, ddr5, ddr4, ddr0]);
        }
        5 => {
            // VR
            let lt = pred.at(-1, -1) as u32;
            let l0 = pred.at(-1, 0) as u32;
            let l1 = pred.at(-1, 1) as u32;
            let l2 = pred.at(-1, 2) as u32;
            let top: [u16; 4] = pred.row_n(-1, 0);
            let (t0, t1, t2, t3) = (top[0] as u32, top[1] as u32, top[2] as u32, top[3] as u32);
            let vr0 = ((1 + lt + t0) >> 1) as u16;
            let vr1 = ((1 + t0 + t1) >> 1) as u16;
            let vr2 = ((1 + t1 + t2) >> 1) as u16;
            let vr3 = ((1 + t2 + t3) >> 1) as u16;
            let vr4 = ((2 + l0 + (lt << 1) + t0) >> 2) as u16;
            let vr5 = ((2 + lt + (t0 << 1) + t1) >> 2) as u16;
            let vr6 = ((2 + t0 + (t1 << 1) + t2) >> 2) as u16;
            let vr7 = ((2 + t1 + (t2 << 1) + t3) >> 2) as u16;
            let vr8 = ((2 + lt + (l0 << 1) + l1) >> 2) as u16;
            let vr9 = ((2 + l0 + (l1 << 1) + l2) >> 2) as u16;
            pred.row_mut(0, 0, 4).copy_from_slice(&[vr0, vr1, vr2, vr3]);
            pred.row_mut(1, 0, 4).copy_from_slice(&[vr4, vr5, vr6, vr7]);
            pred.row_mut(2, 0, 4).copy_from_slice(&[vr8, vr0, vr1, vr2]);
            pred.row_mut(3, 0, 4).copy_from_slice(&[vr9, vr4, vr5, vr6]);
        }
        6 => {
            // HD
            let lt = pred.at(-1, -1) as u32;
            let l0 = pred.at(-1, 0) as u32;
            let l1 = pred.at(-1, 1) as u32;
            let l2 = pred.at(-1, 2) as u32;
            let l3 = pred.at(-1, 3) as u32;
            let top: [u16; 3] = pred.row_n(-1, 0);
            let (t0, t1, t2) = (top[0] as u32, top[1] as u32, top[2] as u32);
            let hd0 = ((1 + lt + l0) >> 1) as u16;
            let hd1 = ((2 + lt + (l0 << 1) + l1) >> 2) as u16;
            let hd2 = ((1 + l0 + l1) >> 1) as u16;
            let hd3 = ((2 + l0 + (l1 << 1) + l2) >> 2) as u16;
            let hd4 = ((1 + l1 + l2) >> 1) as u16;
            let hd5 = ((2 + l1 + (l2 << 1) + l3) >> 2) as u16;
            let hd6 = ((1 + l2 + l3) >> 1) as u16;
            let hd7 = ((2 + l0 + (lt << 1) + t0) >> 2) as u16;
            let hd8 = ((2 + lt + (t0 << 1) + t1) >> 2) as u16;
            let hd9 = ((2 + t0 + (t1 << 1) + t2) >> 2) as u16;
            pred.row_mut(0, 0, 4).copy_from_slice(&[hd0, hd7, hd8, hd9]);
            pred.row_mut(1, 0, 4).copy_from_slice(&[hd2, hd1, hd0, hd7]);
            pred.row_mut(2, 0, 4).copy_from_slice(&[hd4, hd3, hd2, hd1]);
            pred.row_mut(3, 0, 4).copy_from_slice(&[hd6, hd5, hd4, hd3]);
        }
        7 => {
            // VL
            let top: [u16; 7] = pred.row_n(-1, 0);
            let t = |i: usize| top[i] as u32;
            let vl0 = ((1 + t(0) + t(1)) >> 1) as u16;
            let vl1 = ((1 + t(1) + t(2)) >> 1) as u16;
            let vl2 = ((1 + t(2) + t(3)) >> 1) as u16;
            let vl3 = ((1 + t(3) + t(4)) >> 1) as u16;
            let vl4 = ((1 + t(4) + t(5)) >> 1) as u16;
            let vl5 = ((2 + t(0) + (t(1) << 1) + t(2)) >> 2) as u16;
            let vl6 = ((2 + t(1) + (t(2) << 1) + t(3)) >> 2) as u16;
            let vl7 = ((2 + t(2) + (t(3) << 1) + t(4)) >> 2) as u16;
            let vl8 = ((2 + t(3) + (t(4) << 1) + t(5)) >> 2) as u16;
            let vl9 = ((2 + t(4) + (t(5) << 1) + t(6)) >> 2) as u16;
            pred.row_mut(0, 0, 4).copy_from_slice(&[vl0, vl1, vl2, vl3]);
            pred.row_mut(1, 0, 4).copy_from_slice(&[vl5, vl6, vl7, vl8]);
            pred.row_mut(2, 0, 4).copy_from_slice(&[vl1, vl2, vl3, vl4]);
            pred.row_mut(3, 0, 4).copy_from_slice(&[vl6, vl7, vl8, vl9]);
        }
        8 => {
            // HU
            let l0 = pred.at(-1, 0) as u32;
            let l1 = pred.at(-1, 1) as u32;
            let l2 = pred.at(-1, 2) as u32;
            let l3 = pred.at(-1, 3) as u32;
            let l01 = 1 + l0 + l1;
            let l12 = 1 + l1 + l2;
            let l23 = 1 + l2 + l3;
            let hu0 = (l01 >> 1) as u16;
            let hu1 = ((l01 + l12) >> 2) as u16;
            let hu2 = (l12 >> 1) as u16;
            let hu3 = ((l12 + l23) >> 2) as u16;
            let hu4 = (l23 >> 1) as u16;
            let hu5 = ((1 + l23 + (l3 << 1)) >> 2) as u16;
            let l3 = l3 as u16;
            pred.row_mut(0, 0, 4).copy_from_slice(&[hu0, hu1, hu2, hu3]);
            pred.row_mut(1, 0, 4).copy_from_slice(&[hu2, hu3, hu4, hu5]);
            pred.row_mut(2, 0, 4).copy_from_slice(&[hu4, hu5, l3, l3]);
            pred.row_mut(3, 0, 4).copy_from_slice(&[l3, l3, l3, l3]);
        }
        9 => {
            // DC Left
            let mut sum = 0u32;
            for i in 0..4isize {
                sum += pred.at(-1, i) as u32;
            }
            let mean = ((sum + 2) >> 2) as u16;
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 4).fill(mean);
            }
        }
        10 => {
            // DC Top
            let top: [u16; 4] = pred.row_n(-1, 0);
            let sum: u32 = top.iter().map(|&v| v as u32).sum();
            let mean = ((sum + 2) >> 2) as u16;
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 4).fill(mean);
            }
        }
        11 => {
            // DC NA
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 4).fill(neutral);
            }
        }
        12 => {
            // DDL Top (top-right unavailable: replicate T3)
            let t = pred.row_n::<4>(-1, 0).map(|v| v as u32);
            let t01 = 1 + t[0] + t[1];
            let t12 = 1 + t[1] + t[2];
            let t23 = 1 + t[2] + t[3];
            let t33 = 1 + (t[3] << 1);
            let d3 = (t33 >> 1) as u16;
            let list = [
                ((t01 + t12) >> 2) as u16,
                ((t12 + t23) >> 2) as u16,
                ((t23 + t33) >> 2) as u16,
                d3,
                d3,
                d3,
                d3,
            ];
            for dy in 0..4usize {
                pred.row_mut(dy as isize, 0, 4)
                    .copy_from_slice(&list[dy..dy + 4]);
            }
        }
        13 => {
            // VL Top (top-right unavailable: replicate T3)
            let t = pred.row_n::<4>(-1, 0).map(|v| v as u32);
            let t01 = 1 + t[0] + t[1];
            let t12 = 1 + t[1] + t[2];
            let t23 = 1 + t[2] + t[3];
            let t33 = 1 + (t[3] << 1);
            let v3 = (t33 >> 1) as u16;
            let list = [
                (t01 >> 1) as u16,
                (t12 >> 1) as u16,
                (t23 >> 1) as u16,
                v3,
                v3,
                ((t01 + t12) >> 2) as u16,
                ((t12 + t23) >> 2) as u16,
                ((t23 + t33) >> 2) as u16,
                v3,
                v3,
            ];
            for (dy, &o) in [0usize, 5, 1, 6].iter().enumerate() {
                pred.row_mut(dy as isize, 0, 4)
                    .copy_from_slice(&list[o..o + 4]);
            }
        }
        _ => {}
    }
}

fn i8x8_filter_top8_u16(pred: &PlaneCursorMut16<'_>, tl_avail: bool, tr_avail: bool) -> [u16; 8] {
    let t: [u16; 8] = pred.row_n(-1, 0);
    let mut f = [0u16; 8];
    f[0] = if tl_avail {
        tap3_u16(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge_u16(t[0], t[1])
    };
    for i in 1..7 {
        f[i] = tap3_u16(t[i - 1], t[i], t[i + 1]);
    }
    f[7] = if tr_avail {
        tap3_u16(t[6], t[7], pred.at(8, -1))
    } else {
        tap3_edge_u16(t[7], t[6])
    };
    f
}

fn i8x8_filter_left8_u16(pred: &PlaneCursorMut16<'_>, tl_avail: bool) -> [u16; 8] {
    let l: [u16; 8] = core::array::from_fn(|i| pred.at(-1, i as isize));
    let mut f = [0u16; 8];
    f[0] = if tl_avail {
        tap3_u16(pred.at(-1, -1), l[0], l[1])
    } else {
        tap3_edge_u16(l[0], l[1])
    };
    for i in 1..7 {
        f[i] = tap3_u16(l[i - 1], l[i], l[i + 1]);
    }
    f[7] = tap3_edge_u16(l[7], l[6]);
    f
}

#[inline(always)]
fn i8x8_filter_tl_u16(pred: &PlaneCursorMut16<'_>) -> u16 {
    tap3_u16(pred.at(-1, 0), pred.at(-1, -1), pred.at(0, -1))
}

fn i8x8_filter_top16_u16(pred: &PlaneCursorMut16<'_>, tl_avail: bool) -> [u16; 16] {
    let t: [u16; 16] = pred.row_n(-1, 0);
    let mut f = [0u16; 16];
    f[0] = if tl_avail {
        tap3_u16(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge_u16(t[0], t[1])
    };
    for i in 1..15 {
        f[i] = tap3_u16(t[i - 1], t[i], t[i + 1]);
    }
    f[15] = tap3_edge_u16(t[15], t[14]);
    f
}

fn i8x8_filter_top16_edge_u16(pred: &PlaneCursorMut16<'_>, tl_avail: bool) -> [u16; 16] {
    let t: [u16; 8] = pred.row_n(-1, 0);
    let mut f = [0u16; 16];
    f[0] = if tl_avail {
        tap3_u16(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge_u16(t[0], t[1])
    };
    for i in 1..7 {
        f[i] = tap3_u16(t[i - 1], t[i], t[i + 1]);
    }
    f[7] = tap3_edge_u16(t[7], t[6]);
    f[8..].fill(t[7]);
    f
}

fn i8x8_pred_ddl_body_u16(pred: &mut PlaneCursorMut16<'_>, f: &[u16; 16]) {
    for i in 0..8 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8 {
            row[j] = if i == 7 && j == 7 {
                tap3_edge_u16(f[15], f[14])
            } else {
                tap3_u16(f[i + j], f[i + j + 1], f[i + j + 2])
            };
        }
    }
}

fn i8x8_pred_vl_body_u16(pred: &mut PlaneCursorMut16<'_>, f: &[u16; 16]) {
    for i in 0..8 {
        let base = i >> 1;
        let row = pred.row_mut(i as isize, 0, 8);
        if i & 0x01 == 0 {
            for j in 0..8 {
                row[j] = tap2_u16(f[j + base], f[j + base + 1]);
            }
        } else {
            for j in 0..8 {
                row[j] = tap3_u16(f[j + base], f[j + base + 1], f[j + base + 2]);
            }
        }
    }
}

/// 8x8 luma intra prediction for >8-bit planes (Clause 8.3.2).
///
/// Mode index matches `pGetI8x8LumaPredFunc[0..14]`.
pub(crate) fn intra_8x8_u16(
    pred: &mut PlaneCursorMut16<'_>,
    mode: usize,
    tl_avail: bool,
    tr_avail: bool,
    bit_depth: u8,
) {
    let neutral = 1u16 << (bit_depth - 1);
    match mode {
        0 => {
            let f = i8x8_filter_top8_u16(pred, tl_avail, tr_avail);
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).copy_from_slice(&f);
            }
        }
        1 => {
            let f = i8x8_filter_left8_u16(pred, tl_avail);
            for (dy, &v) in f.iter().enumerate() {
                pred.row_mut(dy as isize, 0, 8).fill(v);
            }
        }
        2 => {
            let fl = i8x8_filter_left8_u16(pred, tl_avail);
            let ft = i8x8_filter_top8_u16(pred, tl_avail, tr_avail);
            let total: u32 = fl.iter().chain(ft.iter()).map(|&v| v as u32).sum();
            let mean = ((total + 8) >> 4) as u16;
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).fill(mean);
            }
        }
        3 => {
            let f = i8x8_filter_top16_u16(pred, tl_avail);
            i8x8_pred_ddl_body_u16(pred, &f);
        }
        4 => {
            let ftl = i8x8_filter_tl_u16(pred);
            let fl = i8x8_filter_left8_u16(pred, true);
            let ft = i8x8_filter_top8_u16(pred, true, tr_avail);
            for i in 0..8usize {
                let row = pred.row_mut(i as isize, 0, 8);
                for j in 0..i.saturating_sub(1) {
                    row[j] = tap3_u16(fl[i - j - 2], fl[i - j - 1], fl[i - j]);
                }
                if i >= 1 {
                    row[i - 1] = tap3_u16(ftl, fl[0], fl[1]);
                }
                row[i] = tap3_u16(ft[0], ftl, fl[0]);
                if i < 7 {
                    row[i + 1] = tap3_u16(ftl, ft[0], ft[1]);
                }
                for j in (i + 2)..8 {
                    row[j] = tap3_u16(ft[j - i - 2], ft[j - i - 1], ft[j - i]);
                }
            }
        }
        5 => {
            let ftl = i8x8_filter_tl_u16(pred);
            let fl = i8x8_filter_left8_u16(pred, true);
            let ft = i8x8_filter_top8_u16(pred, true, tr_avail);
            for i in 0..8i32 {
                let row = pred.row_mut(i as isize, 0, 8);
                for j in 0..8i32 {
                    let z = (j << 1) - i;
                    let zdiv = j - (i >> 1);
                    row[j as usize] = if z >= 0 {
                        if z & 0x01 == 0 {
                            if zdiv > 0 {
                                tap2_u16(ft[(zdiv - 1) as usize], ft[zdiv as usize])
                            } else {
                                tap2_u16(ftl, ft[0])
                            }
                        } else if zdiv > 1 {
                            tap3_u16(
                                ft[(zdiv - 2) as usize],
                                ft[(zdiv - 1) as usize],
                                ft[zdiv as usize],
                            )
                        } else {
                            tap3_u16(ftl, ft[0], ft[1])
                        }
                    } else if z == -1 {
                        tap3_u16(fl[0], ftl, ft[0])
                    } else if z < -2 {
                        tap3_u16(
                            fl[(-z - 1) as usize],
                            fl[(-z - 2) as usize],
                            fl[(-z - 3) as usize],
                        )
                    } else {
                        tap3_u16(fl[1], fl[0], ftl)
                    };
                }
            }
        }
        6 => {
            let ftl = i8x8_filter_tl_u16(pred);
            let fl = i8x8_filter_left8_u16(pred, true);
            let ft = i8x8_filter_top8_u16(pred, true, tr_avail);
            for i in 0..8i32 {
                let row = pred.row_mut(i as isize, 0, 8);
                for j in 0..8i32 {
                    let z = (i << 1) - j;
                    let zdiv = i - (j >> 1);
                    row[j as usize] = if z >= 0 {
                        if z & 0x01 == 0 {
                            if zdiv == 0 {
                                tap2_u16(ftl, fl[0])
                            } else {
                                tap2_u16(fl[(zdiv - 1) as usize], fl[zdiv as usize])
                            }
                        } else if zdiv == 1 {
                            tap3_u16(ftl, fl[0], fl[1])
                        } else {
                            tap3_u16(
                                fl[(zdiv - 2) as usize],
                                fl[(zdiv - 1) as usize],
                                fl[zdiv as usize],
                            )
                        }
                    } else if z == -1 {
                        tap3_u16(fl[0], ftl, ft[0])
                    } else if z < -2 {
                        tap3_u16(
                            ft[(-z - 1) as usize],
                            ft[(-z - 2) as usize],
                            ft[(-z - 3) as usize],
                        )
                    } else {
                        tap3_u16(ft[1], ft[0], ftl)
                    };
                }
            }
        }
        7 => {
            let f = i8x8_filter_top16_u16(pred, tl_avail);
            i8x8_pred_vl_body_u16(pred, &f);
        }
        8 => {
            let fl = i8x8_filter_left8_u16(pred, tl_avail);
            for i in 0..8i32 {
                let row = pred.row_mut(i as isize, 0, 8);
                for j in 0..8i32 {
                    let z = j + (i << 1);
                    row[j as usize] = if z < 13 {
                        let h = (z >> 1) as usize;
                        if z & 0x01 == 0 {
                            tap2_u16(fl[h], fl[h + 1])
                        } else {
                            tap3_u16(fl[h], fl[h + 1], fl[h + 2])
                        }
                    } else if z == 13 {
                        tap3_edge_u16(fl[7], fl[6])
                    } else {
                        fl[7]
                    };
                }
            }
        }
        9 => {
            let fl = i8x8_filter_left8_u16(pred, tl_avail);
            let total: u32 = fl.iter().map(|&v| v as u32).sum();
            let mean = ((total + 4) >> 3) as u16;
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).fill(mean);
            }
        }
        10 => {
            let ft = i8x8_filter_top8_u16(pred, tl_avail, tr_avail);
            let total: u32 = ft.iter().map(|&v| v as u32).sum();
            let mean = ((total + 4) >> 3) as u16;
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).fill(mean);
            }
        }
        11 => {
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).fill(neutral);
            }
        }
        12 => {
            let f = i8x8_filter_top16_edge_u16(pred, tl_avail);
            i8x8_pred_ddl_body_u16(pred, &f);
        }
        13 => {
            let f = i8x8_filter_top16_edge_u16(pred, tl_avail);
            i8x8_pred_vl_body_u16(pred, &f);
        }
        _ => {}
    }
}

/// 16x16 luma intra prediction for >8-bit planes (Clause 8.3.3).
///
/// Mode index matches `pGetI16x16LumaPredFunc[0..7]`:
/// `0:V, 1:H, 2:DC, 3:Plane, 4:DC_Left, 5:DC_Top, 6:DC_NA`.
pub(crate) fn intra_16x16_u16(pred: &mut PlaneCursorMut16<'_>, mode: usize, bit_depth: u8) {
    let max_val = (1u16 << bit_depth) - 1;
    let neutral = 1u16 << (bit_depth - 1);
    match mode {
        0 => {
            let top: [u16; 16] = pred.row_n(-1, 0);
            for dy in 0..16isize {
                pred.row_mut(dy, 0, 16).copy_from_slice(&top);
            }
        }
        1 => {
            let left: [u16; 16] = core::array::from_fn(|i| pred.at(-1, i as isize));
            for (dy, &v) in left.iter().enumerate() {
                pred.row_mut(dy as isize, 0, 16).fill(v);
            }
        }
        2 => {
            let top: [u16; 16] = pred.row_n(-1, 0);
            let mut sum: u32 = top.iter().map(|&v| v as u32).sum();
            for i in 0..16isize {
                sum += pred.at(-1, i) as u32;
            }
            let mean = ((sum + 16) >> 5) as u16;
            for dy in 0..16isize {
                pred.row_mut(dy, 0, 16).fill(mean);
            }
        }
        3 => {
            let top: [u16; 17] = pred.row_n(-1, -1);
            let mut left = [0u16; 17];
            left[0] = top[0];
            for i in 0..16 {
                left[1 + i] = pred.at(-1, i as isize);
            }
            let mut top_sum: i32 = 0;
            let mut left_sum: i32 = 0;
            for i in 0..8usize {
                top_sum += (i as i32 + 1) * (top[9 + i] as i32 - top[7 - i] as i32);
                left_sum += (i as i32 + 1) * (left[9 + i] as i32 - left[7 - i] as i32);
            }
            let a = (left[16] as i32 + top[16] as i32) << 4;
            let b = (5 * top_sum + 32) >> 6;
            let c = (5 * left_sum + 32) >> 6;
            for y in 0..16i32 {
                let base = a + c * (y - 7) + 16;
                let row = pred.row_mut(y as isize, 0, 16);
                for (x, dst) in row.iter_mut().enumerate() {
                    *dst = clip_sample((base + b * (x as i32 - 7)) >> 5, max_val);
                }
            }
        }
        4 => {
            let mut sum = 0u32;
            for i in 0..16isize {
                sum += pred.at(-1, i) as u32;
            }
            let mean = ((sum + 8) >> 4) as u16;
            for dy in 0..16isize {
                pred.row_mut(dy, 0, 16).fill(mean);
            }
        }
        5 => {
            let top: [u16; 16] = pred.row_n(-1, 0);
            let sum: u32 = top.iter().map(|&v| v as u32).sum();
            let mean = ((sum + 8) >> 4) as u16;
            for dy in 0..16isize {
                pred.row_mut(dy, 0, 16).fill(mean);
            }
        }
        6 => {
            for dy in 0..16isize {
                pred.row_mut(dy, 0, 16).fill(neutral);
            }
        }
        _ => {}
    }
}

/// 8x8 chroma intra prediction for >8-bit 4:2:0 planes (Clause 8.3.4).
///
/// Mode index matches `pGetIChromaPredFunc[0..7]`:
/// `0:DC, 1:H, 2:V, 3:Plane, 4:DC_Left, 5:DC_Top, 6:DC_NA`.
pub(crate) fn intra_chroma_8x8_u16(pred: &mut PlaneCursorMut16<'_>, mode: usize, bit_depth: u8) {
    let max_val = (1u16 << bit_depth) - 1;
    let neutral = 1u16 << (bit_depth - 1);
    match mode {
        0 => {
            let top: [u16; 8] = pred.row_n(-1, 0);
            let left: [u16; 8] = core::array::from_fn(|i| pred.at(-1, i as isize));
            let sum_top0: u32 = top[0..4].iter().map(|&v| v as u32).sum();
            let sum_top1: u32 = top[4..8].iter().map(|&v| v as u32).sum();
            let sum_left0: u32 = left[0..4].iter().map(|&v| v as u32).sum();
            let sum_left1: u32 = left[4..8].iter().map(|&v| v as u32).sum();
            let m0 = ((sum_top0 + sum_left0 + 4) >> 3) as u16;
            let m1 = ((sum_top1 + 2) >> 2) as u16;
            let m2 = ((sum_left1 + 2) >> 2) as u16;
            let m3 = ((sum_top1 + sum_left1 + 4) >> 3) as u16;
            let up = [m0, m0, m0, m0, m1, m1, m1, m1];
            let dn = [m2, m2, m2, m2, m3, m3, m3, m3];
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 8).copy_from_slice(&up);
            }
            for dy in 4..8isize {
                pred.row_mut(dy, 0, 8).copy_from_slice(&dn);
            }
        }
        1 => {
            let left: [u16; 8] = core::array::from_fn(|i| pred.at(-1, i as isize));
            for (dy, &v) in left.iter().enumerate() {
                pred.row_mut(dy as isize, 0, 8).fill(v);
            }
        }
        2 => {
            let top: [u16; 8] = pred.row_n(-1, 0);
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).copy_from_slice(&top);
            }
        }
        3 => {
            let top: [u16; 9] = pred.row_n(-1, -1);
            let mut left = [0u16; 9];
            left[0] = top[0];
            for i in 0..8 {
                left[1 + i] = pred.at(-1, i as isize);
            }
            let mut top_sum: i32 = 0;
            let mut left_sum: i32 = 0;
            for i in 0..4usize {
                top_sum += (i as i32 + 1) * (top[5 + i] as i32 - top[3 - i] as i32);
                left_sum += (i as i32 + 1) * (left[5 + i] as i32 - left[3 - i] as i32);
            }
            let a = (left[8] as i32 + top[8] as i32) << 4;
            let b = (17 * top_sum + 16) >> 5;
            let c = (17 * left_sum + 16) >> 5;
            for y in 0..8i32 {
                let base = a + c * (y - 3) + 16;
                let row = pred.row_mut(y as isize, 0, 8);
                for (x, dst) in row.iter_mut().enumerate() {
                    *dst = clip_sample((base + b * (x as i32 - 3)) >> 5, max_val);
                }
            }
        }
        4 => {
            let left: [u16; 8] = core::array::from_fn(|i| pred.at(-1, i as isize));
            let up = ((left[0..4].iter().map(|&v| v as u32).sum::<u32>() + 2) >> 2) as u16;
            let dn = ((left[4..8].iter().map(|&v| v as u32).sum::<u32>() + 2) >> 2) as u16;
            for dy in 0..4isize {
                pred.row_mut(dy, 0, 8).fill(up);
            }
            for dy in 4..8isize {
                pred.row_mut(dy, 0, 8).fill(dn);
            }
        }
        5 => {
            let top: [u16; 8] = pred.row_n(-1, 0);
            let m0 = ((top[0..4].iter().map(|&v| v as u32).sum::<u32>() + 2) >> 2) as u16;
            let m1 = ((top[4..8].iter().map(|&v| v as u32).sum::<u32>() + 2) >> 2) as u16;
            let row = [m0, m0, m0, m0, m1, m1, m1, m1];
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).copy_from_slice(&row);
            }
        }
        6 => {
            for dy in 0..8isize {
                pred.row_mut(dy, 0, 8).fill(neutral);
            }
        }
        _ => {}
    }
}

// ============================================================================
// Motion Compensation & Weighted Prediction (H.264 Clauses 8.4.2.2 & 8.4.2.3)
// ============================================================================

#[inline(always)]
fn fir6_h(src: &PlaneCursor16<'_>, x: isize, y: isize) -> i32 {
    let r = src.row(y, x - 2, 6);
    (r[0] as i32 + r[5] as i32) - 5 * (r[1] as i32 + r[4] as i32) + 20 * (r[2] as i32 + r[3] as i32)
}

#[inline(always)]
fn fir6_v(src: &PlaneCursor16<'_>, x: isize, y: isize) -> i32 {
    (src.at(x, y - 2) as i32 + src.at(x, y + 3) as i32)
        - 5 * (src.at(x, y - 1) as i32 + src.at(x, y + 2) as i32)
        + 20 * (src.at(x, y) as i32 + src.at(x, y + 1) as i32)
}

#[inline(always)]
fn fir6_hv(src: &PlaneCursor16<'_>, x: isize, y: isize) -> i32 {
    let h0 = fir6_h(src, x, y - 2);
    let h1 = fir6_h(src, x, y - 1);
    let h2 = fir6_h(src, x, y);
    let h3 = fir6_h(src, x, y + 1);
    let h4 = fir6_h(src, x, y + 2);
    let h5 = fir6_h(src, x, y + 3);
    (h0 + h5) - 5 * (h1 + h4) + 20 * (h2 + h3)
}

#[inline(always)]
fn avg2_u16(a: u16, b: u16) -> u16 {
    ((a as u32 + b as u32 + 1) >> 1) as u16
}

/// Quarter-pel luma motion compensation for >8-bit planes (Clause 8.4.2.2.1).
pub(crate) fn mc_luma_u16(
    src: &PlaneCursor16<'_>,
    dst: &mut PlaneCursorMut16<'_>,
    w: usize,
    h: usize,
    mvx: i16,
    mvy: i16,
    max_val: u16,
) {
    let xf = (mvx & 3) as u8;
    let yf = (mvy & 3) as u8;
    if xf == 0 && yf == 0 {
        for y in 0..h {
            dst.row_mut(y as isize, 0, w)
                .copy_from_slice(src.row(y as isize, 0, w));
        }
        return;
    }

    let hhalf = |x: isize, y: isize| clip_sample((fir6_h(src, x, y) + 16) >> 5, max_val);
    let vhalf = |x: isize, y: isize| clip_sample((fir6_v(src, x, y) + 16) >> 5, max_val);
    let chalf = |x: isize, y: isize| clip_sample((fir6_hv(src, x, y) + 512) >> 10, max_val);

    for y in 0..h {
        let yi = y as isize;
        let row = dst.row_mut(yi, 0, w);
        for (x, out) in row.iter_mut().enumerate() {
            let xi = x as isize;
            *out = match (xf, yf) {
                (1, 0) => avg2_u16(src.at(xi, yi), hhalf(xi, yi)), // a
                (2, 0) => hhalf(xi, yi),                           // b
                (3, 0) => avg2_u16(src.at(xi + 1, yi), hhalf(xi, yi)), // c
                (0, 1) => avg2_u16(src.at(xi, yi), vhalf(xi, yi)), // d
                (0, 2) => vhalf(xi, yi),                           // h
                (0, 3) => avg2_u16(src.at(xi, yi + 1), vhalf(xi, yi)), // n
                (1, 1) => avg2_u16(hhalf(xi, yi), vhalf(xi, yi)),  // e
                (2, 1) => avg2_u16(hhalf(xi, yi), chalf(xi, yi)),  // f
                (3, 1) => avg2_u16(hhalf(xi, yi), vhalf(xi + 1, yi)), // g
                (1, 2) => avg2_u16(vhalf(xi, yi), chalf(xi, yi)),  // i
                (2, 2) => chalf(xi, yi),                           // j
                (3, 2) => avg2_u16(chalf(xi, yi), vhalf(xi + 1, yi)), // k
                (1, 3) => avg2_u16(vhalf(xi, yi), hhalf(xi, yi + 1)), // p
                (2, 3) => avg2_u16(chalf(xi, yi), hhalf(xi, yi + 1)), // q
                (3, 3) => avg2_u16(vhalf(xi + 1, yi), hhalf(xi, yi + 1)), // r
                _ => src.at(xi, yi),
            };
        }
    }
}

/// Eighth-pel bilinear chroma motion compensation for >8-bit planes (Clause 8.4.2.2.2).
pub(crate) fn mc_chroma_u16(
    src: &PlaneCursor16<'_>,
    dst: &mut PlaneCursorMut16<'_>,
    w: usize,
    h: usize,
    mvx: i16,
    mvy: i16,
) {
    let xf = (mvx & 7) as u32;
    let yf = (mvy & 7) as u32;
    if xf == 0 && yf == 0 {
        for y in 0..h {
            dst.row_mut(y as isize, 0, w)
                .copy_from_slice(src.row(y as isize, 0, w));
        }
        return;
    }
    let w00 = (8 - xf) * (8 - yf);
    let w10 = xf * (8 - yf);
    let w01 = (8 - xf) * yf;
    let w11 = xf * yf;
    for y in 0..h {
        let yi = y as isize;
        let r0 = src.row(yi, 0, w + 1);
        let r1 = src.row(yi + 1, 0, w + 1);
        let out = dst.row_mut(yi, 0, w);
        for x in 0..w {
            let sum = w00 * r0[x] as u32
                + w10 * r0[x + 1] as u32
                + w01 * r1[x] as u32
                + w11 * r1[x + 1] as u32
                + 32;
            out[x] = (sum >> 6) as u16;
        }
    }
}

/// In-place equal-weight bi-prediction average `(dst + src + 1) >> 1`.
pub(crate) fn pixel_avg_in_place_u16(
    dst: &mut PlaneCursorMut16<'_>,
    src: &PlaneCursor16<'_>,
    w: usize,
    h: usize,
) {
    for y in 0..h {
        let yi = y as isize;
        let srow = src.row(yi, 0, w);
        let drow = dst.row_mut(yi, 0, w);
        for (d, &s) in drow.iter_mut().zip(srow.iter()) {
            *d = avg2_u16(*d, s);
        }
    }
}

/// In-place explicit uni-prediction weighting (Clause 8.4.2.3.2, Eq. 8-274/8-275).
///
/// `raw_offset` is the unscaled bitstream `se(v)` offset in `[-128, 127]`; it is
/// scaled by `1 << (bit_depth - 8)` inside this kernel per Eq. (8-291)/(8-292).
pub(crate) fn weight_in_place_u16(
    dst: &mut PlaneCursorMut16<'_>,
    w: usize,
    h: usize,
    log2_wd: i32,
    weight: i32,
    raw_offset: i32,
    bit_depth: u8,
) {
    let max_val = (1u16 << bit_depth) - 1;
    let offset = raw_offset << (bit_depth - 8);
    if log2_wd >= 1 {
        let round = 1i32 << (log2_wd - 1);
        for y in 0..h {
            let row = dst.row_mut(y as isize, 0, w);
            for p in row.iter_mut() {
                let v = (((*p as i32) * weight + round) >> log2_wd) + offset;
                *p = clip_sample(v, max_val);
            }
        }
    } else {
        for y in 0..h {
            let row = dst.row_mut(y as isize, 0, w);
            for p in row.iter_mut() {
                let v = (*p as i32) * weight + offset;
                *p = clip_sample(v, max_val);
            }
        }
    }
}

/// In-place bi-prediction weighting (Clause 8.4.2.3.2, Eq. 8-276).
///
/// `raw_o0` and `raw_o1` are unscaled bitstream `se(v)` offsets (pass `0, 0` for
/// implicit weighting). Each is scaled by `1 << (bit_depth - 8)` BEFORE averaging
/// `((o0 + o1 + 1) >> 1)` per Eq. (8-296)/(8-297).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bi_weight_in_place_u16(
    dst: &mut PlaneCursorMut16<'_>,
    src: &PlaneCursor16<'_>,
    w: usize,
    h: usize,
    log2_wd: i32,
    w0: i32,
    raw_o0: i32,
    w1: i32,
    raw_o1: i32,
    bit_depth: u8,
) {
    let max_val = (1u16 << bit_depth) - 1;
    let shift = bit_depth - 8;
    let o0 = raw_o0 << shift;
    let o1 = raw_o1 << shift;
    let offset = (o0 + o1 + 1) >> 1;
    let round = 1i32 << log2_wd;
    let rshift = log2_wd + 1;
    for y in 0..h {
        let yi = y as isize;
        let srow = src.row(yi, 0, w);
        let drow = dst.row_mut(yi, 0, w);
        for (d, &s) in drow.iter_mut().zip(srow.iter()) {
            let v = (((*d as i32) * w0 + (s as i32) * w1 + round) >> rshift) + offset;
            *d = clip_sample(v, max_val);
        }
    }
}

// ============================================================================
// In-Loop Deblocking Filter (H.264 Clauses 8.7.2.2 - 8.7.2.4)
// ============================================================================

#[inline(always)]
fn alpha_beta_u16(qp: i32, alpha_off: i32, beta_off: i32, bit_depth: u8) -> (i32, i32, i32) {
    let shift = bit_depth - 8;
    let index_a = qp + alpha_off;
    let alpha = (alpha_table(index_a) as i32) << shift;
    let beta = (beta_table(qp + beta_off) as i32) << shift;
    (index_a, alpha, beta)
}

#[inline(always)]
fn filter_edge_sample_lt4_u16(
    pix: &mut PlaneCursorMut16<'_>,
    line_off: isize,
    step_x: isize,
    alpha: i32,
    beta: i32,
    tc0: i32,
    chroma_style: bool,
    max_val: u16,
) {
    let p2 = pix.at(line_off - 3 * step_x, 0) as i32;
    let p1 = pix.at(line_off - 2 * step_x, 0) as i32;
    let p0 = pix.at(line_off - step_x, 0) as i32;
    let q0 = pix.at(line_off, 0) as i32;
    let q1 = pix.at(line_off + step_x, 0) as i32;
    let q2 = pix.at(line_off + 2 * step_x, 0) as i32;

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    let (tc, filt_p1, filt_q1) = if chroma_style {
        // Eq. (8-466): +1 is NEVER scaled by bit depth.
        (tc0 + 1, false, false)
    } else {
        // Eq. (8-465): each +1 is NEVER scaled by bit depth.
        let ap_lt = (p2 - p0).abs() < beta;
        let aq_lt = (q2 - q0).abs() < beta;
        (tc0 + ap_lt as i32 + aq_lt as i32, ap_lt, aq_lt)
    };

    let delta = WELS_CLIP3((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
    pix.set(line_off - step_x, 0, clip_sample(p0 + delta, max_val));
    pix.set(line_off, 0, clip_sample(q0 - delta, max_val));

    if filt_p1 {
        let dp1 = WELS_CLIP3((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1, -tc0, tc0);
        pix.set(line_off - 2 * step_x, 0, clip_sample(p1 + dp1, max_val));
    }
    if filt_q1 {
        let dq1 = WELS_CLIP3((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1, -tc0, tc0);
        pix.set(line_off + step_x, 0, clip_sample(q1 + dq1, max_val));
    }
}

#[inline(always)]
fn filter_edge_sample_eq4_u16(
    pix: &mut PlaneCursorMut16<'_>,
    line_off: isize,
    step_x: isize,
    alpha: i32,
    beta: i32,
    chroma_style: bool,
) {
    let p0 = pix.at(line_off - step_x, 0) as i32;
    let p1 = pix.at(line_off - 2 * step_x, 0) as i32;
    let q0 = pix.at(line_off, 0) as i32;
    let q1 = pix.at(line_off + step_x, 0) as i32;

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    if chroma_style {
        pix.set(line_off - step_x, 0, ((2 * p1 + p0 + q1 + 2) >> 2) as u16);
        pix.set(line_off, 0, ((2 * q1 + q0 + p1 + 2) >> 2) as u16);
        return;
    }

    let p2 = pix.at(line_off - 3 * step_x, 0) as i32;
    let q2 = pix.at(line_off + 2 * step_x, 0) as i32;
    // Eq. (8-476): `+ 2` is NEVER scaled by bit depth.
    let small_gap = (p0 - q0).abs() < ((alpha >> 2) + 2);

    if small_gap && (p2 - p0).abs() < beta {
        let p3 = pix.at(line_off - 4 * step_x, 0) as i32;
        pix.set(
            line_off - step_x,
            0,
            ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16,
        );
        pix.set(line_off - 2 * step_x, 0, ((p2 + p1 + p0 + q0 + 2) >> 2) as u16);
        pix.set(
            line_off - 3 * step_x,
            0,
            ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16,
        );
    } else {
        pix.set(line_off - step_x, 0, ((2 * p1 + p0 + q1 + 2) >> 2) as u16);
    }

    if small_gap && (q2 - q0).abs() < beta {
        let q3 = pix.at(line_off + 3 * step_x, 0) as i32;
        pix.set(
            line_off,
            0,
            ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16,
        );
        pix.set(line_off + step_x, 0, ((p0 + q0 + q1 + q2 + 2) >> 2) as u16);
        pix.set(
            line_off + 2 * step_x,
            0,
            ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16,
        );
    } else {
        pix.set(line_off, 0, ((2 * q1 + q0 + p1 + 2) >> 2) as u16);
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_edge_lt4_u16(
    pix: &mut PlaneCursorMut16<'_>,
    step_x: isize,
    step_y: isize,
    lines_per_seg: usize,
    index_a: i32,
    alpha: i32,
    beta: i32,
    bs: u32,
    chroma_style: bool,
    bit_depth: u8,
) {
    if alpha <= 0 || beta <= 0 || bs == 0 {
        return;
    }
    let shift = bit_depth - 8;
    let max_val = (1u16 << bit_depth) - 1;
    let tbl = tc0_table(index_a);
    for seg in 0..4usize {
        let b = ((bs >> (seg * 8)) & 3) as usize;
        if b == 0 {
            continue;
        }
        let raw_tc0 = tbl[b];
        if raw_tc0 < 0 {
            continue;
        }
        let tc0 = (raw_tc0 as i32) << shift;
        for k in 0..lines_per_seg {
            let line_off = ((seg * lines_per_seg + k) as isize) * step_y;
            filter_edge_sample_lt4_u16(
                pix,
                line_off,
                step_x,
                alpha,
                beta,
                tc0,
                chroma_style,
                max_val,
            );
        }
    }
}

fn deblock_edge_eq4_u16(
    pix: &mut PlaneCursorMut16<'_>,
    step_x: isize,
    step_y: isize,
    lines: usize,
    alpha: i32,
    beta: i32,
    chroma_style: bool,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    for i in 0..lines {
        filter_edge_sample_eq4_u16(pix, (i as isize) * step_y, step_x, alpha, beta, chroma_style);
    }
}

/// Deblocks an Intra macroblock (or `I_PCM`) on >8-bit planes.
pub(crate) fn deblock_intra_mb_u16(
    pCurDqLayer: &DqLayerState,
    planes: &mut [PlaneBandMut16<'_>; 3],
    pFilter: &mut SDeblockingFilter,
    boundary_flag: i32,
    format: PicFormat,
) {
    let mb_xy = pCurDqLayer.iMbXyIndex;
    let mb_x = pCurDqLayer.iMbX;
    let mb_y = pCurDqLayer.iMbY;
    let mb_w = pCurDqLayer.iMbWidth;
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;
    let is_8x8 = *pCurDqLayer.grid.transform_size8x8_flag.get(mb_xy as usize);
    let bd_y = format.bit_depth_luma;
    let bd_c = format.bit_depth_chroma;
    let chroma_style = format.chroma_format_idc != 3;
    const BS3: u32 = 0x0303_0303;

    // Luma V then H.
    {
        let mut cur_y = planes[0].cursor_mut((mb_x << 4) as isize, (mb_y << 4) as isize);
        let stride_y = cur_y.stride() as isize;
        let cur_qp = *pCurDqLayer.grid.luma_qp.get(mb_xy as usize) as i32;
        let (cur_idx_a, cur_alpha, cur_beta) = alpha_beta_u16(cur_qp, alpha_off, beta_off, bd_y);

        if (boundary_flag & LEFT_FLAG_MASK) != 0 {
            let left_qp = *pCurDqLayer.grid.luma_qp.get((mb_xy - 1) as usize) as i32;
            let qp_av = (cur_qp + left_qp + 1) >> 1;
            let (_, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_y);
            deblock_edge_eq4_u16(&mut cur_y, 1, stride_y, 16, a, b, false);
        }
        if cur_alpha > 0 && cur_beta > 0 {
            if !is_8x8 {
                deblock_edge_lt4_u16(
                    &mut cur_y.reborrow(4, 0),
                    1,
                    stride_y,
                    4,
                    cur_idx_a,
                    cur_alpha,
                    cur_beta,
                    BS3,
                    false,
                    bd_y,
                );
            }
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(8, 0),
                1,
                stride_y,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                BS3,
                false,
                bd_y,
            );
            if !is_8x8 {
                deblock_edge_lt4_u16(
                    &mut cur_y.reborrow(12, 0),
                    1,
                    stride_y,
                    4,
                    cur_idx_a,
                    cur_alpha,
                    cur_beta,
                    BS3,
                    false,
                    bd_y,
                );
            }
        }

        if (boundary_flag & TOP_FLAG_MASK) != 0 {
            let top_qp = *pCurDqLayer.grid.luma_qp.get((mb_xy - mb_w) as usize) as i32;
            let qp_av = (cur_qp + top_qp + 1) >> 1;
            let (_, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_y);
            deblock_edge_eq4_u16(&mut cur_y, stride_y, 1, 16, a, b, false);
        }
        if cur_alpha > 0 && cur_beta > 0 {
            if !is_8x8 {
                deblock_edge_lt4_u16(
                    &mut cur_y.reborrow(0, 4),
                    stride_y,
                    1,
                    4,
                    cur_idx_a,
                    cur_alpha,
                    cur_beta,
                    BS3,
                    false,
                    bd_y,
                );
            }
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(0, 8),
                stride_y,
                1,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                BS3,
                false,
                bd_y,
            );
            if !is_8x8 {
                deblock_edge_lt4_u16(
                    &mut cur_y.reborrow(0, 12),
                    stride_y,
                    1,
                    4,
                    cur_idx_a,
                    cur_alpha,
                    cur_beta,
                    BS3,
                    false,
                    bd_y,
                );
            }
        }
        pFilter.iLumaQP = cur_qp as i8;
    }

    if format.is_monochrome() {
        return;
    }

    // Chroma (Cb, Cr) V then H.
    let cur_cqp = *pCurDqLayer.grid.chroma_qp.get(mb_xy as usize);
    for plane in 0..2usize {
        if planes[plane + 1].is_empty() {
            continue;
        }
        let mut cur_c = planes[plane + 1].cursor_mut((mb_x << 3) as isize, (mb_y << 3) as isize);
        let stride_c = cur_c.stride() as isize;
        let cqp = cur_cqp[plane] as i32;
        let (idx_a, alpha, beta) = alpha_beta_u16(cqp, alpha_off, beta_off, bd_c);

        if (boundary_flag & LEFT_FLAG_MASK) != 0 {
            let left_cqp = pCurDqLayer.grid.chroma_qp.get((mb_xy - 1) as usize)[plane] as i32;
            let qp_av = (cqp + left_cqp + 1) >> 1;
            let (_, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_c);
            deblock_edge_eq4_u16(&mut cur_c, 1, stride_c, 8, a, b, chroma_style);
        }
        deblock_edge_lt4_u16(
            &mut cur_c.reborrow(4, 0),
            1,
            stride_c,
            2,
            idx_a,
            alpha,
            beta,
            BS3,
            chroma_style,
            bd_c,
        );

        if (boundary_flag & TOP_FLAG_MASK) != 0 {
            let top_cqp = pCurDqLayer.grid.chroma_qp.get((mb_xy - mb_w) as usize)[plane] as i32;
            let qp_av = (cqp + top_cqp + 1) >> 1;
            let (_, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_c);
            deblock_edge_eq4_u16(&mut cur_c, stride_c, 1, 8, a, b, chroma_style);
        }
        deblock_edge_lt4_u16(
            &mut cur_c.reborrow(0, 4),
            stride_c,
            1,
            2,
            idx_a,
            alpha,
            beta,
            BS3,
            chroma_style,
            bd_c,
        );
    }
    pFilter.iChromaQP = cur_cqp;
}

/// Deblocks an Inter macroblock on >8-bit planes.
pub(crate) fn deblock_inter_mb_u16(
    pCurDqLayer: &DqLayerState,
    planes: &mut [PlaneBandMut16<'_>; 3],
    pFilter: &mut SDeblockingFilter,
    nBS: &[[u32; 4]; 2],
    boundary_flag: i32,
    format: PicFormat,
) {
    let mb_xy = pCurDqLayer.iMbXyIndex;
    let is_8x8 = *pCurDqLayer.grid.transform_size8x8_flag.get(mb_xy as usize);

    let bs_v0 = if (boundary_flag & LEFT_FLAG_MASK) != 0 {
        nBS[0][0]
    } else {
        0
    };
    let bs_v1 = if is_8x8 { 0 } else { nBS[0][1] };
    let bs_v2 = nBS[0][2];
    let bs_v3 = if is_8x8 { 0 } else { nBS[0][3] };

    let bs_h0 = if (boundary_flag & TOP_FLAG_MASK) != 0 {
        nBS[1][0]
    } else {
        0
    };
    let bs_h1 = if is_8x8 { 0 } else { nBS[1][1] };
    let bs_h2 = nBS[1][2];
    let bs_h3 = if is_8x8 { 0 } else { nBS[1][3] };

    if (bs_v0 | bs_v1 | bs_v2 | bs_v3 | bs_h0 | bs_h1 | bs_h2 | bs_h3) == 0 {
        return;
    }

    let mb_x = pCurDqLayer.iMbX;
    let mb_y = pCurDqLayer.iMbY;
    let mb_w = pCurDqLayer.iMbWidth;
    let alpha_off = pFilter.iSliceAlphaC0Offset as i32;
    let beta_off = pFilter.iSliceBetaOffset as i32;
    let bd_y = format.bit_depth_luma;
    let bd_c = format.bit_depth_chroma;
    let chroma_style = format.chroma_format_idc != 3;

    let cur_luma_qp = *pCurDqLayer.grid.luma_qp.get(mb_xy as usize) as i32;
    let cur_cqp = *pCurDqLayer.grid.chroma_qp.get(mb_xy as usize);

    // Luma V then H.
    {
        let mut cur_y = planes[0].cursor_mut((mb_x << 4) as isize, (mb_y << 4) as isize);
        let stride_y = cur_y.stride() as isize;
        let (cur_idx_a, cur_alpha, cur_beta) =
            alpha_beta_u16(cur_luma_qp, alpha_off, beta_off, bd_y);

        if bs_v0 != 0 {
            let left_qp = *pCurDqLayer.grid.luma_qp.get((mb_xy - 1) as usize) as i32;
            let qp_av = (cur_luma_qp + left_qp + 1) >> 1;
            let (ia, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_y);
            if (bs_v0 & 0xFF) == 4 {
                deblock_edge_eq4_u16(&mut cur_y, 1, stride_y, 16, a, b, false);
            } else {
                deblock_edge_lt4_u16(&mut cur_y, 1, stride_y, 4, ia, a, b, bs_v0, false, bd_y);
            }
        }
        if bs_v1 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(4, 0),
                1,
                stride_y,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_v1,
                false,
                bd_y,
            );
        }
        if bs_v2 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(8, 0),
                1,
                stride_y,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_v2,
                false,
                bd_y,
            );
        }
        if bs_v3 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(12, 0),
                1,
                stride_y,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_v3,
                false,
                bd_y,
            );
        }

        if bs_h0 != 0 {
            let top_qp = *pCurDqLayer.grid.luma_qp.get((mb_xy - mb_w) as usize) as i32;
            let qp_av = (cur_luma_qp + top_qp + 1) >> 1;
            let (ia, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_y);
            if (bs_h0 & 0xFF) == 4 {
                deblock_edge_eq4_u16(&mut cur_y, stride_y, 1, 16, a, b, false);
            } else {
                deblock_edge_lt4_u16(&mut cur_y, stride_y, 1, 4, ia, a, b, bs_h0, false, bd_y);
            }
        }
        if bs_h1 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(0, 4),
                stride_y,
                1,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_h1,
                false,
                bd_y,
            );
        }
        if bs_h2 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(0, 8),
                stride_y,
                1,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_h2,
                false,
                bd_y,
            );
        }
        if bs_h3 != 0 {
            deblock_edge_lt4_u16(
                &mut cur_y.reborrow(0, 12),
                stride_y,
                1,
                4,
                cur_idx_a,
                cur_alpha,
                cur_beta,
                bs_h3,
                false,
                bd_y,
            );
        }
    }

    if !format.is_monochrome() && (bs_v0 | bs_v2 | bs_h0 | bs_h2) != 0 {
        for plane in 0..2usize {
            if planes[plane + 1].is_empty() {
                continue;
            }
            let mut cur_c =
                planes[plane + 1].cursor_mut((mb_x << 3) as isize, (mb_y << 3) as isize);
            let stride_c = cur_c.stride() as isize;
            let cqp = cur_cqp[plane] as i32;
            let (cur_ia, cur_a, cur_b) = alpha_beta_u16(cqp, alpha_off, beta_off, bd_c);

            if bs_v0 != 0 {
                let left_cqp = pCurDqLayer.grid.chroma_qp.get((mb_xy - 1) as usize)[plane] as i32;
                let qp_av = (cqp + left_cqp + 1) >> 1;
                let (ia, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_c);
                if (bs_v0 & 0xFF) == 4 {
                    deblock_edge_eq4_u16(&mut cur_c, 1, stride_c, 8, a, b, chroma_style);
                } else {
                    deblock_edge_lt4_u16(
                        &mut cur_c,
                        1,
                        stride_c,
                        2,
                        ia,
                        a,
                        b,
                        bs_v0,
                        chroma_style,
                        bd_c,
                    );
                }
            }
            if bs_v2 != 0 {
                deblock_edge_lt4_u16(
                    &mut cur_c.reborrow(4, 0),
                    1,
                    stride_c,
                    2,
                    cur_ia,
                    cur_a,
                    cur_b,
                    bs_v2,
                    chroma_style,
                    bd_c,
                );
            }

            if bs_h0 != 0 {
                let top_cqp = pCurDqLayer.grid.chroma_qp.get((mb_xy - mb_w) as usize)[plane] as i32;
                let qp_av = (cqp + top_cqp + 1) >> 1;
                let (ia, a, b) = alpha_beta_u16(qp_av, alpha_off, beta_off, bd_c);
                if (bs_h0 & 0xFF) == 4 {
                    deblock_edge_eq4_u16(&mut cur_c, stride_c, 1, 8, a, b, chroma_style);
                } else {
                    deblock_edge_lt4_u16(
                        &mut cur_c,
                        stride_c,
                        1,
                        2,
                        ia,
                        a,
                        b,
                        bs_h0,
                        chroma_style,
                        bd_c,
                    );
                }
            }
            if bs_h2 != 0 {
                deblock_edge_lt4_u16(
                    &mut cur_c.reborrow(0, 4),
                    stride_c,
                    1,
                    2,
                    cur_ia,
                    cur_a,
                    cur_b,
                    bs_h2,
                    chroma_style,
                    bd_c,
                );
            }
        }
    }

    pFilter.iLumaQP = cur_luma_qp as i8;
    pFilter.iChromaQP = cur_cqp;
}

// ============================================================================
// Reference Border Expansion for 16-bit Planes
// ============================================================================

/// Incrementally pads the border for macroblock row `mb_y` (`0..mb_h`) in a
/// 16-bit [`PlaneBandMut16`], mirroring `expand_pic::expand_mb_row`.
pub(crate) fn expand_mb_row_u16(
    plane: &mut PlaneBandMut16<'_>,
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
    pad: usize,
    row_px: usize,
) {
    assert!(
        pic_w > 0 && pic_h > 0 && mb_h > 0 && row_px > 0 && mb_y < mb_h,
        "invalid 16-bit incremental expand geometry: pic=({pic_w}x{pic_h}) mb_y={mb_y}/{mb_h} row_px={row_px}"
    );
    let stride = plane.stride();
    let biased_origin = plane.biased_origin();
    let buf = plane.buf_mut();
    assert!(
        stride >= pic_w + 2 * pad,
        "stride {stride} cannot hold a padded row of {pic_w} + 2*{pad}"
    );

    let y_start = mb_y * row_px;
    let y_end = ((mb_y + 1) * row_px).min(pic_h);
    assert!(
        y_start < y_end,
        "mb_y={mb_y} with row_px={row_px} exceeds pic_h={pic_h}"
    );

    for y in y_start..y_end {
        let row = usize::try_from(biased_origin + (y as isize) * (stride as isize))
            .expect("band row offset must be non-negative");
        assert!(
            row >= pad && row + pic_w + pad <= buf.len(),
            "band does not cover row {y} (row={row}, len={})",
            buf.len()
        );
        let left = buf[row];
        let right = buf[row + pic_w - 1];
        buf[row - pad..row].fill(left);
        buf[row + pic_w..row + pic_w + pad].fill(right);
    }

    if mb_y == 0 {
        let row0 = usize::try_from(biased_origin).expect("band origin must be non-negative");
        assert!(
            row0 >= pad * stride + pad && row0 + pic_w + pad <= buf.len(),
            "top band does not cover top margin (row0={row0}, pad={pad}, stride={stride}, len={})",
            buf.len()
        );
        let src_start = row0 - pad;
        let src_end = row0 + pic_w + pad;
        for i in 1..=pad {
            let dst_start = src_start - i * stride;
            buf.copy_within(src_start..src_end, dst_start);
        }
    }

    if mb_y + 1 == mb_h {
        let last = usize::try_from(biased_origin + ((pic_h - 1) as isize) * (stride as isize))
            .expect("bottom row offset must be non-negative");
        assert!(
            last >= pad && last + pad * stride + pic_w + pad <= buf.len(),
            "bottom band does not cover bottom margin (last={last}, pad={pad}, stride={stride}, len={})",
            buf.len()
        );
        let src_start = last - pad;
        let src_end = last + pic_w + pad;
        for i in 1..=pad {
            let dst_start = src_start + i * stride;
            buf.copy_within(src_start..src_end, dst_start);
        }
    }
}

/// Expands reference border padding for a single MB row across all 16-bit planes.
pub(crate) fn expand_mb_row_planes_u16(
    planes: &mut [PlaneBandMut16<'_>; 3],
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
) {
    if !planes[0].is_empty() {
        expand_mb_row_u16(
            &mut planes[0],
            mb_y,
            mb_h,
            pic_w,
            pic_h,
            PAD_LUMA,
            ROW_PX_LUMA,
        );
    }
    let cw = pic_w >> 1;
    let ch = pic_h >> 1;
    if !planes[1].is_empty() {
        expand_mb_row_u16(
            &mut planes[1],
            mb_y,
            mb_h,
            cw,
            ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
    }
    if !planes[2].is_empty() {
        expand_mb_row_u16(
            &mut planes[2],
            mb_y,
            mb_h,
            cw,
            ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
    }
}

// ============================================================================
// I_PCM Bit-Packed Sample Unpacking (H.264 Clause 7.3.5)
// ============================================================================

/// Exact byte length of one byte-aligned `I_PCM` macroblock payload in the
/// bitstream for `format`.
///
/// Luma always has 256 samples (`256 * bd_y` bits = `32 * bd_y` bytes).
/// For 4:2:0 (`chroma_format_idc == 1`), each chroma plane has 64 samples
/// (`64 * bd_c` bits = `8 * bd_c` bytes, `16 * bd_c` total). Monochrome has 0.
#[inline]
pub(crate) fn ipcm_byte_len(format: PicFormat) -> usize {
    let luma_bytes = 32 * (format.bit_depth_luma as usize);
    let chroma_bytes = match format.chroma_format_idc {
        0 => 0,
        1 => 16 * (format.bit_depth_chroma as usize),
        2 => 32 * (format.bit_depth_chroma as usize),
        3 => 64 * (format.bit_depth_chroma as usize),
        _ => 16 * (format.bit_depth_chroma as usize),
    };
    luma_bytes + chroma_bytes
}

struct PcmBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> PcmBitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline(always)]
    fn read_u16(&mut self, bits: u8) -> u16 {
        let mut acc = 0u32;
        let mut rem = bits as usize;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = 8 - bit_off;
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = (1u32 << take) - 1;
            let chunk = ((self.data[byte_idx] as u32) >> shift) & mask;
            acc = (acc << take) | chunk;
            self.bit_pos += take;
            rem -= take;
        }
        acc as u16
    }
}

/// Unpacks an `I_PCM` macroblock from `pcm` into either 8-bit or 16-bit
/// destination picture bands, skipping chroma on monochrome (`chroma_format_idc == 0`).
pub(crate) fn write_ipcm_to_planes_any(
    planes: &mut PicPlanesMut<'_>,
    mb_x: i32,
    mb_y: i32,
    pcm: &[u8],
    format: PicFormat,
) {
    debug_assert!(pcm.len() >= ipcm_byte_len(format));
    match planes {
        PicPlanesMut::Bit8(bands) => {
            if bands[0].is_empty() {
                return;
            }
            let mut c_y = bands[0].cursor_mut((mb_x as isize) << 4, (mb_y as isize) << 4);
            for r in 0..16 {
                c_y.row_mut(r as isize, 0, 16)
                    .copy_from_slice(&pcm[r * 16..][..16]);
            }
            if !format.is_monochrome() && !bands[1].is_empty() && !bands[2].is_empty() {
                let [_, cb, cr] = bands;
                let (mut c_cb, mut c_cr) = PlaneBandMut::cursor_mut_pair(
                    cb,
                    cr,
                    (mb_x as isize) << 3,
                    (mb_y as isize) << 3,
                );
                for r in 0..8 {
                    c_cb.row_mut(r as isize, 0, 8)
                        .copy_from_slice(&pcm[256 + r * 8..][..8]);
                    c_cr.row_mut(r as isize, 0, 8)
                        .copy_from_slice(&pcm[320 + r * 8..][..8]);
                }
            }
        }
        PicPlanesMut::Bit16(bands) => {
            if bands[0].is_empty() {
                return;
            }
            let bd_y = format.bit_depth_luma;
            let bd_c = format.bit_depth_chroma;
            let mut br = PcmBitReader::new(pcm);
            {
                let mut c_y = bands[0].cursor_mut((mb_x as isize) << 4, (mb_y as isize) << 4);
                for r in 0..16 {
                    let row = c_y.row_mut(r as isize, 0, 16);
                    for dst in row.iter_mut() {
                        *dst = br.read_u16(bd_y);
                    }
                }
            }
            if !format.is_monochrome() && !bands[1].is_empty() && !bands[2].is_empty() {
                let mut c_cb = bands[1].cursor_mut((mb_x as isize) << 3, (mb_y as isize) << 3);
                for r in 0..8 {
                    let row = c_cb.row_mut(r as isize, 0, 8);
                    for dst in row.iter_mut() {
                        *dst = br.read_u16(bd_c);
                    }
                }
                let mut c_cr = bands[2].cursor_mut((mb_x as isize) << 3, (mb_y as isize) << 3);
                for r in 0..8 {
                    let row = c_cr.row_mut(r as isize, 0, 8);
                    for dst in row.iter_mut() {
                        *dst = br.read_u16(bd_c);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_10bit_format(mono: bool) -> PicFormat {
        PicFormat {
            bit_depth_luma: 10,
            bit_depth_chroma: 10,
            chroma_format_idc: if mono { 0 } else { 1 },
        }
    }

    #[test]
    fn idct_4x4_and_8x8_handle_coefficients_above_i16_max() {
        // Scaled DC coefficient > i16::MAX (e.g. 40_000 -> residual +625 at 10-bit).
        let mut buf = [100u16; 16];
        let mut cur = PlaneCursorMut16::new(&mut buf, 0, 4);
        let mut rs4 = [0i32; 16];
        rs4[0] = 40_000;
        idct_4x4_add_u16(&mut cur, &rs4, 1023);
        let expected = ((32 + 40_000) >> 6) + 100; // 625 + 100 = 725
        assert!(buf.iter().all(|&v| v == expected as u16));

        // 8x8 DC coefficient > i16::MAX (e.g. 50_000 -> residual +781 at 10-bit).
        let mut buf8 = [200u16; 64];
        let mut cur8 = PlaneCursorMut16::new(&mut buf8, 0, 8);
        let mut rs8 = [0i32; 64];
        rs8[0] = 50_000;
        idct_8x8_add_u16(&mut cur8, &rs8, 1023);
        let expected8 = ((32 + 50_000) >> 6) + 200; // 781 + 200 = 981
        assert!(buf8.iter().all(|&v| v == expected8 as u16));

        // Saturation to [0, 1023].
        let mut buf_clip = [500u16; 16];
        rs4[0] = 100_000;
        {
            let mut cur_clip = PlaneCursorMut16::new(&mut buf_clip, 0, 4);
            idct_4x4_add_u16(&mut cur_clip, &rs4, 1023);
        }
        assert!(buf_clip.iter().all(|&v| v == 1023));
        rs4[0] = -100_000;
        {
            let mut cur_clip = PlaneCursorMut16::new(&mut buf_clip, 0, 4);
            idct_4x4_add_u16(&mut cur_clip, &rs4, 1023);
        }
        assert!(buf_clip.iter().all(|&v| v == 0));
    }

    #[test]
    fn intra_dc_na_and_plane_respect_bit_depth() {
        for bd in [9u8, 10u8] {
            let neutral = 1u16 << (bd - 1);
            let mut buf4 = [0u16; 8 * 8];
            let mut c4 = PlaneCursorMut16::new(&mut buf4, 8 + 1, 8);
            intra_4x4_u16(&mut c4, 11, bd);
            for y in 0..4isize {
                assert_eq!(c4.row(y, 0, 4), &[neutral; 4]);
            }

            let mut buf8 = [0u16; 16 * 16];
            let mut c8 = PlaneCursorMut16::new(&mut buf8, 16 + 1, 16);
            intra_8x8_u16(&mut c8, 11, false, false, bd);
            for y in 0..8isize {
                assert_eq!(c8.row(y, 0, 8), &[neutral; 8]);
            }

            let mut buf16 = [0u16; 32 * 32];
            let mut c16 = PlaneCursorMut16::new(&mut buf16, 32 + 1, 32);
            intra_16x16_u16(&mut c16, 6, bd);
            for y in 0..16isize {
                assert_eq!(c16.row(y, 0, 16), &[neutral; 16]);
            }

            let mut bufc = [0u16; 16 * 16];
            let mut cc = PlaneCursorMut16::new(&mut bufc, 16 + 1, 16);
            intra_chroma_8x8_u16(&mut cc, 6, bd);
            for y in 0..8isize {
                assert_eq!(cc.row(y, 0, 8), &[neutral; 8]);
            }
        }
    }

    #[test]
    fn mc_luma_and_chroma_10bit_constant_and_qpel() {
        // Constant 10-bit plane (val = 900) must stay exactly 900 for all 16 qpel offsets.
        let src_buf = [900u16; 32 * 32];
        let src = PlaneCursor16::new(&src_buf, 8 * 32 + 8, 32);
        let mut dst_buf = [0u16; 8 * 8];
        for yf in 0..4i16 {
            for xf in 0..4i16 {
                let mut dst = PlaneCursorMut16::new(&mut dst_buf, 0, 8);
                mc_luma_u16(&src, &mut dst, 4, 4, xf, yf, 1023);
                for y in 0..4isize {
                    assert_eq!(dst.row(y, 0, 4), &[900u16; 4], "xf={xf}, yf={yf}");
                }
            }
        }

        // Chroma bilinear at (4, 4) = midpoint of 4 samples: (100 + 300 + 500 + 700 + 2) / 4 = 400.
        let mut csrc_buf = [0u16; 16 * 16];
        csrc_buf[0] = 100;
        csrc_buf[1] = 300;
        csrc_buf[16] = 500;
        csrc_buf[17] = 700;
        let csrc = PlaneCursor16::new(&csrc_buf, 0, 16);
        let mut cdst_buf = [0u16; 4];
        let mut cdst = PlaneCursorMut16::new(&mut cdst_buf, 0, 2);
        mc_chroma_u16(&csrc, &mut cdst, 1, 1, 4, 4);
        assert_eq!(cdst.at(0, 0), 400);
    }

    #[test]
    fn weighted_pred_scales_offsets_before_bipred_average() {
        // Uni-pred 10-bit: log2_wd=0, weight=1, raw_offset=5 -> scaled offset=20.
        let mut d = [500u16; 4];
        weight_in_place_u16(&mut PlaneCursorMut16::new(&mut d, 0, 2), 2, 2, 0, 1, 5, 10);
        assert_eq!(d, [520; 4]);

        // Bi-pred 10-bit: raw_o0=1 (scaled 4), raw_o1=2 (scaled 8):
        // Eq. (8-276) + (8-296)/(8-297): (4 + 8 + 1) >> 1 = 6 (NOT ((1+2+1)>>1)<<2 = 8!).
        let mut p0 = [400u16; 4];
        let p1 = [400u16; 4];
        bi_weight_in_place_u16(
            &mut PlaneCursorMut16::new(&mut p0, 0, 2),
            &PlaneCursor16::new(&p1, 0, 2),
            2,
            2,
            5,
            32,
            1,
            32,
            2,
            10,
        );
        assert_eq!(p0, [406; 4]);

        // Same check at 9-bit: raw_o0=1 (scaled 2), raw_o1=2 (scaled 4): (2 + 4 + 1) >> 1 = 3.
        let mut p0_9 = [200u16; 4];
        let p1_9 = [200u16; 4];
        bi_weight_in_place_u16(
            &mut PlaneCursorMut16::new(&mut p0_9, 0, 2),
            &PlaneCursor16::new(&p1_9, 0, 2),
            2,
            2,
            5,
            32,
            1,
            32,
            2,
            9,
        );
        assert_eq!(p0_9, [203; 4]);
    }

    #[test]
    fn deblock_u16_scales_thresholds_but_not_plus1_plus2() {
        // At indexA = 16, alpha' = 4, beta' = 2, tc0'(bS=1) = 0.
        // At 10-bit (shift=2): alpha = 16, beta = 8, tc0 = 0.
        // For luma bS=1 with ap < beta and aq < beta: tc = tc0 + 1 + 1 = 2 (unscaled +1 each!).
        let mut line = [500u16, 500, 500, 500, 512, 512, 512, 512];
        let mut cur = PlaneCursorMut16::new(&mut line, 4, 8);
        deblock_edge_lt4_u16(&mut cur, 1, 8, 1, 16, 16, 8, 1, false, 10);
        // raw delta = (((512 - 500) << 2) + (500 - 512) + 4) >> 3 = (48 - 12 + 4) >> 3 = 5, clipped to tc = 2.
        assert_eq!(line[3], 502);
        assert_eq!(line[4], 510);
        // tc0 = 0 => p1 and q1 remain unchanged.
        assert_eq!(line[2], 500);
        assert_eq!(line[5], 512);

        // bS=4 strong filter boundary: alpha=16 => (alpha >> 2) + 2 = 6 (NOT 4 + 8 = 12!).
        // With |p0 - q0| = 6, strong filter MUST NOT trigger (6 < 6 is false); weak filter runs.
        let mut line4 = [500u16, 500, 500, 500, 506, 506, 506, 506];
        let mut cur4 = PlaneCursorMut16::new(&mut line4, 4, 8);
        deblock_edge_eq4_u16(&mut cur4, 1, 8, 1, 16, 8, false);
        // Weak: p0' = (2*500 + 500 + 506 + 2) >> 2 = 502; p1 unchanged (500).
        assert_eq!(line4[3], 502);
        assert_eq!(line4[2], 500);
        // With |p0 - q0| = 5 (< 6), strong filter DOES trigger and modifies p1 & p2.
        let mut line4s = [500u16, 500, 500, 500, 505, 505, 505, 505];
        let mut cur4s = PlaneCursorMut16::new(&mut line4s, 4, 8);
        deblock_edge_eq4_u16(&mut cur4s, 1, 8, 1, 16, 8, false);
        // Strong p1' = (500 + 500 + 500 + 505 + 2) >> 2 = 501.
        assert_eq!(line4s[2], 501);
    }

    #[test]
    fn ipcm_byte_len_and_10bit_unpack_roundtrip() {
        assert_eq!(ipcm_byte_len(PicFormat::I420_8BIT), 384);
        assert_eq!(ipcm_byte_len(make_10bit_format(false)), 480);
        assert_eq!(ipcm_byte_len(make_10bit_format(true)), 320);
        assert_eq!(
            ipcm_byte_len(PicFormat {
                bit_depth_luma: 9,
                bit_depth_chroma: 9,
                chroma_format_idc: 1,
            }),
            432
        );

        // Pack 384 10-bit samples (256 Y, 64 Cb, 64 Cr) MSB-first into 480 bytes.
        let mut samples = Vec::with_capacity(384);
        for i in 0..384u16 {
            samples.push((i * 7 + 13) & 0x3FF);
        }
        let mut bytes = Vec::with_capacity(480);
        let mut acc = 0u32;
        let mut bits = 0usize;
        for &s in &samples {
            acc = (acc << 10) | (s as u32);
            bits += 10;
            while bits >= 8 {
                bits -= 8;
                bytes.push(((acc >> bits) & 0xFF) as u8);
            }
        }
        assert_eq!(bytes.len(), 480);

        let mut y_buf = vec![0u16; 16 * 16];
        let mut u_buf = vec![0u16; 8 * 8];
        let mut v_buf = vec![0u16; 8 * 8];
        let mut planes = PicPlanesMut::Bit16([
            PlaneBandMut16::from_raw_parts(&mut y_buf, 16, 0),
            PlaneBandMut16::from_raw_parts(&mut u_buf, 8, 0),
            PlaneBandMut16::from_raw_parts(&mut v_buf, 8, 0),
        ]);
        write_ipcm_to_planes_any(&mut planes, 0, 0, &bytes, make_10bit_format(false));
        assert_eq!(&y_buf[..], &samples[..256]);
        assert_eq!(&u_buf[..], &samples[256..320]);
        assert_eq!(&v_buf[..], &samples[320..384]);
    }
}
