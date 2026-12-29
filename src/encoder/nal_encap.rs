// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

// Copyright (c) 2013, Cisco Systems
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice, this
//   list of conditions and the following disclaimer in the documentation and/or
//   other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
// ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! NAL unit encapsulation.
//!
//! C++: `codec/encoder/core/src/nal_encap.cpp`.
//!
//! Annex B start code prefixes (`0x00000001`), 1-byte AVC and 4-byte SVC extension NAL
//! headers, emulation prevention escaping (`0x000003`), and SVC prefix NAL serialization.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
// ============================================================================
// Constants & Return Codes
// ============================================================================
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

/// Size in bytes of the Annex B 4-byte start code prefix (`0x00 0x00 0x00 0x01`).
pub const NAL_HEADER_SIZE: usize = 4;

/// Maximum byte length of a raw RBSP scratch buffer (`pOut.sBsBuffer` or
/// `pThreadBsBuffer[k]`). Both `BsWriter::bits_pos` (`(pos << 3) + 32 - left_bits`)
/// and `GetBsPosCabac` (`diff * 8 + (m_iLowBitCnt - 9)`, with `m_iLowBitCnt <= 63`)
/// compute bit positions in `i32`, which would wrap at `1 << 28` bytes (256 MiB).
pub const MAX_RBSP_BS_SIZE: usize = ((i32::MAX as usize >> 3) - 8) & !3;

/// Maximum byte length of an encapsulated Annex B output buffer (`pFrameBs` or
/// `SWelsSliceBs::pBs`), bounded by `i32` length and cursor fields
/// (`iPosBsBuffer`, `iNalLen`, `iLayerSize`, `iFrameSize`).
pub const MAX_FRAME_BS_SIZE: usize = i32::MAX as usize;

/// Fallibly ensures `buf` has at least `headroom` bytes available past `pos`,
/// preserving `buf[..pos]` and returning `Ok(true)` when `buf` was reallocated.
#[inline]
pub fn ensure_rbsp_headroom(buf: &mut Vec<u8>, pos: usize, headroom: usize) -> Result<bool, ()> {
    let min_len = pos.checked_add(headroom).ok_or(())?;
    if min_len <= buf.len() {
        return Ok(false);
    }
    let used_len = pos.min(buf.len());
    crate::try_grow_zeroed(buf, used_len, min_len, MAX_RBSP_BS_SIZE)
}

/// Minimum destination buffer size required by [`WelsEncodeNal`] for `raw`
/// (Annex B start code + header + optional 3-byte SVC extension + payload + 1,
/// scaled by 1.5x for worst-case emulation-prevention escaping).
///
/// Returns `None` if `raw.iStartPos` or `raw.iPayloadSize` is negative, or if the
/// length computation overflows `usize`.
#[inline]
pub fn encoded_nal_min_buf_len(raw: &SWelsNalRaw) -> Option<usize> {
    if raw.iStartPos < 0 || raw.iPayloadSize < 0 {
        return None;
    }
    let nal_type = raw.sNalExt.sNalUnitHeader.eNalUnitType;
    let ext_len = if nal_type == EWelsNalUnitType::NAL_UNIT_PREFIX
        || nal_type == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT
    {
        3
    } else {
        0
    };
    let assumed = NAL_HEADER_SIZE
        .checked_add(ext_len)?
        .checked_add(raw.iPayloadSize as usize)?
        .checked_add(1)?;
    assumed.checked_add(assumed >> 1)
}

/// Return codes matching OpenH264 encoder error specifications.
pub use crate::encoder::error_code::{
    ENC_RETURN_INVALIDINPUT, ENC_RETURN_MEMALLOCERR, ENC_RETURN_SUCCESS, ENC_RETURN_UNEXPECTED,
    ENC_RETURN_VLCOVERFLOWFOUND,
};

// ============================================================================
// Enums & Structs
// ============================================================================

pub use crate::common::wels_common_defs::{EWelsNalRefIdc, EWelsNalUnitType, SNalUnitHeaderExt};
pub use crate::safe::bits::BsWriter;

/// Raw payload descriptor for a NAL unit before encapsulation.
///
/// The payload is `iStartPos .. iStartPos + iPayloadSize` of a buffer this record does
/// not name: the caller of [`WelsEncodeNal`] supplies it — the frame's `pOut->sBsBuffer`
/// for the frame list, the thread buffer for a slice's list.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SWelsNalRaw {
    pub iPayloadSize: i32,
    pub sNalExt: SNalUnitHeaderExt,
    pub iStartPos: i32,
}

impl Default for SWelsNalRaw {
    fn default() -> Self {
        Self {
            iPayloadSize: 0,
            sNalExt: SNalUnitHeaderExt::default(),
            iStartPos: 0,
        }
    }
}

/// Frame bitstream output buffer and its NAL descriptor list.
///
/// The `sNalList` entries carry offsets into `sBsBuffer`, never pointers; the caller of
/// `WelsEncodeNal` passes `&sBsBuffer[..]` beside the entry.
#[derive(Debug)]
pub struct SWelsEncoderOutput {
    pub sBsBuffer: Vec<u8>,
    pub sBsWrite: BsWriter,
    pub sNalList: Vec<SWelsNalRaw>,
    pub sNalLen: Vec<i32>,
    pub iNalIndex: i32,
    pub iLayerBsIndex: i32,
    /// Where the current layer's NAL lengths start in [`sNalLen`](Self::sNalLen),
    /// the safe half of `SLayerBSInfo::pNalLengthInByte`.
    ///
    /// The ABI struct the application walks carries a `*mut i32` per layer, each the
    /// previous layer's pointer advanced by that layer's NAL count, and all of them point
    /// into this struct's own `sNalLen`. This index is the authoritative state during
    /// encoding; the ABI pointers are stamped from `iNalCount` once encoding succeeds.
    pub iNalLenBase: usize,
}

impl Default for SWelsEncoderOutput {
    fn default() -> Self {
        Self {
            sBsBuffer: Vec::new(),
            sBsWrite: BsWriter::new(),
            sNalList: Vec::new(),
            sNalLen: Vec::new(),
            iNalIndex: 0,
            iLayerBsIndex: 0,
            iNalLenBase: 0,
        }
    }
}

impl SWelsEncoderOutput {
    /// Fallibly constructs the frame output on the heap with its buffers sized and zeroed.
    pub fn try_new_boxed(kiBsLen: usize, kiCountNals: usize) -> Result<Box<Self>, ()> {
        let sBsBuffer = crate::try_vec_zeroed(kiBsLen)?;
        Ok(Box::new(Self {
            sBsBuffer,
            sBsWrite: BsWriter::new(),
            sNalList: vec![SWelsNalRaw::default(); kiCountNals],
            sNalLen: vec![0; kiCountNals],
            iNalIndex: 0,
            iLayerBsIndex: 0,
            iNalLenBase: 0,
        }))
    }

    /// Stores the NAL length at `kiIdx` within the current layer — the safe form of
    /// `*pNalLengthInByte.add(kiIdx) = kiLen`.
    #[inline]
    pub fn set_nal_len_at(&mut self, kiIdx: usize, kiLen: i32) {
        let kiBase = self.iNalLenBase;
        self.sNalLen[kiBase + kiIdx] = kiLen;
    }

    /// Advance to the next layer's slot — the safe form of the ABI chain's
    /// `next.pNalLengthInByte = prev.pNalLengthInByte.add(iNalCount)`.
    #[inline]
    pub fn advance_nal_len_base(&mut self, kiCount: usize) {
        self.iNalLenBase += kiCount;
    }
}

/// Thread-local bitstream state allocated per slice.
///
/// `pBs` is `Some` when the slice writes independently and `None` when it shares the
/// frame's buffer; `slice_writer`/`slice_bs_buffer` read only that bit.
#[derive(Debug)]
pub struct SWelsSliceBs {
    pub pBs: Option<Vec<u8>>,
    pub uiBsPos: u32,
    pub sBsWrite: BsWriter,
    pub sNalList: [SWelsNalRaw; 2],
    pub iNalLen: [i32; 2],
    pub iNalIndex: i32,
}

impl Default for SWelsSliceBs {
    fn default() -> Self {
        Self {
            pBs: None,
            uiBsPos: 0,
            sBsWrite: BsWriter::new(),
            sNalList: [SWelsNalRaw::default(), SWelsNalRaw::default()],
            iNalLen: [0, 0],
            iNalIndex: 0,
        }
    }
}

// ============================================================================
// Bitstream Helper Functions
// ============================================================================

// The writer family, from `vlc_encoder.rs` — C++ `codec/common/inc/golomb_common.h`.
pub use crate::encoder::vlc_encoder::{BsGetBitsPos, BsRbspTrailingBits, BsWriteOneBit};

// ============================================================================
// Core NAL Encapsulation Functions
// ============================================================================

/// Initializes a new raw NAL unit entry in the global encoder output context.
#[inline]
pub fn WelsLoadNal(pEncoderOuput: &mut SWelsEncoderOutput, kiType: i32, kiNalRefIdc: i32) {
    if pEncoderOuput.sNalList.is_empty() {
        return;
    }
    let pWelsEncoderOuput = pEncoderOuput;
    let iNalIndex = pWelsEncoderOuput.iNalIndex as usize;
    let kiStartPos = BsGetBitsPos(&pWelsEncoderOuput.sBsWrite) >> 3;
    let pRawNal = &mut pWelsEncoderOuput.sNalList[iNalIndex];
    let sNalUnitHeader = &mut pRawNal.sNalExt.sNalUnitHeader;

    sNalUnitHeader.eNalUnitType = EWelsNalUnitType::from(kiType);
    sNalUnitHeader.uiNalRefIdc = kiNalRefIdc as u8;
    sNalUnitHeader.uiForbiddenZeroBit = 0;

    pRawNal.iStartPos = kiStartPos;
    pRawNal.iPayloadSize = 0;
}

/// Finalizes the raw NAL unit currently being written in `pEncoderOuput`.
#[inline]
pub fn WelsUnloadNal(pEncoderOuput: &mut SWelsEncoderOutput) {
    if pEncoderOuput.sNalList.is_empty() {
        return;
    }
    let pWelsEncoderOuput = pEncoderOuput;
    let kiEndPos = BsGetBitsPos(&pWelsEncoderOuput.sBsWrite) >> 3;
    let iIdx = pWelsEncoderOuput.iNalIndex as usize;
    let pRawNal = &mut pWelsEncoderOuput.sNalList[iIdx];

    pRawNal.iPayloadSize = kiEndPos - pRawNal.iStartPos;

    pWelsEncoderOuput.iNalIndex += 1;
}

/// Initializes a raw NAL unit entry for a thread-local slice bitstream context.
#[inline]
pub extern "C" fn WelsLoadNalForSlice(pSliceBs: &mut SWelsSliceBs, kiType: i32, kiNalRefIdc: i32) {
    let pSlice = pSliceBs;
    let pRawNal = &mut pSlice.sNalList[pSlice.iNalIndex as usize];
    let sNalUnitHeader = &mut pRawNal.sNalExt.sNalUnitHeader;
    let kiStartPos = BsGetBitsPos(&pSlice.sBsWrite) >> 3;

    sNalUnitHeader.eNalUnitType = EWelsNalUnitType::from(kiType);
    sNalUnitHeader.uiNalRefIdc = kiNalRefIdc as u8;
    sNalUnitHeader.uiForbiddenZeroBit = 0;

    pRawNal.iStartPos = kiStartPos;
    pRawNal.iPayloadSize = 0;
}

/// Finalizes the slice-thread-local raw NAL unit payload size and advances the NAL index.
#[inline]
pub extern "C" fn WelsUnloadNalForSlice(pSliceBs: &mut SWelsSliceBs) {
    let pSlice = pSliceBs;
    let pIdx = &mut pSlice.iNalIndex;
    let pRawNal = &mut pSlice.sNalList[*pIdx as usize];
    let kiEndPos = BsGetBitsPos(&pSlice.sBsWrite) >> 3;

    pRawNal.iPayloadSize = kiEndPos - pRawNal.iStartPos;
    *pIdx += 1;
}

/// Encapsulates an unescaped raw NAL payload into an Annex B byte stream (EBSP): the
/// 4-byte start code prefix, the 1-byte base NAL header or 4-byte SVC extension header,
/// then the payload with emulation prevention bytes (`0x03`) inserted.
///
/// The payload is `src[raw.iStartPos .. raw.iStartPos + raw.iPayloadSize]`. `ext` is the
/// SVC extension header, required exactly when the NAL type is a prefix or an extension
/// slice.
#[inline]
pub fn WelsEncodeNal(
    raw: &SWelsNalRaw,
    src: &[u8],
    ext: Option<&SNalUnitHeaderExt>,
    dst: Option<&mut [u8]>,
    out_len: &mut i32,
) -> i32 {
    let Some(dst) = dst else {
        return ENC_RETURN_INVALIDINPUT;
    };
    *out_len = 0;

    let dst_len = dst.len();
    let nal_type = raw.sNalExt.sNalUnitHeader.eNalUnitType;
    let kbNALExt = nal_type == EWelsNalUnitType::NAL_UNIT_PREFIX
        || nal_type == EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT;

    if raw.iStartPos < 0 || raw.iPayloadSize < 0 {
        return ENC_RETURN_UNEXPECTED;
    }
    let start_pos = raw.iStartPos as usize;
    let payload_size = raw.iPayloadSize as usize;
    let end_pos = match start_pos.checked_add(payload_size) {
        Some(end) => end,
        None => return ENC_RETURN_UNEXPECTED,
    };
    let Some(payload) = src.get(start_pos..end_pos) else {
        return ENC_RETURN_UNEXPECTED;
    };

    let min_required = encoded_nal_min_buf_len(raw).unwrap_or(usize::MAX);
    if dst_len < min_required {
        return ENC_RETURN_MEMALLOCERR;
    }

    let mut iDstPos = 0usize;
    let mut iZeroCount: i32 = 0;

    let kuiStartCodePrefix: [u8; 4] = [0, 0, 0, 1];
    if iDstPos + 4 > dst.len() {
        return ENC_RETURN_MEMALLOCERR;
    }
    dst[iDstPos..iDstPos + 4].copy_from_slice(&kuiStartCodePrefix);
    iDstPos += 4;

    // 1-Byte NAL Unit Header
    let nri = raw.sNalExt.sNalUnitHeader.uiNalRefIdc;
    let utype = raw.sNalExt.sNalUnitHeader.eNalUnitType as u8;
    if iDstPos >= dst.len() {
        return ENC_RETURN_MEMALLOCERR;
    }
    dst[iDstPos] = (nri << 5) | (utype & 0x1f);
    iDstPos += 1;

    if kbNALExt {
        // Every caller that emits a prefix or extension NAL passes the layer's header.
        let Some(sNalExt) = ext else {
            return ENC_RETURN_UNEXPECTED;
        };

        if iDstPos + 3 > dst.len() {
            return ENC_RETURN_MEMALLOCERR;
        }

        // Extension Byte 1: reserved_one_bit (0x80) | idr_flag (bit 6)
        dst[iDstPos] = 0x80 | ((sNalExt.bIdrFlag as u8) << 6);
        iDstPos += 1;

        // Extension Byte 2: no_inter_layer_pred_flag (0x80) | dependency_id (bits 6..4)
        dst[iDstPos] = 0x80 | ((sNalExt.uiDependencyId) << 4);
        iDstPos += 1;

        // Extension Byte 3: temporal_id (bits 7..5) | discardable_flag (bit 3) | reserved_three_2bits (0x07)
        dst[iDstPos] =
            ((sNalExt.uiTemporalId) << 5) | ((sNalExt.bDiscardableFlag as u8) << 3) | 0x07;
        iDstPos += 1;
    }

    // Emulation prevention escaping loop
    for &byte_val in payload {
        if iZeroCount == 2 && byte_val <= 3 {
            if iDstPos >= dst.len() {
                return ENC_RETURN_MEMALLOCERR;
            }
            dst[iDstPos] = 3;
            iDstPos += 1;
            iZeroCount = 0;
        }
        if byte_val == 0 {
            iZeroCount += 1;
        } else {
            iZeroCount = 0;
        }
        if iDstPos >= dst.len() {
            return ENC_RETURN_MEMALLOCERR;
        }
        dst[iDstPos] = byte_val;
        iDstPos += 1;
    }

    *out_len = iDstPos as i32;

    ENC_RETURN_SUCCESS
}

/// Writes the RBSP payload for an SVC Prefix NAL unit (NAL unit type 14).
///
/// `buf` must be the buffer `pBsWriter` is positioned in.
#[inline]
pub fn WelsWriteSVCPrefixNal(
    buf: &mut [u8],
    pBsWriter: &mut BsWriter,
    kiNalRefIdc: i32,
    _kbIdrFlag: bool,
) -> i32 {
    if kiNalRefIdc > 0 {
        let pBs = &mut *pBsWriter;
        BsWriteOneBit(buf, pBs, 0); // bStoreRefBasePicFlag = false
        BsWriteOneBit(buf, pBs, 0); // additional_prefix_nal_unit_extension_flag = false
        BsRbspTrailingBits(buf, pBs);
        if pBs.is_overflow() {
            return ENC_RETURN_VLCOVERFLOWFOUND;
        }
    }
    0
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::vlc_encoder::{BsFlush, BsWriteBits};

    #[test]
    fn test_wels_encode_nal_standard_avc() {
        let raw_payload = [0x00, 0x00, 0x01, 0xAA, 0x00, 0x00, 0x00, 0xBB];
        let mut raw_nal = SWelsNalRaw::default();
        raw_nal.iPayloadSize = raw_payload.len() as i32;
        raw_nal.sNalExt.sNalUnitHeader.eNalUnitType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE;
        raw_nal.sNalExt.sNalUnitHeader.uiNalRefIdc = EWelsNalRefIdc::NRI_PRI_HIGHEST as u8;

        let mut dst_buffer = [0u8; 128];
        let mut dst_len: i32 = 0;

        let ret = WelsEncodeNal(
            &raw_nal,
            &raw_payload,
            None,
            Some(&mut dst_buffer),
            &mut dst_len,
        );

        assert_eq!(ret, ENC_RETURN_SUCCESS);
        assert!(dst_len > 0);

        assert_eq!(&dst_buffer[0..4], &[0x00, 0x00, 0x00, 0x01]);

        // NAL header: (3 << 5) | 1 = 0x61
        assert_eq!(dst_buffer[4], (3 << 5) | 1);

        // The escaping: [0x00, 0x00, 0x01] -> [0x00, 0x00, 0x03, 0x01], [0xAA],
        // [0x00, 0x00, 0x00] -> [0x00, 0x00, 0x03, 0x00], [0xBB].
        let expected_payload = [0x00, 0x00, 0x03, 0x01, 0xAA, 0x00, 0x00, 0x03, 0x00, 0xBB];
        assert_eq!(
            &dst_buffer[5..5 + expected_payload.len()],
            &expected_payload
        );
        assert_eq!(dst_len as usize, 5 + expected_payload.len());
    }

    #[test]
    fn test_wels_encode_nal_svc_extension() {
        let raw_payload = [0x12, 0x34];
        let mut raw_nal = SWelsNalRaw::default();
        raw_nal.iPayloadSize = raw_payload.len() as i32;
        raw_nal.sNalExt.sNalUnitHeader.eNalUnitType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT;
        raw_nal.sNalExt.sNalUnitHeader.uiNalRefIdc = EWelsNalRefIdc::NRI_PRI_HIGH as u8;

        let mut ext_header = SNalUnitHeaderExt::default();
        ext_header.bIdrFlag = true;
        ext_header.uiDependencyId = 2;
        ext_header.uiTemporalId = 3;
        ext_header.bDiscardableFlag = true;

        let mut dst_buffer = [0u8; 128];
        let mut dst_len: i32 = 0;

        let ret = WelsEncodeNal(
            &raw_nal,
            &raw_payload,
            Some(&ext_header),
            Some(&mut dst_buffer),
            &mut dst_len,
        );

        assert_eq!(ret, ENC_RETURN_SUCCESS);

        assert_eq!(&dst_buffer[0..4], &[0x00, 0x00, 0x00, 0x01]);

        // Base NAL header: (2 << 5) | 20 = 0x40 | 0x14 = 0x54
        assert_eq!(dst_buffer[4], (2 << 5) | 20);

        // Ext Byte 1: 0x80 | (1 << 6) = 0xC0
        assert_eq!(dst_buffer[5], 0xC0);

        // Ext Byte 2: 0x80 | (2 << 4) = 0xA0
        assert_eq!(dst_buffer[6], 0xA0);

        // Ext Byte 3: (3 << 5) | (1 << 3) | 0x07 = 0x60 | 0x08 | 0x07 = 0x6F
        assert_eq!(dst_buffer[7], 0x6F);

        assert_eq!(&dst_buffer[8..10], &[0x12, 0x34]);
        assert_eq!(dst_len, 10);
    }

    #[test]
    fn test_wels_encode_nal_buffer_too_small() {
        let raw_payload = [0x00; 100];
        let mut raw_nal = SWelsNalRaw::default();
        raw_nal.iPayloadSize = 100;
        raw_nal.sNalExt.sNalUnitHeader.eNalUnitType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE;

        let mut dst_buffer = [0u8; 10];
        let mut dst_len: i32 = 0;

        let ret = WelsEncodeNal(
            &raw_nal,
            &raw_payload,
            None,
            Some(&mut dst_buffer),
            &mut dst_len,
        );

        assert_eq!(ret, ENC_RETURN_MEMALLOCERR);
    }

    #[test]
    fn test_wels_load_and_unload_nal_slice() {
        let mut bs_buf = vec![0u8; 1024];
        let mut slice_bs = SWelsSliceBs::default();
        slice_bs.sBsWrite = BsWriter::new();

        WelsLoadNalForSlice(
            &mut slice_bs,
            EWelsNalUnitType::NAL_UNIT_CODED_SLICE as i32,
            EWelsNalRefIdc::NRI_PRI_HIGH as i32,
        );
        assert_eq!(slice_bs.sNalList[0].iStartPos, 0);

        // 16 bits, so the payload size lands at 2 bytes.
        BsWriteBits(&mut bs_buf, &mut slice_bs.sBsWrite, 16, 0xABCD);
        BsFlush(&mut bs_buf, &mut slice_bs.sBsWrite);

        WelsUnloadNalForSlice(&mut slice_bs);
        assert_eq!(slice_bs.sNalList[0].iPayloadSize, 2);
        assert_eq!(slice_bs.iNalIndex, 1);
    }

    #[test]
    fn test_wels_encode_nal_invalid_payload_bounds() {
        let raw_payload = [0x01, 0x02, 0x03];
        let mut raw_nal = SWelsNalRaw::default();
        raw_nal.iStartPos = -1;
        raw_nal.iPayloadSize = 2;
        raw_nal.sNalExt.sNalUnitHeader.eNalUnitType = EWelsNalUnitType::NAL_UNIT_CODED_SLICE;

        let mut dst_buffer = [0u8; 64];
        let mut dst_len: i32 = 0;

        // Negative start pos
        let ret = WelsEncodeNal(
            &raw_nal,
            &raw_payload,
            None,
            Some(&mut dst_buffer),
            &mut dst_len,
        );
        assert_eq!(ret, ENC_RETURN_UNEXPECTED);

        // Out of bounds payload slice
        raw_nal.iStartPos = 1;
        raw_nal.iPayloadSize = 10;
        let ret = WelsEncodeNal(
            &raw_nal,
            &raw_payload,
            None,
            Some(&mut dst_buffer),
            &mut dst_len,
        );
        assert_eq!(ret, ENC_RETURN_UNEXPECTED);

        // Missing destination buffer
        raw_nal.iPayloadSize = 2;
        let ret = WelsEncodeNal(&raw_nal, &raw_payload, None, None, &mut dst_len);
        assert_eq!(ret, ENC_RETURN_INVALIDINPUT);
    }

    #[test]
    fn test_wels_write_svc_prefix_nal_overflow() {
        let mut buf = [0u8; 1];
        let mut writer = BsWriter::new();
        // Force overflow on writer
        writer.set_overflow(true);

        let ret = WelsWriteSVCPrefixNal(&mut buf, &mut writer, 1, false);
        assert_eq!(ret, ENC_RETURN_VLCOVERFLOWFOUND);
    }

    #[test]
    fn test_encoded_nal_min_buf_len_and_rbsp_cap() {
        let mut raw = SWelsNalRaw {
            iPayloadSize: 10,
            ..Default::default()
        };
        for (ty, expected) in [
            (EWelsNalUnitType::NAL_UNIT_CODED_SLICE, Some(22)), // 15 * 1.5
            (EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT, Some(27)), // 18 * 1.5
            (EWelsNalUnitType::NAL_UNIT_PREFIX, Some(27)),
        ] {
            raw.sNalExt.sNalUnitHeader.eNalUnitType = ty;
            assert_eq!(encoded_nal_min_buf_len(&raw), expected);
        }
        raw.iStartPos = -1;
        assert_eq!(encoded_nal_min_buf_len(&raw), None);
        raw.iStartPos = 0;
        raw.iPayloadSize = -1;
        assert_eq!(encoded_nal_min_buf_len(&raw), None);

        assert_eq!(MAX_RBSP_BS_SIZE & 3, 0);
        assert!(MAX_RBSP_BS_SIZE * 8 + 54 <= i32::MAX as usize);
        let mut buf = vec![0u8; 8];
        assert_eq!(ensure_rbsp_headroom(&mut buf, usize::MAX - 4, 16), Err(()));
        assert_eq!(ensure_rbsp_headroom(&mut buf, 4, MAX_RBSP_BS_SIZE), Err(()));
        assert_eq!(buf.len(), 8);
    }
}
