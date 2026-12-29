// Copyright 2026 The Chromium Authors
// Use of this source code is governed by the LICENSE_CHROMIUM file.

//! Integration tests verifying dynamic growth of RBSP, per-slice, and frame
//! bitstream buffers on incompressible `QP = 0` frames.

#[path = "common/mod.rs"]
mod common;

use common::decode_bytes_per_nal;
use common::frame_gen::fill_seeded_noise;
use openh264rs::api::codec_api::*;
use openh264rs::split_annexb_units;

fn init_layer(layer: &mut SSpatialLayerConfig, w: i32, h: i32, entropy: i32) {
    layer.iVideoWidth = w;
    layer.iVideoHeight = h;
    layer.fFrameRate = 30.0;
    layer.iSpatialBitrate = 10_000_000;
    layer.iMaxSpatialBitrate = UNSPECIFIED_BIT_RATE;
    layer.iDLayerQp = 0;
    layer.uiProfileIdc = if entropy != 0 {
        EProfileIdc::PRO_MAIN
    } else {
        EProfileIdc::PRO_BASELINE
    };
}

fn qp0_param(w: i32, h: i32, entropy: i32) -> SEncParamExt {
    let mut p = SEncParamExt::default();
    assert_eq!(Encoder::new().default_params(&mut p), CM_RESULT_SUCCESS);
    p.iPicWidth = w;
    p.iPicHeight = h;
    p.iTargetBitrate = 10_000_000;
    p.iMaxBitrate = UNSPECIFIED_BIT_RATE;
    p.fMaxFrameRate = 30.0;
    p.iRCMode = RC_MODES::RC_OFF_MODE;
    p.iEntropyCodingModeFlag = entropy;
    p.bEnableFrameSkip = false;
    p.bEnableSceneChangeDetect = false;
    p.bEnableDenoise = false;
    p.bEnableBackgroundDetection = false;
    p.bEnableAdaptiveQuant = false;
    p.iMinQp = 0;
    p.iMaxQp = 51;
    p.uiIntraPeriod = 0;
    p.iSpatialLayerNum = 1;
    init_layer(&mut p.sSpatialLayers[0], w, h, entropy);
    p
}

fn encode_and_decode(param: &SEncParamExt, frames: usize, label: &str) -> (usize, usize) {
    let (w, h) = (param.iPicWidth, param.iPicHeight);
    let num_layers = param.iSpatialLayerNum as usize;
    let mut enc = Encoder::new();
    assert_eq!(enc.initialize_ext(param), CM_RESULT_SUCCESS, "init {label}");

    let mut yuv = vec![0u8; (w as usize * h as usize * 3) / 2];
    let mut seed = 0x1234_5678u32;
    let mut streams = vec![Vec::new(); num_layers];
    let (mut max_frame, mut max_nal) = (0usize, 0usize);

    for f in 0..frames {
        fill_seeded_noise(&mut yuv, &mut seed);
        let mut src = SourcePicture::from_i420(&yuv, w, h);
        src.uiTimeStamp = (f as i64) * 33;
        let mut info = SFrameBSInfo::default();
        assert_eq!(
            enc.encode_frame(&src, &mut info),
            CM_RESULT_SUCCESS,
            "{label} f{f}"
        );
        let expected_type = if f == 0 {
            EVideoFrameType::videoFrameTypeIDR
        } else {
            EVideoFrameType::videoFrameTypeP
        };
        assert_eq!(info.eFrameType, expected_type, "{label} f{f}");
        if f == 0 {
            let layers = info.layers();
            assert!(layers.len() > num_layers && layers[0].bs_buf(&enc).starts_with(&[0, 0, 0, 1]));
        }
        let mut frame_bytes = 0usize;
        for layer in info.layers() {
            let bytes = layer.bs_buf(&enc);
            frame_bytes += bytes.len();
            for unit in split_annexb_units(bytes) {
                max_nal = max_nal.max(unit.len());
            }
            streams[layer.uiSpatialId as usize].extend_from_slice(bytes);
        }
        assert_eq!(frame_bytes as i32, info.iFrameSizeInBytes, "{label} f{f}");
        max_frame = max_frame.max(frame_bytes);
    }
    assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);

    for (did, stream) in streams.iter().enumerate() {
        let tag = format!("{label}_l{did}");
        let decoded = decode_bytes_per_nal(stream, &tag, false);
        assert_eq!(decoded.frames, frames, "{tag}");
        assert_eq!(decoded.state_union, DECODING_STATE::dsErrorFree, "{tag}");
    }
    (max_frame, max_nal)
}

#[test]
pub(crate) fn qp0_noise_single_slice_cavlc_and_cabac() {
    for entropy in [0, 1] {
        let mut p = qp0_param(128, 128, entropy);
        p.bPrefixNalAddingCtrl = entropy == 0;
        let (peak, _) = encode_and_decode(&p, 3, &format!("st_e{entropy}"));
        assert!(
            peak > 16 * 1024,
            "peak {peak} must exceed 16 KiB initial RBSP floor"
        );
    }
}

#[test]
pub(crate) fn qp0_noise_multithreaded_fixed_and_size_limited_slices() {
    for entropy in [0, 1] {
        let mut fixed = qp0_param(256, 256, entropy);
        fixed.iMultipleThreadIdc = 2;
        fixed.bPrefixNalAddingCtrl = entropy == 0;
        fixed.sSpatialLayers[0].sSliceArgument.uiSliceMode = SliceModeEnum::SM_FIXEDSLCNUM_SLICE;
        fixed.sSpatialLayers[0].sSliceArgument.uiSliceNum = 2;
        let (_, max_nal) = encode_and_decode(&fixed, 2, &format!("mt_fixed_e{entropy}"));
        assert!(
            max_nal > 16 * 1024,
            "max_nal {max_nal} must exceed 16 KiB worker slot floor"
        );

        for threads in [1u16, 2u16] {
            let mut dyn_p = qp0_param(128, 128, entropy);
            dyn_p.iMultipleThreadIdc = threads;
            dyn_p.uiMaxNalSize = 420;
            dyn_p.sSpatialLayers[0].sSliceArgument.uiSliceMode =
                SliceModeEnum::SM_SIZELIMITED_SLICE;
            dyn_p.sSpatialLayers[0].sSliceArgument.uiSliceSizeConstraint = 401;
            encode_and_decode(&dyn_p, 2, &format!("dyn_t{threads}_e{entropy}"));
        }
    }
}

#[test]
pub(crate) fn qp0_noise_simulcast_two_layers_with_parasets() {
    let mut p = qp0_param(256, 256, 0);
    p.bSimulcastAVC = true;
    p.iSpatialLayerNum = 2;
    p.iTargetBitrate = 20_000_000;
    init_layer(&mut p.sSpatialLayers[0], 128, 128, 0);
    init_layer(&mut p.sSpatialLayers[1], 256, 256, 0);
    let (peak, _) = encode_and_decode(&p, 2, "simulcast");
    assert!(
        peak > 24 * 1024,
        "peak {peak} must exceed initial ST simulcast RBSP buffer"
    );
}
