//! Opus decoding for the C++ runtime's `xapu.dll` (hle/modules/apu.h): the
//! `opus-pure` crate the Rust runtime decodes with (larp-hle modules/apu.rs),
//! behind four functions, so the C++ build vendors no decoder of its own.
//! Declared in `include/larp/ffi/gpu_rust_runtime.h`.
//!
//! Not part of the GPU layer; it is here because this crate is the one Rust
//! library the C++ `larp.exe` links.

use opus_pure::OpusDecoder;

/// A decoder at 48 kHz for `channels` channels (1 or 2); null if the crate
/// refuses. Freed by [`larp_rs_opus_free`].
#[unsafe(no_mangle)]
pub extern "C" fn larp_rs_opus_new(channels: u32) -> *mut OpusDecoder {
    match OpusDecoder::new(48_000, channels as usize) {
        Ok(d) => Box::into_raw(Box::new(d)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_rs_opus_free(decoder: *mut OpusDecoder) {
    if !decoder.is_null() {
        // SAFETY: made by `larp_rs_opus_new`, freed once (the caller).
        drop(unsafe { Box::from_raw(decoder) });
    }
}

/// `OpusDecoder::reset_state`: false if it failed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_rs_opus_reset(decoder: *mut OpusDecoder) -> bool {
    if decoder.is_null() {
        return false;
    }
    // SAFETY: a decoder from `larp_rs_opus_new`, used by one thread at a time.
    unsafe { &mut *decoder }.reset_state().is_ok()
}

/// `OpusDecoder::decode`: one packet into `pcm` (interleaved floats, room for
/// `max_frames` frames of the decoder's channels). The frames decoded, or -1
/// if the packet did not decode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn larp_rs_opus_decode(
    decoder: *mut OpusDecoder,
    packet: *const u8,
    len: usize,
    pcm: *mut f32,
    max_frames: usize,
) -> i32 {
    if decoder.is_null() || max_frames == 0 {
        return -1;
    }
    // SAFETY: a decoder from `larp_rs_opus_new`, used by one thread at a time;
    // `len` bytes at `packet`; room for `max_frames` frames at `pcm`.
    let (decoder, packet, pcm) = unsafe {
        let decoder = &mut *decoder;
        let Some(samples) = max_frames.checked_mul(decoder.channels()) else { return -1 };
        if samples > isize::MAX as usize / std::mem::size_of::<f32>() || len > isize::MAX as usize {
            return -1;
        }
        if (len != 0 && packet.is_null()) || pcm.is_null() {
            return -1;
        }
        let packet = if len == 0 { &[] } else { std::slice::from_raw_parts(packet, len) };
        let pcm = std::slice::from_raw_parts_mut(pcm, samples);
        (decoder, packet, pcm)
    };
    match decoder.decode(packet, max_frames, pcm) {
        Ok(frames) => frames as i32,
        Err(_) => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, MAX_PACKET_BYTES, OpusEncoder};

    const MAX_FRAMES: usize = 5760;

    /// A few packets of a tone, `channels` wide, 20 ms each.
    fn packets(channels: usize, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = OpusEncoder::new(48_000, channels, Application::Audio).expect("encoder");
        (0..count)
            .map(|p| {
                let pcm: Vec<f32> = (0..960)
                    .flat_map(|i| {
                        let t = (p * 960 + i) as f32 / 48_000.0;
                        (0..channels).map(move |c| 0.4 * (t * 2.0 * std::f32::consts::PI * (440.0 + 220.0 * c as f32)).sin())
                    })
                    .collect();
                let mut packet = vec![0u8; MAX_PACKET_BYTES];
                let n = encoder.encode(&pcm, 960, &mut packet).expect("encode");
                packet.truncate(n);
                packet
            })
            .collect()
    }

    /// The wrappers give what the crate gives when called as larp-hle calls
    /// it, bit for bit. With `LARP_APU_CORPUS` set, the packets and the
    /// crate's own output are also written there for the C++ side's check
    /// (tools/apu_smoke.cpp): per stream `channels, packets`, per packet
    /// `len, bytes, frames, floats` (u32 and f32, little-endian).
    #[test]
    fn wrappers_decode_as_the_crate() {
        let mut corpus = Vec::new();
        for channels in [1usize, 2] {
            let packets = packets(channels, 12);
            let mut direct = OpusDecoder::new(48_000, channels).expect("decoder");
            let wrapped = larp_rs_opus_new(channels as u32);
            assert!(!wrapped.is_null());
            corpus.extend((channels as u32).to_le_bytes());
            corpus.extend((packets.len() as u32).to_le_bytes());
            for packet in &packets {
                let mut want = vec![0f32; MAX_FRAMES * channels];
                let frames = direct.decode(packet, MAX_FRAMES, &mut want).expect("decode");
                assert_eq!(frames, 960);
                let mut got = vec![0f32; MAX_FRAMES * channels];
                let n = unsafe { larp_rs_opus_decode(wrapped, packet.as_ptr(), packet.len(), got.as_mut_ptr(), MAX_FRAMES) };
                assert_eq!(n as usize, frames);
                let bits = |v: &[f32]| v[..frames * channels].iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want));
                assert!(want[..frames * channels].iter().any(|s| s.abs() > 0.01), "silence decoded");
                corpus.extend((packet.len() as u32).to_le_bytes());
                corpus.extend(packet);
                corpus.extend((frames as u32).to_le_bytes());
                for s in &want[..frames * channels] {
                    corpus.extend(s.to_le_bytes());
                }
            }
            // A packet that is no packet fails; a reset decoder goes on.
            // (Code 3 with a frame count of zero, RFC 6716 3.2.5.)
            let junk = [0x03u8, 0x00];
            let mut got = vec![0f32; MAX_FRAMES * channels];
            let failed = unsafe { larp_rs_opus_decode(wrapped, junk.as_ptr(), junk.len(), got.as_mut_ptr(), MAX_FRAMES) };
            assert_eq!(failed, -1);
            assert!(unsafe { larp_rs_opus_reset(wrapped) });
            unsafe { larp_rs_opus_free(wrapped) };
        }
        if let Ok(path) = std::env::var("LARP_APU_CORPUS") {
            std::fs::write(path, corpus).expect("writing the corpus");
        }
    }

    #[test]
    fn wrappers_refuse_null_pointers_and_unrepresentable_lengths() {
        assert!(!unsafe { larp_rs_opus_reset(std::ptr::null_mut()) });
        assert_eq!(unsafe { larp_rs_opus_decode(std::ptr::null_mut(), std::ptr::null(), 1, std::ptr::null_mut(), 1) }, -1);

        let decoder = larp_rs_opus_new(1);
        assert!(!decoder.is_null());
        let mut pcm = [0.0f32; 960];
        assert_eq!(unsafe { larp_rs_opus_decode(decoder, std::ptr::null(), 1, pcm.as_mut_ptr(), 960) }, -1);
        assert_eq!(unsafe { larp_rs_opus_decode(decoder, [0u8].as_ptr(), 1, std::ptr::null_mut(), 960) }, -1);
        assert_eq!(unsafe { larp_rs_opus_decode(decoder, [0u8].as_ptr(), 1, pcm.as_mut_ptr(), 0) }, -1);
        assert_eq!(
            unsafe { larp_rs_opus_decode(decoder, [0u8].as_ptr(), 1, pcm.as_mut_ptr(), usize::MAX) },
            -1
        );
        unsafe { larp_rs_opus_free(decoder) };

        let stereo = larp_rs_opus_new(2);
        assert!(!stereo.is_null());
        assert_eq!(
            unsafe { larp_rs_opus_decode(stereo, [0u8].as_ptr(), 1, pcm.as_mut_ptr(), usize::MAX) },
            -1
        );
        unsafe { larp_rs_opus_free(stereo) };
    }
}
