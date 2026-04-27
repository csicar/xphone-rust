// Opus codec implementation (RFC 6716, payload type 115).
//
// Uses the `opus` crate (libopus FFI) gated behind the `opus-codec` feature.
// The encoder/decoder operate at the configured PCM rate (8kHz or 16kHz),
// but RTP timestamps use the 48kHz clock per RFC 7587.

use super::CodecProcessor;
use crate::config::PcmRate;
use opus::{Application, Channels, Decoder, Encoder};

const PAYLOAD_TYPE: u8 = 115;
const CLOCK_RATE: u32 = 48000;
const SAMPLES_PER_FRAME: u32 = 960; // 20ms at 48kHz clock (RTP timestamp increment)

pub struct OpusProcessor {
    enc: Encoder,
    dec: Decoder,
    pcm_rate: PcmRate,
}

impl OpusProcessor {
    pub fn new(pcm_rate: PcmRate) -> Option<Self> {
        let rate = pcm_rate.as_hz();
        let enc = Encoder::new(rate, Channels::Mono, Application::Voip).ok()?;
        let dec = Decoder::new(rate, Channels::Mono).ok()?;
        Some(Self { enc, dec, pcm_rate })
    }

    /// Maximum decode buffer size (handles up to 120ms Opus frames).
    fn max_decode_samples(&self) -> usize {
        // 120ms at the configured PCM rate
        (self.pcm_rate.as_hz() as usize) / 1000 * 120
    }
}

impl CodecProcessor for OpusProcessor {
    fn decode(&mut self, payload: &[u8]) -> Vec<i16> {
        let mut out = vec![0i16; self.max_decode_samples()];
        match self.dec.decode(payload, &mut out, false) {
            Ok(n) => {
                out.truncate(n);
                out
            }
            Err(e) => {
                tracing::warn!("opus decode error: {}", e);
                Vec::new()
            }
        }
    }

    fn encode(&mut self, samples: &[i16]) -> Vec<u8> {
        let expected = self.pcm_rate.samples_per_frame() as usize;
        match self.enc.encode_vec(samples, 4000) {
            Ok(data) => data,
            Err(e) => {
                tracing::warn!(
                    "opus encode error: {} (got {} samples, expected {} for {:?})",
                    e,
                    samples.len(),
                    expected,
                    self.pcm_rate
                );
                Vec::new()
            }
        }
    }

    fn payload_type(&self) -> u8 {
        PAYLOAD_TYPE
    }

    fn clock_rate(&self) -> u32 {
        CLOCK_RATE
    }

    /// RTP timestamp increment per frame (48kHz clock per RFC 7587).
    fn samples_per_frame(&self) -> u32 {
        SAMPLES_PER_FRAME
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_size(rate: PcmRate) -> usize {
        rate.samples_per_frame() as usize
    }

    #[test]
    fn interface_8k() {
        let p = OpusProcessor::new(PcmRate::Rate8000).unwrap();
        assert_eq!(p.payload_type(), 115);
        assert_eq!(p.clock_rate(), 48000);
        assert_eq!(p.samples_per_frame(), 960);
    }

    #[test]
    fn interface_16k() {
        let p = OpusProcessor::new(PcmRate::Rate16000).unwrap();
        assert_eq!(p.payload_type(), 115);
        assert_eq!(p.clock_rate(), 48000);
        assert_eq!(p.samples_per_frame(), 960); // RTP timestamp increment stays 960
    }

    #[test]
    fn round_trip_silence_8k() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let silence = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&silence);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        // Silence should decode to near-zero values
        for &s in &decoded {
            assert!(s.abs() < 100, "expected near-silence, got {}", s);
        }
    }

    #[test]
    fn round_trip_silence_16k() {
        let rate = PcmRate::Rate16000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let silence = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&silence);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        for &s in &decoded {
            assert!(s.abs() < 100, "expected near-silence, got {}", s);
        }
    }

    #[test]
    fn round_trip_tone_8k() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let tone: Vec<i16> = (0..frame_size(rate))
            .map(|i| {
                let t = i as f64 / rate.as_hz() as f64;
                (f64::sin(2.0 * std::f64::consts::PI * 440.0 * t) * 16000.0) as i16
            })
            .collect();
        let encoded = p.encode(&tone);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        // Should have non-trivial energy
        let energy: i64 = decoded.iter().map(|&s| (s as i64) * (s as i64)).sum();
        assert!(energy > 0, "decoded tone should have energy");
    }

    #[test]
    fn round_trip_tone_16k() {
        let rate = PcmRate::Rate16000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let tone: Vec<i16> = (0..frame_size(rate))
            .map(|i| {
                let t = i as f64 / rate.as_hz() as f64;
                (f64::sin(2.0 * std::f64::consts::PI * 440.0 * t) * 16000.0) as i16
            })
            .collect();
        let encoded = p.encode(&tone);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        let energy: i64 = decoded.iter().map(|&s| (s as i64) * (s as i64)).sum();
        assert!(energy > 0, "decoded tone should have energy");
    }

    #[test]
    fn compression_8k() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let pcm = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&pcm);
        // Opus compressed output should be smaller than raw PCM (320 bytes)
        assert!(
            encoded.len() < frame_size(rate) * 2,
            "encoded {} bytes >= raw {} bytes",
            encoded.len(),
            frame_size(rate) * 2
        );
    }

    #[test]
    fn compression_16k() {
        let rate = PcmRate::Rate16000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let pcm = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&pcm);
        // Opus compressed output should be smaller than raw PCM (320 bytes)
        assert!(
            encoded.len() < frame_size(rate) * 2,
            "encoded {} bytes >= raw {} bytes",
            encoded.len(),
            frame_size(rate) * 2
        );
    }

    #[test]
    fn output_size_bounded() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let tone: Vec<i16> = (0..frame_size(rate))
            .map(|i| ((i as f64 * 0.1).sin() * 20000.0) as i16)
            .collect();
        let encoded = p.encode(&tone);
        // Max Opus frame at 8kHz VoIP should be well under 4000 bytes
        assert!(encoded.len() < 4000);
        assert!(!encoded.is_empty());
    }

    #[test]
    fn stateful_encoding() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let pcm = vec![1000i16; frame_size(rate)];
        let first = p.encode(&pcm);
        let second = p.encode(&pcm);
        // Opus is stateful — second frame may differ from first
        // Both should be valid non-empty output
        assert!(!first.is_empty());
        assert!(!second.is_empty());
    }

    #[test]
    fn multi_frame_round_trip_8k() {
        let rate = PcmRate::Rate8000;
        let mut p = OpusProcessor::new(rate).unwrap();
        for i in 0..5 {
            let pcm: Vec<i16> = (0..frame_size(rate))
                .map(|j| ((j as f64 + i as f64 * 100.0) * 0.05).sin() as i16 * 10000)
                .collect();
            let encoded = p.encode(&pcm);
            assert!(!encoded.is_empty(), "frame {} encode failed", i);
            let decoded = p.decode(&encoded);
            assert_eq!(decoded.len(), frame_size(rate), "frame {} decode size", i);
        }
    }

    #[test]
    fn multi_frame_round_trip_16k() {
        let rate = PcmRate::Rate16000;
        let mut p = OpusProcessor::new(rate).unwrap();
        for i in 0..5 {
            let pcm: Vec<i16> = (0..frame_size(rate))
                .map(|j| ((j as f64 + i as f64 * 100.0) * 0.05).sin() as i16 * 10000)
                .collect();
            let encoded = p.encode(&pcm);
            assert!(!encoded.is_empty(), "frame {} encode failed", i);
            let decoded = p.decode(&encoded);
            assert_eq!(decoded.len(), frame_size(rate), "frame {} decode size", i);
        }
    }

    #[test]
    fn max_decode_samples_8k() {
        let p = OpusProcessor::new(PcmRate::Rate8000).unwrap();
        assert_eq!(p.max_decode_samples(), 960); // 120ms at 8kHz
    }

    #[test]
    fn max_decode_samples_16k() {
        let p = OpusProcessor::new(PcmRate::Rate16000).unwrap();
        assert_eq!(p.max_decode_samples(), 1920); // 120ms at 16kHz
    }

    #[test]
    fn max_decode_samples_24k() {
        let p = OpusProcessor::new(PcmRate::Rate24000).unwrap();
        assert_eq!(p.max_decode_samples(), 2880); // 120ms at 24kHz
    }

    #[test]
    fn max_decode_samples_48k() {
        let p = OpusProcessor::new(PcmRate::Rate48000).unwrap();
        assert_eq!(p.max_decode_samples(), 5760); // 120ms at 48kHz
    }

    #[test]
    fn interface_24k() {
        let p = OpusProcessor::new(PcmRate::Rate24000).unwrap();
        assert_eq!(p.payload_type(), 115);
        assert_eq!(p.clock_rate(), 48000);
        assert_eq!(p.samples_per_frame(), 960); // RTP timestamp increment stays 960
    }

    #[test]
    fn interface_48k() {
        let p = OpusProcessor::new(PcmRate::Rate48000).unwrap();
        assert_eq!(p.payload_type(), 115);
        assert_eq!(p.clock_rate(), 48000);
        assert_eq!(p.samples_per_frame(), 960); // RTP timestamp increment stays 960
    }

    #[test]
    fn round_trip_silence_24k() {
        let rate = PcmRate::Rate24000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let silence = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&silence);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        for &s in &decoded {
            assert!(s.abs() < 100, "expected near-silence, got {}", s);
        }
    }

    #[test]
    fn round_trip_silence_48k() {
        let rate = PcmRate::Rate48000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let silence = vec![0i16; frame_size(rate)];
        let encoded = p.encode(&silence);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        for &s in &decoded {
            assert!(s.abs() < 100, "expected near-silence, got {}", s);
        }
    }

    #[test]
    fn round_trip_tone_24k() {
        let rate = PcmRate::Rate24000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let tone: Vec<i16> = (0..frame_size(rate))
            .map(|i| {
                let t = i as f64 / rate.as_hz() as f64;
                (f64::sin(2.0 * std::f64::consts::PI * 440.0 * t) * 16000.0) as i16
            })
            .collect();
        let encoded = p.encode(&tone);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        let energy: i64 = decoded.iter().map(|&s| (s as i64) * (s as i64)).sum();
        assert!(energy > 0, "decoded tone should have energy");
    }

    #[test]
    fn round_trip_tone_48k() {
        let rate = PcmRate::Rate48000;
        let mut p = OpusProcessor::new(rate).unwrap();
        let tone: Vec<i16> = (0..frame_size(rate))
            .map(|i| {
                let t = i as f64 / rate.as_hz() as f64;
                (f64::sin(2.0 * std::f64::consts::PI * 440.0 * t) * 16000.0) as i16
            })
            .collect();
        let encoded = p.encode(&tone);
        assert!(!encoded.is_empty());
        let decoded = p.decode(&encoded);
        assert_eq!(decoded.len(), frame_size(rate));
        let energy: i64 = decoded.iter().map(|&s| (s as i64) * (s as i64)).sum();
        assert!(energy > 0, "decoded tone should have energy");
    }
}
