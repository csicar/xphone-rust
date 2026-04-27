use super::CodecProcessor;
use crate::config::PcmRate;

/// Segment boundaries for A-law encoding (13-bit domain).
const A_LAW_SEG_END: [i32; 8] = [0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF];

/// A-law decode table: maps each A-law byte to its 16-bit linear PCM value.
static A_LAW_DECODE_TABLE: std::sync::LazyLock<[i16; 256]> = std::sync::LazyLock::new(|| {
    let mut table = [0i16; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let a = (i as u8) ^ 0x55;
        let mut t = ((a & 0x0F) as i32) << 4;
        let seg = ((a & 0x70) >> 4) as i32;
        match seg {
            0 => t += 8,
            1 => t += 0x108,
            _ => {
                t += 0x108;
                t <<= (seg - 1) as u32;
            }
        }
        if a & 0x80 != 0 {
            *entry = t as i16;
        } else {
            *entry = (-t) as i16;
        }
    }
    table
});

fn encode_a_law(sample: i16) -> u8 {
    let pcm_val = (sample as i32) >> 3; // scale 16-bit to 13-bit
    let (mask, pcm_val) = if pcm_val >= 0 {
        (0xD5u8, pcm_val)
    } else {
        (0x55u8, -pcm_val - 1)
    };

    // Find segment.
    let mut seg = 0;
    while seg < 8 {
        if pcm_val <= A_LAW_SEG_END[seg] {
            break;
        }
        seg += 1;
    }

    if seg >= 8 {
        return 0x7F ^ mask;
    }

    let aval = if seg < 2 {
        ((pcm_val >> 1) & 0x0F) as u8
    } else {
        ((pcm_val >> seg as u32) & 0x0F) as u8
    };

    ((seg as u8) << 4 | aval) ^ mask
}

/// G.711 A-law codec processor (ITU-T G.711, payload type 8).
///
/// When used with a 16kHz PCM pipeline, simple 2:1 resampling is applied:
/// - **Encode**: downsample 16kHz to 8kHz (take every other sample)
/// - **Decode**: upsample 8kHz to 16kHz (duplicate each sample)
pub struct PcmaProcessor {
    pcm_rate: PcmRate,
}

impl Default for PcmaProcessor {
    fn default() -> Self {
        Self::new(PcmRate::Rate8000)
    }
}

impl PcmaProcessor {
    pub fn new(pcm_rate: PcmRate) -> Self {
        let _ = &*A_LAW_DECODE_TABLE;
        PcmaProcessor { pcm_rate }
    }
}

impl CodecProcessor for PcmaProcessor {
    fn decode(&mut self, payload: &[u8]) -> Vec<i16> {
        let decoded: Vec<i16> = payload
            .iter()
            .map(|&b| A_LAW_DECODE_TABLE[b as usize])
            .collect();

        match self.pcm_rate {
            PcmRate::Rate8000 => decoded,
            PcmRate::Rate16000 => {
                // Upsample 2:1: duplicate each sample (8kHz → 16kHz)
                decoded.iter().flat_map(|&s| [s; 2]).collect()
            }
            PcmRate::Rate24000 => {
                // Upsample 3:1: triplicate each sample (8kHz → 24kHz)
                decoded.iter().flat_map(|&s| [s; 3]).collect()
            }
            PcmRate::Rate48000 => {
                // Upsample 6:1: replicate each sample 6 times (8kHz → 48kHz)
                decoded.iter().flat_map(|&s| [s; 6]).collect()
            }
        }
    }

    fn encode(&mut self, samples: &[i16]) -> Vec<u8> {
        match self.pcm_rate {
            PcmRate::Rate8000 => samples.iter().map(|&s| encode_a_law(s)).collect(),
            PcmRate::Rate16000 => {
                // Downsample 2:1: take every other sample (16kHz → 8kHz)
                samples
                    .iter()
                    .step_by(2)
                    .map(|&s| encode_a_law(s))
                    .collect()
            }
            PcmRate::Rate24000 => {
                // Downsample 3:1: take every third sample (24kHz → 8kHz)
                samples
                    .iter()
                    .step_by(3)
                    .map(|&s| encode_a_law(s))
                    .collect()
            }
            PcmRate::Rate48000 => {
                // Downsample 6:1: take every sixth sample (48kHz → 8kHz)
                samples
                    .iter()
                    .step_by(6)
                    .map(|&s| encode_a_law(s))
                    .collect()
            }
        }
    }

    fn payload_type(&self) -> u8 {
        8
    }

    fn clock_rate(&self) -> u32 {
        8000
    }

    fn samples_per_frame(&self) -> u32 {
        self.pcm_rate.samples_per_frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_known_values() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate8000);
        // 0xD5 is A-law silence -> small value near 0
        let decoded = cp.decode(&[0xD5])[0];
        assert!(
            (decoded as f64).abs() <= 8.0,
            "A-law silence should be near zero, got {decoded}"
        );
        // Verify positive and negative sides exist.
        assert!(cp.decode(&[0x80])[0] > 0, "0x80 should be positive");
        assert!(cp.decode(&[0x00])[0] < 0, "0x00 should be negative");
    }

    #[test]
    fn encode_known_values() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate8000);
        // 0 encodes to 0xD5 (A-law silence).
        assert_eq!(cp.encode(&[0])[0], 0xD5);
        // Positive and negative should produce different bytes.
        let pos_enc = cp.encode(&[1000])[0];
        let neg_enc = cp.encode(&[-1000])[0];
        assert_ne!(pos_enc, neg_enc);
    }

    #[test]
    fn round_trip() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate8000);
        let test_samples: Vec<i16> = vec![0, 100, -100, 1000, -1000, 8000, -8000, 16000, -16000];
        for &sample in &test_samples {
            let encoded = cp.encode(&[sample]);
            let decoded = cp.decode(&encoded);
            let tolerance = (sample as f64).abs() * 0.02;
            let tolerance = if tolerance < 16.0 { 16.0 } else { tolerance };
            let diff = (decoded[0] as f64 - sample as f64).abs();
            assert!(
                diff <= tolerance + 1.0,
                "sample {sample}: encoded=0x{:02X} decoded={}",
                encoded[0],
                decoded[0]
            );
        }
    }

    #[test]
    fn frame_size() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate8000);
        let payload = vec![0u8; 160];
        let samples = cp.decode(&payload);
        assert_eq!(samples.len(), 160);

        let pcm = vec![0i16; 160];
        let encoded = cp.encode(&pcm);
        assert_eq!(encoded.len(), 160);
    }

    #[test]
    fn silence() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate8000);
        let silence = vec![0i16; 160];
        let encoded = cp.encode(&silence);
        let decoded = cp.decode(&encoded);
        for (i, &s) in decoded.iter().enumerate() {
            assert!((s as f64).abs() <= 16.0, "sample {i} not near zero: {s}");
        }
    }

    #[test]
    fn samples_per_frame_8k() {
        let cp = PcmaProcessor::new(PcmRate::Rate8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[test]
    fn samples_per_frame_16k() {
        let cp = PcmaProcessor::new(PcmRate::Rate16000);
        assert_eq!(cp.samples_per_frame(), 320);
    }

    #[test]
    fn round_trip_16k() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate16000);
        // 320 samples at 16kHz encode to 160 bytes, decode back to 320 samples
        let samples: Vec<i16> = (0..320)
            .map(|i| ((i as f64 * 0.05).sin() * 8000.0) as i16)
            .collect();

        let encoded = cp.encode(&samples);
        // 320 samples -> 160 bytes (downsample 2:1)
        assert_eq!(encoded.len(), 160);

        let decoded = cp.decode(&encoded);
        // 160 bytes -> 320 samples (upsample 2:1)
        assert_eq!(decoded.len(), 320);

        // Check energy is preserved (lossy codec, but shape should be similar)
        let orig_energy: f64 = samples.iter().map(|&s| (s as f64).powi(2)).sum();
        let dec_energy: f64 = decoded.iter().map(|&s| (s as f64).powi(2)).sum();
        let ratio = dec_energy / orig_energy;
        assert!(
            (0.5..2.0).contains(&ratio),
            "energy ratio {ratio} out of range"
        );
    }

    #[test]
    fn silence_16k() {
        let mut cp = PcmaProcessor::new(PcmRate::Rate16000);
        let silence = vec![0i16; 320];
        let encoded = cp.encode(&silence);
        assert_eq!(encoded.len(), 160);
        let decoded = cp.decode(&encoded);
        assert_eq!(decoded.len(), 320);
        for (i, &s) in decoded.iter().enumerate() {
            assert!((s as f64).abs() <= 16.0, "sample {i} not near zero: {s}");
        }
    }
}
