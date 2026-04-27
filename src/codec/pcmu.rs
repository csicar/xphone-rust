use super::CodecProcessor;
use crate::config::PcmRate;

const MU_LAW_BIAS: i32 = 0x84; // 132
const MU_LAW_CLIP: i32 = 32635;

/// Mu-law decode table: maps each mu-law byte to its 16-bit linear PCM value.
static MU_LAW_DECODE_TABLE: std::sync::LazyLock<[i16; 256]> = std::sync::LazyLock::new(|| {
    let mut table = [0i16; 256];
    for (i, entry) in table.iter_mut().enumerate() {
        let b = (i as u8) ^ 0xFF;
        let mut t = (((b & 0x0F) as i32) << 3) + MU_LAW_BIAS;
        t <<= ((b >> 4) & 7) as u32;
        if b & 0x80 != 0 {
            *entry = (MU_LAW_BIAS - t) as i16;
        } else {
            *entry = (t - MU_LAW_BIAS) as i16;
        }
    }
    table
});

/// Mu-law exponent lookup table.
static MU_LAW_EXP_LUT: std::sync::LazyLock<[i32; 256]> = std::sync::LazyLock::new(|| {
    let mut lut = [0i32; 256];
    for (i, entry) in lut.iter_mut().enumerate().skip(1) {
        let mut val = i;
        let mut exp = 0;
        while val > 1 {
            val >>= 1;
            exp += 1;
        }
        if exp > 7 {
            exp = 7;
        }
        *entry = exp;
    }
    lut
});

fn encode_mu_law(sample: i16) -> u8 {
    let s = sample as i32;
    let sign = (s >> 8) & 0x80;
    let mut s = if sign != 0 { -s } else { s };
    if s > MU_LAW_CLIP {
        s = MU_LAW_CLIP;
    }
    s += MU_LAW_BIAS;

    let exp = MU_LAW_EXP_LUT[((s >> 7) & 0xFF) as usize];
    let mantissa = (s >> (exp + 3)) & 0x0F;

    (!(sign | (exp << 4) | mantissa)) as u8
}

/// G.711 mu-law codec processor (ITU-T G.711, payload type 0).
///
/// When used with a 16kHz PCM pipeline, simple 2:1 resampling is applied:
/// - **Encode**: downsample 16kHz to 8kHz (take every other sample)
/// - **Decode**: upsample 8kHz to 16kHz (duplicate each sample)
pub struct PcmuProcessor {
    pcm_rate: PcmRate,
}

impl Default for PcmuProcessor {
    fn default() -> Self {
        Self::new(PcmRate::Rate8000)
    }
}

impl PcmuProcessor {
    pub fn new(pcm_rate: PcmRate) -> Self {
        // Force lazy init of tables.
        let _ = &*MU_LAW_DECODE_TABLE;
        let _ = &*MU_LAW_EXP_LUT;
        PcmuProcessor { pcm_rate }
    }
}

impl CodecProcessor for PcmuProcessor {
    fn decode(&mut self, payload: &[u8]) -> Vec<i16> {
        let decoded: Vec<i16> = payload
            .iter()
            .map(|&b| MU_LAW_DECODE_TABLE[b as usize])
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
            PcmRate::Rate8000 => samples.iter().map(|&s| encode_mu_law(s)).collect(),
            PcmRate::Rate16000 => {
                // Downsample 2:1: take every other sample (16kHz → 8kHz)
                samples
                    .iter()
                    .step_by(2)
                    .map(|&s| encode_mu_law(s))
                    .collect()
            }
            PcmRate::Rate24000 => {
                // Downsample 3:1: take every third sample (24kHz → 8kHz)
                samples
                    .iter()
                    .step_by(3)
                    .map(|&s| encode_mu_law(s))
                    .collect()
            }
            PcmRate::Rate48000 => {
                // Downsample 6:1: take every sixth sample (48kHz → 8kHz)
                samples
                    .iter()
                    .step_by(6)
                    .map(|&s| encode_mu_law(s))
                    .collect()
            }
        }
    }

    fn payload_type(&self) -> u8 {
        0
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
        let mut cp = PcmuProcessor::new(PcmRate::Rate8000);
        // 0xFF is mu-law silence -> 0
        assert_eq!(cp.decode(&[0xFF])[0], 0);
        // 0x80 -> large positive
        assert!(cp.decode(&[0x80])[0] > 16000);
        // 0x00 -> large negative
        assert!(cp.decode(&[0x00])[0] < -16000);
    }

    #[test]
    fn encode_known_values() {
        let mut cp = PcmuProcessor::new(PcmRate::Rate8000);
        // 0 -> 0xFF (silence)
        assert_eq!(cp.encode(&[0])[0], 0xFF);
        // Positive and negative samples should differ.
        let pos_enc = cp.encode(&[1000])[0];
        let neg_enc = cp.encode(&[-1000])[0];
        assert_ne!(pos_enc, neg_enc);
    }

    #[test]
    fn round_trip() {
        let mut cp = PcmuProcessor::new(PcmRate::Rate8000);
        let test_samples: Vec<i16> = vec![0, 100, -100, 1000, -1000, 8000, -8000, 16000, -16000];
        for &sample in &test_samples {
            let encoded = cp.encode(&[sample]);
            let decoded = cp.decode(&encoded);
            let tolerance = (sample as f64).abs() * 0.02;
            let tolerance = if tolerance < 8.0 { 8.0 } else { tolerance };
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
        let mut cp = PcmuProcessor::new(PcmRate::Rate8000);
        // 160 bytes PCMU <-> 160 samples
        let payload = vec![0u8; 160];
        let samples = cp.decode(&payload);
        assert_eq!(samples.len(), 160);

        let pcm = vec![0i16; 160];
        let encoded = cp.encode(&pcm);
        assert_eq!(encoded.len(), 160);
    }

    #[test]
    fn silence() {
        let mut cp = PcmuProcessor::new(PcmRate::Rate8000);
        let silence = vec![0i16; 160];
        let encoded = cp.encode(&silence);
        let decoded = cp.decode(&encoded);
        for (i, &s) in decoded.iter().enumerate() {
            assert!((s as f64).abs() <= 8.0, "sample {i} not near zero: {s}");
        }
    }

    #[test]
    fn samples_per_frame_8k() {
        let cp = PcmuProcessor::new(PcmRate::Rate8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[test]
    fn samples_per_frame_16k() {
        let cp = PcmuProcessor::new(PcmRate::Rate16000);
        assert_eq!(cp.samples_per_frame(), 320);
    }

    #[test]
    fn round_trip_16k() {
        let mut cp = PcmuProcessor::new(PcmRate::Rate16000);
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
        let mut cp = PcmuProcessor::new(PcmRate::Rate16000);
        let silence = vec![0i16; 320];
        let encoded = cp.encode(&silence);
        assert_eq!(encoded.len(), 160);
        let decoded = cp.decode(&encoded);
        assert_eq!(decoded.len(), 320);
        for (i, &s) in decoded.iter().enumerate() {
            assert!((s as f64).abs() <= 8.0, "sample {i} not near zero: {s}");
        }
    }
}
