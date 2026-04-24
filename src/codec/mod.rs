use crate::config::PcmRate;

pub mod g722;
#[cfg(feature = "g729-codec")]
pub mod g729_codec;
#[cfg(feature = "opus-codec")]
pub mod opus_codec;
pub mod pcma;
pub mod pcmu;

/// Handles encoding and decoding for a specific audio codec.
pub trait CodecProcessor: Send {
    /// Decodes an RTP payload into PCM samples.
    fn decode(&mut self, payload: &[u8]) -> Vec<i16>;
    /// Encodes PCM samples into an RTP payload.
    fn encode(&mut self, samples: &[i16]) -> Vec<u8>;
    /// Returns the RTP payload type number for this codec.
    fn payload_type(&self) -> u8;
    /// Returns the codec clock rate in Hz.
    fn clock_rate(&self) -> u32;
    /// Returns the number of samples per frame (e.g., 160 for 20ms at 8kHz).
    fn samples_per_frame(&self) -> u32;
}

/// Returns a [`CodecProcessor`] for the given RTP payload type.
/// Returns `None` for unsupported payload types.
pub fn new_codec_processor(payload_type: i32, pcm_rate: PcmRate) -> Option<Box<dyn CodecProcessor>> {
    match payload_type {
        0 => Some(Box::new(pcmu::PcmuProcessor::new(pcm_rate))),
        8 => Some(Box::new(pcma::PcmaProcessor::new(pcm_rate))),
        9 => Some(Box::new(g722::G722Processor::new(pcm_rate))),
        #[cfg(feature = "g729-codec")]
        18 => g729_codec::G729Processor::new().map(|p| Box::new(p) as Box<dyn CodecProcessor>),
        #[cfg(feature = "opus-codec")]
        115 => opus_codec::OpusProcessor::new(pcm_rate).map(|p| Box::new(p) as Box<dyn CodecProcessor>),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_processor_pcmu_interface() {
        let cp = new_codec_processor(0, PcmRate::Rate8000).unwrap();
        assert_eq!(cp.payload_type(), 0);
        assert_eq!(cp.clock_rate(), 8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[test]
    fn codec_processor_pcmu_16k() {
        let cp = new_codec_processor(0, PcmRate::Rate16000).unwrap();
        assert_eq!(cp.payload_type(), 0);
        assert_eq!(cp.clock_rate(), 8000); // RTP clock rate stays 8kHz
        assert_eq!(cp.samples_per_frame(), 320);
    }

    #[test]
    fn codec_processor_pcma_interface() {
        let cp = new_codec_processor(8, PcmRate::Rate8000).unwrap();
        assert_eq!(cp.payload_type(), 8);
        assert_eq!(cp.clock_rate(), 8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[test]
    fn codec_processor_pcma_16k() {
        let cp = new_codec_processor(8, PcmRate::Rate16000).unwrap();
        assert_eq!(cp.payload_type(), 8);
        assert_eq!(cp.clock_rate(), 8000); // RTP clock rate stays 8kHz
        assert_eq!(cp.samples_per_frame(), 320);
    }

    #[test]
    fn codec_processor_g722_interface() {
        let cp = new_codec_processor(9, PcmRate::Rate8000).unwrap();
        assert_eq!(cp.payload_type(), 9);
        assert_eq!(cp.clock_rate(), 8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[test]
    fn codec_processor_g722_16k() {
        let cp = new_codec_processor(9, PcmRate::Rate16000).unwrap();
        assert_eq!(cp.payload_type(), 9);
        assert_eq!(cp.clock_rate(), 8000); // RFC 3551 quirk
        assert_eq!(cp.samples_per_frame(), 320);
    }

    #[test]
    fn codec_processor_unknown_returns_none() {
        assert!(new_codec_processor(99, PcmRate::Rate8000).is_none());
    }

    #[cfg(not(feature = "g729-codec"))]
    #[test]
    fn codec_processor_g729_without_feature_returns_none() {
        assert!(new_codec_processor(18, PcmRate::Rate8000).is_none());
    }

    #[cfg(feature = "g729-codec")]
    #[test]
    fn codec_processor_g729_with_feature_returns_some() {
        let cp = new_codec_processor(18, PcmRate::Rate8000).unwrap();
        assert_eq!(cp.payload_type(), 18);
        assert_eq!(cp.clock_rate(), 8000);
        assert_eq!(cp.samples_per_frame(), 160);
    }

    #[cfg(not(feature = "opus-codec"))]
    #[test]
    fn codec_processor_opus_without_feature_returns_none() {
        assert!(new_codec_processor(115, PcmRate::Rate8000).is_none());
    }

    #[cfg(feature = "opus-codec")]
    #[test]
    fn codec_processor_opus_with_feature_returns_some() {
        let cp = new_codec_processor(115, PcmRate::Rate8000).unwrap();
        assert_eq!(cp.payload_type(), 115);
        assert_eq!(cp.clock_rate(), 48000);
        assert_eq!(cp.samples_per_frame(), 960);
    }
}
