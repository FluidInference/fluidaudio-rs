//! Cohere Transcribe 2.0 Nano against the real model.
//!
//! Needs the `q8/` folder of huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml
//! (encoder, decoder, vocab) in `FLUIDAUDIO_COHERE_DIR`:
//!     FLUIDAUDIO_COHERE_DIR=/path/to/q8 cargo test --test cohere -- --ignored --nocapture
//!
//! The clips were made with `say -v Samantha` / `say -v Kyoko` and
//! `afconvert -f WAVE -d LEI16@16000 -c 1`.

use fluidaudio_rs::{CohereTranscriptMode, FluidAudio};

const EN_CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cohere_en.wav");
const JA_CLIP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cohere_ja.wav");

/// Samples of a 16-bit PCM WAV, scaled to [-1, 1].
fn read_pcm16_wav(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    assert_eq!(&bytes[0..4], b"RIFF");
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            return bytes[pos + 8..pos + 8 + len]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
        }
        pos += 8 + len + (len & 1);
    }
    panic!("{path} has no data chunk");
}

fn is_japanese_script(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF | 0x4E00..=0x9FFF)
}

#[test]
#[ignore = "needs the Cohere 2.0 Nano q8 model in FLUIDAUDIO_COHERE_DIR"]
fn transcribes_english_and_japanese() {
    let Ok(dir) = std::env::var("FLUIDAUDIO_COHERE_DIR") else {
        eprintln!("skipped: FLUIDAUDIO_COHERE_DIR is not set");
        return;
    };
    let audio = FluidAudio::new().expect("bridge");
    audio.init_cohere(&dir).expect("load Cohere 2.0 Nano");
    assert!(audio.is_cohere_available());

    let en = audio
        .transcribe_cohere_file(EN_CLIP, Some("en"), CohereTranscriptMode::Verbatim)
        .expect("English file");
    println!("en file: {en:?}");
    assert!(en.to_lowercase().contains("amsterdam"), "{en:?}");

    let en_samples = audio
        .transcribe_cohere_samples(
            &read_pcm16_wav(EN_CLIP),
            Some("en"),
            CohereTranscriptMode::Clean,
        )
        .expect("English samples");
    println!("en samples: {en_samples:?}");
    assert!(
        en_samples.to_lowercase().contains("amsterdam"),
        "{en_samples:?}"
    );

    let ja = audio
        .transcribe_cohere_file(JA_CLIP, None, CohereTranscriptMode::Verbatim)
        .expect("Japanese file, detected");
    println!("ja file, detected: {ja:?}");
    assert!(!ja.trim().is_empty(), "{ja:?}");
    assert!(ja.chars().any(is_japanese_script), "{ja:?}");
}
