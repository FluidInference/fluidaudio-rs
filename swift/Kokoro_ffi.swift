import FluidAudio
import Foundation

// MARK: - Kokoro TTS C FFI
//
// Native Rust binding for FluidAudio's KokoroAneManager. Mirrors the ASR/diarize
// @_cdecl pattern in FluidAudioBridge.swift: recover the bridge from the opaque
// pointer, call the (synchronous) internal method, marshal the result out.

/// Emit a diagnostic to stderr. `synthesize` returns raw WAV bytes that callers
/// typically stream to stdout (see examples/kokoro.rs), so diagnostics must not
/// go to stdout or they corrupt the audio stream.
private func kokoroLog(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

/// Failure codes these entry points return. Kept distinct from a blanket `-1`
/// because a caller cannot act on the three the same way: a missing asset under
/// offline mode is fixed by staging it, an uninitialized engine is a call-order
/// bug, and everything else is diagnosable only from the stderr line.
enum KokoroStatus {
    static let ok: Int32 = 0
    static let failed: Int32 = -1
    static let notInitialized: Int32 = -2
    /// `ModelHub.offlineMode` blocked a fetch, or a required model was absent
    /// from the local cache while offline.
    static let assetsUnavailable: Int32 = -3
}

/// Log `error` and map it onto a `KokoroStatus`.
private func kokoroFailure(_ context: String, _ error: Error) -> Int32 {
    kokoroLog("\(context): \(error)")
    if let download = error as? DownloadError {
        switch download {
        case .networkDisabled, .modelMissing:
            return KokoroStatus.assetsUnavailable
        default:
            return KokoroStatus.failed
        }
    }
    // The `AssetDownloader` helpers never raise `DownloadError`, so a missing
    // voice pack or pinyin dictionary arrives as one of these instead. They mean
    // the same thing to a caller — an asset is not there — and collapsing them
    // into the generic failure would cost it the one message it can act on.
    if let kokoro = error as? KokoroAneError {
        switch kokoro {
        case .downloadFailed, .voicePackMissing, .vocabMissing, .modelNotLoaded:
            return KokoroStatus.assetsUnavailable
        default:
            return KokoroStatus.failed
        }
    }
    if error is AssetDownloader.Error {
        return KokoroStatus.assetsUnavailable
    }
    if case BridgeError.notInitialized = error {
        return KokoroStatus.notInitialized
    }
    return KokoroStatus.failed
}

/// Shared body of both init entry points. `computeUnits` is the kebab-case preset
/// name `TtsComputeUnitPreset(cliValue:)` accepts (`default`, `all-ane`,
/// `cpu-and-gpu`, `cpu-only`). NULL or empty keeps the backend's empirical
/// per-stage mapping. An unrecognised value is a caller bug, so it fails rather
/// than silently synthesising on units the caller did not ask for.
private func initializeKokoro(
    _ ptr: UnsafeMutableRawPointer?,
    _ defaultVoice: UnsafePointer<CChar>?,
    _ lang: UnsafePointer<CChar>?,
    _ computeUnits: UnsafePointer<CChar>?
) -> Int32 {
    guard let ptr = ptr else { return KokoroStatus.failed }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    let voice = defaultVoice.map { String(cString: $0) } ?? "af_heart"
    let langString = lang.map { String(cString: $0) } ?? ""
    let unitsString = computeUnits.map { String(cString: $0) } ?? ""

    let preset: TtsComputeUnitPreset
    if unitsString.isEmpty {
        preset = .default
    } else if let parsed = TtsComputeUnitPreset(cliValue: unitsString) {
        preset = parsed
    } else {
        kokoroLog(
            "Kokoro init error: unknown compute-units preset '\(unitsString)' "
                + "(expected one of: \(TtsComputeUnitPreset.allCases.map(\.cliValue).joined(separator: ", ")))")
        return KokoroStatus.failed
    }

    do {
        try bridge.initializeKokoro(defaultVoice: voice, lang: langString, computeUnits: preset)
        return KokoroStatus.ok
    } catch {
        return kokoroFailure("Kokoro init error", error)
    }
}

/// Initialize on FluidAudio's empirical per-stage compute-unit mapping.
///
/// Kept at three parameters so the existing C symbol's arity is unchanged —
/// anything linking these entry points from an older build keeps working.
@_cdecl("fluidaudio_initialize_kokoro")
public func fluidaudio_initialize_kokoro(
    _ ptr: UnsafeMutableRawPointer?,
    _ defaultVoice: UnsafePointer<CChar>?,
    _ lang: UnsafePointer<CChar>?
) -> Int32 {
    initializeKokoro(ptr, defaultVoice, lang, nil)
}

/// Same, but pins every pipeline stage to an explicit preset. See
/// `initializeKokoro` for the accepted spellings and the failure contract.
@_cdecl("fluidaudio_initialize_kokoro_with_compute_units")
public func fluidaudio_initialize_kokoro_with_compute_units(
    _ ptr: UnsafeMutableRawPointer?,
    _ defaultVoice: UnsafePointer<CChar>?,
    _ lang: UnsafePointer<CChar>?,
    _ computeUnits: UnsafePointer<CChar>?
) -> Int32 {
    initializeKokoro(ptr, defaultVoice, lang, computeUnits)
}

/// Synthesize `text` with `voice` at `speed`; returns a complete WAV byte buffer
/// (24 kHz mono 16-bit PCM (i16), at the model's native level) via `outBytes`/`outLen`. The caller owns the buffer and must
/// free it with `fluidaudio_kokoro_free_bytes`.
@_cdecl("fluidaudio_kokoro_synthesize")
public func fluidaudio_kokoro_synthesize(
    _ ptr: UnsafeMutableRawPointer?,
    _ text: UnsafePointer<CChar>?,
    _ voice: UnsafePointer<CChar>?,
    _ speed: Float,
    _ outBytes: UnsafeMutablePointer<UnsafeMutablePointer<UInt8>?>?,
    _ outLen: UnsafeMutablePointer<UInt>?
) -> Int32 {
    // Both output pointers are required: without them the caller can neither
    // receive the buffer nor its length, and allocating anyway would leak.
    guard let ptr = ptr, let text = text, let outBytes = outBytes, let outLen = outLen else {
        return KokoroStatus.failed
    }
    outBytes.pointee = nil
    outLen.pointee = 0
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    let textString = String(cString: text)
    let voiceString = voice.map { String(cString: $0) } ?? "af_heart"
    do {
        let data = try bridge.synthesizeKokoro(text: textString, voice: voiceString, speed: speed)
        let count = data.count
        let buf = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
        data.copyBytes(to: buf, count: count)
        outBytes.pointee = buf
        outLen.pointee = UInt(count)
        return KokoroStatus.ok
    } catch {
        return kokoroFailure("Kokoro synthesize error", error)
    }
}

/// `words` and `phonemes` are parallel arrays of `count` NUL-terminated UTF-8
/// strings, copied before return. `count == 0` clears the table and ignores both
/// pointers. Fails when Kokoro is not initialized.
@_cdecl("fluidaudio_kokoro_set_english_lexicon")
public func fluidaudio_kokoro_set_english_lexicon(
    _ ptr: UnsafeMutableRawPointer?,
    _ words: UnsafePointer<UnsafePointer<CChar>?>?,
    _ phonemes: UnsafePointer<UnsafePointer<CChar>?>?,
    _ count: UInt
) -> Int32 {
    guard let ptr = ptr else { return KokoroStatus.failed }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()

    var entries: [String: String] = [:]
    if count > 0 {
        guard let words = words, let phonemes = phonemes else {
            kokoroLog("Kokoro lexicon error: \(count) entries requested with a NULL array")
            return KokoroStatus.failed
        }
        for index in 0..<Int(count) {
            guard let word = words[index], let ipa = phonemes[index] else {
                kokoroLog("Kokoro lexicon error: NULL string at index \(index)")
                return KokoroStatus.failed
            }
            entries[String(cString: word)] = String(cString: ipa)
        }
    }

    do {
        try bridge.setKokoroEnglishLexicon(entries)
        return KokoroStatus.ok
    } catch {
        return kokoroFailure("Kokoro lexicon error", error)
    }
}

@_cdecl("fluidaudio_kokoro_free_bytes")
public func fluidaudio_kokoro_free_bytes(_ p: UnsafeMutablePointer<UInt8>?) {
    p?.deallocate()
}

/// Synthesize `text` with `voice` at `speed`; returns the chain's raw fp32
/// samples via `outSamples`/`outCount` and their rate via `outSampleRate`.
///
/// Same audio as `fluidaudio_kokoro_synthesize` one step earlier in the chain:
/// fp32 rather than the WAV path's 16-bit PCM. Since FluidAudio 0.15.7 both
/// paths sit at the model's native level (the WAV wrapper no longer
/// peak-normalizes). The caller owns the buffer and must free it with
/// `fluidaudio_kokoro_free_samples`.
@_cdecl("fluidaudio_kokoro_synthesize_samples")
public func fluidaudio_kokoro_synthesize_samples(
    _ ptr: UnsafeMutableRawPointer?,
    _ text: UnsafePointer<CChar>?,
    _ voice: UnsafePointer<CChar>?,
    _ speed: Float,
    _ outSamples: UnsafeMutablePointer<UnsafeMutablePointer<Float>?>?,
    _ outCount: UnsafeMutablePointer<UInt>?,
    _ outSampleRate: UnsafeMutablePointer<UInt32>?
) -> Int32 {
    // Every output pointer is required: without them the caller can neither
    // receive the buffer nor interpret it, and allocating anyway would leak.
    guard let ptr = ptr, let text = text, let outSamples = outSamples, let outCount = outCount,
        let outSampleRate = outSampleRate
    else {
        return KokoroStatus.failed
    }
    outSamples.pointee = nil
    outCount.pointee = 0
    outSampleRate.pointee = 0
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    let textString = String(cString: text)
    let voiceString = voice.map { String(cString: $0) } ?? "af_heart"
    do {
        let (samples, sampleRate) = try bridge.synthesizeKokoroSamples(
            text: textString, voice: voiceString, speed: speed)
        // `allocate(capacity: 0)` is legal but its pointer must never be written
        // through, so the copy is guarded on a real base address instead.
        let buf = UnsafeMutablePointer<Float>.allocate(capacity: max(samples.count, 1))
        samples.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                buf.update(from: base, count: src.count)
            }
        }
        outSamples.pointee = buf
        outCount.pointee = UInt(samples.count)
        outSampleRate.pointee = UInt32(sampleRate)
        return KokoroStatus.ok
    } catch {
        return kokoroFailure("Kokoro synthesize error", error)
    }
}

@_cdecl("fluidaudio_kokoro_free_samples")
public func fluidaudio_kokoro_free_samples(_ p: UnsafeMutablePointer<Float>?) {
    p?.deallocate()
}

@_cdecl("fluidaudio_is_kokoro_available")
public func fluidaudio_is_kokoro_available(_ ptr: UnsafeMutableRawPointer?) -> Int32 {
    guard let ptr = ptr else { return 0 }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    return bridge.isKokoroAvailable() ? 1 : 0
}
