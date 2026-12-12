import FluidAudio
import Foundation

// MARK: - Cohere Transcribe 2.0 Nano C FFI

/// Status codes of the Cohere entry points. Every failure also writes a
/// message to `outError` (freed with `fluidaudio_free_string`).
enum CohereStatus {
    static let ok: Int32 = 0
    static let failed: Int32 = -1
    static let notInitialized: Int32 = -2
    static let invalidArgument: Int32 = -3
}

private struct CohereFailure: Error {
    let status: Int32
    let message: String
}

extension FluidAudioBridgeInternal {
    /// Loads the Nano from `dir` (the `q8/` folder of
    /// FluidInference/cohere-transcribe-2.0-nano-coreml). Reads local files only.
    ///
    /// `CoherePipeline.loadModels` picks the newest encoder and decoder present:
    /// `cohere_encoder_v3` and `cohere_decoder_cache_external_v4` square with `x * x`, and
    /// fall back to the earlier `pow` exports (which decode garbage on some Neural Engines,
    /// FluidAudio #1242) only when they are absent. So the check asks for one file of each
    /// kind and names the newest when none is there.
    func initializeCohere(modelDir: String) throws {
        let dir = URL(fileURLWithPath: modelDir, isDirectory: true)
        let present = { (name: String) in
            FileManager.default.fileExists(atPath: dir.appendingPathComponent(name).path)
        }
        let alternatives: [[String]] = [
            [
                ModelNames.CohereTranscribe.encoderV3CompiledFile,
                ModelNames.CohereTranscribe.encoderV2CompiledFile,
                ModelNames.CohereTranscribe.encoderCompiledFile,
            ],
            [
                CoherePipeline.DecoderVariant.v4.compiledFileName,
                CoherePipeline.DecoderVariant.v3.compiledFileName,
            ],
            [ModelNames.CohereTranscribe.vocab],
        ]
        let missing = alternatives.filter { !$0.contains(where: present) }.map { $0[0] }
        guard missing.isEmpty else {
            throw CohereFailure(
                status: CohereStatus.invalidArgument,
                message: "Cohere model dir \(modelDir) is missing \(missing.joined(separator: ", "))")
        }

        let semaphore = DispatchSemaphore(value: 0)
        var loaded: CoherePipeline.LoadedModels?
        var loadError: Error?
        Task {
            do {
                // The binding returns text only, so the word timestamp heads stay unloaded.
                loaded = try await CoherePipeline.loadModels(
                    encoderDir: dir, decoderDir: dir, vocabDir: dir, model: .transcribe2Nano,
                    wordTimestamps: false)
            } catch {
                loadError = error
            }
            semaphore.signal()
        }
        semaphore.wait()

        if let error = loadError {
            throw CohereFailure(
                status: CohereStatus.failed,
                message: "loading Cohere from \(modelDir): \(error.localizedDescription)")
        }
        cohereModels = loaded
    }

    /// `language` must already be validated.
    func transcribeCohere(
        samples: [Float], language: CohereAsrConfig.Language?, mode: CohereAsrConfig.TranscriptMode
    ) throws -> String {
        guard let models = cohereModels else {
            throw CohereFailure(
                status: CohereStatus.notInitialized,
                message: "Cohere is not initialized (call init_cohere first)")
        }

        let semaphore = DispatchSemaphore(value: 0)
        var result: CoherePipeline.TranscriptionResult?
        var transcribeError: Error?
        Task {
            do {
                result = try await CoherePipeline().transcribeLong(
                    audio: samples, models: models, language: language, transcriptMode: mode)
            } catch {
                transcribeError = error
            }
            semaphore.signal()
        }
        semaphore.wait()

        if let error = transcribeError {
            throw CohereFailure(status: CohereStatus.failed, message: "Cohere transcription: \(error.localizedDescription)")
        }
        guard let r = result else {
            throw CohereFailure(status: CohereStatus.failed, message: "Cohere transcription returned no result")
        }
        return r.text
    }
}

private func setError(_ out: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?, _ message: String) {
    out?.pointee = strdup(message)
}

/// Validates `lang` (NULL means detect) and `mode` (0 verbatim, 1 clean).
private func parseCohereArguments(
    _ lang: UnsafePointer<CChar>?, _ mode: Int32
) throws -> (CohereAsrConfig.Language?, CohereAsrConfig.TranscriptMode) {
    var language: CohereAsrConfig.Language?
    if let lang {
        let code = String(cString: lang)
        guard let parsed = CohereAsrConfig.Language(rawValue: code) else {
            let accepted = CohereAsrConfig.Language.allCases.map(\.rawValue).joined(separator: ", ")
            throw CohereFailure(
                status: CohereStatus.invalidArgument,
                message: "unsupported Cohere language '\(code)' (expected one of: \(accepted))")
        }
        language = parsed
    }
    let transcriptMode: CohereAsrConfig.TranscriptMode
    switch mode {
    case 0: transcriptMode = .verbatim
    case 1: transcriptMode = .clean
    default:
        throw CohereFailure(status: CohereStatus.invalidArgument, message: "unknown Cohere transcript mode \(mode)")
    }
    return (language, transcriptMode)
}

private func runCohere(
    _ ptr: UnsafeMutableRawPointer?,
    _ lang: UnsafePointer<CChar>?,
    _ mode: Int32,
    _ outText: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
    _ samples: () throws -> [Float]
) -> Int32 {
    outText?.pointee = nil
    outError?.pointee = nil
    guard let ptr, let outText else {
        setError(outError, "Cohere transcribe: NULL bridge or output pointer")
        return CohereStatus.failed
    }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    do {
        // Arguments first, so a bad code is reported whether or not a model is loaded.
        let (language, transcriptMode) = try parseCohereArguments(lang, mode)
        let text = try bridge.transcribeCohere(
            samples: try samples(), language: language, mode: transcriptMode)
        outText.pointee = strdup(text)
        return CohereStatus.ok
    } catch let failure as CohereFailure {
        setError(outError, failure.message)
        return failure.status
    } catch {
        setError(outError, "Cohere transcribe: \(error.localizedDescription)")
        return CohereStatus.failed
    }
}

@_cdecl("fluidaudio_initialize_cohere")
public func fluidaudio_initialize_cohere(
    _ ptr: UnsafeMutableRawPointer?,
    _ modelDir: UnsafePointer<CChar>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    outError?.pointee = nil
    guard let ptr, let modelDir else {
        setError(outError, "Cohere init: NULL bridge or model dir")
        return CohereStatus.failed
    }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    do {
        try bridge.initializeCohere(modelDir: String(cString: modelDir))
        return CohereStatus.ok
    } catch let failure as CohereFailure {
        setError(outError, failure.message)
        return failure.status
    } catch {
        setError(outError, "Cohere init: \(error.localizedDescription)")
        return CohereStatus.failed
    }
}

@_cdecl("fluidaudio_is_cohere_available")
public func fluidaudio_is_cohere_available(_ ptr: UnsafeMutableRawPointer?) -> Int32 {
    guard let ptr else { return 0 }
    let bridge = Unmanaged<FluidAudioBridgeInternal>.fromOpaque(ptr).takeUnretainedValue()
    return bridge.cohereModels != nil ? 1 : 0
}

/// `lang`: ISO 639-1 code or NULL to detect. `mode`: 0 verbatim, 1 clean.
/// `outText` and `outError` are freed with
/// `fluidaudio_free_string`.
@_cdecl("fluidaudio_cohere_transcribe_file")
public func fluidaudio_cohere_transcribe_file(
    _ ptr: UnsafeMutableRawPointer?,
    _ path: UnsafePointer<CChar>?,
    _ lang: UnsafePointer<CChar>?,
    _ mode: Int32,
    _ outText: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    runCohere(ptr, lang, mode, outText, outError) {
        guard let path else {
            throw CohereFailure(status: CohereStatus.failed, message: "Cohere transcribe: NULL path")
        }
        return try AudioConverter().resampleAudioFile(path: String(cString: path))
    }
}

/// Same as `fluidaudio_cohere_transcribe_file` on 16 kHz mono f32 samples.
@_cdecl("fluidaudio_cohere_transcribe_samples")
public func fluidaudio_cohere_transcribe_samples(
    _ ptr: UnsafeMutableRawPointer?,
    _ samples: UnsafePointer<Float>?,
    _ count: UInt,
    _ lang: UnsafePointer<CChar>?,
    _ mode: Int32,
    _ outText: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?,
    _ outError: UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
) -> Int32 {
    runCohere(ptr, lang, mode, outText, outError) {
        guard let samples, count > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: samples, count: Int(count)))
    }
}
