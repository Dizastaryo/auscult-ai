import AVFoundation
import Foundation

struct RawRecording {
    let samples: [Double]
    let rate: Int
    let inputName: String
}

/// Thread-safe sink: the audio thread appends, the UI polls.
private final class SampleSink: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []

    func append(_ buffer: AVAudioPCMBuffer) {
        guard let data = buffer.floatChannelData else { return }
        let chunk = UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength))
        lock.lock()
        samples.append(contentsOf: chunk)
        lock.unlock()
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return samples.count
    }

    func tail(_ n: Int) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        return Array(samples.suffix(n))
    }

    func take() -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let out = samples
        samples = []
        return out
    }
}

@MainActor
final class HeartRecorder: ObservableObject {
    enum Failure: LocalizedError {
        case permissionDenied, noInput, interrupted

        var errorDescription: String? {
            switch self {
            case .permissionDenied: return "Нет доступа к микрофону. Разрешите его в Настройках."
            case .noInput: return "Микрофон недоступен."
            case .interrupted: return "Запись прервана. Повторите её."
            }
        }
    }

    static let duration = 20.0

    @Published private(set) var isRecording = false
    @Published private(set) var progress = 0.0
    /// Recent waveform peaks for the live view.
    @Published private(set) var trace: [Float] = []

    private let engine = AVAudioEngine()
    private var interrupted = false

    /// Records for `duration` seconds. Cancelling the task stops the recording.
    func record() async throws -> RawRecording {
        guard await AVAudioApplication.requestRecordPermission() else { throw Failure.permissionDenied }
        let session = AVAudioSession.sharedInstance()
        // .measurement switches off gain control and voice processing, which would distort heart sounds.
        try session.setCategory(.record, mode: .measurement)
        try session.setPreferredSampleRate(48000)
        try session.setActive(true)
        defer { try? session.setActive(false, options: .notifyOthersOnDeactivation) }
        try? Self.preferBottomMicrophone(session)

        let format = engine.inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw Failure.noInput }
        let sink = SampleSink()
        Self.installTap(on: engine.inputNode, format: format, sink: sink)
        interrupted = false
        let center = NotificationCenter.default
        let observers = [AVAudioSession.interruptionNotification, AVAudioSession.routeChangeNotification].map { name in
            center.addObserver(forName: name, object: nil, queue: .main) { [weak self] note in
                let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
                let deviceChanged = reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
                    || reason == AVAudioSession.RouteChangeReason.newDeviceAvailable.rawValue
                guard name == AVAudioSession.interruptionNotification || deviceChanged else { return }
                Task { @MainActor in self?.interrupted = true }
            }
        }
        defer {
            observers.forEach(center.removeObserver)
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            isRecording = false
        }
        engine.prepare()
        try engine.start()
        isRecording = true
        progress = 0

        let rate = format.sampleRate
        let needed = Int(Self.duration * rate)
        let deadline = Date.now.addingTimeInterval(Self.duration + 5)
        while sink.count < needed {
            try await Task.sleep(for: .milliseconds(50))
            if interrupted || Date.now > deadline { throw Failure.interrupted }
            progress = min(1, Double(sink.count) / Double(needed))
            trace = Self.peaks(sink.tail(Int(3 * rate)), buckets: 120)
        }
        let samples = sink.take().prefix(needed).map(Double.init)
        return RawRecording(samples: samples, rate: Int(rate), inputName: session.currentRoute.inputs.first?.portName ?? "")
    }

    /// Outside the main actor: the closure runs on the realtime audio thread.
    private nonisolated static func installTap(on node: AVAudioInputNode, format: AVAudioFormat, sink: SampleSink) {
        node.installTap(onBus: 0, bufferSize: 2048, format: format) { buffer, _ in sink.append(buffer) }
    }

    /// The bottom microphone is the one that is easy to press to the chest. External microphones win when connected.
    private nonisolated static func preferBottomMicrophone(_ session: AVAudioSession) throws {
        guard let input = session.currentRoute.inputs.first, input.portType == .builtInMic,
              let bottom = input.dataSources?.first(where: { $0.orientation == .bottom }) else { return }
        try session.setInputDataSource(bottom)
    }

    nonisolated static func peaks(_ x: [Float], buckets: Int) -> [Float] {
        guard !x.isEmpty else { return [] }
        let size = max(1, x.count / buckets)
        return stride(from: 0, to: x.count, by: size).map { s in
            x[s..<min(s + size, x.count)].reduce(Float(0)) { max($0, abs($1)) }
        }
    }
}
