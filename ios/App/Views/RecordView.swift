import CardioCore
import SwiftUI

struct RecordView: View {
    private enum Stage: Equatable {
        case ready, recording, analysing
        case rejected([QualityIssue])
        case failed(String)
    }

    let site: AuscultationSite
    let onDone: (PointRecording) -> Void

    @Environment(\.dismiss) private var dismiss
    @StateObject private var recorder = HeartRecorder()
    @State private var stage = Stage.ready
    @State private var job: Task<Void, Never>?

    var body: some View {
        NavigationStack {
            VStack(spacing: 24) {
                Text(site.placement).font(.title2.bold()).multilineTextAlignment(.center)
                Spacer()
                content
                Spacer()
                action
            }
            .padding(24)
            .navigationTitle(site.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Закрыть") { dismiss() }
                }
            }
        }
        .interactiveDismissDisabled()
        .onDisappear { job?.cancel() }
        .onChange(of: stage) { _, new in UIApplication.shared.isIdleTimerDisabled = new == .recording }
    }

    @ViewBuilder private var content: some View {
        switch stage {
        case .ready:
            VStack(alignment: .leading, spacing: 16) {
                Label("Найдите тихое место, выключите звук", systemImage: "speaker.slash")
                Label("Снимите чехол, прижмите нижний край телефона к коже", systemImage: "iphone")
                Label("Или подключите стетоскоп с микрофоном", systemImage: "stethoscope")
                Label("Сидите неподвижно и дышите спокойно \(Int(HeartRecorder.duration)) секунд", systemImage: "figure.seated.side")
            }
        case .recording:
            VStack(spacing: 24) {
                Waveform(peaks: recorder.trace).frame(height: 120)
                ProgressView(value: recorder.progress)
                Text("Осталось \(Int((HeartRecorder.duration * (1 - recorder.progress)).rounded(.up))) с").monospacedDigit()
            }
        case .analysing:
            ProgressView("Анализ на телефоне")
        case .rejected(let issues):
            VStack(alignment: .leading, spacing: 16) {
                Text("Запись не подошла").font(.title2.bold())
                ForEach(issues, id: \.self) { Label($0.hint, systemImage: "arrow.counterclockwise") }
            }
        case .failed(let message):
            ContentUnavailableView("Не получилось", systemImage: "exclamationmark.triangle", description: Text(message))
        }
    }

    @ViewBuilder private var action: some View {
        switch stage {
        case .recording:
            Button { job?.cancel() } label: { Text("Остановить").primaryLabel() }.buttonStyle(.bordered)
        case .analysing:
            EmptyView()
        case .ready, .rejected, .failed:
            Button(action: start) { Text(stage == .ready ? "Начать запись" : "Записать ещё раз").primaryLabel() }
                .buttonStyle(.borderedProminent)
        }
    }

    private func start() {
        stage = .recording
        job = Task {
            do {
                let raw = try await recorder.record()
                stage = .analysing
                let meta = try await MurmurEngine.shared.metadata()
                let (signal, quality) = await Self.prepare(raw, meta)
                guard quality.isAcceptable else {
                    stage = .rejected(quality.issues)
                    return
                }
                let result = try await MurmurEngine.shared.analyze(signal)
                try Task.checkCancellation()
                onDone(PointRecording(site: site, signal: signal, rate: meta.sampleRate, heartRate: quality.rhythm?.beatsPerMinute,
                                      inputName: raw.inputName, score: result.score, attention: result.attention))
                UINotificationFeedbackGenerator().notificationOccurred(.success)
                dismiss()
            } catch is CancellationError {
                stage = .ready
            } catch {
                stage = .failed(error.localizedDescription)
            }
        }
    }

    private nonisolated static func prepare(_ raw: RawRecording, _ meta: ModelMetadata) async -> ([Float], QualityReport) {
        await Task.detached(priority: .userInitiated) {
            let x = SignalConditioner(sos: meta.sos, targetRate: meta.sampleRate).condition(raw.samples, sampleRate: raw.rate)
            return (x, SignalQuality.assess(raw: raw.samples, rawRate: raw.rate, conditioned: x, rate: meta.sampleRate))
        }.value
    }
}

extension QualityIssue {
    var hint: String {
        switch self {
        case .tooShort: return "Запись слишком короткая."
        case .clipped: return "Звук слишком громкий: ослабьте нажим, не трите телефон о кожу."
        case .tooQuiet: return "Звука почти нет: прижмите микрофон плотнее."
        case .noHeartbeat: return "Сердцебиение не слышно: проверьте точку и уберите посторонний шум."
        }
    }
}
