import CardioCore
import SwiftData
import SwiftUI

struct DisclaimerView: View {
    let accept: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 24) {
            Spacer()
            Image(systemName: "waveform.path.ecg").font(.system(size: 48)).foregroundStyle(Theme.accent)
            Text("Послушать сердце телефоном").font(.largeTitle.bold())
            VStack(alignment: .leading, spacing: 16) {
                Label("Приложение ищет шумы в сердце по звуку. Это исследовательский скрининг, не диагноз.", systemImage: "stethoscope")
                Label("Не определяет инфаркт, ишемию и многие другие болезни.", systemImage: "xmark.circle")
                Label("Записи и анализ остаются на этом телефоне.", systemImage: "lock")
                Label("При боли в груди, обмороке или сильной одышке звоните 103 или 112.", systemImage: "phone")
            }
            Spacer()
            Button(action: accept) { Text("Понимаю, продолжить").primaryLabel() }.buttonStyle(.borderedProminent)
        }
        .padding(24)
    }
}

struct AboutView: View {
    @Environment(\.modelContext) private var context
    @State private var meta: ModelMetadata?
    @State private var confirmDelete = false
    @State private var error: String?

    var body: some View {
        List {
            Section("Модель") {
                if let meta {
                    LabeledContent("Версия", value: meta.version)
                    LabeledContent("Порог шума", value: meta.thresholds.present.formatted(.percent.precision(.fractionLength(1))))
                } else {
                    Text("Обученная модель не установлена")
                }
            }
            Section("Ограничения") {
                Text("Модель обучена на наборе CirCor DigiScope: в основном дети и подростки, электронный стетоскоп. Для взрослых и для микрофона телефона точность может быть ниже.")
                Text("Диастолических шумов в обучающих данных почти нет, полагаться на их обнаружение нельзя.")
                Text("Приложение не является медицинским изделием.")
            }
            Section {
                Button("Удалить все обследования", role: .destructive) { confirmDelete = true }
            } footer: {
                Text(error ?? "Данные хранятся только на телефоне и не попадают в iCloud.")
            }
        }
        .navigationTitle("О приложении")
        .task { meta = try? await MurmurEngine.shared.metadata() }
        .confirmationDialog("Удалить все обследования без возможности восстановления?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Удалить", role: .destructive) {
                do {
                    // One by one: batch delete skips the cascade and would leave recordings on disk.
                    try context.fetch(FetchDescriptor<Examination>()).forEach(context.delete)
                    try context.save()
                } catch {
                    self.error = error.localizedDescription
                }
            }
        }
    }
}
