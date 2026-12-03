import CardioCore
import SwiftData
import SwiftUI

struct HomeView: View {
    @Environment(\.modelContext) private var context
    @Query(sort: \Examination.date, order: .reverse) private var items: [Examination]
    @State private var path: [Examination] = []
    @State private var askName = false
    @State private var name = ""

    var body: some View {
        NavigationStack(path: $path) {
            Group {
                if items.isEmpty {
                    ContentUnavailableView("Обследований пока нет", systemImage: "waveform.path.ecg",
                                           description: Text("Запишите тоны сердца в четырёх точках. Это займёт около трёх минут, нужна тихая комната."))
                } else {
                    List {
                        ForEach(items) { item in
                            NavigationLink(value: item) { ExaminationRow(item: item) }
                        }
                        .onDelete { $0.map { items[$0] }.forEach(context.delete) }
                    }
                }
            }
            .navigationTitle("Кардиоскрин")
            .navigationDestination(for: Examination.self) { ExaminationView(examination: $0) }
            .toolbar {
                NavigationLink { AboutView() } label: { Label("О приложении", systemImage: "info.circle") }
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 8) {
                    if !MurmurEngine.isModelBundled {
                        Text("В этой сборке нет обученной модели, анализ недоступен.")
                            .font(.footnote)
                            .foregroundStyle(Theme.caution)
                    }
                    Button {
                        name = ""
                        askName = true
                    } label: {
                        Label("Новое обследование", systemImage: "plus").primaryLabel()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!MurmurEngine.isModelBundled)
                }
                .padding(16)
                .background(.bar)
            }
            .alert("Новое обследование", isPresented: $askName) {
                TextField("Имя или номер", text: $name)
                Button("Начать") { start() }
                Button("Отмена", role: .cancel) {}
            } message: {
                Text("Подпись видна только на этом телефоне.")
            }
        }
    }

    private func start() {
        let label = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let item = Examination(label: label.isEmpty ? "Без имени" : label)
        context.insert(item)
        path.append(item)
    }
}

private struct ExaminationRow: View {
    let item: Examination

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(item.label).font(.headline)
                Text(item.date, format: .dateTime.day().month().year().hour().minute())
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            if let v = item.verdict {
                Label(v.shortTitle, systemImage: v.icon).font(.footnote).foregroundStyle(v.color)
            } else {
                Text("Не завершено").font(.footnote).foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }
}

extension Verdict {
    var title: String {
        switch self {
        case .murmur: return "Возможен шум в сердце"
        case .noMurmur: return "Шум не обнаружен"
        case .uncertain: return "Недостаточно данных"
        }
    }

    var shortTitle: String {
        switch self {
        case .murmur: return "Шум"
        case .noMurmur: return "Без шума"
        case .uncertain: return "Неясно"
        }
    }

    var advice: String {
        switch self {
        case .murmur:
            return "Покажите результат врачу. Шум бывает и у здоровых людей, причину устанавливает эхокардиография."
        case .noMurmur:
            return "Это не исключает болезнь сердца: часть нарушений по звуку не определяется. При жалобах обратитесь к врачу."
        case .uncertain:
            return "Модель не уверена в ответе. Повторите записи в тишине или обратитесь к врачу."
        }
    }

    var icon: String {
        switch self {
        case .murmur: return "exclamationmark.triangle.fill"
        case .noMurmur: return "checkmark.circle.fill"
        case .uncertain: return "questionmark.circle.fill"
        }
    }

    var color: Color {
        switch self {
        case .murmur: return Theme.alert
        case .noMurmur: return Theme.calm
        case .uncertain: return Theme.caution
        }
    }
}

extension View {
    func primaryLabel() -> some View {
        font(.headline).frame(maxWidth: .infinity, minHeight: 44)
    }
}
