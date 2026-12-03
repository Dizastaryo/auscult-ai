import CardioCore
import SwiftData
import SwiftUI

/// One examination: four points, then the conclusion.
struct ExaminationView: View {
    @Environment(\.modelContext) private var context
    @Bindable var examination: Examination
    @State private var recordingSite: AuscultationSite?
    @State private var error: String?

    private var missing: [AuscultationSite] {
        AuscultationSite.allCases.filter { examination.recording(at: $0) == nil }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                if let verdict = examination.verdict { ConclusionCard(examination: examination, verdict: verdict) }
                ChestMap(examination: examination, next: missing.first) { recordingSite = $0 }
                    .frame(maxWidth: 320)
                    .frame(maxWidth: .infinity)
                VStack(spacing: 12) {
                    ForEach(AuscultationSite.allCases) { site in
                        PointCard(site: site, recording: examination.recording(at: site)) { recordingSite = site }
                    }
                }
                Text("При боли в груди, обмороке или сильной одышке звоните 103 или 112, не дожидаясь результата.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .padding(16)
        }
        .navigationTitle(examination.label)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            if let report = examination.report {
                ShareLink(item: report, preview: SharePreview("Отчёт для врача")) { Label("Отчёт для врача", systemImage: "square.and.arrow.up") }
            }
        }
        .safeAreaInset(edge: .bottom) {
            if let next = missing.first {
                Button { recordingSite = next } label: { Text("Записать: \(next.title)").primaryLabel() }
                    .buttonStyle(.borderedProminent)
                    .padding(16)
                    .background(.bar)
            }
        }
        .fullScreenCover(item: $recordingSite) { site in
            RecordView(site: site) { recording in
                if let old = examination.recording(at: site) { context.delete(old) }
                examination.recordings.removeAll { $0.siteRaw == site.rawValue }
                examination.recordings.append(recording)
                Task { await conclude() }
            }
        }
        .alert("Ошибка анализа", isPresented: .init(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("Понятно", role: .cancel) {}
        } message: {
            Text(error ?? "")
        }
    }

    private func conclude() async {
        do {
            let meta = try await MurmurEngine.shared.metadata()
            if missing.isEmpty, let c = Screening.conclude(examination.orderedRecordings.map(\.score), thresholds: meta.thresholds) {
                examination.apply(c, version: meta.version)
            }
            try context.save()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

struct ConclusionCard: View {
    let examination: Examination
    let verdict: Verdict

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(verdict.title, systemImage: verdict.icon).font(.title2.bold()).foregroundStyle(verdict.color)
            Text(verdict.advice)
            if let p = examination.present {
                LabeledContent("Оценка вероятности шума", value: p.formatted(.percent.precision(.fractionLength(0))))
            }
            if let p = examination.unknown {
                LabeledContent("Плохая разборчивость записи", value: p.formatted(.percent.precision(.fractionLength(0))))
            }
            Text("Это скрининг, а не диагноз. Модель \(examination.modelVersion ?? "")")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .padding(24)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(verdict.color.opacity(0.08), in: .rect(cornerRadius: 16))
    }
}

private struct PointCard: View {
    let site: AuscultationSite
    let recording: PointRecording?
    let record: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(site.title).font(.headline)
                    Text(site.placement).font(.footnote).foregroundStyle(.secondary)
                }
                Spacer()
                Button(recording == nil ? "Записать" : "Повторить", action: record)
                    .font(.footnote)
                    .buttonStyle(.bordered)
                    .frame(minHeight: 44)
            }
            if let recording {
                Waveform(peaks: HeartRecorder.peaks(recording.signal, buckets: 120), attention: recording.attention)
                    .frame(height: 56)
                HStack {
                    Text("Шум: \(recording.present.formatted(.percent.precision(.fractionLength(0))))")
                    Spacer()
                    if let hr = recording.heartRate { Text("Пульс около \(Int(hr.rounded()))") }
                }
                .font(.footnote)
                .monospacedDigit()
                Text("Насыщенный цвет: участки, на которые сильнее опиралась модель.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .background(Color(.secondarySystemBackground), in: .rect(cornerRadius: 16))
    }
}

struct Waveform: View {
    let peaks: [Float]
    var attention: [Double] = []

    var body: some View {
        Canvas { ctx, size in
            guard let top = peaks.sorted().dropLast(peaks.count / 50).last, top > 0 else { return }
            let step = size.width / CGFloat(peaks.count)
            for (i, p) in peaks.enumerated() {
                let h = max(1, size.height * CGFloat(min(1, p / top)))
                let weight = attention.isEmpty ? 1 : attention[min(attention.count - 1, i * attention.count / peaks.count)]
                let rect = CGRect(x: CGFloat(i) * step, y: (size.height - h) / 2, width: max(1, step * 0.7), height: h)
                ctx.fill(Path(roundedRect: rect, cornerRadius: 1), with: .color(Theme.accent.opacity(0.25 + 0.75 * weight)))
            }
        }
        .accessibilityLabel("График звука сердца")
    }
}

/// Where to place the phone. Drawn as seen from the front: the patient's left is on the right.
private struct ChestMap: View {
    let examination: Examination
    let next: AuscultationSite?
    let select: (AuscultationSite) -> Void

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            ZStack {
                ChestOutline().stroke(Color.secondary.opacity(0.5), lineWidth: 2)
                Text("Правая").font(.footnote).foregroundStyle(.secondary).position(x: w * 0.12, y: h * 0.95)
                Text("Левая").font(.footnote).foregroundStyle(.secondary).position(x: w * 0.88, y: h * 0.95)
                ForEach(Array(AuscultationSite.allCases.enumerated()), id: \.element) { index, site in
                    let done = examination.recording(at: site) != nil
                    Button { select(site) } label: {
                        ZStack {
                            Circle().fill(done ? Theme.calm : site == next ? Theme.accent : Color(.systemGray3)).frame(width: 30, height: 30)
                            if done {
                                Image(systemName: "checkmark").font(.footnote.bold()).foregroundStyle(.white)
                            } else {
                                Text("\(index + 1)").font(.footnote.bold()).foregroundStyle(.white)
                            }
                        }
                        .frame(width: 44, height: 44)
                        .contentShape(.circle)
                    }
                    .accessibilityLabel("\(site.title), \(done ? "записано" : "не записано")")
                    .position(x: site.position.x * w, y: site.position.y * h)
                }
            }
        }
        .aspectRatio(1.1, contentMode: .fit)
    }
}

private struct ChestOutline: Shape {
    func path(in r: CGRect) -> Path {
        func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: r.minX + x * r.width, y: r.minY + y * r.height) }
        var p = Path()
        p.move(to: pt(0.40, 0.02))
        p.addQuadCurve(to: pt(0.08, 0.20), control: pt(0.38, 0.14))
        p.addQuadCurve(to: pt(0.18, 0.98), control: pt(0.22, 0.55))
        p.move(to: pt(0.60, 0.02))
        p.addQuadCurve(to: pt(0.92, 0.20), control: pt(0.62, 0.14))
        p.addQuadCurve(to: pt(0.82, 0.98), control: pt(0.78, 0.55))
        p.move(to: pt(0.50, 0.22))            // sternum
        p.addLine(to: pt(0.50, 0.68))
        p.move(to: pt(0.50, 0.22))            // collarbones
        p.addQuadCurve(to: pt(0.22, 0.18), control: pt(0.36, 0.24))
        p.move(to: pt(0.50, 0.22))
        p.addQuadCurve(to: pt(0.78, 0.18), control: pt(0.64, 0.24))
        return p
    }
}
