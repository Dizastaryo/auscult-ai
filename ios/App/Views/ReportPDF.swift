import CardioCore
import CoreTransferable
import SwiftUI
import UniformTypeIdentifiers

/// The PDF is rendered only when the user actually shares it.
struct ReportPDF: Transferable {
    let page: ReportPage

    static var transferRepresentation: some TransferRepresentation {
        DataRepresentation(exportedContentType: .pdf) { report in
            try await MainActor.run { try report.render() }
        }
        .suggestedFileName("cardio-report.pdf")
    }

    enum Failure: Error { case rendering }

    @MainActor private func render() throws -> Data {
        let data = NSMutableData()
        var ok = false
        ImageRenderer(content: page).render { size, draw in
            var box = CGRect(origin: .zero, size: size)
            guard let consumer = CGDataConsumer(data: data as CFMutableData),
                  let pdf = CGContext(consumer: consumer, mediaBox: &box, nil) else { return }
            pdf.beginPDFPage(nil)
            draw(pdf)
            pdf.endPDFPage()
            pdf.closePDF()
            ok = true
        }
        guard ok else { throw Failure.rendering }
        return data as Data
    }
}

/// Plain values only, so the page can be created on any thread.
struct ReportPage: View, Sendable {
    struct Point: Sendable, Identifiable {
        let id: String
        let title: String
        let present: Double
        let heartRate: Double?
        let input: String
        let peaks: [Float]
        let attention: [Double]
    }

    let label: String
    let date: Date
    let verdict: Verdict
    let present: Double
    let version: String
    let points: [Point]

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Скрининг шумов сердца").font(.title.bold())
            Text("\(label), \(date.formatted(date: .long, time: .shortened))")
            Text(verdict.title).font(.title2.bold()).foregroundStyle(verdict.color)
            Text("Оценка вероятности шума: \(present.formatted(.percent.precision(.fractionLength(0))))")
            ForEach(points) { p in
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(p.title): \(p.present.formatted(.percent.precision(.fractionLength(0))))\(p.heartRate.map { ", пульс около \(Int($0.rounded()))" } ?? "")")
                        .font(.headline)
                    Waveform(peaks: p.peaks, attention: p.attention).frame(height: 48)
                    Text("Источник: \(p.input)").font(.footnote)
                }
            }
            Spacer()
            Text("Автоматический исследовательский скрининг, не диагноз и не медицинское изделие. Модель \(version).").font(.footnote)
        }
        .padding(40)
        .frame(width: 595, height: 842, alignment: .topLeading)
        .background(.white)
        .environment(\.colorScheme, .light)
    }
}

extension Examination {
    var report: ReportPDF? {
        guard let verdict, let present else { return nil }
        let points = orderedRecordings.map { r in
            ReportPage.Point(id: r.siteRaw, title: r.site?.title ?? r.siteRaw, present: r.present, heartRate: r.heartRate, input: r.inputName,
                             peaks: HeartRecorder.peaks(r.signal, buckets: 120), attention: r.attention)
        }
        return ReportPDF(page: ReportPage(label: label, date: date, verdict: verdict, present: present, version: modelVersion ?? "", points: points))
    }
}
