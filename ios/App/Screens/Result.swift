import AVFoundation
import AuscultKit
import PDFKit
import SwiftUI

/// The detailed result: the verdict, where in each recording the model heard a murmur, details, how far to trust it, the report.
struct ResultView: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    let id: String
    @State var model: ResultModel? = nil            // not private: the view is built from another file
    @State var player = Player()

    var body: some View {
        ScrollView {
            if let d = model?.detail {
                content(d)
            } else if let e = model?.error {
                VStack(spacing: 12) {
                    Image(systemName: "wifi.exclamationmark").font(.system(size: 36)).foregroundStyle(Palette.ink3)
                    Text(e).font(Typo.body).foregroundStyle(Palette.ink2).multilineTextAlignment(.center)
                    Button(L("Повторить")) { Task { await model?.load() } }.buttonStyle(GhostButton()).frame(width: 180)
                }
                .padding(40).frame(maxWidth: .infinity)
            } else {
                ResultSkeleton()
            }
        }
        .background(Palette.paper.ignoresSafeArea())
        .safeAreaInset(edge: .bottom) {
            if model?.detail != nil {
                Button { router.path.append(.report(id)) } label: { Label(L("Отчёт для врача"), systemImage: "doc.text") }
                    .buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper, height: 52))
                    .padding(.horizontal, 20).padding(.top, 12).padding(.bottom, 4)
                    .background(LinearGradient(colors: [Palette.paper.opacity(0), Palette.paper], startPoint: .top, endPoint: .center))
            }
        }
        .navigationTitle(L("Результат"))
        .navigationBarTitleDisplayMode(.inline)
        .task {
            if model == nil { model = ResultModel(api: app.api, id: id) }
            await model?.load()
        }
        .onDisappear { player.stop() }
    }

    @ViewBuilder private func content(_ d: ResultDetail) -> some View {
        let t = Texts.card(d.card)
        let color = Palette.tone(t.tone)
        let a = d.analysis
        VStack(alignment: .leading, spacing: 24) {
            Text("\(d.card.person) · \(Texts.dateTime(d.card.createdAt))").font(Typo.sans(14)).foregroundStyle(Palette.ink3).padding(.horizontal, 4)
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Circle().fill(color).frame(width: 8, height: 8)
                    Text(a.branch == .child ? L("Детская модель") : L("Взрослая модель")).kicker()
                }
                Text(t.title).font(Typo.serif(23)).fixedSize(horizontal: false, vertical: true)
                if let s = t.scale, let th = t.threshold {
                    VerdictScale(score: s, threshold: th, color: color, markBorder: color.opacity(0.1)).padding(.top, 4)
                }
                if let note = t.note { Text(note).font(Typo.small).foregroundStyle(Palette.ink2).padding(.top, 4) }
            }
            .padding(20).frame(maxWidth: .infinity, alignment: .leading)
            .background(color.opacity(0.1), in: RoundedRectangle(cornerRadius: 24, style: .continuous))

            if let beat = a.shownCycle {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(L("Один удар сердца")).font(Typo.sans(16, .semibold))
                        Text(Texts.heartbeat(beat, a)).font(Typo.small).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
                    }
                    HeartbeatPicture(cycle: beat, murmur: (a.child?.murmurProbability ?? 0) >= 0.5)
                    Text(Texts.heartbeatFacts(beat)).font(Typo.sans(12)).foregroundStyle(Palette.ink3)
                }
                .cardStyle(radius: 20)
                .accessibilityElement(children: .combine)
            }

            VStack(alignment: .leading, spacing: 12) {
                SectionTitle(text: a.branch == .child ? L("Где модель услышала шум") : L("Записи"))
                ForEach(Array(a.recordings.enumerated()), id: \.offset) { i, r in
                    RecordingRow(index: i, recording: r, envelope: i < d.envelopes.count ? d.envelopes[i] : [],
                                 murmur: a.child?.verdict == "signs" || (a.child?.murmurProbability ?? 0) >= 0.5,
                                 canPlay: d.audio, player: player, load: { await model?.audio(i) })
                }
                if a.branch == .child {
                    HStack(spacing: 16) {
                        Label { Text(L("здесь модель слышит шум")) } icon: { RoundedRectangle(cornerRadius: 3).fill(Palette.signs).frame(width: 10, height: 10) }
                        Label { Text(L("тоны сердца")) } icon: { RoundedRectangle(cornerRadius: 3).fill(Palette.ink4).frame(width: 10, height: 10) }
                    }
                    .font(Typo.sans(12)).foregroundStyle(Palette.ink3)
                }
            }

            if let told = d.anamnesis, !(told.symptoms.isEmpty && told.riskFactors.isEmpty && told.summary.isEmpty) {
                VStack(spacing: 8) {
                    SectionTitle(text: L("Что вы рассказали"))
                    WhiteList {
                        detail(L("Жалобы"), Texts.symptomList(told.symptoms), nil)
                        Divider1()
                        detail(L("Факторы риска"), Texts.riskList(told.riskFactors), nil)
                        if !told.summary.isEmpty {
                            Divider1()
                            detail(L("Подробнее"), told.summary, nil)
                        }
                    }
                }
            }

            if let plan = d.plan {
                VStack(alignment: .leading, spacing: 8) {
                    SectionTitle(text: L("Что делать дальше"))
                    PlanContent(plan: plan).padding(20).frame(maxWidth: .infinity, alignment: .leading)
                        .background(Palette.card, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                        .shadow(color: Palette.shadow.opacity(0.07), radius: 12, y: 6)
                }
            }

            VStack(spacing: 8) {
                SectionTitle(text: L("Детали"))
                WhiteList {
                    if let ch = a.child {
                        if let def = ch.defect, ch.verdict == "signs", let name = Texts.defect(def.code) {
                            detail(L("Похоже на"), name, "\(Int((def.probability * 100).rounded()))%")
                            Divider1()
                        }
                        detail(L("Шум слышен"), ch.murmurProbability >= 0.5 ? L("да") : L("нет"), "\(Int((ch.murmurProbability * 100).rounded()))%")
                    }
                    if let ad = a.adult {
                        detail(L("Ритм"), ["regular": L("ровный"), "irregular": L("неровный"), "unclear": L("неясно")][ad.rhythm.verdict] ?? ad.rhythm.verdict, nil)
                        Divider1()
                        detail(L("Пульс"), ad.pulse.bpm.map { L("{0} уд/мин", Int($0.rounded())) }
                               ?? (ad.rhythm.verdict == "irregular" ? L("при неровном ритме по звуку не считается") : L("не определён")), nil)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 8) {
                SectionTitle(text: L("Насколько можно доверять"))
                if a.branch == .child {
                    HStack(spacing: 8) {
                        Stat(value: Accuracy.childSensitivity, text: L("детей с пороком модель находит"))
                        Stat(value: Accuracy.childFalseAlarms, text: L("здоровых детей встревожит зря"))
                    }
                    Text(L("Проверено на {0} детях, которых модель никогда не слышала. Подтвердить или снять подозрение может только УЗИ сердца.", Accuracy.childTested))
                        .font(Typo.small).foregroundStyle(Palette.ink3).padding(.horizontal, 4)
                } else {
                    HStack(spacing: 8) {
                        Stat(value: Accuracy.rhythmFound, text: L("неровного ритма модель находит"))
                        Stat(value: Accuracy.pumpAUROC, text: L("AUROC для сниженной насосной функции"))
                    }
                    Text(L("Ритм сверен с ЭКГ у 620 взрослых. Насосную функцию измеряет только УЗИ сердца: модель оценивает вероятность её снижения."))
                        .font(Typo.small).foregroundStyle(Palette.ink3).padding(.horizontal, 4)
                }
            }
        }
        .padding(.horizontal, 20).padding(.top, 8).padding(.bottom, 24)
    }

    private func detail(_ title: String, _ value: String, _ number: String?) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(Typo.sans(16))
                Text(value).font(Typo.small).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            if let number { Text(number).font(Typo.mono(16, .medium)) }
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
    }
}

private struct Stat: View {
    let value: String
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value).font(Typo.mono(26, .medium)).tracking(-1)
            Text(text).font(Typo.sans(12)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .cardStyle(radius: 18, padding: 14)
    }
}

private struct RecordingRow: View {
    let index: Int
    let recording: Analysis.Recording
    let envelope: [Double]
    let murmur: Bool
    let canPlay: Bool
    let player: Player
    let load: () async -> Data?

    var body: some View {
        let q = Texts.quality(recording.quality)
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                Button {
                    Task {
                        if player.playing == index { player.stop() } else if let d = await load() { player.play(d, index: index) }
                    }
                } label: {
                    Image(systemName: player.playing == index ? "pause.fill" : "play.fill").font(.system(size: 13))
                        .frame(width: 32, height: 32).background(Palette.paper2, in: Circle()).foregroundStyle(canPlay ? Palette.ink : Palette.ink4)
                }
                .disabled(!canPlay)
                .accessibilityLabel(canPlay ? L("Прослушать") : L("Запись не сохранялась"))
                VStack(alignment: .leading, spacing: 1) {
                    Text(recording.site.map { "\($0.number) · \(Texts.siteName($0))" } ?? L("Запись {0}", index + 1)).font(Typo.sans(15, .semibold))
                    Text(L("{0} · качество {1}", Texts.seconds(recording.durationS), q.text)).font(Typo.mono(12)).foregroundStyle(Palette.ink3)
                }
                Spacer()
                if !recording.used { QualityTag(text: L("не использована"), good: false) }
                else if murmur && recording.attention.contains(where: { $0 > 0.5 }) { QualityTag(text: L("шум"), good: false) }
            }
            Waveform(envelope: envelope, attention: recording.attention, murmur: murmur)
        }
        .cardStyle(radius: 20)
        .opacity(recording.used ? 1 : 0.6)
    }
}

/// The shape of the result screen while it loads.
private struct ResultSkeleton: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            SkeletonBlock(height: 14, radius: 7).frame(width: 180)
            SkeletonBlock(height: 150, radius: 24)
            SkeletonBlock(height: 12, radius: 6).frame(width: 140).padding(.top, 8)
            SkeletonBlock(height: 96, radius: 20)
            SkeletonBlock(height: 96, radius: 20)
            SkeletonBlock(height: 120, radius: 20)
        }
        .padding(.horizontal, 20).padding(.top, 8)
        .modifier(Breathing())
    }
}

/// Plays a kept recording.
@MainActor @Observable
final class Player: NSObject, AVAudioPlayerDelegate {
    private(set) var playing: Int?
    private var player: AVAudioPlayer?

    func play(_ data: Data, index: Int) {
        stop()
        try? AVAudioSession.sharedInstance().setCategory(.playback)
        player = try? AVAudioPlayer(data: data)
        player?.delegate = self
        if player?.play() == true { playing = index }
    }

    func stop() {
        player?.stop()
        player = nil
        playing = nil
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in self.playing = nil }
    }
}

// ---------- the doctor's report

struct ReportView: View {
    @Environment(AppModel.self) private var app
    let id: String
    @State var pdf: URL? = nil                      // not private: the view is built from another file
    @State var error: String? = nil

    var body: some View {
        VStack(spacing: 0) {
            if let pdf {
                PDFPreview(url: pdf).background(Color(hex: 0xD5DCE5))
                HStack(spacing: 8) {
                    ShareLink(item: pdf) { Label(L("Отправить"), systemImage: "square.and.arrow.up") }
                        .buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper, height: 52))
                }
                .padding(.horizontal, 20).padding(.vertical, 12)
            } else if let error {
                Text(error).padding(40)
            } else {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Palette.paper.ignoresSafeArea())
        .navigationTitle(L("Отчёт для врача"))
        .navigationBarTitleDisplayMode(.inline)
        .task { await build() }
    }

    private func build() async {
        let m = ResultModel(api: app.api, id: id)
        await m.load()
        guard let d = m.detail else { error = m.error ?? L("Не удалось загрузить результат."); return }
        let person = app.profile.people.first { $0.id == d.card.personId }
        let report = Report.make(d, person: person)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(report.fileName)
        do {
            try ReportPDF.render(report).write(to: url)
            pdf = url
        } catch {
            self.error = L("Не удалось собрать PDF.")
        }
    }
}

private struct PDFPreview: UIViewRepresentable {
    let url: URL
    func makeUIView(context: Context) -> PDFView {
        let v = PDFView()
        v.autoScales = true
        v.backgroundColor = UIColor(red: 0.835, green: 0.863, blue: 0.898, alpha: 1)
        v.document = PDFDocument(url: url)
        return v
    }
    func updateUIView(_ v: PDFView, context: Context) {}
}

/// One A4 page drawn with UIKit text: sharp in any viewer, selectable, small.
enum ReportPDF {
    // static, not local: a default argument of a nested function cannot capture a local value
    static let ink = UIColor(white: 0.13, alpha: 1)
    static let grey = UIColor(white: 0.45, alpha: 1)
    static let page = CGRect(x: 0, y: 0, width: 595, height: 842)      // A4 in points
    static let margin: CGFloat = 48
    static let width: CGFloat = 595 - 2 * 48

    static func render(_ r: Report) -> Data {
        let brand = UIColor(red: 0.114, green: 0.373, blue: 0.761, alpha: 1)        // the mark's blue
        let tone: UIColor = switch r.tone {
        case .ok: UIColor(red: 0.18, green: 0.48, blue: 0.37, alpha: 1)
        case .unclear: UIColor(red: 0.35, green: 0.43, blue: 0.53, alpha: 1)
        case .signs: UIColor(red: 0.77, green: 0.35, blue: 0.11, alpha: 1)
        case .urgent: UIColor(red: 0.82, green: 0.14, blue: 0.16, alpha: 1)
        }
        func font(_ name: String, _ size: CGFloat, _ fallback: UIFont.Weight = .regular) -> UIFont {
            UIFont(name: name, size: size) ?? .systemFont(ofSize: size, weight: fallback)
        }
        let title = font("Literata-Italic", 20, .semibold), h = font("Literata", 13, .semibold), body = font("Onest", 10), small = font("Onest", 8)

        return UIGraphicsPDFRenderer(bounds: page).pdfData { ctx in
            ctx.beginPage()
            var y = margin
            /// A new page when the next block would not fit: a long plan or many recordings never run off the paper.
            func room(_ h: CGFloat) {
                if y + h > page.height - margin { ctx.beginPage(); y = margin }
            }
            func text(_ s: String, _ f: UIFont, _ c: UIColor = ink, x: CGFloat = margin, w: CGFloat = width) -> CGFloat {
                let a = NSAttributedString(string: s, attributes: [.font: f, .foregroundColor: c])
                let rect = a.boundingRect(with: CGSize(width: w, height: 1000), options: [.usesLineFragmentOrigin], context: nil)
                a.draw(with: CGRect(x: x, y: y, width: w, height: rect.height), options: [.usesLineFragmentOrigin], context: nil)
                return ceil(rect.height)
            }
            func measure(_ s: String, _ f: UIFont, _ w: CGFloat) -> CGFloat {
                ceil(NSAttributedString(string: s, attributes: [.font: f]).boundingRect(with: CGSize(width: w, height: 1000),
                                                                                       options: [.usesLineFragmentOrigin], context: nil).height)
            }
            func rows(_ list: [Report.Row]) {
                for row in list {
                    room(max(measure(row.label, body, width * 0.4), measure(row.value, body, width * 0.58)) + 8)
                    let left = text(row.label, body, grey, w: width * 0.4)
                    let right = text(row.value, body, x: margin + width * 0.42, w: width * 0.58)
                    y += max(left, right) + 4
                    UIColor(white: 0.9, alpha: 1).setFill()
                    UIRectFill(CGRect(x: margin, y: y - 2, width: width, height: 0.5))
                    y += 3
                }
            }
            _ = text("Tyńda", title, brand)
            _ = text(L("Автоматический анализ звуков сердца"), small, grey, x: margin + width / 2, w: width / 2)
            y += 28
            brand.setFill(); UIRectFill(CGRect(x: margin, y: y, width: width, height: 1.5)); y += 14
            y += text(L("Пациент"), h) + 6; rows(r.patient); y += 10
            y += text(L("Записи"), h) + 6; rows(r.recordings); y += 12
            // the verdict box: measured first, so the tinted background goes under the text
            let headFont = font("Onest", 12, .semibold)
            let boxHeight = 8 + measure(r.headline, headFont, width - 20) + 4 + measure(r.finding, body, width - 20) + 8
            room(boxHeight + 20)
            tone.withAlphaComponent(0.08).setFill(); UIRectFill(CGRect(x: margin, y: y, width: width, height: boxHeight))
            tone.setFill(); UIRectFill(CGRect(x: margin, y: y, width: 3, height: boxHeight))
            y += 8
            y += text(r.headline, headFont, x: margin + 12, w: width - 20) + 4
            y += text(r.finding, body, x: margin + 12, w: width - 20) + 20
            if !r.plan.isEmpty {
                room(60)
                y += text(L("Рекомендации"), h) + 6
                rows(r.plan)
                if let note = r.planNote { room(measure(note, body, width) + 8); y += 4; y += text(note, body, grey) + 4 }
                y += text(L("Составлены ИИ-помощником по результату модели и жалобам, с проверкой по медицинским правилам; не являются назначением."),
                          small, grey) + 16
            }
            room(measure(r.method, body, width) + measure(r.limits, body, width) + 80)
            y += text(L("Метод и точность"), h) + 6
            y += text(r.method, body) + 14
            y += text(L("Ограничения"), h) + 6
            y += text(r.limits, body) + 20
            UIColor(white: 0.85, alpha: 1).setFill(); UIRectFill(CGRect(x: margin, y: y, width: width, height: 0.5)); y += 6
            _ = text(r.footer, small, grey)
        }
    }
}
