import AuscultKit
import SwiftUI

/// The card for recordings: the chest with its four points, a file for each, the quality of each at once, one button to send.
struct RecordCard: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    let request: RecordRequest
    let active: Bool

    var body: some View {
        let chat = app.chat
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(L("Записи · {0}", request.person)).kicker()
                Spacer()
                Text(request.model + L(" модель")).font(Typo.sans(11, .semibold, relativeTo: .caption2)).foregroundStyle(Palette.brand)
            }
            if active {
                ChestDiagram(done: Set(chat.attachments.keys), width: 150).frame(maxWidth: .infinity).padding(.vertical, 6)
                Text(chat.attachments.isEmpty ? L("Лучше все 4 точки, хватит и одной · 20–30 секунд каждая")
                     : L("Прикреплено {0} из {1}", chat.attachments.count, request.sites.count))
                    .font(Typo.sans(12, .medium)).foregroundStyle(chat.attachments.isEmpty ? Palette.ink3 : Palette.brand)
                    .frame(maxWidth: .infinity).multilineTextAlignment(.center).padding(.bottom, 6)
                    .contentTransition(.numericText())
                if chat.attachments.isEmpty {
                    Button { router.pick(.any) } label: { Label(L("Выбрать файлы сразу"), systemImage: "square.stack.3d.up") }
                        .buttonStyle(GhostButton())
                    Text(L("Точку узнаем по имени файла (AV, PV, TV, MV), остальные встанут по порядку."))
                        .font(Typo.sans(12)).foregroundStyle(Palette.ink3).frame(maxWidth: .infinity).multilineTextAlignment(.center)
                        .padding(.top, 6).padding(.bottom, 4)
                }
                VStack(spacing: 0) {
                    ForEach(request.sites) { site in
                        PointRow(site: site, attachment: chat.attachments[site], problem: chat.attachProblems[site],
                                 pick: { router.pick(.site(site)) }, remove: { chat.detach(site) })
                        if site != request.sites.last { Divider1() }
                    }
                }
                Button { Task { await chat.upload() } } label: {
                    Text(chat.attachments.isEmpty ? L("Прикрепите хотя бы одну запись")
                         : L("Отправить на анализ · {0} {1}", chat.attachments.count, Texts.plural(chat.attachments.count, "запись", "записи", "записей")))
                }
                .buttonStyle(FilledButton(color: chat.canUpload ? Palette.brand : Palette.ink4, height: 48))
                .disabled(!chat.canUpload)
                .padding(.top, 10)
                Button { router.howTo = true } label: { Label(L("Как записать"), systemImage: "book") }
                    .font(Typo.sans(14, .medium)).foregroundStyle(Palette.ink2).frame(maxWidth: .infinity, minHeight: 40)
            } else {
                Text(L("Этот запрос закрыт. Для новой проверки напишите помощнику или нажмите ✎ вверху."))
                    .font(Typo.small).foregroundStyle(Palette.ink3).padding(.top, 6)
            }
        }
        .cardStyle()
        .padding(.top, 4)
        .animation(.easeOut(duration: 0.2), value: chat.attachments.count)
    }
}

private struct PointRow: View {
    let site: Site
    let attachment: Attachment?
    let problem: AudioInfo.Problem?
    let pick: () -> Void
    let remove: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            Text("\(site.number)").font(Typo.mono(12)).foregroundStyle(attachment != nil ? .white : Palette.ink2)
                .frame(width: 26, height: 26).background(attachment != nil ? Palette.brand : Palette.paper2, in: Circle())
            VStack(alignment: .leading, spacing: 1) {
                Text(Texts.siteName(site)).font(Typo.sans(15, .medium))
                if let a = attachment {
                    Text([a.fileName, Texts.fileInfo(a.info)].filter { !$0.isEmpty }.joined(separator: " · "))
                        .font(Typo.mono(12)).foregroundStyle(Palette.ink3).lineLimit(1).truncationMode(.middle)
                } else if let problem {
                    Text(problem.label).font(Typo.sans(12)).foregroundStyle(Palette.signs)
                } else {
                    // where to put the stethoscope, in plain words: few people know where "2-е межреберье" is
                    Text(Texts.siteHint(site)).font(Typo.sans(12)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 4)
            if attachment != nil {
                QualityTag(text: L("готово"), good: true)
                Button(action: remove) { Image(systemName: "xmark.circle.fill").font(.system(size: 18)).foregroundStyle(Palette.ink3).frame(width: 36, height: 44) }
                    .accessibilityLabel(L("Убрать запись {0}", Texts.siteName(site)))
            } else {
                Button(action: pick) { Label(L("Файл"), systemImage: "plus") }
                    .font(Typo.sans(14, .medium)).foregroundStyle(Palette.brand).frame(minWidth: 64, minHeight: 44)
                    .accessibilityLabel(L("Прикрепить запись: {0}", Texts.siteName(site)))
            }
        }
        .padding(.vertical, 6)
    }
}

/// While the models listen: the steps, the current one turning. The analysis takes seconds; the steps are honest about what happens.
struct AnalysisProgress: View {
    let files: Int
    @State var started = Date()              // not private: built from another file

    var body: some View {
        TimelineView(.periodic(from: .now, by: 0.5)) { t in
            let s = t.date.timeIntervalSince(started)
            let step = s < 1 ? 0 : s < 2.5 ? 1 : s < 12 ? 2 : 3
            VStack(alignment: .leading, spacing: 0) {
                Text(L("Анализ")).kicker()
                VStack(spacing: 0) {
                    row(0, step, L("Записи получены"))
                    row(1, step, L("Проверка качества"))
                    row(2, step, L("Модель слушает сердце…"))
                    row(3, step, L("Готовлю результат"))
                }
                .padding(.top, 6)
                GeometryReader { g in
                    Capsule().fill(Palette.paper2)
                        .overlay(alignment: .leading) {
                            Capsule().fill(LinearGradient(colors: [Palette.brand, Palette.brand2], startPoint: .leading, endPoint: .trailing))
                                .frame(width: g.size.width * min(0.95, 0.15 + s / 14))
                        }
                }
                .frame(height: 6).padding(.top, 12)
            }
            .cardStyle()
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(L("Идёт анализ, записей: {0}", files))
    }

    private func row(_ i: Int, _ step: Int, _ text: String) -> some View {
        Step(state: i < step ? .done : i == step ? .now : .later, number: i + 1, text: text)
    }
}

/// The verdict card: drawn from the models' codes only (Texts.card); the assistant cannot change it.
struct ResultCardView: View {
    @Environment(AppModel.self) private var app
    @Environment(Router.self) private var router
    @Environment(\.zoomNamespace) private var zoom
    let card: ResultCard

    var body: some View {
        let t = Texts.card(card)
        let color = Palette.tone(t.tone)
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Circle().fill(color).frame(width: 8, height: 8).background(Circle().fill(color.opacity(0.15)).padding(-4))
                Text(t.kicker).kicker().lineLimit(1)
            }
            Text(t.title).font(Typo.serif(23)).tracking(-0.2).foregroundStyle(Palette.ink).fixedSize(horizontal: false, vertical: true)
                .padding(.top, 10).padding(.bottom, 14)
            if let s = t.scale, let th = t.threshold { VerdictScale(score: s, threshold: th, color: color) }
            VStack(spacing: 0) {
                ForEach(t.rows, id: \.label) { r in
                    Divider1()
                    // Words are never cut: on one line when the row fits, otherwise the value goes under the label. ("снижения нет" once
                    // read "снижен…", and later broke into "снижени / я нет": both can be read as the opposite.)
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .firstTextBaseline, spacing: 16) {
                            Text(r.label).foregroundStyle(Palette.ink2).fixedSize()
                            Spacer(minLength: 0)
                            VerdictValue(row: r).fixedSize()
                        }
                        VStack(alignment: .leading, spacing: 3) {
                            Text(r.label).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
                            VerdictValue(row: r)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .font(Typo.sans(15)).padding(.vertical, 10)
                }
            }
            .padding(.top, 14)
            if let note = t.note {
                Label(note, systemImage: "info.circle").font(Typo.sans(13)).foregroundStyle(Color(hex: 0x3C4B5E))
                    .padding(12).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Palette.unclear.opacity(0.12), in: RoundedRectangle(cornerRadius: 14, style: .continuous)).padding(.top, 10)
            }
            if card.verdict == .unclear, let person = card.personId {
                // the usual cause is the recording: one tap opens a new card for the same person
                Button { Task { await app.chat.recheck(personId: person) } } label: { Label(L("Записать ещё раз"), systemImage: "arrow.clockwise") }
                    .buttonStyle(FilledButton(color: Palette.brand, height: 48)).padding(.top, 14)
            }
            HStack(spacing: 8) {
                Button { router.path.append(.result(card.resultId)) } label: { Label(L("Подробнее"), systemImage: "chevron.right").labelStyle(TrailingIcon()) }
                Button { router.path.append(.report(card.resultId)) } label: { Label(L("Для врача"), systemImage: "doc.text") }
            }
            .buttonStyle(GhostButton())
            .padding(.top, 14)
            Label(Texts.provenance, systemImage: "cpu").font(Typo.sans(12)).foregroundStyle(Palette.ink3).padding(.top, 14)
        }
        .padding(20)
        .background(Palette.card)
        .overlay(alignment: .top) { Rectangle().fill(color).frame(height: 4) }
        .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
        .zoomSource("card-\(card.resultId)", in: zoom)
        .shadow(color: Palette.shadow.opacity(0.08), radius: 12, y: 6)
        .padding(.top, 4)
        .accessibilityElement(children: .contain)
    }
}

/// The value of a verdict row: its own font, green with a tick when it is good news.
private struct VerdictValue: View {
    let row: Texts.Card.Row
    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Text(row.value).font(row.mono ? Typo.mono(15, .medium) : Typo.sans(15, .semibold)).fixedSize(horizontal: false, vertical: true)
            if row.good { Image(systemName: "checkmark").font(.system(size: 12, weight: .bold)) }
        }
        .foregroundStyle(row.good ? Palette.ok : Palette.ink)
    }
}

/// Red only here. Shown because code found an urgent symptom, not because the assistant guessed one.
struct UrgentCard: View {
    @Environment(\.openURL) private var openURL
    let reasons: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Label(L("Не ждите проверки"), systemImage: "exclamationmark.triangle.fill")
                .font(Typo.sans(12, .bold, relativeTo: .caption)).tracking(0.6).textCase(.uppercase).foregroundStyle(Palette.urgent)
            Text(L("Вызовите скорую прямо сейчас")).font(Typo.serif(23)).padding(.top, 10).padding(.bottom, 8)
            Text(Texts.urgentText(reasons)).font(Typo.sans(15)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Button { openURL(.phone("103")) } label: { Label(L("Позвонить 103"), systemImage: "phone.fill") }
                    .buttonStyle(FilledButton(color: Palette.urgent))
                    .frame(maxWidth: .infinity).layoutPriority(2)
                Button { openURL(.phone("112")) } label: { Text("112") }
                    .buttonStyle(GhostButton(height: 56)).frame(width: 96)
            }
            .padding(.top, 16)
        }
        .padding(20)
        .background(.white, in: RoundedRectangle(cornerRadius: 24, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 24, style: .continuous).strokeBorder(Palette.urgent, lineWidth: 2))
        .shadow(color: Palette.urgent.opacity(0.14), radius: 16, y: 8)
        .padding(.top, 4)
        .sensoryFeedback(.warning, trigger: reasons)
    }
}
