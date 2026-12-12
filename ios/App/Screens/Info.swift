import AuscultKit
import SwiftUI

/// "How to record": the same chest as on the recordings card, where each point is, three rules.
struct HowToSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL
    @Environment(AppModel.self) private var app
    @State private var samples = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                Text("Как записать сердце").font(Typo.serif(30)).tracking(-0.4).padding(.top, 20)
                Text("Электронный стетоскоп, 20–30 секунд в каждой точке").font(Typo.sans(14)).foregroundStyle(Palette.ink3).padding(.top, 4)
                ChestDiagram(done: Set(Site.allCases), width: 210).frame(maxWidth: .infinity).padding(.top, 16)
                VStack(spacing: 0) {
                    ForEach(Site.allCases) { s in
                        HStack(spacing: 12) {
                            Text("\(s.number)").font(Typo.mono(12)).foregroundStyle(.white).frame(width: 26, height: 26).background(Palette.brand, in: Circle())
                            VStack(alignment: .leading, spacing: 1) {
                                Text(Texts.siteName(s)).font(Typo.sans(15, .medium))
                                Text(Texts.siteWhere(s)).font(Typo.sans(12)).foregroundStyle(Palette.ink3)
                            }
                            Spacer()
                        }
                        .padding(.vertical, 10)
                        if s != .MV { Divider1() }
                    }
                }
                VStack(spacing: 0) {
                    rule(1, "Тишина и покой", "Человек спокойно сидит или лежит, не разговаривает. Ребёнка можно держать на руках.")
                    Divider1()
                    rule(2, "Прямо на кожу", "Мембрану прижмите плотно, не через одежду, и не двигайте во время записи.")
                    Divider1()
                    rule(3, "Файл", "WAV или FLAC, от 5 секунд до 2 минут. Подойдёт файл из приложения стетоскопа. Микрофон телефона не подходит.")
                    Divider1()
                    rule(4, "Несколько файлов сразу", "Если в имени файла есть точка (AV, PV, TV, MV), запись встанет на своё место сама.")
                }
                .padding(.top, 16)
                if samples {
                    // a stethoscope is not at hand: real recordings from open datasets, saved to Files and attached as usual
                    Button { openURL(ServerAddress.current.appendingPathComponent("samples")) } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "waveform.badge.plus").font(.system(size: 18)).foregroundStyle(Palette.brand)
                                .frame(width: 40, height: 40).background(Palette.brandSoft, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Нет стетоскопа под рукой?").font(Typo.sans(15, .semibold)).foregroundStyle(Palette.ink)
                                Text("Примеры записей из научных датасетов: сохраните в «Файлы» и прикрепите").font(Typo.sans(13))
                                    .foregroundStyle(Palette.ink3).multilineTextAlignment(.leading)
                            }
                            Spacer(minLength: 0)
                            Image(systemName: "arrow.up.right").font(.system(size: 13, weight: .semibold)).foregroundStyle(Palette.ink3)
                        }
                        .padding(14).background(Palette.card, in: RoundedRectangle(cornerRadius: 18, style: .continuous)).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain).padding(.top, 8)
                }
                Button("Понятно") { dismiss() }.buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper)).padding(.top, 16)
            }
            .padding(.horizontal, 20).padding(.bottom, 24)
        }
        .background(Palette.paper.ignoresSafeArea())
        .task { samples = await app.api.hasSamples() }
    }

    private func rule(_ n: Int, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Text("\(n)").font(Typo.serifItalic(24)).foregroundStyle(Palette.brand).frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(Typo.sans(16, .semibold))
                Text(text).font(Typo.sans(14)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 12)
    }
}

/// An honest answer to "how does it work and can I trust it": the path of a recording, who does what, measured accuracy, limits.
struct AboutView: View {
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                Text("Как это работает").font(Typo.serif(30)).tracking(-0.4)
                VStack(alignment: .leading, spacing: 0) {
                    stage("stethoscope", "вы", "Запись стетоскопа", "До 4 точек, от 5 секунд до 2 минут.", last: false)
                    stage("checkmark.shield", "сервер", "Проверка качества", "Тихие, короткие и перегруженные записи не идут в анализ.", last: false)
                    stage("cpu", "наши модели", "Анализ звука", "По возрасту: детская модель (3 мес – 17 лет) или взрослая (ритм, пульс, насосная функция).", last: false)
                    stage("bubble.left", "ИИ-помощник", "Расспрос и план", "ИИ на основе Claude расспрашивает о жалобах, сопоставляет их с ответом модели и подсказывает, к какому врачу и с какими обследованиями идти. Звук он не слышит и вердикт не меняет.", last: false)
                    stage("checkmark.seal", "правила", "Страховка", "Срочные симптомы и минимально нужные обследования определяет код по медицинским правилам: помощник может добавить, но не убрать.", last: true)
                }
                block("Детская модель · \(Accuracy.childTested) незнакомых детей", [
                    (Accuracy.childSensitivity, "находит детей с пороком (VSD, ASD, PDA)"), (Accuracy.childFalseAlarms, "ложных тревог у здоровых"),
                    (Accuracy.childAUROC, "AUROC, качество разделения"), (Accuracy.childType, "верно называет тип порока"),
                ])
                block("Взрослая модель", [
                    (Accuracy.rhythmFound, "находит неровный ритм (сверено с ЭКГ)"), (Accuracy.rhythmFalse, "ложных тревог при ровном ритме"),
                    (Accuracy.pumpAUROC, "AUROC для сниженной насосной функции"),
                ])
                VStack(alignment: .leading, spacing: 8) {
                    SectionTitle(text: "Ограничения")
                    Text("Tyńda **не ставит диагноз** и не заменяет врача. Не подходит для детей младше 3 месяцев. Не услышит болезнь, которая не даёт шума. Нужна запись электронного стетоскопа, а не микрофона телефона.")
                        .font(Typo.sans(15)).foregroundStyle(Palette.ink2).lineSpacing(3)
                }
                VStack(alignment: .leading, spacing: 0) {
                    NavigationLink(value: Router.Route.legal(Legal.terms.id)) {
                        ListRow(icon: "doc.text", title: Legal.terms.title) { Image(systemName: "chevron.right").foregroundStyle(Palette.ink3) }
                    }
                    Divider1()
                    NavigationLink(value: Router.Route.legal(Legal.privacy.id)) {
                        ListRow(icon: "lock.shield", title: Legal.privacy.title) { Image(systemName: "chevron.right").foregroundStyle(Palette.ink3) }
                    }
                }
                .buttonStyle(.plain)
                .background(Palette.card, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
                Text("Tyńda \(AppInfo.version) · дипломный проект · модели обучены автором")
                    .font(Typo.small).foregroundStyle(Palette.ink3).frame(maxWidth: .infinity).multilineTextAlignment(.center)
            }
            .padding(.horizontal, 20).padding(.vertical, 8)
        }
        .background(Palette.paper.ignoresSafeArea())
        .navigationTitle("О системе")
        .navigationBarTitleDisplayMode(.inline)
    }

    private func stage(_ icon: String, _ who: String, _ title: String, _ text: String, last: Bool) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: icon).font(.system(size: 18)).foregroundStyle(Palette.brand)
                .frame(width: 40, height: 40).background(Palette.card, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .shadow(color: Color(red: 0.31, green: 0.16, blue: 0.12).opacity(0.08), radius: 8, y: 4)
                .overlay(alignment: .top) {
                    if !last { Rectangle().fill(Palette.ink4).frame(width: 2, height: 30).offset(y: 46) }
                }
            VStack(alignment: .leading, spacing: 1) {
                Text(who).font(Typo.mono(11)).foregroundStyle(Palette.ink3)
                Text(title).font(Typo.sans(16, .semibold))
                Text(text).font(Typo.sans(14)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 10)
    }

    private func block(_ title: String, _ stats: [(String, String)]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            SectionTitle(text: title)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                ForEach(stats, id: \.1) { v, t in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(v).font(Typo.mono(26, .medium)).tracking(-1)
                        Text(t).font(Typo.sans(12)).foregroundStyle(Palette.ink3).fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, minHeight: 84, alignment: .topLeading)
                    .cardStyle(radius: 18, padding: 14)
                }
            }
        }
    }
}

/// One of the documents (Legal): the same text before login (as a sheet) and in the profile.
struct LegalView: View {
    let document: Legal.Document

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                Text(document.title).font(Typo.serif(28)).tracking(-0.3)
                Text(document.lead).font(Typo.sans(16)).foregroundStyle(Palette.ink2).fixedSize(horizontal: false, vertical: true)
                ForEach(Array(document.sections.enumerated()), id: \.offset) { _, s in
                    VStack(alignment: .leading, spacing: 6) {
                        Text(s.title).font(Typo.sans(16, .semibold))
                        Text(s.text).font(Typo.sans(15)).foregroundStyle(Palette.ink2).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
                    }
                }
                Text("Версия \(Legal.version)").font(Typo.small).foregroundStyle(Palette.ink3)
            }
            .padding(.horizontal, 20).padding(.vertical, 16)
            .textSelection(.enabled)
        }
        .background(Palette.paper.ignoresSafeArea())
        .navigationTitle(document.title)
        .navigationBarTitleDisplayMode(.inline)
    }
}

struct LegalSheet: View {
    @Environment(\.dismiss) private var dismiss
    let document: Legal.Document

    var body: some View {
        NavigationStack {
            LegalView(document: document)
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Готово") { dismiss() } } }
        }
    }
}

enum AppInfo {
    static var version: String {
        let v = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""
        let b = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? ""
        return b.isEmpty ? v : "\(v) (\(b))"
    }
}
