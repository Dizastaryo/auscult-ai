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
                Text(L("Как записать сердце")).font(Typo.serif(30)).tracking(-0.4).padding(.top, 20)
                Text(L("Электронный стетоскоп, 20–30 секунд в каждой точке")).font(Typo.sans(14)).foregroundStyle(Palette.ink3).padding(.top, 4)
                ChestDiagram(done: Set(Site.allCases), width: 210).frame(maxWidth: .infinity).padding(.top, 16)
                VStack(spacing: 0) {
                    ForEach(Site.allCases) { s in
                        HStack(spacing: 12) {
                            Text("\(s.number)").font(Typo.mono(12)).foregroundStyle(.white).frame(width: 26, height: 26).background(Palette.brand, in: Circle())
                            VStack(alignment: .leading, spacing: 1) {
                                Text(Texts.siteName(s)).font(Typo.sans(15, .medium))
                                Text(Texts.siteHint(s)).font(Typo.sans(12)).foregroundStyle(Palette.ink2)
                                Text(Texts.siteWhere(s)).font(Typo.sans(11)).foregroundStyle(Palette.ink3)
                            }
                            Spacer()
                        }
                        .padding(.vertical, 10)
                        if s != .MV { Divider1() }
                    }
                }
                VStack(spacing: 0) {
                    rule(1, L("Тишина и покой"), L("Человек спокойно сидит или лежит, не разговаривает. Ребёнка можно держать на руках."))
                    Divider1()
                    rule(2, L("Прямо на кожу"), L("Мембрану прижмите плотно, не через одежду, и не двигайте во время записи."))
                    Divider1()
                    rule(3, L("Файл"), L("От 5 секунд до 2 минут, из приложения стетоскопа: микрофон телефона сам по себе не подходит. Лучше всего WAV или FLAC; M4A и MP3 тоже подойдут, но сжатие убирает часть тихих звуков. Голос, музыку и шум без ударов сердца проверка не примет."))
                    Divider1()
                    rule(4, L("Несколько файлов сразу"), L("Если в имени файла есть точка (AV, PV, TV, MV), запись встанет на своё место сама."))
                }
                .padding(.top, 16)
                if samples {
                    // a stethoscope is not at hand: real recordings from open datasets, saved to Files and attached as usual
                    Button { openURL(ServerAddress.current.appendingPathComponent("samples")) } label: {
                        HStack(spacing: 12) {
                            Image(systemName: "waveform.badge.plus").font(.system(size: 18)).foregroundStyle(Palette.brand)
                                .frame(width: 40, height: 40).background(Palette.brandSoft, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L("Нет стетоскопа под рукой?")).font(Typo.sans(15, .semibold)).foregroundStyle(Palette.ink)
                                Text(L("Примеры записей из научных датасетов: сохраните в «Файлы» и прикрепите")).font(Typo.sans(13))
                                    .foregroundStyle(Palette.ink3).multilineTextAlignment(.leading)
                            }
                            Spacer(minLength: 0)
                            Image(systemName: "arrow.up.right").font(.system(size: 13, weight: .semibold)).foregroundStyle(Palette.ink3)
                        }
                        .padding(14).background(Palette.card, in: RoundedRectangle(cornerRadius: 18, style: .continuous)).contentShape(Rectangle())
                    }
                    .buttonStyle(.plain).padding(.top, 8)
                }
                Button(L("Понятно")) { dismiss() }.buttonStyle(FilledButton(color: Palette.ink, foreground: Palette.paper)).padding(.top, 16)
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
                Text(L("Как это работает")).font(Typo.serif(30)).tracking(-0.4)
                VStack(alignment: .leading, spacing: 0) {
                    stage("stethoscope", L("вы"), L("Запись стетоскопа"), L("До 4 точек, от 5 секунд до 2 минут."), last: false)
                    stage("checkmark.shield", L("сервер"), L("Проверка качества"), L("Тихие, короткие и перегруженные записи не идут в анализ."), last: false)
                    stage("cpu", L("наши модели"), L("Анализ звука"), L("По возрасту: детская модель (3 мес – 17 лет) или взрослая (ритм, пульс, насосная функция)."), last: false)
                    stage("bubble.left", L("ИИ-помощник"), L("Расспрос и план"), L("ИИ на основе Claude расспрашивает о жалобах, сопоставляет их с ответом модели и подсказывает, к какому врачу и с какими обследованиями идти. Звук он не слышит и вердикт не меняет."), last: false)
                    stage("checkmark.seal", L("правила"), L("Страховка"), L("Срочные симптомы и минимально нужные обследования определяет код по медицинским правилам: помощник может добавить, но не убрать."), last: true)
                }
                block(L("Детская модель · {0} незнакомых детей", Accuracy.childTested), [
                    (Accuracy.childSensitivity, L("находит детей с пороком (VSD, ASD, PDA)")), (Accuracy.childFalseAlarms, L("ложных тревог у здоровых")),
                    (Accuracy.childAUROC, L("AUROC, качество разделения")), (Accuracy.childType, L("верно называет тип порока")),
                ])
                block(L("Взрослая модель"), [
                    (Accuracy.rhythmFound, L("находит неровный ритм (сверено с ЭКГ)")), (Accuracy.rhythmFalse, L("ложных тревог при ровном ритме")),
                    (Accuracy.pumpAUROC, L("AUROC для сниженной насосной функции")),
                ])
                VStack(alignment: .leading, spacing: 8) {
                    SectionTitle(text: L("Ограничения"))
                    Text(LocalizedStringKey(L("Tyńda **не ставит диагноз** и не заменяет врача. Не подходит для детей младше 3 месяцев. Не услышит болезнь, которая не даёт шума. Нужна запись электронного стетоскопа, а не микрофона телефона.")))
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
                Text(L("Tyńda {0} · дипломный проект · модели обучены автором", AppInfo.version))
                    .font(Typo.small).foregroundStyle(Palette.ink3).frame(maxWidth: .infinity).multilineTextAlignment(.center)
            }
            .padding(.horizontal, 20).padding(.vertical, 8)
        }
        .background(Palette.paper.ignoresSafeArea())
        .navigationTitle(L("О системе"))
        .navigationBarTitleDisplayMode(.inline)
    }

    private func stage(_ icon: String, _ who: String, _ title: String, _ text: String, last: Bool) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: icon).font(.system(size: 18)).foregroundStyle(Palette.brand)
                .frame(width: 40, height: 40).background(Palette.card, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                .shadow(color: Palette.shadow.opacity(0.08), radius: 8, y: 4)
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
                Text(L("Версия {0}", Legal.version)).font(Typo.small).foregroundStyle(Palette.ink3)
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
                .toolbar { ToolbarItem(placement: .confirmationAction) { Button(L("Готово")) { dismiss() } } }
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
