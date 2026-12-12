import Foundation

/// The one-page report for the doctor: who, when, which recordings, what the model said and how accurate it is, the limits of the method.
/// Only text here; the app lays it out as a PDF.
public struct Report: Equatable, Sendable {
    public struct Row: Equatable, Sendable {
        public var label: String
        public var value: String
    }

    public var patient: [Row]
    public var recordings: [Row]
    public var tone: Texts.Tone
    public var headline: String
    public var finding: String
    public var plan: [Row]                   // what was advised after the check; empty if no plan was given
    public var planNote: String?
    public var method: String
    public var limits: String
    public var footer: String
    public var fileName: String

    public static func make(_ d: ResultDetail, person: Person?, calendar: Calendar = .russian) -> Report {
        let a = d.analysis, c = d.card
        let date = Self.date(c.createdAt, calendar: calendar)
        var patient = [Row(label: L("Имя"), value: c.person)]
        if let p = person {
            patient.append(Row(label: L("Дата рождения"), value: "\(Texts.birth(p)) (\(p.age))"))
        } else {
            patient.append(Row(label: L("Возраст"), value: String(format: "%.1f", a.ageYears).replacingOccurrences(of: ".", with: ",") + L(" г.")))
        }
        patient.append(Row(label: L("Дата проверки"), value: date))
        let said = a.branch == .child ? L("Жалобы (со слов родителя)") : L("Жалобы")
        patient.append(Row(label: said, value: Texts.symptomList(d.anamnesis?.symptoms ?? a.symptoms ?? a.urgentReasons)))
        if let h = d.anamnesis {
            if !h.riskFactors.isEmpty { patient.append(Row(label: L("Факторы риска"), value: Texts.riskList(h.riskFactors))) }
            if !h.summary.isEmpty { patient.append(Row(label: L("Со слов"), value: h.summary)) }
        }

        let recordings = a.recordings.enumerated().map { i, r -> Row in
            let site = r.site.map { L("{0} точка ({1})", Texts.siteName($0), $0.number) } ?? L("Запись {0}", i + 1)
            let q = Texts.quality(r.quality)
            let used = r.used ? "" : L(", не использована")
            return Row(label: site, value: L("{0}, {1} Гц, качество: {2}{3}", Texts.seconds(r.durationS), r.sampleRate, q.text, used))
        }

        var headline: String, finding: String
        if let ch = a.child {
            switch ch.verdict {
            case "signs": headline = L("Есть признаки патологии: рекомендована ЭхоКГ")
            case "no_signs": headline = L("Признаков патологии, требующей ЭхоКГ, не выявлено")
            default: headline = L("Результат неопределённый: рекомендована повторная запись")
            }
            finding = L("Оценка {0}", comma(ch.score)) + (ch.threshold.map { L(" (порог {0})", comma($0)) } ?? "") + ". "
            finding += ch.murmurProbability >= 0.5 ? L("Шум выявлен ({0}).", percent(ch.murmurProbability)) : L("Шум не выявлен.")
            if ch.verdict == "signs", let def = ch.defect, let name = Texts.defect(def.code) {
                finding += L(" Наиболее вероятно: {0} ({1}).", name, percent(def.probability))
            }
        } else if let ad = a.adult {
            switch (ad.pump.verdict, ad.rhythm.verdict) {
            case ("signs", _): headline = L("Признаки снижения фракции выброса: рекомендована ЭхоКГ")
            case (_, "irregular"): headline = L("Неровный ритм: рекомендована ЭКГ")
            case ("unclear", _), (_, "unclear"): headline = L("Результат неопределённый: рекомендована повторная запись")
            default: headline = L("Признаков снижения насосной функции и нарушений ритма не выявлено")
            }
            let rhythm = ["regular": L("ровный"), "irregular": L("неровный"), "unclear": L("неопределённый")][ad.rhythm.verdict] ?? ad.rhythm.verdict
            finding = L("Ритм: {0}. Пульс: {1}.", rhythm, ad.pulse.bpm.map { L("{0} уд/мин", Int($0.rounded())) } ?? L("не определён"))
            if let s = ad.pump.score { finding += L(" Оценка снижения ФВ ≤ 40%: {0}.", comma(s)) }
        } else {
            headline = L("Нет ответа модели")
            finding = ""
        }
        if a.reliability == "limited" { finding += L(" Возраст, для которого у модели мало данных: результат ориентировочный.") }
        if !a.urgentReasons.isEmpty { finding += L(" Отмечены опасные симптомы: {0}.", Texts.symptomList(a.urgentReasons)) }

        let method = a.branch == .child
            ? L("Нейросеть, обученная на 1 358 детях (CirCor, ZCHSound), сжатая из модели M2D (ViT). На закрытом тесте из {0} детей: AUROC {1}, чувствительность {2}, ложные тревоги {3} (VSD, ASD, PDA), тип порока верно назван в {4}.", Accuracy.childTested, Accuracy.childAUROC, Accuracy.childSensitivity, Accuracy.childFalseAlarms, Accuracy.childType)
            : L("Ритм и пульс по звуку сверены с одновременной ЭКГ у 620 взрослых: неровный ритм выявлен в {0}, ложные тревоги {1}. Насосная функция (ФВ ≤ 40% по ЭхоКГ): AUROC {2} на перекрёстной проверке.", Accuracy.rhythmFound, Accuracy.rhythmFalse, Accuracy.pumpAUROC)
        let limits = a.branch == .child
            ? L("Не является медицинским заключением. Не исключает патологию без слышимого шума. Не предназначен для детей младше 3 месяцев.")
            : L("Не является медицинским заключением. Не измеряет фракцию выброса, а оценивает вероятность её снижения. Надёжнее всего после 40 лет.")
        var plan: [Row] = []
        if let p = d.plan {
            plan.append(Row(label: L("Срок"), value: Texts.urgency(p.urgency).title))
            plan.append(Row(label: L("Специалист"), value: Texts.specialist(p.specialist)))
            for t in p.tests { plan.append(Row(label: Texts.test(t.code), value: t.why)) }
        }
        let models = a.models.sorted { $0.key < $1.key }.map(\.value).joined(separator: ", ")
        let day = date.split(separator: ",").first.map(String.init) ?? date
        return Report(patient: patient, recordings: recordings, tone: Texts.tone(c.verdict), headline: headline, finding: finding,
                      plan: plan, planNote: d.plan.map(\.summary).flatMap { $0.isEmpty ? nil : $0 }, method: method, limits: limits, footer: L("ID проверки {0} · модели {1} · Tyńda", c.resultId.prefix(8), models),
                      fileName: "Tyńda \(c.person) \(day).pdf")
    }

    static func comma(_ x: Double) -> String { String(format: "%.2f", x).replacingOccurrences(of: ".", with: ",") }
    static func percent(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }

    static func date(_ d: Date, calendar: Calendar) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Lang.current.locale
        f.dateFormat = "dd.MM.yyyy, HH:mm"
        return f.string(from: d)
    }
}
