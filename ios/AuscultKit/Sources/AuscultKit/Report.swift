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
        var patient = [Row(label: "Имя", value: c.person)]
        if let p = person {
            patient.append(Row(label: "Дата рождения", value: "\(Texts.birth(p)) (\(p.age))"))
        } else {
            patient.append(Row(label: "Возраст", value: String(format: "%.1f", a.ageYears).replacingOccurrences(of: ".", with: ",") + " г."))
        }
        patient.append(Row(label: "Дата проверки", value: date))
        let said = a.branch == .child ? "Жалобы (со слов родителя)" : "Жалобы"
        patient.append(Row(label: said, value: Texts.symptomList(d.anamnesis?.symptoms ?? a.symptoms ?? a.urgentReasons)))
        if let h = d.anamnesis {
            if !h.riskFactors.isEmpty { patient.append(Row(label: "Факторы риска", value: Texts.riskList(h.riskFactors))) }
            if !h.summary.isEmpty { patient.append(Row(label: "Со слов", value: h.summary)) }
        }

        let recordings = a.recordings.enumerated().map { i, r -> Row in
            let site = r.site.map { "\(Texts.siteName($0)) точка (\($0.number))" } ?? "Запись \(i + 1)"
            let q = Texts.quality(r.quality)
            let used = r.used ? "" : ", не использована"
            return Row(label: site, value: "\(Texts.seconds(r.durationS)), \(r.sampleRate) Гц, качество: \(q.text)\(used)")
        }

        var headline: String, finding: String
        if let ch = a.child {
            switch ch.verdict {
            case "signs": headline = "Есть признаки патологии: рекомендована ЭхоКГ"
            case "no_signs": headline = "Признаков патологии, требующей ЭхоКГ, не выявлено"
            default: headline = "Результат неопределённый: рекомендована повторная запись"
            }
            finding = "Оценка \(comma(ch.score))" + (ch.threshold.map { " (порог \(comma($0)))" } ?? "") + ". "
            finding += ch.murmurProbability >= 0.5 ? "Шум выявлен (\(percent(ch.murmurProbability)))." : "Шум не выявлен."
            if ch.verdict == "signs", let def = ch.defect, let name = Texts.defect(def.code) {
                finding += " Наиболее вероятно: \(name) (\(percent(def.probability)))."
            }
        } else if let ad = a.adult {
            switch (ad.pump.verdict, ad.rhythm.verdict) {
            case ("signs", _): headline = "Признаки снижения фракции выброса: рекомендована ЭхоКГ"
            case (_, "irregular"): headline = "Неровный ритм: рекомендована ЭКГ"
            case ("unclear", _), (_, "unclear"): headline = "Результат неопределённый: рекомендована повторная запись"
            default: headline = "Признаков снижения насосной функции и нарушений ритма не выявлено"
            }
            let rhythm = ["regular": "ровный", "irregular": "неровный", "unclear": "неопределённый"][ad.rhythm.verdict] ?? ad.rhythm.verdict
            finding = "Ритм: \(rhythm). Пульс: \(ad.pulse.bpm.map { "\(Int($0.rounded())) уд/мин" } ?? "не определён")."
            if let s = ad.pump.score { finding += " Оценка снижения ФВ ≤ 40%: \(comma(s))." }
        } else {
            headline = "Нет ответа модели"
            finding = ""
        }
        if a.reliability == "limited" { finding += " Возраст, для которого у модели мало данных: результат ориентировочный." }
        if !a.urgentReasons.isEmpty { finding += " Отмечены опасные симптомы: \(Texts.symptomList(a.urgentReasons))." }

        let method = a.branch == .child
            ? "Нейросеть, обученная на 1 358 детях (CirCor, ZCHSound), сжатая из модели M2D (ViT). На закрытом тесте из \(Accuracy.childTested) детей: "
              + "AUROC \(Accuracy.childAUROC), чувствительность \(Accuracy.childSensitivity), ложные тревоги \(Accuracy.childFalseAlarms) "
              + "(VSD, ASD, PDA), тип порока верно назван в \(Accuracy.childType)."
            : "Ритм и пульс по звуку сверены с одновременной ЭКГ у 620 взрослых: неровный ритм выявлен в \(Accuracy.rhythmFound), "
              + "ложные тревоги \(Accuracy.rhythmFalse). Насосная функция (ФВ ≤ 40% по ЭхоКГ): AUROC \(Accuracy.pumpAUROC) на перекрёстной проверке."
        let limits = a.branch == .child
            ? "Не является медицинским заключением. Не исключает патологию без слышимого шума. Не предназначен для детей младше 3 месяцев."
            : "Не является медицинским заключением. Не измеряет фракцию выброса, а оценивает вероятность её снижения. Надёжнее всего после 40 лет."
        var plan: [Row] = []
        if let p = d.plan {
            plan.append(Row(label: "Срок", value: Texts.urgency(p.urgency).title))
            plan.append(Row(label: "Специалист", value: Texts.specialist(p.specialist)))
            for t in p.tests { plan.append(Row(label: Texts.test(t.code), value: t.why)) }
        }
        let models = a.models.sorted { $0.key < $1.key }.map(\.value).joined(separator: ", ")
        let day = date.split(separator: ",").first.map(String.init) ?? date
        return Report(patient: patient, recordings: recordings, tone: Texts.tone(c.verdict), headline: headline, finding: finding,
                      plan: plan, planNote: d.plan.map(\.summary).flatMap { $0.isEmpty ? nil : $0 }, method: method, limits: limits, footer: "ID проверки \(c.resultId.prefix(8)) · модели \(models) · Auscult",
                      fileName: "Auscult \(c.person) \(day).pdf")
    }

    static func comma(_ x: Double) -> String { String(format: "%.2f", x).replacingOccurrences(of: ".", with: ",") }
    static func percent(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }

    static func date(_ d: Date, calendar: Calendar) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "dd.MM.yyyy, HH:mm"
        return f.string(from: d)
    }
}
