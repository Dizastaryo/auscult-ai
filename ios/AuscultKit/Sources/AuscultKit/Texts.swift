import Foundation

/// Every word the app shows about codes: verdicts, points, quality, symptoms, ages, dates. One place, so the screens stay consistent.
public enum Texts {
    public static func siteName(_ s: Site) -> String {
        switch s {
        case .AV: return "Аортальная"
        case .PV: return "Лёгочная"
        case .TV: return "Трикуспидальная"
        case .MV: return "Митральная"
        }
    }

    /// The point written in a file's name: "50001_AV.wav", "child-murmur_MV.wav", "1005263204_APEX_PCG.wav". nil: not written.
    public static func site(fromFileName name: String) -> Site? {
        let stem = name.split(separator: "/").last.map(String.init) ?? name
        let base = stem.contains(".") ? String(stem[..<stem.lastIndex(of: ".")!]) : stem
        let aliases: [String: Site] = ["AV": .AV, "PV": .PV, "TV": .TV, "MV": .MV, "RUSB": .AV, "LUSB": .PV, "LLSB": .TV, "APEX": .MV]
        let tokens = base.uppercased().split { !($0.isLetter || $0.isNumber) }
        return tokens.reversed().lazy.compactMap { aliases[String($0)] }.first
    }

    public static func siteWhere(_ s: Site) -> String {
        switch s {
        case .AV: return "2-е межреберье справа от грудины"
        case .PV: return "2-е межреберье слева от грудины"
        case .TV: return "4-е межреберье слева у грудины"
        case .MV: return "верхушка: 5-е межреберье, под соском"
        }
    }

    public static func quality(_ codes: [String]) -> (text: String, good: Bool) {
        let names = ["ok": "хорошая", "too_short": "короткая", "silent": "тихая", "clipped": "перегружена", "weak_rhythm": "слабый ритм"]
        let good = codes == ["ok"]
        return (codes.compactMap { names[$0] }.joined(separator: ", "), good)
    }

    public static let symptoms: [String: String] = [
        "chest_pain": "боль в груди", "fainting": "обмороки", "severe_breathlessness": "сильная одышка", "blue_lips": "синеют губы",
        "palpitations": "сердцебиение", "swelling": "отёки", "breathlessness_on_exertion": "одышка при нагрузке",
        "poor_feeding_or_growth": "плохо ест или растёт", "fatigue": "быстро устаёт",
        "chest_pain_on_exertion": "боль в груди при нагрузке", "dizziness": "головокружение", "frequent_infections": "частые бронхиты и пневмонии",
    ]

    public static let riskFactors: [String: String] = [
        "hypertension": "повышенное давление", "diabetes": "диабет", "smoking": "курение", "high_cholesterol": "высокий холестерин",
        "heart_disease": "болезни сердца в прошлом", "family_sudden_death": "внезапная смерть родственника до 50 лет",
        "family_heart_disease": "болезни сердца у родных", "prematurity": "недоношенность", "genetic_syndrome": "генетический синдром",
    ]

    public static func riskList(_ codes: [String]) -> String {
        codes.isEmpty ? "нет" : codes.map { riskFactors[$0] ?? $0 }.joined(separator: ", ")
    }

    // ---------- the plan

    public static func urgency(_ code: String) -> (title: String, short: String) {
        switch code {
        case "now": return ("Срочно: вызовите скорую", "срочно")
        case "days": return ("В ближайшие дни", "в ближайшие дни")
        case "weeks": return ("В течение 2–4 недель", "в течение 2–4 недель")
        default: return ("Планово, когда удобно", "планово")
        }
    }

    public static func urgencyTone(_ code: String) -> Tone {
        switch code {
        case "now": return .urgent
        case "days", "weeks": return .signs
        default: return .ok
        }
    }

    public static func specialist(_ code: String) -> String {
        ["pediatrician": "Педиатр", "pediatric_cardiologist": "Детский кардиолог", "therapist": "Терапевт", "cardiologist": "Кардиолог",
         "emergency": "Скорая помощь, 103"][code] ?? code
    }

    /// What to search for in Maps: the specialist of the plan, near the person.
    public static func mapsQuery(_ plan: Plan) -> String? {
        switch plan.specialist {
        case "pediatric_cardiologist": return "детский кардиолог"
        case "cardiologist": return "кардиолог"
        case "pediatrician": return "детская поликлиника"
        case "therapist": return "поликлиника терапевт"
        default: return nil                                    // emergency: the plan says call 103, not search
        }
    }

    /// The reminder to book the visit: sooner plans remind sooner. nil: nothing to book (an emergency).
    public struct Reminder: Equatable, Sendable {
        public var title: String
        public var body: String
        public var afterDays: Int
    }

    public static func reminder(_ plan: Plan) -> Reminder? {
        let days: Int
        switch plan.urgency {
        case "now": return nil
        case "days": days = 1
        case "weeks": days = 3
        default: days = 14
        }
        let who = specialist(plan.specialist).lowercased()
        let tests = plan.tests.prefix(2).map { test($0.code) }.joined(separator: ", ")
        return Reminder(title: "Запись к врачу: \(plan.person)",
                        body: "По плану Tyńda — \(who), \(urgency(plan.urgency).short)." + (tests.isEmpty ? "" : " Обследования: \(tests)."),
                        afterDays: days)
    }

    public static func test(_ code: String) -> String {
        ["echo": "УЗИ сердца (ЭхоКГ)", "ecg": "ЭКГ", "holter": "Холтер: ЭКГ за сутки", "bp_monitoring": "Давление за сутки (СМАД)",
         "stress_test": "Нагрузочный тест", "blood_count": "Общий анализ крови", "nt_probnp": "NT-proBNP, анализ крови",
         "lipids": "Холестерин и липиды", "glucose": "Глюкоза и HbA1c", "thyroid": "Щитовидная железа (ТТГ)",
         "electrolytes": "Калий и магний", "pulse_oximetry": "Пульсоксиметрия"][code] ?? code
    }

    public static func symptomList(_ codes: [String]) -> String {
        codes.isEmpty ? "нет" : codes.map { symptoms[$0] ?? $0 }.joined(separator: ", ")
    }

    public static func defect(_ code: String?) -> String? {
        switch code {
        case "VSD": return "дефект межжелудочковой перегородки"
        case "ASD": return "дефект межпредсердной перегородки"
        case "other": return "другой порок (модель не уверена, какой)"
        default: return nil
        }
    }

    // ---------- verdict

    public enum Tone: String, Sendable { case ok, unclear, signs, urgent }

    public static func tone(_ v: Verdict) -> Tone {
        switch v {
        case .noSigns: return .ok
        case .unclear: return .unclear
        case .signs: return .signs
        case .urgent: return .urgent
        }
    }

    public static func historyLabel(_ v: Verdict?) -> String {
        switch v {
        case .noSigns: return "признаков нет"
        case .unclear: return "неясно"
        case .signs: return "есть признаки"
        case .urgent: return "срочно"
        case nil: return "не завершена"
        }
    }

    /// The verdict card: kicker, title, rows. Built from the models' codes only.
    public struct Card: Equatable, Sendable {
        public struct Row: Equatable, Sendable {
            public var label: String
            public var value: String
            public var good: Bool = false
            public var mono: Bool = false
        }
        public var tone: Tone
        public var kicker: String
        public var title: String
        public var rows: [Row]
        public var scale: Double?              // where the score sits on the bar, 0...1, children only
        public var threshold: Double?
        public var note: String?               // limited reliability
    }

    public static func card(_ c: ResultCard) -> Card {
        let years = Int(c.ageYears)
        let who = "\(c.person), \(years) \(plural(years, "год", "года", "лет"))"
        let used = c.recordings.filter(\.used).count
        let recordings = Card.Row(label: "Записи", value: "\(used) из \(c.recordings.count) \(used == 1 ? "подошла" : "подошли")")
        var note: String?
        if c.reliability == "limited" {
            note = c.branch == .adult
                ? "Модель для взрослых точнее всего после 40 лет. Для этого возраста результат ориентировочный."
                : "В 15–17 лет у детской модели меньше данных. Результат ориентировочный."
        }
        if c.branch == .child, let ch = c.child {
            let title: String
            switch c.verdict {
            case .signs: title = c.ageYears < 18 ? "Есть признаки. Покажите ребёнка кардиологу" : "Есть признаки. Покажитесь кардиологу"
            case .noSigns: title = "Признаков порока не найдено"
            case .unclear: title = "Модель не уверена. Лучше записать ещё раз"
            case .urgent: title = "Сначала срочная помощь"
            }
            var rows = [Card.Row(label: "Шум в записях", value: ch.murmurHeard ? "слышен" : "не слышен")]
            if c.verdict == .signs, let d = defect(ch.resembles) { rows.append(.init(label: "Похоже на", value: d)) }
            rows.append(recordings)
            return Card(tone: tone(c.verdict), kicker: "Детская модель · \(who)", title: title, rows: rows, scale: ch.score, threshold: ch.threshold, note: note)
        }
        let a = c.adult
        let title: String
        switch c.verdict {
        case .noSigns: title = "Признаков проблем не найдено"
        case .signs: title = a?.pumpingFunction == "signs" ? "Есть признаки слабости сердца. Нужен кардиолог" : "Ритм неровный. Нужна ЭКГ"
        case .unclear: title = "Модель не уверена. Лучше записать ещё раз"
        case .urgent: title = "Сначала срочная помощь"
        }
        var rows: [Card.Row] = []
        if let a {
            let rhythm = ["regular": "ровный", "irregular": "неровный", "unclear": "неясно"][a.rhythm] ?? a.rhythm
            rows.append(.init(label: "Ритм", value: rhythm, good: a.rhythm == "regular"))
            var pulse = a.pulseBpm.map { "\($0) уд/мин" } ?? (a.rhythm == "irregular" ? "не считается" : "не определён")
            if a.pulseFlag == "slow" { pulse += " · редкий" }
            if a.pulseFlag == "fast" { pulse += " · частый" }
            rows.append(.init(label: "Пульс", value: pulse, mono: a.pulseBpm != nil))
            let pump = ["no_signs": "снижения нет", "signs": "есть признаки снижения", "unclear": "неясно", "not_available": "нет модели"][a.pumpingFunction] ?? a.pumpingFunction
            rows.append(.init(label: "Насосная функция", value: pump, good: a.pumpingFunction == "no_signs"))
        }
        rows.append(recordings)
        return Card(tone: tone(c.verdict), kicker: "Взрослая модель · \(who)", title: title, rows: rows, scale: nil, threshold: nil, note: note)
    }

    public static let provenance = "Вердикт выдала обученная модель по звуку. ИИ-помощник только объясняет его. Это не диагноз."

    public static func urgentText(_ reasons: [String]) -> String {
        if reasons.contains("chest_pain") {
            return "Давящая боль в груди дольше 15 минут может быть сердечным приступом. Запись стетоскопа этого не исключит."
        }
        if reasons.contains("fainting") { return "Обморок может быть признаком опасного нарушения ритма. Запись стетоскопа этого не исключит." }
        if reasons.contains("blue_lips") { return "Синие губы говорят о нехватке кислорода. Нужна помощь врача прямо сейчас." }
        return "Сильная одышка в покое требует осмотра врача сейчас, а не проверки по записи."
    }

    // ---------- words

    public static func plural(_ n: Int, _ one: String, _ few: String, _ many: String) -> String {
        let a = abs(n) % 100, b = a % 10
        if a > 10 && a < 20 { return many }
        if b == 1 { return one }
        if b >= 2 && b <= 4 { return few }
        return many
    }

    /// +77011234567 -> +7 701 ••• 45 67
    public static func maskedPhone(_ phone: String) -> String {
        let d = phone.filter(\.isNumber)
        guard d.count >= 11 else { return phone }
        let c = Array(d)
        let country = String(c[0..<(c.count - 10)])
        return "+\(country) \(String(c[c.count - 10..<c.count - 7])) ••• \(String(c[c.count - 4..<c.count - 2])) \(String(c[c.count - 2..<c.count]))"
    }

    public static func seconds(_ s: Double) -> String { "\(Int(s.rounded())) с" }

    public static func initial(_ name: String?) -> String { String((name ?? "?").trimmingCharacters(in: .whitespaces).prefix(1)).uppercased() }

    /// "Сегодня", "Вчера", "Ноябрь", "Ноябрь 2025": headers of the history.
    public static func historyGroup(_ date: Date, now: Date = Date(), calendar: Calendar = .russian) -> String {
        if calendar.isDate(date, inSameDayAs: now) { return "Сегодня" }
        if let y = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: y) { return "Вчера" }
        let f = DateFormatter()
        f.calendar = calendar
        f.locale = Locale(identifier: "ru_RU")
        f.timeZone = calendar.timeZone
        f.dateFormat = calendar.component(.year, from: date) == calendar.component(.year, from: now) ? "LLLL" : "LLLL yyyy"
        return f.string(from: date).capitalized(with: Locale(identifier: "ru_RU"))
    }

    public static func time(_ date: Date, calendar: Calendar = .russian) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "HH:mm"
        return f.string(from: date)
    }

    public static func dateTime(_ date: Date, calendar: Calendar = .russian) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Locale(identifier: "ru_RU")
        f.dateFormat = "d MMMM, HH:mm"
        return f.string(from: date)
    }

    public static func birth(_ p: Person) -> String {
        if let m = p.birthMonth { return String(format: "%02d.%d", m, p.birthYear) }
        return "\(p.birthYear)"
    }
}

public extension Calendar {
    static var russian: Calendar {
        var c = Calendar(identifier: .gregorian)
        c.locale = Locale(identifier: "ru_RU")
        c.timeZone = .current
        return c
    }
}

/// Measured quality of the models, as shown in "О системе", the result screen and the doctor's report.
/// Children: the locked test, opened once (340 children). Adults: the authors' five folds and a second hospital.
public enum Accuracy {
    public static let childSensitivity = "87%"       // children with a defect found (ZCHSound locked test)
    public static let childFalseAlarms = "2%"         // healthy children alarmed for nothing
    public static let childAUROC = "0,98"
    public static let childType = "84%"               // defect type named correctly
    public static let childTested = 340
    public static let rhythmFound = "88%"
    public static let rhythmFalse = "2%"
    public static let pumpAUROC = "0,90"
}
