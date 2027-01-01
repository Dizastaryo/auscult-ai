import Foundation

/// Every word the app shows about codes: verdicts, points, quality, symptoms, ages, dates. One place, so the screens stay consistent.
public enum Texts {
    public static func siteName(_ s: Site) -> String {
        switch s {
        case .AV: return L("Аортальная")
        case .PV: return L("Лёгочная")
        case .TV: return L("Трикуспидальная")
        case .MV: return L("Митральная")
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

    /// Where to put the stethoscope, in words for someone who never counted ribs (the card for recordings).
    public static func siteHint(_ s: Site) -> String {
        switch s {
        case .AV: return L("справа от грудины, на 2 пальца ниже ключицы")
        case .PV: return L("слева от грудины, на 2 пальца ниже ключицы")
        case .TV: return L("слева у нижнего края грудины")
        case .MV: return L("чуть ниже левого соска")
        }
    }

    /// What is known about a picked file: its length, and the format when it is lossy or measured by the server only.
    public static func fileInfo(_ info: AudioInfo?) -> String {
        guard let info else { return "" }
        guard let s = info.seconds else { return info.format.name }
        return info.format.lossy ? "\(seconds(s)) · \(info.format.name)" : seconds(s)
    }

    public static func siteWhere(_ s: Site) -> String {
        switch s {
        case .AV: return L("2-е межреберье справа от грудины")
        case .PV: return L("2-е межреберье слева от грудины")
        case .TV: return L("4-е межреберье слева у грудины")
        case .MV: return L("верхушка: 5-е межреберье, под соском")
        }
    }

    public static func quality(_ codes: [String]) -> (text: String, good: Bool) {
        let names = ["ok": L("хорошая"), "too_short": L("короткая"), "silent": L("тихая"), "clipped": L("перегружена"), "weak_rhythm": L("слабый ритм"),
                     "not_heart": L("не похоже на сердце"), "compressed": L("сжатый формат")]
        let good = codes == ["ok"]
        return (codes.compactMap { names[$0] }.joined(separator: ", "), good)
    }

    public static var symptoms: [String: String] { [
        "chest_pain": L("боль в груди"), "fainting": L("обмороки"), "severe_breathlessness": L("сильная одышка"), "blue_lips": L("синеют губы"),
        "palpitations": L("сердцебиение"), "swelling": L("отёки"), "breathlessness_on_exertion": L("одышка при нагрузке"),
        "poor_feeding_or_growth": L("плохо ест или растёт"), "fatigue": L("быстро устаёт"),
        "chest_pain_on_exertion": L("боль в груди при нагрузке"), "dizziness": L("головокружение"), "frequent_infections": L("частые бронхиты и пневмонии"),
    ] }

    public static var riskFactors: [String: String] { [
        "hypertension": L("повышенное давление"), "diabetes": L("диабет"), "smoking": L("курение"), "high_cholesterol": L("высокий холестерин"),
        "heart_disease": L("болезни сердца в прошлом"), "family_sudden_death": L("внезапная смерть родственника до 50 лет"),
        "family_heart_disease": L("болезни сердца у родных"), "prematurity": L("недоношенность"), "genetic_syndrome": L("генетический синдром"),
    ] }

    public static func riskList(_ codes: [String]) -> String {
        codes.isEmpty ? L("нет") : codes.map { riskFactors[$0] ?? $0 }.joined(separator: ", ")
    }

    // ---------- the plan

    public static func urgency(_ code: String) -> (title: String, short: String) {
        switch code {
        case "now": return (L("Срочно: вызовите скорую"), L("срочно"))
        case "days": return (L("В ближайшие дни"), L("в ближайшие дни"))
        case "weeks": return (L("В течение 2–4 недель"), L("в течение 2–4 недель"))
        default: return (L("Планово, когда удобно"), L("планово"))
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
        ["pediatrician": L("Педиатр"), "pediatric_cardiologist": L("Детский кардиолог"), "therapist": L("Терапевт"), "cardiologist": L("Кардиолог"),
         "emergency": L("Скорая помощь, 103")][code] ?? code
    }

    /// What to search for in Maps: the specialist of the plan, near the person.
    public static func mapsQuery(_ plan: Plan) -> String? {
        switch plan.specialist {
        case "pediatric_cardiologist": return L("детский кардиолог")
        case "cardiologist": return L("кардиолог")
        case "pediatrician": return L("детская поликлиника")
        case "therapist": return L("поликлиника терапевт")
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
        return Reminder(title: L("Запись к врачу: {0}", plan.person),
                        body: L("По плану Tyńda — {0}, {1}.", who, urgency(plan.urgency).short) + (tests.isEmpty ? "" : L(" Обследования: {0}.", tests)),
                        afterDays: days)
    }

    public static func test(_ code: String) -> String {
        ["echo": L("УЗИ сердца (ЭхоКГ)"), "ecg": L("ЭКГ"), "holter": L("Холтер: ЭКГ за сутки"), "bp_monitoring": L("Давление за сутки (СМАД)"),
         "stress_test": L("Нагрузочный тест"), "blood_count": L("Общий анализ крови"), "nt_probnp": L("NT-proBNP, анализ крови"),
         "lipids": L("Холестерин и липиды"), "glucose": L("Глюкоза и HbA1c"), "thyroid": L("Щитовидная железа (ТТГ)"),
         "electrolytes": L("Калий и магний"), "pulse_oximetry": L("Пульсоксиметрия")][code] ?? code
    }

    public static func symptomList(_ codes: [String]) -> String {
        codes.isEmpty ? L("нет") : codes.map { symptoms[$0] ?? $0 }.joined(separator: ", ")
    }

    public static func defect(_ code: String?) -> String? {
        switch code {
        case "VSD": return L("дефект межжелудочковой перегородки")
        case "ASD": return L("дефект межпредсердной перегородки")
        case "other": return L("другой порок (модель не уверена, какой)")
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
        case .noSigns: return L("признаков нет")
        case .unclear: return L("неясно")
        case .signs: return L("есть признаки")
        case .urgent: return L("срочно")
        case nil: return L("не завершена")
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
        let recordings = Card.Row(label: L("Записи"), value: used == 1 ? L("{0} из {1} подошла", used, c.recordings.count) : L("{0} из {1} подошли", used, c.recordings.count))
        var note: String?
        if c.reliability == "limited" {
            note = c.branch == .adult
                ? L("До 40 лет мы оцениваем по звуку только ритм и пульс. Насосную функцию модель умеет слышать у людей старше.")
                : L("В 15–17 лет у детской модели меньше данных. Результат ориентировочный.")
        }
        if c.branch == .child, let ch = c.child {
            let title: String
            switch c.verdict {
            case .signs: title = c.ageYears < 18 ? L("Есть признаки. Покажите ребёнка кардиологу") : L("Есть признаки. Покажитесь кардиологу")
            case .noSigns: title = L("Признаков порока не найдено")
            case .unclear: title = L("Модель не уверена. Лучше записать ещё раз")
            case .urgent: title = L("Сначала срочная помощь")
            }
            var rows = [Card.Row(label: L("Шум в записях"), value: ch.murmurHeard ? L("слышен") : L("не слышен"))]
            if c.verdict == .signs, let d = defect(ch.resembles) { rows.append(.init(label: L("Похоже на"), value: d)) }
            rows.append(recordings)
            return Card(tone: tone(c.verdict), kicker: L("Детская модель · {0}", who), title: title, rows: rows, scale: ch.score, threshold: ch.threshold, note: note)
        }
        let a = c.adult
        let title: String
        switch c.verdict {
        case .noSigns: title = L("Признаков проблем не найдено")
        case .signs: title = a?.pumpingFunction == "signs" ? L("Есть признаки слабости сердца. Нужен кардиолог") : L("Ритм неровный. Нужна ЭКГ")
        case .unclear: title = L("Модель не уверена. Лучше записать ещё раз")
        case .urgent: title = L("Сначала срочная помощь")
        }
        var rows: [Card.Row] = []
        if let a {
            let rhythm = ["regular": L("ровный"), "irregular": L("неровный"), "unclear": L("неясно")][a.rhythm] ?? a.rhythm
            rows.append(.init(label: L("Ритм"), value: rhythm, good: a.rhythm == "regular"))
            var pulse = a.pulseBpm.map { L("{0} уд/мин", $0) } ?? (a.rhythm == "irregular" ? L("не считается") : L("не определён"))
            if a.pulseFlag == "slow" { pulse += L(" · редкий") }
            if a.pulseFlag == "fast" { pulse += L(" · частый") }
            rows.append(.init(label: L("Пульс"), value: pulse, mono: a.pulseBpm != nil))
            let pump = ["no_signs": L("снижения нет"), "signs": L("есть признаки снижения"), "unclear": L("неясно"), "not_available": c.reliability == "limited" ? L("до 40 лет не оцениваем") : L("нет модели")][a.pumpingFunction] ?? a.pumpingFunction
            rows.append(.init(label: L("Насосная функция"), value: pump, good: a.pumpingFunction == "no_signs"))
        }
        rows.append(recordings)
        return Card(tone: tone(c.verdict), kicker: L("Взрослая модель · {0}", who), title: title, rows: rows, scale: nil, threshold: nil, note: note)
    }

    /// Under the picture of one heartbeat. "Quiet" is said only when the verdict says so too: the picture never argues with the verdict.
    public static func heartbeat(_ c: HeartCycle, _ a: Analysis) -> String {
        if let ch = a.child {
            if ch.murmurProbability >= 0.5 && c.hasMurmur { return L("Так его услышала модель. Цветом отмечено, где она слышит шум.") }
            if ch.verdict == "no_signs" && !c.hasMurmur { return L("Так его услышала модель. Между тонами тихо: шума она не слышит.") }
        }
        return L("Так его услышала модель. Тоны – это звук закрытия клапанов, после них сердце отдыхает.")
    }

    public static func heartbeatFacts(_ c: HeartCycle) -> String {
        L("Усреднено ударов: {0}. Длительность одного: {1} с", c.beats, String(format: "%.2f", Double(c.cycleMs) / 1000).replacingOccurrences(of: ".", with: ","))
    }

    public static var provenance: String { L("Вердикт выдала обученная модель по звуку. ИИ-помощник только объясняет его. Это не диагноз.") }

    public static func urgentText(_ reasons: [String]) -> String {
        if reasons.contains("chest_pain") {
            return L("Давящая боль в груди дольше 15 минут может быть сердечным приступом. Запись стетоскопа этого не исключит.")
        }
        if reasons.contains("fainting") { return L("Обморок может быть признаком опасного нарушения ритма. Запись стетоскопа этого не исключит.") }
        if reasons.contains("blue_lips") { return L("Синие губы говорят о нехватке кислорода. Нужна помощь врача прямо сейчас.") }
        return L("Сильная одышка в покое требует осмотра врача сейчас, а не проверки по записи.")
    }

    // ---------- words

    /// Russian agrees the noun with the number ("1 запись", "3 записи", "5 записей"); Kazakh keeps it as it is ("5 жазба").
    public static func plural(_ n: Int, _ one: String, _ few: String, _ many: String) -> String {
        if Lang.current == .kk { return L(one) }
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

    public static func seconds(_ s: Double) -> String { L("{0} с", Int(s.rounded())) }

    public static func initial(_ name: String?) -> String { String((name ?? "?").trimmingCharacters(in: .whitespaces).prefix(1)).uppercased() }

    /// "Сегодня", "Вчера", "Ноябрь", "Ноябрь 2025": headers of the history.
    public static func historyGroup(_ date: Date, now: Date = Date(), calendar: Calendar = .russian) -> String {
        if calendar.isDate(date, inSameDayAs: now) { return L("Сегодня") }
        if let y = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: y) { return L("Вчера") }
        let f = DateFormatter()
        f.calendar = calendar
        f.locale = Lang.current.locale
        f.timeZone = calendar.timeZone
        f.dateFormat = calendar.component(.year, from: date) == calendar.component(.year, from: now) ? "LLLL" : "LLLL yyyy"
        return f.string(from: date).capitalized(with: Lang.current.locale)
    }

    public static func time(_ date: Date, calendar: Calendar = .russian) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Lang.current.locale
        f.dateFormat = "HH:mm"
        return f.string(from: date)
    }

    public static func dateTime(_ date: Date, calendar: Calendar = .russian) -> String {
        let f = DateFormatter()
        f.calendar = calendar
        f.timeZone = calendar.timeZone
        f.locale = Lang.current.locale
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
        c.locale = Lang.current.locale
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
