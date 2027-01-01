import Foundation

/// The server in memory: the same answers as server/heartapi, with a scripted assistant and the family of the mockup
/// (Айгерим, 34, her daughter Алия, 6, her mother). For SwiftUI previews, UI tests and screenshots in CI; never in a real session.
public actor MockServer: Transport {
    private var user: User
    private var people: [Person]
    private var chats: [String: ChatDetail] = [:]
    private var results: [String: ResultDetail] = [:]
    private var explanations: [String: [Message]] = [:]     // assistant words waiting for POST .../explain
    private var polls = 0
    private var nextMessage = 1000
    private var nextId = 1
    private let now: Date
    private var unseeded: Bool

    public init(seeded: Bool = true, now: Date = Date()) {
        self.now = now
        user = User(id: "u1", phone: "+77011232145", name: "Айгерим", isDemo: false, keepAudio: false, createdAt: now)
        people = [
            Self.person("p-self", "Айгерим", "self", age: 34, now: now),
            Self.person("p-alia", "Алия", "child", age: 6, now: now),
            Self.person("p-mama", "Мама", "other", age: 61, now: now),
        ]
        unseeded = seeded                       // filled on the first request: an actor's init cannot call its methods
    }

    // ---------- transport

    public func send(_ r: HTTPRequest) async throws -> HTTPResponse {
        if unseeded { unseeded = false; seed() }
        let parts = r.path.split(separator: "?").first.map(String.init) ?? r.path
        let p = parts.split(separator: "/").map(String.init)      // ["v1", "chats", id, "messages"]
        let body = r.body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        switch (r.method, p.count > 1 ? p[1] : "", p.count) {
        case ("GET", "auth", 3) where p[2] == "options":
            return ok(LoginOptions(whatsapp: true, demo: true))
        case ("POST", "auth", 3) where p[2] == "whatsapp":
            polls = 0
            let text = "Код входа в Tyńda: 482913"
            return ok(LoginStarted(id: "login1", secret: "s", code: "482913", number: "77000000001", text: text,
                                   link: "https://wa.me/77000000001?text=Код%20входа", expiresIn: 120))
        case ("GET", "auth", 4):
            polls += 1
            if polls < 3 { return ok(LoginPolled(status: "pending", expiresIn: 100, token: nil, user: nil)) }
            return ok(LoginPolled(status: "verified", expiresIn: 0, token: "mock-token", user: user))
        case ("POST", "auth", 3) where p[2] == "mock":
            return ok(LoginPolled(status: "verified", expiresIn: 0, token: "mock-token", user: user))
        case ("POST", "auth", 3) where p[2] == "demo":
            return ok(LoginPolled(status: "verified", expiresIn: 0, token: "mock-token", user: user))
        case ("POST", "auth", 3):
            return empty()
        case ("GET", "me", 2):
            return ok(Me(user: user, people: people))
        case ("PATCH", "me", 2):
            if let k = body["keep_audio"] as? Bool { user.keepAudio = k }
            if let n = body["name"] as? String { user.name = n }
            if let c = body["consent"] as? String { user.consent = c }
            return ok(["user": user])
        case ("DELETE", "me", 2):
            return empty()
        case ("GET", "people", 2):
            return ok(people)
        case ("POST", "people", 2), ("PATCH", "people", 3):
            let id = p.count == 3 ? p[2] : "p\(nextId)"
            nextId += 1
            let person = Self.person(id, body["name"] as? String ?? "?", body["relation"] as? String ?? "child", body["birth_year"] as? Int ?? 2020,
                                     body["birth_month"] as? Int, now: now)
            if let i = people.firstIndex(where: { $0.id == id }) { people[i] = person } else { people.append(person) }
            return ok(person, status: p.count == 3 ? 200 : 201)
        case ("DELETE", "people", 3):
            people.removeAll { $0.id == p[2] }
            return empty()
        case ("GET", "chats", 2):
            return ok(chats.values.filter { $0.messages.contains(where: \.isMine) }.sorted { $0.updatedAt > $1.updatedAt }.map(Self.summary))
        case ("POST", "chats", 2):
            if let empty = chats.values.first(where: { !$0.messages.contains(where: \.isMine) }) { return ok(empty, status: 201) }
            let c = newChat(at: now)
            return ok(c, status: 201)
        case ("GET", "chats", 3):
            guard let c = chats[p[2]] else { return problem(404, "not_found", "Такого чата нет.") }
            return ok(c)
        case ("DELETE", "chats", 3):
            chats[p[2]] = nil
            return empty()
        case ("POST", "chats", 4) where p[3] == "messages":
            let text = body["text"] as? String ?? ""
            if let whose = chats[p[2]]?.messages.last?.choices?.whose, let id = whose[text], let person = people.first(where: { $0.id == id }) {
                return ok(answerWhose(text, person, in: p[2]))
            }
            return ok(NewMessages(messages: say(text, in: p[2])))
        case ("POST", "chats", 4) where p[3] == "check":
            let person = people.first { $0.id == body["person_id"] as? String } ?? people[1]
            return ok(NewMessages(messages: [msg(p[2], "user", .text, "Хочу проверить: \(person.name).")] + request(person, in: p[2])))
        case ("POST", "chats", 4) where p[3] == "recordings":
            let form = r.body.map { String(decoding: $0, as: UTF8.self) } ?? ""
            let files = form.components(separatedBy: "filename=").count - 1
            let sites = form.components(separatedBy: "name=\"sites\"\r\n\r\n").dropFirst().first?.components(separatedBy: "\r\n").first ?? ""
            let all = analyse(chat: p[2], sites: sites.split(separator: ",").compactMap { Site(rawValue: String($0)) }, files: max(files, 1))
            guard r.path.contains("explain=later") else { return ok(NewMessages(messages: all)) }
            explanations[p[2]] = Array(all.dropFirst(2))          // the verdict now, the assistant's words on /explain
            return ok(NewMessages(messages: Array(all.prefix(2))))
        case ("POST", "chats", 4) where p[3] == "files":
            let form = r.body.map { String(decoding: $0, as: UTF8.self) } ?? ""
            let names = form.components(separatedBy: "filename=\"").dropFirst().compactMap { $0.components(separatedBy: "\"").first }
            let files = names.map { SentFiles.File(fileId: UUID().uuidString, name: $0, seconds: 22, point: Texts.site(fromFileName: $0), problem: nil,
                                                   compressed: !$0.lowercased().hasSuffix(".wav")) }
            // as the server: the question is the app's, the family as buttons with ages, and "Другой человек"
            let labels = people.map { "\($0.name), \($0.age)" } + ["Другой человек"]
            let whose = Dictionary(uniqueKeysWithValues: zip(labels, people.map(\.id) + ["other"]))
            let out = [msg(p[2], "user", .files, nil, data: SentFiles(files: files)),
                       msg(p[2], "assistant", .text, "Чьи это записи?"),
                       msg(p[2], "assistant", .choices, nil, data: Choices(options: labels, multiple: false, whose: whose))]
            append(out, to: p[2])
            return ok(NewMessages(messages: out))
        case ("POST", "chats", 4) where p[3] == "explain":
            defer { explanations[p[2]] = nil }
            return ok(NewMessages(messages: explanations[p[2]] ?? []))
        case ("GET", "results", 2):
            return ok(results.values.map(\.card).sorted { $0.createdAt > $1.createdAt })
        case ("GET", "results", 3):
            guard let d = results[p[2]] else { return problem(404, "not_found", "Такого результата нет.") }
            return ok(d)
        case ("GET", "results", 5):
            return HTTPResponse(status: 200, body: WAV.make(seconds: 6))
        default:
            return problem(404, "not_found", "Нет такого адреса.")
        }
    }

    // ---------- the scripted assistant

    private func say(_ text: String, in chatId: String) -> [Message] {
        let t = text.lowercased()
        var out = [msg(chatId, "user", .text, text)]
        let mine = chats[chatId]?.messages.filter(\.isMine).count ?? 0
        if ["груд", "губ", "обморок", "одышка в покое"].contains(where: t.contains) {
            out.append(msg(chatId, "assistant", .urgent, nil, data: Urgent(reasons: t.contains("груд") ? ["chest_pain"] : ["blue_lips"])))
            out.append(msg(chatId, "assistant", .text, "Пожалуйста, позвоните сейчас. Пока ждёте: сядьте, не ходите, откройте входную дверь и держите телефон рядом.\n\nПроверку сделаем потом, когда врачи вас осмотрят."))
        } else if t.contains("курс") || t.contains("погод") {
            out.append(msg(chatId, "assistant", .text, "С этим я не помогу: я помощник только по здоровью сердца. Могу проверить сердце по записи стетоскопа или разобрать жалобы. Продолжим?"))
        } else if mine == 0 {
            out.append(msg(chatId, "assistant", .text, "Приятно познакомиться! Для кого проверка?"))
            out.append(msg(chatId, "assistant", .choices, nil, data: Choices(options: people.map(\.name) + ["Добавить"], multiple: false)))
        } else if mine == 1 {
            let person = people.first { t.contains($0.name.lowercased()) } ?? people[1]
            setPerson(person, chatId)
            let model = person.branch == .child ? "детская модель" : "взрослая модель"
            out.append(msg(chatId, "assistant", .text, "\(person.name): \(person.age), поэтому запись послушает **\(model)**. Замечали ли вы что-то из этого?"))
            let options = person.branch == .child
                ? ["Быстро устаёт", "Одышка при игре", "Плохо набирает вес", "Синеют губы", "Обмороки", "Ничего из этого"]
                : ["Перебои в сердце", "Одышка при нагрузке", "Отёки ног", "Боль в груди", "Ничего из этого"]
            out.append(msg(chatId, "assistant", .choices, nil, data: Choices(options: options, multiple: true)))
        } else if chats[chatId]?.pending == nil, let person = people.first(where: { $0.id == chats[chatId]?.messages.compactMap(\.recordRequest).last?.personId }) ?? people.dropFirst().first {
            out += request(person, in: chatId, lead: t.contains("ничего") ? "Хорошо, срочных признаков нет." : "Понятно, отмечу это.")
        } else {
            out.append(msg(chatId, "assistant", .text, "Шумы у детей встречаются часто, и большинство из них безобидны. Точно разобраться поможет только УЗИ сердца, поэтому лучше не откладывать визит к кардиологу. Если появятся синие губы, обмороки или сильная одышка, звоните 103."))
        }
        append(out, to: chatId)
        return out
    }

    /// A name under "Чьи это записи?": the models listen at once; the verdict now, the assistant's words on /explain.
    private func answerWhose(_ text: String, _ person: Person, in chatId: String) -> NewMessages {
        let files = chats[chatId]?.messages.last(where: { $0.kind == .files })?.sentFiles?.files ?? []
        setPerson(person, chatId)
        chats[chatId]?.pending = Pending(personId: person.id, symptoms: [])
        let all = analyse(chat: chatId, sites: files.compactMap(\.point), files: max(files.count, 1))
        guard all.count >= 2 else { return NewMessages(messages: []) }
        let mine = msg(chatId, "user", .text, text)
        chats[chatId]?.messages.removeAll { $0.id == all[0].id }
        let at = max(0, (chats[chatId]?.messages.count ?? 0) - (all.count - 1))      // before the verdict and the words after it
        chats[chatId]?.messages.insert(mine, at: at)
        explanations[chatId] = Array(all.dropFirst(2))
        return NewMessages(messages: [mine, all[1]], explain: true)
    }

    private func request(_ person: Person, in chatId: String, lead: String = "") -> [Message] {
        setPerson(person, chatId)
        chats[chatId]?.pending = Pending(personId: person.id, symptoms: [])
        let card = RecordRequest(personId: person.id, person: person.name, age: person.age, branch: person.branch, model: person.model,
                                 reliability: person.reliability, sites: Site.allCases, maxFiles: 4, seconds: .init(min: 5, best: 20, max: 120))
        let out = [msg(chatId, "assistant", .text, (lead.isEmpty ? "" : lead + " ") + "Теперь прикрепите записи стетоскопа. Лучше все 4 точки, но хватит и одной."),
                   msg(chatId, "assistant", .recordRequest, nil, data: card)]
        return out
    }

    private func analyse(chat chatId: String, sites: [Site], files: Int) -> [Message] {
        guard let pending = chats[chatId]?.pending, let person = people.first(where: { $0.id == pending.personId }) else { return [] }
        let detail = Self.result(id: "r\(nextId)", person: person, sites: sites.isEmpty ? Array(Site.allCases.prefix(files)) : sites,
                                 signs: person.branch == .child, at: Date(), chatId: chatId)
        let plan = detail.plan!
        nextId += 1
        results[detail.card.resultId] = detail
        chats[chatId]?.pending = nil
        chats[chatId]?.verdict = detail.card.verdict
        let names = detail.analysis.recordings.compactMap(\.site).map { Texts.siteName($0).lowercased() }.joined(separator: ", ")
        let out = [msg(chatId, "user", .recordings, "Отправлены записи: \(names)",
                       data: SentRecordings(files: detail.analysis.recordings.map { .init(site: $0.site, durationS: $0.durationS, quality: $0.quality, used: $0.used) })),
                   msg(chatId, "assistant", .analysis, nil, data: detail.card),
                   msg(chatId, "assistant", .text, Self.explanation(detail.card)),
                   msg(chatId, "assistant", .plan, nil, data: plan)]
        append(out, to: chatId)
        return out
    }

    static func explanation(_ c: ResultCard) -> String {
        if c.branch == .child && c.verdict == .signs {
            return "Айгерим, модель услышала в записях \(c.person == "Алия" ? "Алии" : c.person) **шум**. Вместе с тем, что Алия быстро устаёт, это стоит показать детскому кардиологу.\n\nЭто **не диагноз**. Шумы бывают у многих детей, и чаще всего они безобидны. Разобраться точно поможет УЗИ сердца. Если появится одышка в покое или посинеют губы, звоните 103."
        }
        return "Хорошие новости: ритм ровный, пульс спокойный, признаков ослабления сердца по звуку нет.\n\nЕсли появятся перебои, одышка или отёки, сделайте новую проверку: звук показывает не всё."
    }

    // ---------- helpers

    private func newChat(at date: Date) -> ChatDetail {
        let id = "c\(nextId)"
        nextId += 1
        let greeting = Message(id: next(), role: "assistant", kind: .text, text: Self.greeting, data: nil, createdAt: date)
        let c = ChatDetail(id: id, title: "Новая проверка", person: nil, verdict: nil, pending: nil, createdAt: date, updatedAt: date, messages: [greeting])
        chats[id] = c
        return c
    }

    public static let greeting = "Здравствуйте! Я **Tyńda**, ИИ-помощник по здоровью сердца. Расспрошу о самочувствии, наши модели прослушают запись стетоскопа, а я сведу всё вместе и подскажу, к какому врачу и с какими обследованиями идти. Это не диагноз, а первый шаг.\n\nКого будем проверять?"

    private func setPerson(_ person: Person, _ chatId: String) {
        chats[chatId]?.person = person.name
        if chats[chatId]?.title == "Новая проверка" { chats[chatId]?.title = "\(person.name), сердце" }
    }

    private func append(_ m: [Message], to chatId: String) {
        let fresh = m.filter { msg in !(chats[chatId]?.messages.contains { $0.id == msg.id } ?? false) }
        chats[chatId]?.messages.append(contentsOf: fresh)
        chats[chatId]?.updatedAt = Date()
    }

    private func next() -> Int {
        nextMessage += 1
        return nextMessage
    }

    private func msg<T: Encodable>(_ chat: String, _ role: String, _ kind: Message.Kind, _ text: String?, data: T) -> Message {
        let value = (try? JSONCoding.encoder.encode(data)).flatMap { try? JSONCoding.decoder.decode(JSONValue.self, from: $0) }
        return Message(id: next(), role: role, kind: kind, text: text, data: value, createdAt: Date())
    }

    private func msg(_ chat: String, _ role: String, _ kind: Message.Kind, _ text: String?) -> Message {
        Message(id: next(), role: role, kind: kind, text: text, data: nil, createdAt: Date())
    }

    private func ok<T: Encodable>(_ value: T, status: Int = 200) -> HTTPResponse {
        HTTPResponse(status: status, body: (try? JSONCoding.encoder.encode(value)) ?? Data())
    }

    private func empty() -> HTTPResponse { HTTPResponse(status: 204, body: Data()) }

    private func problem(_ status: Int, _ code: String, _ message: String) -> HTTPResponse {
        HTTPResponse(status: status, body: Data("{\"error\":{\"code\":\"\(code)\",\"message\":\"\(message)\"}}".utf8))
    }

    static func summary(_ c: ChatDetail) -> ChatSummary {
        ChatSummary(id: c.id, title: c.title, person: c.person, verdict: c.verdict, pending: c.pending, createdAt: c.createdAt, updatedAt: c.updatedAt)
    }

    /// Someone who is so many years and a half today: the family must not grow younger every January.
    static func person(_ id: String, _ name: String, _ relation: String, age: Int, now: Date) -> Person {
        let cal = Calendar.russian
        let born = cal.component(.year, from: now) * 12 + cal.component(.month, from: now) - 1 - age * 12 - 6
        return person(id, name, relation, born / 12, born % 12 + 1, now: now)
    }

    static func person(_ id: String, _ name: String, _ relation: String, _ year: Int, _ month: Int?, now: Date) -> Person {
        let cal = Calendar.russian
        let months = (cal.component(.year, from: now) - year) * 12 + cal.component(.month, from: now) - (month ?? 7)
        let years = months / 12
        let branch: Branch? = months < 3 ? nil : years < 18 ? .child : .adult
        let age = months < 24 ? "\(months) \(Texts.plural(months, "месяц", "месяца", "месяцев"))" : "\(years) \(Texts.plural(years, "год", "года", "лет"))"
        let limited = (branch == .adult && years < 40) || (branch == .child && years >= 15)
        return Person(id: id, name: name, relation: relation, birthYear: year, birthMonth: month, ageMonths: months, age: age, branch: branch,
                      model: branch == .child ? "детская" : branch == .adult ? "взрослая" : "нет", reliability: limited ? "limited" : "normal", note: nil)
    }

    static func envelope(seed: Int, murmur: Bool) -> [Double] {
        (0..<400).map { i in
            let phase = Double(i % 57) / 57
            var v = 0.06 + 0.04 * Double((i * 7919 + seed * 31) % 13) / 13
            if phase < 0.06 { v = 0.95 } else if phase > 0.36 && phase < 0.42 { v = 0.68 } else if murmur && phase > 0.08 && phase < 0.33 { v = 0.35 }
            return v
        }
    }

    /// Two real beats (children of the open CirCor set, as the server drew them), so the screenshots show what the app shows.
    private static let quietBeat: [Double] = [
        0.17, 0.17, 0.2, 0.26, 0.32, 0.39, 0.47, 0.55, 0.62, 0.64, 0.64, 0.65, 0.63, 0.59, 0.56, 0.52, 0.46, 0.39, 0.33, 0.31,
        0.28, 0.26, 0.24, 0.22, 0.2, 0.17, 0.15, 0.14, 0.14, 0.14, 0.13, 0.13, 0.13, 0.13, 0.13, 0.12, 0.12, 0.13, 0.13, 0.14,
        0.16, 0.16, 0.15, 0.15, 0.15, 0.14, 0.13, 0.12, 0.11, 0.12, 0.14, 0.15, 0.15, 0.16, 0.17, 0.17, 0.14, 0.12, 0.11, 0.12,
        0.15, 0.17, 0.26, 0.5, 0.74, 0.97, 0.98, 0.99, 1, 0.86, 0.68, 0.5, 0.38, 0.33, 0.27, 0.22, 0.21, 0.19, 0.17, 0.16,
        0.16, 0.15, 0.14, 0.14, 0.14, 0.14, 0.13, 0.12, 0.11, 0.11, 0.14, 0.17, 0.17, 0.15, 0.14, 0.12, 0.12, 0.12, 0.14, 0.15,
        0.16, 0.16, 0.16, 0.17, 0.2, 0.18, 0.16, 0.14, 0.14, 0.14, 0.13, 0.12, 0.12, 0.1, 0.11, 0.13, 0.13, 0.12, 0.12, 0.12]
    private static let murmurBeat: [Double] = [
        0.44, 0.44, 0.47, 0.58, 0.69, 0.8, 0.85, 0.88, 0.91, 0.93, 0.96, 0.98, 1, 0.96, 0.89, 0.81, 0.75, 0.69, 0.63, 0.57,
        0.55, 0.54, 0.54, 0.53, 0.56, 0.58, 0.61, 0.63, 0.63, 0.65, 0.66, 0.65, 0.65, 0.65, 0.65, 0.66, 0.66, 0.63, 0.62, 0.62,
        0.63, 0.63, 0.62, 0.62, 0.62, 0.62, 0.6, 0.6, 0.58, 0.56, 0.56, 0.55, 0.55, 0.53, 0.53, 0.52, 0.51, 0.49, 0.48, 0.48,
        0.48, 0.51, 0.6, 0.68, 0.75, 0.78, 0.81, 0.83, 0.83, 0.82, 0.8, 0.75, 0.69, 0.62, 0.52, 0.41, 0.33, 0.28, 0.22, 0.17,
        0.14, 0.11, 0.1, 0.1, 0.12, 0.14, 0.18, 0.23, 0.24, 0.28, 0.28, 0.25, 0.21, 0.2, 0.18, 0.18, 0.16, 0.14, 0.14, 0.15,
        0.14, 0.13, 0.13, 0.15, 0.18, 0.21, 0.26, 0.28, 0.27, 0.27, 0.27, 0.26, 0.25, 0.24, 0.23, 0.22, 0.18, 0.18, 0.24, 0.26]

    static func heartCycle(murmur: Bool, child: Bool) -> HeartCycle {
        let s1 = murmur ? 0.236 : 0.22, s2 = murmur ? 0.473 : 0.477
        let heard = (0..<120).map { i in murmur && Double(i) / 119 > s1 - 0.02 && Double(i) / 119 < s2 + 0.02 ? 0.95 : 0.03 }
        return HeartCycle(curve: murmur ? murmurBeat : quietBeat, murmur: child ? heard : [], s1End: s1, s2Start: s2,
                          s2End: murmur ? 0.673 : 0.697, cycleMs: 560, beats: 41)
    }

    static func result(id: String, person: Person, sites: [Site], signs: Bool, at: Date, chatId: String?) -> ResultDetail {
        let child = person.branch == .child
        let recs = sites.enumerated().map { i, s in
            Analysis.Recording(site: s, durationS: [22, 18, 25, 20][i % 4], sampleRate: 4000, quality: ["ok"], used: true,
                               attention: (0..<100).map { j in signs && j % 15 > 2 && j % 15 < 10 ? 0.8 : 0.1 },
                               cycle: heartCycle(murmur: signs, child: child))
        }
        let years = Double(person.ageMonths) / 12
        let analysis = Analysis(
            id: id, createdAt: at, models: child ? ["children": "children/children_studentx5"] : ["adult_rhythm": "adults/rhythm", "adult_pump": "adults/adults_student"],
            branch: child ? .child : .adult, ageYears: (years * 10).rounded() / 10, reliability: person.reliability ?? "normal", urgent: false,
            urgentReasons: [], symptoms: child ? ["fatigue"] : [], recordings: recs,
            child: child ? .init(verdict: signs ? "signs" : "no_signs", score: signs ? 0.91 : 0.12, threshold: 0.45, murmurProbability: signs ? 0.92 : 0.08,
                                 unreadableProbability: 0.03, defect: signs ? .init(code: "VSD", probability: 0.78) : nil) : nil,
            adult: child ? nil : .init(rhythm: .init(verdict: "regular", probability: 0.04), pulse: .init(bpm: 72, flag: nil),
                                       pump: .init(verdict: "no_signs", score: 0.12, efEstimate: 0.6)),
            seconds: 5.8)
        let verdict: Verdict = signs ? .signs : .noSigns
        let card = ResultCard(
            resultId: id, person: person.name, personId: person.id, createdAt: at, verdict: verdict, model: child ? "детская" : "взрослая",
            reliability: analysis.reliability, urgentSymptoms: [], symptoms: analysis.symptoms,
            recordings: recs.map { .init(site: $0.site, used: $0.used, quality: $0.quality) },
            child: child ? .init(verdict: verdict.rawValue, murmurHeard: signs, resembles: signs ? "VSD" : nil, score: analysis.child?.score,
                                 threshold: 0.45, defectProbability: signs ? 0.78 : nil) : nil,
            adult: child ? nil : .init(pumpingFunction: "no_signs", rhythm: "regular", pulseBpm: 72, pulseFlag: nil),
            branch: analysis.branch, ageYears: analysis.ageYears)
        let plan = child && signs
            ? Plan(person: person.name, personId: person.id, resultId: id, urgency: "weeks", specialist: "pediatric_cardiologist",
                   tests: [.init(code: "echo", why: "увидеть перегородки и клапаны: только так подтверждают или снимают порок"),
                           .init(code: "ecg", why: "проверить ритм и нагрузку на отделы сердца")],
                   summary: "Шум в записях и быстрая утомляемость вместе стоит показать детскому кардиологу.")
            : Plan(person: person.name, personId: person.id, resultId: id, urgency: "routine", specialist: child ? "pediatrician" : "therapist",
                   tests: child ? [] : [.init(code: "ecg", why: "раз в год после 40 лет, даже без жалоб")],
                   summary: "По звуку и жалобам поводов для срочного визита нет.")
        let told = Anamnesis(symptoms: analysis.symptoms ?? [], riskFactors: child ? ["prematurity"] : [],
                             summary: child ? "Быстро устаёт на прогулках последние два месяца. Родилась на 35-й неделе." : "Жалоб нет.")
        return ResultDetail(card: card, analysis: analysis, envelopes: recs.indices.map { envelope(seed: $0, murmur: signs) }, audio: false, chatId: chatId,
                            anamnesis: told, plan: plan)
    }

    /// The history of the mockup's menu: today two checks, yesterday an unclear one, in November two more.
    private func seed() {
        let cal = Calendar.russian
        let today = now
        func at(_ daysAgo: Int, _ h: Int, _ m: Int) -> Date {
            let d = cal.date(byAdding: .day, value: -daysAgo, to: today)!
            return cal.date(bySettingHour: h, minute: m, second: 0, of: d) ?? d
        }
        func chat(_ id: String, _ title: String, _ person: Person, _ verdict: Verdict?, _ date: Date, result: ResultDetail?, extra: [Message] = []) {
            var msgs: [Message] = [Message(id: next(), role: "assistant", kind: .text, text: Self.greeting, data: nil, createdAt: date)]
            if let r = result {
                results[r.card.resultId] = r
                msgs.append(msg(id, "user", .recordings, "Отправлены записи: \(r.analysis.recordings.count)",
                                  data: SentRecordings(files: r.analysis.recordings.map { .init(site: $0.site, durationS: $0.durationS, quality: $0.quality, used: true) })))
                msgs.append(msg(id, "assistant", .analysis, nil, data: r.card))
                msgs.append(msg(id, "assistant", .text, Self.explanation(r.card)))
                if let plan = r.plan { msgs.append(msg(id, "assistant", .plan, nil, data: plan)) }
            }
            msgs += extra
            chats[id] = ChatDetail(id: id, title: title, person: person.name, verdict: verdict, pending: nil, createdAt: date, updatedAt: date, messages: msgs)
        }
        let alia = people[1], me = people[0], mama = people[2]
        chat("h1", "Алия, сердце", alia, .signs, at(0, 14, 32), result: Self.result(id: "res-alia", person: alia, sites: [.PV, .MV], signs: true, at: at(0, 14, 32), chatId: "h1"))
        chat("h2", "Я, ритм и пульс", me, .noSigns, at(0, 14, 40), result: Self.result(id: "res-me", person: me, sites: Site.allCases, signs: false, at: at(0, 14, 40), chatId: "h2"))
        chat("h3", "Алия, первая попытка", alia, .unclear, at(1, 21, 5), result: nil,
             extra: [msg("h3", "user", .text, "Запись получилась тихой, что делать?")])
        chat("h4", "Мама, ритм", mama, .noSigns, at(16, 18, 0), result: Self.result(id: "res-mama", person: mama, sites: [.MV], signs: false, at: at(16, 18, 0), chatId: "h4"))
        chat("h5", "Я, боль в груди", me, .urgent, at(32, 9, 12), result: nil,
             extra: [msg("h5", "user", .text, "Давит в груди уже минут 30, отдаёт в руку. Проверь сердце"),
                     msg("h5", "assistant", .urgent, nil, data: Urgent(reasons: ["chest_pain"]))])
    }
}
