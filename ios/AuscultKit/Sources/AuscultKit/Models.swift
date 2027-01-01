import Foundation

// The server's answers (server/heartapi). Keys arrive in snake_case and are converted.

public struct User: Codable, Equatable, Sendable {
    public var id: String
    public var phone: String
    public var name: String?
    public var isDemo: Bool
    public var keepAudio: Bool
    public var createdAt: Date?
    public var consent: String?          // version of the accepted documents (Legal.version)
}

public enum Branch: String, Codable, Sendable { case child, adult }

public struct Person: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var name: String
    public var relation: String          // self | child | other
    public var birthYear: Int
    public var birthMonth: Int?
    public var ageMonths: Int
    public var age: String               // "6 лет", written by the server
    public var branch: Branch?           // nil: younger than 3 months
    public var model: String             // "детская" | "взрослая" | "нет"
    public var reliability: String?      // normal | limited
    public var note: String?

    public var isSelf: Bool { relation == "self" }
}

public struct PersonDraft: Codable, Equatable, Sendable {
    public var name: String
    public var relation: String
    public var birthYear: Int
    public var birthMonth: Int?

    public init(name: String, relation: String, birthYear: Int, birthMonth: Int?) {
        self.name = name
        self.relation = relation
        self.birthYear = birthYear
        self.birthMonth = birthMonth
    }
}

public struct Me: Codable, Equatable, Sendable {
    public var user: User
    public var people: [Person]
}

public enum Verdict: String, Codable, Sendable, CaseIterable {
    case noSigns = "no_signs", unclear, signs, urgent
}

public struct Pending: Codable, Equatable, Sendable {
    public var personId: String
    public var symptoms: [String]
}

public struct ChatSummary: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var title: String
    public var person: String?
    public var verdict: Verdict?
    public var pending: Pending?
    public var createdAt: Date
    public var updatedAt: Date
}

public struct ChatDetail: Codable, Equatable, Sendable {
    public var id: String
    public var title: String
    public var person: String?
    public var verdict: Verdict?
    public var pending: Pending?
    public var createdAt: Date
    public var updatedAt: Date
    public var messages: [Message]
}

public struct Message: Codable, Equatable, Identifiable, Sendable {
    public enum Kind: String, Codable, Sendable {
        case text, choices, person, recordRequest = "record_request", recordings, files, analysis, urgent, plan, notice
        case unknown
        public init(from decoder: Decoder) throws {
            self = Kind(rawValue: try decoder.singleValueContainer().decode(String.self)) ?? .unknown
        }
    }

    public var id: Int
    public var role: String              // user | assistant
    public var kind: Kind
    public var text: String?
    public var data: JSONValue?
    public var createdAt: Date

    public init(id: Int, role: String, kind: Kind, text: String?, data: JSONValue?, createdAt: Date) {
        self.id = id
        self.role = role
        self.kind = kind
        self.text = text
        self.data = data
        self.createdAt = createdAt
    }

    public var isMine: Bool { role == "user" }
    public var choices: Choices? { kind == .choices ? data?.decode(Choices.self) : nil }
    public var person: Person? { kind == .person ? data?.decode(Person.self) : nil }
    public var recordRequest: RecordRequest? { kind == .recordRequest ? data?.decode(RecordRequest.self) : nil }
    public var recordings: SentRecordings? { kind == .recordings ? data?.decode(SentRecordings.self) : nil }
    public var card: ResultCard? { kind == .analysis ? data?.decode(ResultCard.self) : nil }
    public var urgent: Urgent? { kind == .urgent ? data?.decode(Urgent.self) : nil }
    public var plan: Plan? { kind == .plan ? data?.decode(Plan.self) : nil }
    public var sentFiles: SentFiles? { kind == .files ? data?.decode(SentFiles.self) : nil }
}

/// Recordings sent straight into the chat with the paperclip; the assistant asks whose they are and which point each is.
public struct SentFiles: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable {
        public var fileId: String
        public var name: String
        public var seconds: Double?
        public var point: Site?
        public var problem: String?
        public var compressed: Bool?           // a lossy format (M4A, MP3...): analysed, with a warning

        public init(fileId: String, name: String, seconds: Double?, point: Site?, problem: String?, compressed: Bool? = nil) {
            self.fileId = fileId
            self.name = name
            self.seconds = seconds
            self.point = point
            self.problem = problem
            self.compressed = compressed
        }
    }
    public var files: [File]
}

/// What to do next: how soon, whom to see, which tests and why. Proposed by the assistant, raised by the server's safety rules to what
/// the situation requires at least (server/heartapi/clinical.py). Drawn from codes, like the verdict.
public struct Plan: Codable, Equatable, Sendable {
    public struct Test: Codable, Equatable, Sendable {
        public var code: String
        public var why: String
    }
    public var person: String
    public var personId: String?
    public var resultId: String?
    public var urgency: String               // routine | weeks | days | now
    public var specialist: String
    public var tests: [Test]
    public var summary: String
}

/// What the person told before the check: complaints, risk factors, a short summary for the doctor.
public struct Anamnesis: Codable, Equatable, Sendable {
    public var symptoms: [String]
    public var riskFactors: [String]
    public var summary: String
}

public struct Choices: Codable, Equatable, Sendable {
    public var options: [String]
    public var multiple: Bool
    /// "Чьи это записи?" asked by the server about files sent with the paperclip: option -> person id, or "other".
    public var whose: [String: String]?

    public init(options: [String], multiple: Bool, whose: [String: String]? = nil) {
        self.options = options
        self.multiple = multiple
        self.whose = whose
    }
}

public enum Site: String, Codable, CaseIterable, Sendable, Identifiable {
    case AV, PV, TV, MV
    public var id: String { rawValue }
    public var number: Int { Site.allCases.firstIndex(of: self)! + 1 }
}

public struct RecordRequest: Codable, Equatable, Sendable {
    public struct Seconds: Codable, Equatable, Sendable {
        public var min: Double
        public var best: Double
        public var max: Double
    }
    public var personId: String
    public var person: String
    public var age: String
    public var branch: Branch?
    public var model: String
    public var reliability: String?
    public var sites: [Site]
    public var maxFiles: Int
    public var seconds: Seconds
}

public struct SentRecordings: Codable, Equatable, Sendable {
    public struct File: Codable, Equatable, Sendable {
        public var site: Site?
        public var durationS: Double
        public var quality: [String]
        public var used: Bool
    }
    public var files: [File]
}

public struct Urgent: Codable, Equatable, Sendable {
    public var reasons: [String]
}

/// The verdict card, drawn by the app from the models' codes only.
public struct ResultCard: Codable, Equatable, Sendable {
    public struct Recording: Codable, Equatable, Sendable {
        public var site: Site?
        public var used: Bool
        public var quality: [String]
    }
    public struct Child: Codable, Equatable, Sendable {
        public var verdict: String
        public var murmurHeard: Bool
        public var resembles: String?
        public var score: Double?
        public var threshold: Double?
        public var defectProbability: Double?
    }
    public struct Adult: Codable, Equatable, Sendable {
        public var pumpingFunction: String
        public var rhythm: String
        public var pulseBpm: Int?
        public var pulseFlag: String?
    }

    public var resultId: String
    public var person: String
    public var personId: String?
    public var createdAt: Date
    public var verdict: Verdict
    public var model: String
    public var reliability: String
    public var urgentSymptoms: [String]
    public var symptoms: [String]?
    public var recordings: [Recording]
    public var child: Child?
    public var adult: Adult?
    public var branch: Branch
    public var ageYears: Double
}

/// GET /v1/results/{id}: the card plus everything the detail screen and the report need.
public struct ResultDetail: Codable, Equatable, Sendable {
    public var card: ResultCard
    public var analysis: Analysis
    public var envelopes: [[Double]]
    public var audio: Bool
    public var chatId: String?
    public var anamnesis: Anamnesis?
    public var plan: Plan?

    private enum Keys: String, CodingKey { case analysis, envelopes, audio, chatId, anamnesis, plan }

    public init(card: ResultCard, analysis: Analysis, envelopes: [[Double]], audio: Bool, chatId: String?, anamnesis: Anamnesis? = nil,
                plan: Plan? = nil) {
        self.card = card
        self.analysis = analysis
        self.envelopes = envelopes
        self.audio = audio
        self.chatId = chatId
        self.anamnesis = anamnesis
        self.plan = plan
    }

    public init(from decoder: Decoder) throws {
        card = try ResultCard(from: decoder)
        let c = try decoder.container(keyedBy: Keys.self)
        analysis = try c.decode(Analysis.self, forKey: .analysis)
        envelopes = try c.decode([[Double]].self, forKey: .envelopes)
        audio = try c.decode(Bool.self, forKey: .audio)
        chatId = try c.decodeIfPresent(String.self, forKey: .chatId)
        anamnesis = try c.decodeIfPresent(Anamnesis.self, forKey: .anamnesis)
        plan = try c.decodeIfPresent(Plan.self, forKey: .plan)
    }

    public func encode(to encoder: Encoder) throws {
        try card.encode(to: encoder)
        var c = encoder.container(keyedBy: Keys.self)
        try c.encode(analysis, forKey: .analysis)
        try c.encode(envelopes, forKey: .envelopes)
        try c.encode(audio, forKey: .audio)
        try c.encodeIfPresent(chatId, forKey: .chatId)
        try c.encodeIfPresent(anamnesis, forKey: .anamnesis)
        try c.encodeIfPresent(plan, forKey: .plan)
    }
}

/// One heartbeat as the model heard it: the median of a recording's beats, from the first tone to the next first tone.
public struct HeartCycle: Codable, Equatable, Sendable {
    public var curve: [Double]           // loudness 0...1 on an even time axis
    public var murmur: [Double]          // 0...1, how likely a murmur sounds there; empty for adults
    public var s1End: Double
    public var s2Start: Double
    public var s2End: Double
    public var cycleMs: Int
    public var beats: Int

    public init(curve: [Double], murmur: [Double], s1End: Double, s2Start: Double, s2End: Double, cycleMs: Int, beats: Int) {
        self.curve = curve
        self.murmur = murmur
        self.s1End = s1End
        self.s2Start = s2Start
        self.s2End = s2End
        self.cycleMs = cycleMs
        self.beats = beats
    }

    public enum Part: Sendable { case tone, quiet, murmur }

    /// What the piece between points i and i + 1 is. A tone is never called a murmur.
    public func part(_ i: Int) -> Part {
        let t = (Double(i) + 0.5) / Double(max(curve.count - 1, 1))
        if t < s1End || (t > s2Start && t < s2End) { return .tone }
        return i + 1 < murmur.count && (murmur[i] + murmur[i + 1]) / 2 > 0.5 ? .murmur : .quiet
    }

    public var hasMurmur: Bool { (0..<max(curve.count - 1, 0)).contains { part($0) == .murmur } }

    /// The curve as stretches of one kind: from point `from` to point `to`, both included; the next stretch starts where the last one ends.
    public var runs: [(from: Int, to: Int, part: Part)] {
        var out: [(from: Int, to: Int, part: Part)] = []
        for i in 0..<max(curve.count - 1, 0) {
            let p = part(i)
            if let last = out.last, last.part == p { out[out.count - 1].to = i + 1 } else { out.append((from: i, to: i + 1, part: p)) }
        }
        return out
    }
}

public struct Analysis: Codable, Equatable, Sendable {
    public struct Recording: Codable, Equatable, Sendable {
        public var site: Site?
        public var durationS: Double
        public var sampleRate: Int
        public var quality: [String]
        public var used: Bool
        public var attention: [Double]
        public var cycle: HeartCycle?                 // nil for a noisy recording, too few beats, or a check made before this was added
    }
    public struct Child: Codable, Equatable, Sendable {
        public struct Defect: Codable, Equatable, Sendable {
            public var code: String
            public var probability: Double
        }
        public var verdict: String
        public var score: Double
        public var threshold: Double?
        public var murmurProbability: Double
        public var unreadableProbability: Double
        public var defect: Defect?
    }
    public struct Adult: Codable, Equatable, Sendable {
        public struct Rhythm: Codable, Equatable, Sendable { public var verdict: String; public var probability: Double }
        public struct Pulse: Codable, Equatable, Sendable { public var bpm: Double?; public var flag: String? }
        public struct Pump: Codable, Equatable, Sendable { public var verdict: String; public var score: Double?; public var efEstimate: Double? }
        public var rhythm: Rhythm
        public var pulse: Pulse
        public var pump: Pump
    }

    public var id: String
    public var createdAt: Date
    public var models: [String: String]
    public var branch: Branch
    public var ageYears: Double
    public var reliability: String
    public var urgent: Bool
    public var urgentReasons: [String]
    public var symptoms: [String]?
    public var recordings: [Recording]
    public var child: Child?
    public var adult: Adult?
    public var seconds: Double

    /// The beat to show: where the murmur is heard best when the model hears one, else the one made of the most beats.
    public var shownCycle: HeartCycle? {
        let all = recordings.compactMap(\.cycle).filter { $0.curve.count > 1 }
        if (child?.murmurProbability ?? 0) >= 0.5, let best = all.filter(\.hasMurmur).max(by: { $0.murmur.reduce(0, +) < $1.murmur.reduce(0, +) }) { return best }
        return all.max { $0.beats < $1.beats }
    }
}

// ---------- login

public struct LoginStarted: Codable, Equatable, Sendable {
    public var id: String
    public var secret: String
    public var code: String
    public var number: String
    public var text: String
    public var link: String
    public var expiresIn: Int
}

/// GET /v1/auth/options: what the login screen can offer right now.
public struct LoginOptions: Codable, Equatable, Sendable {
    public var whatsapp: Bool
    public var demo: Bool
    public var mock: Bool?               // TEMPORARY: login without WhatsApp (server AUTH_MOCK=1); remove before release
    public init(whatsapp: Bool, demo: Bool, mock: Bool? = nil) {
        self.whatsapp = whatsapp
        self.demo = demo
        self.mock = mock
    }

    public var isMock: Bool { mock == true }
}

public struct LoginPolled: Codable, Equatable, Sendable {
    public var status: String            // pending | verified | used | expired | blocked
    public var expiresIn: Int
    public var token: String?
    public var user: User?
}

/// Several new messages at once: the person's own and what came back.
public struct NewMessages: Codable, Equatable, Sendable {
    public var messages: [Message]
    /// The verdict came first (the models were done); the assistant's words follow with POST .../explain.
    public var explain: Bool?

    public init(messages: [Message], explain: Bool? = nil) {
        self.messages = messages
        self.explain = explain
    }
}
