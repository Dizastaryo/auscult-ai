import Foundation

/// One HTTP exchange. The app sends it with URLSession; tests and previews answer it in memory (MockServer).
public struct HTTPRequest: Sendable, Equatable {
    public var method: String
    public var path: String                  // "/v1/chats?q=..." relative to the server
    public var headers: [String: String]
    public var body: Data?

    public init(method: String, path: String, headers: [String: String] = [:], body: Data? = nil) {
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
    }
}

public struct HTTPResponse: Sendable {
    public var status: Int
    public var body: Data
    public init(status: Int, body: Data) {
        self.status = status
        self.body = body
    }
}

public protocol Transport: Sendable {
    func send(_ request: HTTPRequest) async throws -> HTTPResponse
}

public enum APIError: Error, Equatable, Sendable {
    case offline                              // no connection: the request never reached the server
    case server(status: Int, code: String, message: String)
    case unreadable                           // the server answered something we do not understand

    /// What the person reads.
    public var message: String {
        switch self {
        case .offline: return L("Нет соединения. Проверьте интернет и попробуйте ещё раз.")
        case .server(_, _, let message): return message
        case .unreadable: return L("Сервер ответил непонятно. Попробуйте ещё раз чуть позже.")
        }
    }

    public var code: String {
        switch self {
        case .offline: return "offline"
        case .server(_, let code, _): return code
        case .unreadable: return "unreadable"
        }
    }

    public var isUnauthorized: Bool {
        if case .server(401, _, _) = self { return true }
        if case .server(403, "blocked", _) = self { return true }
        return false
    }
}

/// A file the person attached for one auscultation point.
public struct Attachment: Equatable, Sendable {
    public var site: Site
    public var fileName: String
    public var data: Data
    public var info: AudioInfo?

    public init(site: Site, fileName: String, data: Data, info: AudioInfo? = nil) {
        self.site = site
        self.fileName = fileName
        self.data = data
        self.info = info
    }
}

/// A file waiting under the input to be sent into the chat.
public struct OutgoingFile: Equatable, Identifiable, Sendable {
    public var id = UUID()
    public var name: String
    public var data: Data
    public var info: AudioInfo?

    public init(name: String, data: Data, info: AudioInfo?) {
        self.name = name
        self.data = data
        self.info = info
    }
}

/// Where the session token lives (Keychain in the app, memory in tests).
public protocol TokenStore: AnyObject, Sendable {
    func load() -> String?
    func save(_ token: String?)
}

public final class MemoryTokenStore: TokenStore, @unchecked Sendable {
    private let lock = NSLock()
    private var token: String?
    public init(_ token: String? = nil) { self.token = token }
    public func load() -> String? { lock.lock(); defer { lock.unlock() }; return token }
    public func save(_ token: String?) { lock.lock(); self.token = token; lock.unlock() }
}

/// Every call the app makes to the server (server/heartapi: auth.py, chats.py).
public final class API: Sendable {
    public let transport: Transport
    public let tokens: TokenStore

    public init(transport: Transport, tokens: TokenStore) {
        self.transport = transport
        self.tokens = tokens
    }

    // ---------- login

    public func loginOptions() async throws -> LoginOptions {
        try await call("GET", "/v1/auth/options", auth: false)
    }

    /// The page with example recordings (server/heartapi/samples.py) exists only where they were put.
    public func hasSamples() async -> Bool {
        (try? await raw("GET", "/samples", auth: false)) != nil
    }

    public func startLogin() async throws -> LoginStarted {
        try await call("POST", "/v1/auth/whatsapp", auth: false)
    }

    public func pollLogin(_ started: LoginStarted) async throws -> LoginPolled {
        try await call("GET", "/v1/auth/whatsapp/\(started.id)", headers: ["X-Login-Secret": started.secret], auth: false)
    }

    /// TEMPORARY: login without WhatsApp while the service number is not linked (server AUTH_MOCK=1). Remove before release.
    public func mockLogin() async throws -> LoginPolled {
        try await call("POST", "/v1/auth/mock", headers: [:], body: Data())
    }

    public func demoLogin(code: String) async throws -> LoginPolled {
        try await call("POST", "/v1/auth/demo", json: ["code": code], auth: false)
    }

    public func logout() async {
        _ = try? await raw("POST", "/v1/auth/logout")
        tokens.save(nil)
    }

    // ---------- account and family

    public func me() async throws -> Me { try await call("GET", "/v1/me") }

    public func updateMe(name: String? = nil, keepAudio: Bool? = nil, consent: String? = nil) async throws -> User {
        struct Body: Encodable { var name: String?; var keepAudio: Bool?; var consent: String? }
        struct Out: Decodable { var user: User }
        let out: Out = try await call("PATCH", "/v1/me", json: Body(name: name, keepAudio: keepAudio, consent: consent))
        return out.user
    }

    public func deleteAccount() async throws {
        _ = try await raw("DELETE", "/v1/me")
        tokens.save(nil)
    }

    public func people() async throws -> [Person] { try await call("GET", "/v1/people") }
    public func addPerson(_ p: PersonDraft) async throws -> Person { try await call("POST", "/v1/people", json: p) }
    public func editPerson(_ id: String, _ p: PersonDraft) async throws -> Person { try await call("PATCH", "/v1/people/\(id)", json: p) }
    public func removePerson(_ id: String) async throws { _ = try await raw("DELETE", "/v1/people/\(id)") }

    // ---------- chats

    public func chats(query: String = "") async throws -> [ChatSummary] {
        try await call("GET", query.isEmpty ? "/v1/chats" : "/v1/chats?q=\(Self.escape(query))")
    }

    public func newChat() async throws -> ChatDetail { try await call("POST", "/v1/chats") }
    public func chat(_ id: String) async throws -> ChatDetail { try await call("GET", "/v1/chats/\(id)") }
    public func deleteChat(_ id: String) async throws { _ = try await raw("DELETE", "/v1/chats/\(id)") }

    /// A message; when it answered "Чьи это записи?", the verdict comes back first and `explain` asks for the assistant's words.
    public func say(_ text: String, in chatId: String) async throws -> NewMessages {
        try await call("POST", "/v1/chats/\(chatId)/messages", json: ["text": text])
    }

    public func check(personId: String, symptoms: [String], in chatId: String) async throws -> [Message] {
        struct Body: Encodable { var personId: String; var symptoms: [String] }
        let out: NewMessages = try await call("POST", "/v1/chats/\(chatId)/check", json: Body(personId: personId, symptoms: symptoms))
        return out.messages
    }

    public func upload(_ files: [Attachment], in chatId: String) async throws -> [Message] {
        var form = Multipart()
        let ordered = files.sorted { $0.site.number < $1.site.number }
        form.field("sites", ordered.map(\.site.rawValue).joined(separator: ","))
        for f in ordered {
            form.file("files", name: f.fileName, type: Multipart.audioType(f.fileName), data: f.data)
        }
        // the verdict comes back as soon as the models are done; the assistant's words follow (explain)
        let out: NewMessages = try await call("POST", "/v1/chats/\(chatId)/recordings?explain=later", headers: ["Content-Type": form.contentType],
                                              body: form.finish())
        return out.messages
    }

    /// Recordings straight into the chat (the paperclip), with the text typed next to them.
    public func sendFiles(_ files: [OutgoingFile], text: String, in chatId: String) async throws -> [Message] {
        var form = Multipart()
        form.field("text", text)
        for f in files {
            form.file("files", name: f.name, type: Multipart.audioType(f.name), data: f.data)
        }
        let out: NewMessages = try await call("POST", "/v1/chats/\(chatId)/files", headers: ["Content-Type": form.contentType], body: form.finish())
        return out.messages
    }

    public func explain(in chatId: String) async throws -> [Message] {
        let out: NewMessages = try await call("POST", "/v1/chats/\(chatId)/explain", headers: [:], body: Data())
        return out.messages
    }

    // ---------- results

    public func results(personId: String? = nil) async throws -> [ResultCard] {
        try await call("GET", personId.map { "/v1/results?person_id=\($0)" } ?? "/v1/results")
    }

    public func result(_ id: String) async throws -> ResultDetail { try await call("GET", "/v1/results/\(id)") }
    public func deleteResult(_ id: String) async throws { _ = try await raw("DELETE", "/v1/results/\(id)") }
    public func audio(result id: String, index: Int) async throws -> Data { try await raw("GET", "/v1/results/\(id)/audio/\(index)") }

    // ---------- plumbing

    private func call<T: Decodable>(_ method: String, _ path: String, headers: [String: String] = [:], auth: Bool = true) async throws -> T {
        let data = try await raw(method, path, headers: headers, body: nil, auth: auth)
        return try decode(data)
    }

    private func call<T: Decodable, B: Encodable>(_ method: String, _ path: String, json: B, auth: Bool = true) async throws -> T {
        let body = try JSONCoding.encoder.encode(json)
        let data = try await raw(method, path, headers: ["Content-Type": "application/json"], body: body, auth: auth)
        return try decode(data)
    }

    private func call<T: Decodable>(_ method: String, _ path: String, headers: [String: String], body: Data) async throws -> T {
        try decode(try await raw(method, path, headers: headers, body: body))
    }

    @discardableResult
    private func raw(_ method: String, _ path: String, headers: [String: String] = [:], body: Data? = nil, auth: Bool = true) async throws -> Data {
        var h = headers
        if auth, let t = tokens.load() { h["Authorization"] = "Bearer \(t)" }
        let response: HTTPResponse
        do {
            response = try await transport.send(HTTPRequest(method: method, path: path, headers: h, body: body))
        } catch let e as APIError {
            throw e
        } catch {
            throw APIError.offline
        }
        guard (200..<300).contains(response.status) else {
            struct Problem: Decodable { struct E: Decodable { var code: String; var message: String }; var error: E }
            if let p = try? JSONCoding.decoder.decode(Problem.self, from: response.body) {
                throw APIError.server(status: response.status, code: p.error.code, message: p.error.message)
            }
            throw APIError.server(status: response.status, code: "http_\(response.status)", message: L("Ошибка сервера ({0}). Попробуйте позже.", response.status))
        }
        return response.body
    }

    private func decode<T: Decodable>(_ data: Data) throws -> T {
        do {
            return try JSONCoding.decoder.decode(T.self, from: data)
        } catch {
            throw APIError.unreadable
        }
    }

    static func escape(_ s: String) -> String {
        s.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? ""
    }
}

/// multipart/form-data for the recordings.
public struct Multipart {
    public let boundary = "auscult-\(UUID().uuidString)"
    private var data = Data()

    public init() {}

    public var contentType: String { "multipart/form-data; boundary=\(boundary)" }

    public mutating func field(_ name: String, _ value: String) {
        data.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n")
    }

    public mutating func file(_ field: String, name: String, type: String, data file: Data) {
        let safe = name.replacingOccurrences(of: "\"", with: "")
        data.append("--\(boundary)\r\nContent-Disposition: form-data; name=\"\(field)\"; filename=\"\(safe)\"\r\nContent-Type: \(type)\r\n\r\n")
        data.append(file)
        data.append("\r\n")
    }

    public mutating func finish() -> Data {
        data.append("--\(boundary)--\r\n")
        return data
    }

    /// The content type of a sound file by its name; the server reads the bytes, this is only for what a proxy or a log shows.
    public static func audioType(_ name: String) -> String {
        switch name.lowercased().split(separator: ".").last.map(String.init) ?? "" {
        case "flac": return "audio/flac"
        case "mp3": return "audio/mpeg"
        case "m4a", "mp4", "aac", "mov": return "audio/mp4"
        case "ogg", "opus": return "audio/ogg"
        case "caf": return "audio/x-caf"
        case "aif", "aiff": return "audio/aiff"
        case "amr": return "audio/amr"
        case "3gp": return "audio/3gpp"
        case "webm": return "audio/webm"
        case "wav": return "audio/wav"
        default: return "application/octet-stream"
        }
    }
}

private extension Data {
    mutating func append(_ s: String) { append(Data(s.utf8)) }
}
