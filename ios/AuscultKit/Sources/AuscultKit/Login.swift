import Foundation
import Observation

/// Login through WhatsApp: get a code, open WhatsApp with the message written, wait until the server has seen it, take the session.
@MainActor @Observable
public final class LoginModel {
    public enum Phase: Equatable {
        case idle
        case starting
        case waiting                 // WhatsApp opened, the server has not seen the message yet
        case confirmed(phone: String)
        case failed(String)
    }

    /// Can the server be reached, and which ways in does it offer. Checked when the login screen opens.
    public enum Reach: Equatable {
        case unknown
        case checking
        case ok(LoginOptions)
        case unreachable(String)
    }

    public private(set) var phase: Phase = .idle
    public private(set) var reach: Reach = .unknown
    public private(set) var started: LoginStarted?
    public private(set) var expiresAt: Date?

    private let api: API
    private let sleep: @Sendable (Double) async throws -> Void
    private let now: () -> Date
    private var onSignedIn: (User) -> Void = { _ in }
    private var generation = 0                // a new attempt makes the polling of the old one stop

    public init(api: API, sleep: @escaping @Sendable (Double) async throws -> Void = { try await Task.sleep(nanoseconds: UInt64($0 * 1e9)) },
                now: @escaping () -> Date = Date.init) {
        self.api = api
        self.sleep = sleep
        self.now = now
    }

    public func whenSignedIn(_ f: @escaping (User) -> Void) { onSignedIn = f }

    public var code: String? { started?.code }

    public var link: URL? { started.flatMap { URL(string: $0.link) } }

    public var secondsLeft: Int {
        guard let e = expiresAt else { return 0 }
        return max(0, Int(e.timeIntervalSince(now()).rounded(.up)))
    }

    public var options: LoginOptions? {
        if case .ok(let o) = reach { return o }
        return nil
    }

    /// The first contact with the server. On a phone it is also what makes iOS ask for the local network, before the person taps anything.
    /// quiet: a repeat in the background that does not flash "checking" over a message the person is reading.
    public func checkServer(quiet: Bool = false) async {
        if !quiet { reach = .checking }
        do {
            reach = .ok(try await api.loginOptions())
        } catch let e as APIError where e != .offline {
            reach = .unreachable(e.message)
        } catch {
            reach = .unreachable(L("Сервер не отвечает. Проверьте, что телефон в той же сети Wi-Fi, что и сервер, и что адрес верный."))
        }
    }

    /// While the login screen is open and the server is out of reach, try again every few seconds: after the person allows the local
    /// network, or the server starts, the screen comes alive by itself.
    public func watchServer() async {
        if reach == .unknown { await checkServer() }
        while !Task.isCancelled {
            try? await sleep(4)
            if Task.isCancelled { return }
            if case .unreachable = reach { await checkServer(quiet: true) }
        }
    }

    /// Step 1. Returns the WhatsApp link to open.
    @discardableResult
    public func start() async -> URL? {
        generation += 1
        phase = .starting
        do {
            let s = try await api.startLogin()
            started = s
            expiresAt = now().addingTimeInterval(TimeInterval(s.expiresIn))
            phase = .waiting
            return link
        } catch let e as APIError {
            phase = .failed(e.message)
            if e == .offline || e.code == "whatsapp_unavailable" { await checkServer() }
        } catch {
            phase = .failed(APIError.offline.message)
        }
        return nil
    }

    /// Step 2, while the screen is open: ask every two seconds until the server answers or the code runs out.
    public func waitForConfirmation() async {
        let mine = generation
        guard let s = started else { return }
        while phase == .waiting, mine == generation, !Task.isCancelled {
            do {
                let r = try await api.pollLogin(s)
                guard mine == generation else { return }
                switch r.status {
                case "verified":
                    if let token = r.token, let user = r.user {
                        api.tokens.save(token)
                        phase = .confirmed(phone: user.phone)
                        try? await sleep(1.2)                 // a moment of success, then the chat
                        onSignedIn(user)
                        return
                    }
                    phase = .failed(L("Вход подтверждён, но сессия не получена. Начните заново."))
                case "pending":
                    if secondsLeft == 0 { phase = .failed(L("Время вышло: код действует 2 минуты. Начните заново.")) }
                case "blocked":
                    phase = .failed(L("Вход с этого номера закрыт. Напишите в поддержку."))
                default:                                      // expired, used
                    phase = .failed(L("Время вышло: код действует 2 минуты. Начните заново."))
                }
            } catch let e as APIError where e.code != "offline" {
                phase = .failed(e.message)
                return
            } catch {
                // no connection for a moment: keep waiting, the message may already be on its way
            }
            if phase == .waiting { try? await sleep(2) }
        }
    }

    public func cancel() {
        generation += 1
        started = nil
        expiresAt = nil
        phase = .idle
    }

    /// TEMPORARY: login without WhatsApp as the server's test number (AUTH_MOCK=1). Remove before release.
    public func mock() async {
        generation += 1
        phase = .starting
        do {
            let r = try await api.mockLogin()
            guard let token = r.token, let user = r.user else { phase = .failed(L("Тестовый вход не удался.")); return }
            api.tokens.save(token)
            phase = .confirmed(phone: user.phone)
            try? await sleep(1.2)                         // the same moment of success as after WhatsApp
            onSignedIn(user)
        } catch let e as APIError {
            phase = .failed(e.code == "not_found" ? L("Тестовый вход на сервере выключен.") : e.message)
        } catch {
            phase = .failed(APIError.offline.message)
        }
    }

    /// Login without WhatsApp for the thesis defence (DEMO_CODE on the server).
    public func demo(code: String) async {
        generation += 1
        phase = .starting
        do {
            let r = try await api.demoLogin(code: code.trimmingCharacters(in: .whitespaces))
            guard let token = r.token, let user = r.user else { phase = .failed(L("Демо-вход не удался.")); return }
            api.tokens.save(token)
            phase = .confirmed(phone: user.phone)
            onSignedIn(user)
        } catch let e as APIError {
            phase = .failed(e.code == "not_found" ? L("Демо-вход на сервере выключен.") : e.message)
        } catch {
            phase = .failed(APIError.offline.message)
        }
    }
}

/// The root: who is signed in, and the models of the screens.
@MainActor @Observable
public final class AppModel {
    public enum Stage: Equatable { case launching, signedOut, signedIn }

    public private(set) var stage: Stage = .launching
    public private(set) var user: User?
    public let api: API
    public let login: LoginModel
    public let chat: ChatModel
    public let history: HistoryModel
    public let profile: ProfileModel

    public init(api: API) {
        self.api = api
        login = LoginModel(api: api)
        chat = ChatModel(api: api)
        history = HistoryModel(api: api)
        profile = ProfileModel(api: api)
        login.whenSignedIn { [weak self] user in self?.signedIn(user) }
        chat.onUnauthorized = { [weak self] in Task { await self?.signOut() } }
        history.onUnauthorized = chat.onUnauthorized
        profile.onUnauthorized = chat.onUnauthorized
        chat.onChanged = { [weak self] in Task { await self?.history.refresh() } }
    }

    /// On launch: a saved session goes straight to the chat, without a network round trip blocking the screen.
    public func launch() async {
        guard api.tokens.load() != nil else { stage = .signedOut; return }
        stage = .signedIn
        do {
            let me = try await api.me()
            user = me.user
            profile.set(me)
            await history.refresh()
            if chat.chatId == nil { await chat.startNew() }
        } catch let e as APIError where e.isUnauthorized {
            await signOut()
        } catch {
            // offline at launch: the chat says so when the person sends something
        }
    }

    public func signedIn(_ user: User) {
        self.user = user
        stage = .signedIn
        login.cancel()
        Task {
            // login is possible only with the consent box ticked: the server keeps which version was accepted and when
            if user.consent != Legal.version, let u = try? await api.updateMe(consent: Legal.version) { self.user = u }
            if let me = try? await api.me() { profile.set(me) }
            await history.refresh()
            await chat.startNew()
        }
    }

    public func signOut() async {
        await api.logout()
        user = nil
        chat.reset()
        history.reset()
        profile.reset()
        stage = .signedOut
    }

    public func deleteAccount() async -> String? {
        do {
            try await api.deleteAccount()
        } catch let e as APIError {
            return e.message
        } catch {
            return APIError.offline.message
        }
        await signOut()
        return nil
    }
}
