import AuscultKit
import Foundation
import LocalAuthentication
import Observation
import Security
import SwiftUI

/// HTTP to the server with URLSession. The address is read for every request, so a new one in the settings works at once.
struct URLSessionTransport: Transport {
    let base: @Sendable () -> URL
    let session: URLSession = {
        let c = URLSessionConfiguration.default
        c.timeoutIntervalForRequest = 120            // an analysis with four recordings and the assistant's answer can take a while
        c.waitsForConnectivity = false
        return URLSession(configuration: c)
    }()

    func send(_ r: HTTPRequest) async throws -> HTTPResponse {
        guard let url = URL(string: r.path, relativeTo: base()) else { throw APIError.offline }
        var req = URLRequest(url: url)
        req.httpMethod = r.method
        req.httpBody = r.body
        for (k, v) in r.headers { req.setValue(v, forHTTPHeaderField: k) }
        req.setValue(Lang.current.rawValue, forHTTPHeaderField: "Accept-Language")
        let (data, response) = try await session.data(for: req)
        return HTTPResponse(status: (response as? HTTPURLResponse)?.statusCode ?? 0, body: data)
    }
}

/// The server address: from the build (Info.plist AUSCULT_API_URL), or set in the app for a defence or a test server.
enum ServerAddress {
    private static let key = "server.address"

    static var builtIn: URL {
        let s = Bundle.main.object(forInfoDictionaryKey: "AUSCULT_API_URL") as? String ?? ""
        return ServerURL.normalize(s) ?? URL(string: "http://127.0.0.1:8000")!
    }

    static var current: URL {
        UserDefaults.standard.string(forKey: key).flatMap(ServerURL.normalize) ?? builtIn
    }

    static var isCustom: Bool { UserDefaults.standard.string(forKey: key) != nil }

    static func set(_ url: URL?) {
        if let url, url != builtIn { UserDefaults.standard.set(url.absoluteString, forKey: key) } else { UserDefaults.standard.removeObject(forKey: key) }
    }

    /// nil: the server at this address answers as Tyńda; otherwise what went wrong, in words.
    static func check(_ url: URL) async -> String? {
        let api = API(transport: URLSessionTransport(base: { url }), tokens: MemoryTokenStore())
        do {
            _ = try await api.loginOptions()
            return nil
        } catch let e as APIError where e == .offline {
            return L("По этому адресу никто не отвечает. Проверьте адрес и что телефон в той же сети Wi-Fi.")
        } catch {
            return L("Адрес отвечает, но это не сервер Tyńda.")
        }
    }
}

/// The session token in the Keychain: it survives reinstalling only as long as the device keeps it, and never leaves the device.
final class KeychainTokenStore: TokenStore, @unchecked Sendable {
    private let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: "auscult.session",
                                        kSecAttrAccount as String: "token"]

    func load() -> String? {
        var q = query
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: AnyObject?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    func save(_ token: String?) {
        SecItemDelete(query as CFDictionary)
        guard let token else { return }
        var q = query
        q[kSecValueData as String] = Data(token.utf8)
        q[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        SecItemAdd(q as CFDictionary, nil)
    }
}

/// Face ID before showing the chats, if the person switched it on in the profile.
@MainActor @Observable
final class AppLock {
    private(set) var locked: Bool
    private(set) var enabled: Bool

    init() {
        let on = UserDefaults.standard.bool(forKey: "lock.faceid")
        enabled = on
        locked = on
    }

    static var available: Bool { LAContext().canEvaluatePolicy(.deviceOwnerAuthentication, error: nil) }

    func scene(_ phase: ScenePhase) {
        if phase == .background && enabled { locked = true }
    }

    func unlock() async {
        let ctx = LAContext()
        ctx.localizedCancelTitle = L("Отмена")
        if (try? await ctx.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: L("Откройте свои проверки сердца"))) == true {
            locked = false
        }
    }

    /// Switching it on asks once, so a person cannot lock themselves out without knowing how it works.
    func setEnabled(_ on: Bool) async {
        if on {
            let ctx = LAContext()
            guard (try? await ctx.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: L("Включить вход по Face ID"))) == true else { return }
        }
        enabled = on
        UserDefaults.standard.set(on, forKey: "lock.faceid")
    }
}

/// Screens for screenshots in CI: -mock -screen chat|drawer|profile|result|report|about|howto|login|urgent.
enum Demo {
    static var screen: String? {
        let a = ProcessInfo.processInfo.arguments
        guard let i = a.firstIndex(of: "-screen"), i + 1 < a.count else { return nil }
        return a[i + 1]
    }
}

extension URL {
    static func phone(_ number: String) -> URL { URL(string: "tel:\(number)")! }
}
