import Foundation

/// The address of the server as a person types it on the phone.
public enum ServerURL {
    public static let defaultPort = 8000

    /// "192.168.1.5" -> http://192.168.1.5:8000, "mac.local:9000" -> http://mac.local:9000, "api.example.ru" -> https://api.example.ru.
    /// A local address (an IP, a .local name, a name without dots) gets http and the server's port; any other name gets https.
    /// Paths are dropped: the app adds its own. nil: not an address.
    public static func normalize(_ input: String) -> URL? {
        let s = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty, !s.contains(where: \.isWhitespace) else { return nil }
        var scheme: String?
        var rest = Substring(s)
        if let r = s.range(of: "://") {
            scheme = s[..<r.lowerBound].lowercased()
            rest = s[r.upperBound...]
        }
        let authority = rest.split(separator: "/", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ""
        var host = authority
        var port: Int?
        if let colon = authority.lastIndex(of: ":") {
            host = String(authority[..<colon])
            guard let p = Int(authority[authority.index(after: colon)...]), (1...65535).contains(p) else { return nil }
            port = p
        }
        host = host.lowercased()
        guard !host.isEmpty, host.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "." || $0 == "-" }) else { return nil }
        let local = isLocal(host)
        let chosen = scheme ?? (local ? "http" : "https")
        guard chosen == "http" || chosen == "https" else { return nil }
        if scheme == nil && local && port == nil { port = defaultPort }
        var c = URLComponents()
        c.scheme = chosen
        c.host = host
        c.port = port
        return c.url
    }

    /// An IP address, a .local name or a bare name: the server is in this network, not on the internet.
    public static func isLocal(_ host: String) -> Bool {
        host.hasSuffix(".local") || !host.contains(".") || host.split(separator: ".").allSatisfy { Int($0) != nil }
    }

    /// For the person: "192.168.1.5:8000", "api.example.ru".
    public static func label(_ url: URL) -> String {
        guard let host = url.host else { return url.absoluteString }
        return url.port.map { "\(host):\($0)" } ?? host
    }
}
