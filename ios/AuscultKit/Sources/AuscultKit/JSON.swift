import Foundation

/// Any JSON value: the `data` of a chat message differs by kind and is decoded into a typed payload on demand.
public enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let b = try? c.decode(Bool.self) { self = .bool(b) }
        else if let n = try? c.decode(Double.self) { self = .number(n) }
        else if let s = try? c.decode(String.self) { self = .string(s) }
        else if let a = try? c.decode([JSONValue].self) { self = .array(a) }
        else { self = .object(try c.decode([String: JSONValue].self)) }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let b): try c.encode(b)
        case .number(let n): try c.encode(n)
        case .string(let s): try c.encode(s)
        case .array(let a): try c.encode(a)
        case .object(let o): try c.encode(o)
        }
    }

    /// A typed payload as the server would send it (snake_case keys): for a message shown before the server answered.
    public static func from<T: Encodable>(_ value: T) -> JSONValue? {
        guard let data = try? JSONCoding.encoder.encode(value) else { return nil }
        return try? JSONCoding.decoder.decode(JSONValue.self, from: data)
    }

    /// Re-reads this value as a typed payload (snake_case keys, the server's dates).
    public func decode<T: Decodable>(_ type: T.Type) -> T? {
        guard let data = try? JSONCoding.encoder.encode(self) else { return nil }
        return try? JSONCoding.decoder.decode(T.self, from: data)
    }
}

public enum JSONCoding {
    public static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        d.dateDecodingStrategy = .custom { decoder in
            let s = try decoder.singleValueContainer().decode(String.self)
            guard let date = ServerDate.parse(s) else {
                throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "date \(s)"))
            }
            return date
        }
        return d
    }()

    public static let encoder: JSONEncoder = {
        let e = JSONEncoder()
        e.keyEncodingStrategy = .convertToSnakeCase
        e.dateEncodingStrategy = .custom { date, encoder in
            var c = encoder.singleValueContainer()
            try c.encode(ServerDate.format(date))
        }
        e.outputFormatting = [.sortedKeys]
        return e
    }()
}

/// The server writes ISO 8601 in UTC, with or without fractions of a second, with "Z" or "+00:00".
public enum ServerDate {
    public static func parse(_ s: String) -> Date? {
        var text = s.trimmingCharacters(in: .whitespaces)
        if !text.hasSuffix("Z"), !hasOffset(text) { text += "Z" }        // a time without a zone is UTC on our server
        let withFraction = ISO8601DateFormatter()
        withFraction.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = withFraction.date(from: trimFraction(text)) { return d }
        let plain = ISO8601DateFormatter()
        plain.formatOptions = [.withInternetDateTime]
        return plain.date(from: text)
    }

    public static func format(_ d: Date) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: d)
    }

    private static func hasOffset(_ s: String) -> Bool {
        guard let t = s.firstIndex(of: "T") else { return false }
        return s[t...].contains("+") || s[t...].dropFirst(6).contains("-")
    }

    /// Python writes microseconds (6 digits); the formatter reads at most 3 reliably.
    private static func trimFraction(_ s: String) -> String {
        guard let dot = s.firstIndex(of: ".") else { return s }
        let digits = s[s.index(after: dot)...].prefix { $0.isNumber }
        guard digits.count > 3 else { return s }
        let keep = s.index(dot, offsetBy: 4)
        return String(s[..<keep]) + String(s[digits.endIndex...])
    }
}
