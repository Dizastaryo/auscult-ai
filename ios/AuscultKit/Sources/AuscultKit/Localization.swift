import Foundation

/// The languages of the interface. Kazakh is the main one; Russian can be chosen. The assistant answers in the language the person
/// writes in; before that, in the language of the interface.
public enum Language: String, CaseIterable, Identifiable, Sendable {
    case kk, ru

    public var id: String { rawValue }

    /// The name of the language in itself, for the switch.
    public var name: String {
        switch self {
        case .kk: return "Қазақша"
        case .ru: return "Русский"
        }
    }

    public var locale: Locale { Locale(identifier: self == .kk ? "kk_KZ" : "ru_RU") }
}

/// The current language and the lookup. The Russian text is the key: what the code says is what a Russian reader sees, and the
/// Kazakh table (Kazakh.swift) gives the same sentence in Kazakh. A sentence with no Kazakh yet falls back to Russian, never to a key.
public enum Lang {
    private static let lock = NSLock()
    private static var value: Language = .ru      // the app sets Kazakh at launch; tests read Russian

    public static var current: Language {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }

    public static func text(_ ru: String) -> String {
        current == .ru ? ru : (Kazakh.table[ru] ?? ru)
    }
}

/// A sentence of the interface in the current language.
public func L(_ ru: String) -> String { Lang.text(ru) }

/// A sentence with values: "{0}", "{1}"… in the Russian key and in its translation are replaced by the values.
public func L(_ ru: String, _ values: Any...) -> String {
    var out = Lang.text(ru)
    for (i, v) in values.enumerated() { out = out.replacingOccurrences(of: "{\(i)}", with: "\(v)") }
    return out
}
