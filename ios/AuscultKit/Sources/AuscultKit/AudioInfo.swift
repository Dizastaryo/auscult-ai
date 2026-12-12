import Foundation

/// What can be told about a recording before it is sent: format, rate, length. Only the headers are read, the sound itself is judged
/// by the server (is it a heart at all, too). WAV and FLAC are measured here; the formats phones and stethoscope apps write (M4A, MP3,
/// OGG/Opus, CAF, AIFF, AMR, WebM) are recognised by their first bytes and measured by the server. Limits match the server
/// (heartapi/audio.py, analysis.py).
public struct AudioInfo: Equatable, Sendable {
    public enum Format: String, Sendable {
        case wav, flac, m4a, aac, mp3, ogg, caf, aiff, amr, webm

        /// Compressed with losses: analysed, with a warning that quiet low sounds may be gone.
        public var lossy: Bool { ![.wav, .flac, .caf, .aiff].contains(self) }
        public var name: String { rawValue.uppercased() }
    }
    public enum Problem: Equatable, Sendable {
        case notAudio, tooShort, tooLong, lowRate, tooLarge

        public var text: String {
            switch self {
            case .notAudio: return L("Это не звукозапись. Подойдут WAV, FLAC, M4A, MP3 и другие форматы звука.")
            case .tooShort: return L("Запись короче 5 секунд. Нужно 20–30 секунд.")
            case .tooLong: return L("Запись длиннее 2 минут. Обрежьте её до 20–30 секунд.")
            case .lowRate: return L("Частота записи ниже 2000 Гц: модель её не услышит.")
            case .tooLarge: return L("Файл больше 12 МБ.")
            }
        }

        /// Short label for the list of points.
        public var label: String {
            switch self {
            case .notAudio: return L("не аудио")
            case .tooShort: return L("короткая")
            case .tooLong: return L("длинная")
            case .lowRate: return L("низкая частота")
            case .tooLarge: return L("большой файл")
            }
        }
    }

    public static let minSeconds = 5.0, maxSeconds = 120.0, minRate = 2000, maxBytes = 12 * 1024 * 1024

    public var format: Format
    public var sampleRate: Int?              // nil: measured by the server (a format whose header is not read here)
    public var channels: Int?
    public var seconds: Double?

    public init(format: Format, sampleRate: Int? = nil, channels: Int? = nil, seconds: Double? = nil) {
        self.format = format
        self.sampleRate = sampleRate
        self.channels = channels
        self.seconds = seconds
    }

    /// nil means the server will take it; the server still checks loudness and clipping.
    public static func check(_ data: Data) -> (AudioInfo?, Problem?) {
        guard let info = read(data) else { return (nil, .notAudio) }
        if data.count > maxBytes { return (info, .tooLarge) }
        if let rate = info.sampleRate, rate < minRate { return (info, .lowRate) }
        if let s = info.seconds, s < minSeconds { return (info, .tooShort) }
        if let s = info.seconds, s > maxSeconds { return (info, .tooLong) }
        return (info, nil)
    }

    public static func read(_ data: Data) -> AudioInfo? {
        let b = [UInt8](data.prefix(1 << 16))
        if b.count >= 12, ascii(b, 0, 4) == "RIFF", ascii(b, 8, 4) == "WAVE" { return wav(data) }
        if b.count >= 42, ascii(b, 0, 4) == "fLaC" { return flac(b) }
        return container(b).map { AudioInfo(format: $0) }
    }

    /// The formats whose length needs decoding, by their first bytes.
    static func container(_ b: [UInt8]) -> Format? {
        if b.count >= 12, ascii(b, 4, 4) == "ftyp" { return .m4a }                              // M4A, MP4, MOV, 3GP
        if b.count >= 3, ascii(b, 0, 3) == "ID3" { return .mp3 }
        if b.count >= 4, b[0] == 0xFF, b[1] & 0xE0 == 0xE0 { return b[1] & 0x06 == 0 ? .aac : .mp3 }   // a frame: ADTS or MPEG audio
        if b.count >= 4, ascii(b, 0, 4) == "OggS" { return .ogg }
        if b.count >= 4, ascii(b, 0, 4) == "caff" { return .caf }
        if b.count >= 12, ascii(b, 0, 4) == "FORM", ["AIFF", "AIFC"].contains(ascii(b, 8, 4)) { return .aiff }
        if b.count >= 5, ascii(b, 0, 5) == "#!AMR" { return .amr }
        if b.count >= 4, b[0] == 0x1A, b[1] == 0x45, b[2] == 0xDF, b[3] == 0xA3 { return .webm }
        return nil
    }

    // RIFF chunks: "fmt " gives the rate, channels and bits; "data" gives the length.
    private static func wav(_ data: Data) -> AudioInfo? {
        let b = [UInt8](data)
        var i = 12
        var rate = 0, channels = 0, blockAlign = 0
        var dataBytes: Int?
        while i + 8 <= b.count {
            let id = ascii(b, i, 4)
            let size = Int(u32le(b, i + 4))
            let body = i + 8
            if id == "fmt ", body + 16 <= b.count {
                channels = Int(u16le(b, body + 2))
                rate = Int(u32le(b, body + 4))
                blockAlign = Int(u16le(b, body + 12))
            } else if id == "data" {
                dataBytes = min(size, b.count - body)      // a recorder that never fixed the header writes 0 or 0xFFFFFFFF
                if size == 0 || size == Int(UInt32.max) { dataBytes = b.count - body }
                break
            }
            i = body + size + (size & 1)
        }
        guard rate > 0, channels > 0, blockAlign > 0, let bytes = dataBytes else { return nil }
        return AudioInfo(format: .wav, sampleRate: rate, channels: channels, seconds: Double(bytes / blockAlign) / Double(rate))
    }

    // STREAMINFO, the first metadata block: 20 bits rate, 3 bits channels-1, 5 bits bits-1, 36 bits total samples.
    private static func flac(_ b: [UInt8]) -> AudioInfo? {
        let s = 8                                         // "fLaC" + 4-byte block header
        guard b[4] & 0x7F == 0 else { return nil }        // the first block must be STREAMINFO
        let rate = (Int(b[s + 10]) << 12) | (Int(b[s + 11]) << 4) | (Int(b[s + 12]) >> 4)
        let channels = ((Int(b[s + 12]) >> 1) & 0x07) + 1
        let total = (Int(b[s + 13]) & 0x0F) << 32 | Int(b[s + 14]) << 24 | Int(b[s + 15]) << 16 | Int(b[s + 16]) << 8 | Int(b[s + 17])
        guard rate > 0 else { return nil }
        return AudioInfo(format: .flac, sampleRate: rate, channels: channels, seconds: Double(total) / Double(rate))
    }

    private static func ascii(_ b: [UInt8], _ at: Int, _ n: Int) -> String {
        guard at + n <= b.count else { return "" }
        return String(decoding: b[at..<at + n], as: UTF8.self)
    }

    private static func u16le(_ b: [UInt8], _ i: Int) -> UInt16 { UInt16(b[i]) | UInt16(b[i + 1]) << 8 }
    private static func u32le(_ b: [UInt8], _ i: Int) -> UInt32 {
        UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24
    }
}

/// A WAV file in memory: test fixtures and the demo server.
public enum WAV {
    public static func make(seconds: Double, rate: Int = 4000, tone: Double = 50) -> Data {
        let n = Int(seconds * Double(rate))
        var samples = [Int16](repeating: 0, count: n)
        for i in 0..<n {
            let t = Double(i) / Double(rate)
            let beat = t.truncatingRemainder(dividingBy: 0.85) < 0.08 ? 1.0 : 0.02
            samples[i] = Int16(12000 * beat * sin(2 * .pi * tone * t))
        }
        var d = Data("RIFF".utf8)
        d.append(le32(UInt32(36 + n * 2)))
        d.append(Data("WAVEfmt ".utf8))
        d.append(le32(16)); d.append(le16(1)); d.append(le16(1)); d.append(le32(UInt32(rate)))
        d.append(le32(UInt32(rate * 2))); d.append(le16(2)); d.append(le16(16))
        d.append(Data("data".utf8)); d.append(le32(UInt32(n * 2)))
        samples.withUnsafeBufferPointer { d.append(Data(buffer: $0)) }
        return d
    }

    private static func le16(_ v: UInt16) -> Data { Data([UInt8(v & 0xFF), UInt8(v >> 8)]) }
    private static func le32(_ v: UInt32) -> Data { Data((0..<4).map { UInt8((v >> (8 * $0)) & 0xFF) }) }
}
