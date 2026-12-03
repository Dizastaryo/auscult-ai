import CardioCore
import Foundation
import SwiftData

enum AuscultationSite: String, Codable, CaseIterable, Identifiable {
    case aortic = "AV", pulmonary = "PV", tricuspid = "TV", mitral = "MV"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .aortic: return "Аортальный клапан"
        case .pulmonary: return "Лёгочный клапан"
        case .tricuspid: return "Трёхстворчатый клапан"
        case .mitral: return "Митральный клапан"
        }
    }

    var placement: String {
        switch self {
        case .aortic: return "Второе межреберье у правого края грудины"
        case .pulmonary: return "Второе межреберье у левого края грудины"
        case .tricuspid: return "Нижний край грудины слева, четвёртое межреберье"
        case .mitral: return "Верхушка сердца: пятое межреберье по левой среднеключичной линии"
        }
    }

    /// Position on the chest drawing (0...1), as seen by a person facing the patient.
    var position: CGPoint {
        switch self {
        case .aortic: return CGPoint(x: 0.43, y: 0.36)
        case .pulmonary: return CGPoint(x: 0.57, y: 0.36)
        case .tricuspid: return CGPoint(x: 0.56, y: 0.60)
        case .mitral: return CGPoint(x: 0.68, y: 0.70)
        }
    }
}

@Model
final class Examination {
    var date: Date
    var label: String
    var verdictRaw: String?
    var present: Double?
    var unknown: Double?
    var abnormal: Double?
    var modelVersion: String?
    @Relationship(deleteRule: .cascade, inverse: \PointRecording.examination) var recordings: [PointRecording]

    init(date: Date = .now, label: String) {
        self.date = date
        self.label = label
        self.recordings = []
    }

    var verdict: Verdict? { verdictRaw.flatMap(Verdict.init(rawValue:)) }

    func recording(at site: AuscultationSite) -> PointRecording? {
        recordings.first { $0.siteRaw == site.rawValue }
    }

    var orderedRecordings: [PointRecording] {
        AuscultationSite.allCases.compactMap(recording(at:))
    }

    func apply(_ c: Conclusion, version: String) {
        verdictRaw = c.verdict.rawValue
        present = c.score.present
        unknown = c.score.unknown
        abnormal = c.score.abnormal
        modelVersion = version
    }
}

@Model
final class PointRecording {
    var siteRaw: String
    /// Conditioned signal, Float32 little endian.
    @Attribute(.externalStorage) var signalData: Data
    var rate: Int
    var heartRate: Double?
    var inputName: String
    var present: Double
    var unknown: Double
    var abnormal: Double
    var attention: [Double]
    var examination: Examination?

    init(site: AuscultationSite, signal: [Float], rate: Int, heartRate: Double?, inputName: String, score: PointScore, attention: [Double]) {
        self.siteRaw = site.rawValue
        self.signalData = signal.withUnsafeBytes { Data($0) }
        self.rate = rate
        self.heartRate = heartRate
        self.inputName = inputName
        self.present = score.present
        self.unknown = score.unknown
        self.abnormal = score.abnormal
        self.attention = attention
    }

    var site: AuscultationSite? { AuscultationSite(rawValue: siteRaw) }
    var score: PointScore { PointScore(present: present, unknown: unknown, abnormal: abnormal) }

    var signal: [Float] {
        var out = [Float](repeating: 0, count: signalData.count / MemoryLayout<Float>.stride)
        _ = out.withUnsafeMutableBytes { signalData.copyBytes(to: $0) }
        return out
    }
}

enum Storage {
    /// Medical data: encrypted while the phone is locked and never copied to a cloud backup.
    static func makeContainer() throws -> ModelContainer {
        var dir = URL.applicationSupportDirectory.appending(path: "Examinations", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                attributes: [.protectionKey: FileProtectionType.complete])
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try dir.setResourceValues(values)
        let config = ModelConfiguration(url: dir.appending(path: "store.sqlite"), cloudKitDatabase: .none)
        return try ModelContainer(for: Examination.self, PointRecording.self, configurations: config)
    }
}
