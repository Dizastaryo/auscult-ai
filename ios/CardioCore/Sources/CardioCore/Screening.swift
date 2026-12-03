import Foundation

/// Subset of `metadata.json` written by `cardio.export`.
public struct ModelMetadata: Codable, Sendable {
    public struct Thresholds: Codable, Sendable {
        public let present: Double
        public let unknown: Double
        public init(present: Double, unknown: Double) {
            self.present = present
            self.unknown = unknown
        }
    }

    public let version: String
    public let sampleRate: Int
    public let window: Int
    public let hop: Int
    public let sos: [[Double]]
    public let thresholds: Thresholds

    enum CodingKeys: String, CodingKey {
        case version, window, hop, sos, thresholds
        case sampleRate = "sample_rate"
    }

    public static func load(from url: URL) throws -> ModelMetadata {
        try JSONDecoder().decode(ModelMetadata.self, from: Data(contentsOf: url))
    }
}

public struct PointScore: Codable, Sendable, Equatable {
    public let present: Double
    public let unknown: Double
    public let abnormal: Double
    public init(present: Double, unknown: Double, abnormal: Double) {
        self.present = present
        self.unknown = unknown
        self.abnormal = abnormal
    }

    /// Mean over windows: the order of operations used when the thresholds were tuned.
    public static func average(_ scores: [PointScore]) -> PointScore? {
        guard !scores.isEmpty else { return nil }
        let n = Double(scores.count)
        return PointScore(present: scores.reduce(0) { $0 + $1.present } / n,
                          unknown: scores.reduce(0) { $0 + $1.unknown } / n,
                          abnormal: scores.reduce(0) { $0 + $1.abnormal } / n)
    }
}

public enum Verdict: String, Codable, Sendable {
    case murmur, noMurmur, uncertain
}

public struct Conclusion: Sendable, Equatable {
    public let verdict: Verdict
    public let score: PointScore
}

public enum Screening {
    /// Port of metrics.patient_table + metrics.decide.
    public static func conclude(_ points: [PointScore], thresholds: ModelMetadata.Thresholds) -> Conclusion? {
        guard let mean = PointScore.average(points), let peak = points.map(\.present).max() else { return nil }
        let score = PointScore(present: peak, unknown: mean.unknown, abnormal: mean.abnormal)
        let verdict: Verdict
        if score.present >= thresholds.present {
            verdict = .murmur
        } else if score.unknown >= thresholds.unknown {
            verdict = .uncertain
        } else {
            verdict = .noMurmur
        }
        return Conclusion(verdict: verdict, score: score)
    }
}
