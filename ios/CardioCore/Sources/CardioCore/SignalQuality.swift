import Foundation

public enum QualityIssue: String, Codable, Sendable, CaseIterable {
    case tooShort, clipped, tooQuiet, noHeartbeat
}

public struct HeartRhythm: Sendable, Equatable {
    public let beatsPerMinute: Double
    /// Normalised autocorrelation peak, 0...1.
    public let confidence: Double
}

public struct QualityReport: Sendable, Equatable {
    public let issues: [QualityIssue]
    public let rhythm: HeartRhythm?
    public var isAcceptable: Bool { issues.isEmpty }
}

/// Rule-based gate in front of the model. Limits are engineering defaults, to be calibrated on real phone recordings.
public enum SignalQuality {
    public static let minimumDuration = 10.0
    static let clippingLevel = 0.985
    static let clippingFraction = 0.001
    static let minimumRMS = 1e-5
    static let minimumConfidence = 0.2

    public static func assess(raw: [Double], rawRate: Int, conditioned: [Float], rate: Int) -> QualityReport {
        var issues: [QualityIssue] = []
        if Double(raw.count) / Double(rawRate) < minimumDuration { issues.append(.tooShort) }
        let clipped = raw.lazy.filter { abs($0) >= clippingLevel }.count
        if Double(clipped) > clippingFraction * Double(max(raw.count, 1)) { issues.append(.clipped) }

        let energy = conditioned.reduce(0.0) { $0 + Double($1) * Double($1) }
        let rms = (energy / Double(max(conditioned.count, 1))).squareRoot()
        if rms < minimumRMS {
            issues.append(.tooQuiet)
            return QualityReport(issues: issues, rhythm: nil)
        }
        let rhythm = rhythm(conditioned, rate: rate)
        if (rhythm?.confidence ?? 0) < minimumConfidence { issues.append(.noHeartbeat) }
        return QualityReport(issues: issues, rhythm: rhythm)
    }

    /// Heart rate from the autocorrelation of the amplitude envelope (40...220 bpm).
    public static func rhythm(_ x: [Float], rate: Int) -> HeartRhythm? {
        let step = rate / 100
        guard step > 0 else { return nil }
        var env: [Double] = []
        env.reserveCapacity(x.count / step)
        var i = 0
        while i + step <= x.count {
            var s = 0.0
            for j in i..<(i + step) { s += Double(abs(x[j])) }
            env.append(s / Double(step))
            i += step
        }
        guard env.count > 400 else { return nil }
        // A knock must not outweigh the heartbeat.
        let ceiling = env.sorted()[Int(Double(env.count) * 0.98)]
        env = env.map { min($0, ceiling) }
        // 50 ms smoothing
        let smooth = env.indices.map { k -> Double in
            let lo = max(0, k - 2)
            let hi = min(env.count - 1, k + 2)
            return env[lo...hi].reduce(0, +) / Double(hi - lo + 1)
        }
        let mean = smooth.reduce(0, +) / Double(smooth.count)
        let e = smooth.map { $0 - mean }
        let zero = e.reduce(0) { $0 + $1 * $1 } / Double(e.count)
        guard zero > 0 else { return nil }
        func correlation(_ lag: Int) -> Double {
            var s = 0.0
            for k in 0..<(e.count - lag) { s += e[k] * e[k + lag] }
            return s / Double(e.count - lag) / zero
        }
        let lags = Array(27...150)
        let r = lags.map(correlation)
        guard let peak = r.max(), peak > 0 else { return nil }
        // Multiples of the cycle correlate almost as well: take the earliest local maximum close to the best one.
        for k in 1..<(r.count - 1) where r[k] >= 0.85 * peak && r[k] >= r[k - 1] && r[k] >= r[k + 1] {
            return HeartRhythm(beatsPerMinute: 6000 / Double(lags[k]), confidence: min(1, r[k]))
        }
        return nil
    }
}
