import Foundation

/// Port of `ml/cardio/dsp.py`. Must stay numerically identical: see DSPParityTests.
public struct SignalConditioner: Sendable {
    /// Second-order sections `[b0, b1, b2, a0, a1, a2]`, shipped with the model.
    public let sos: [[Double]]
    public let targetRate: Int

    public init(sos: [[Double]], targetRate: Int) {
        self.sos = sos
        self.targetRate = targetRate
    }

    public func condition(_ input: [Double], sampleRate: Int) -> [Float] {
        guard !input.isEmpty else { return [] }
        let mean = input.reduce(0, +) / Double(input.count)
        var y = Self.resample(input.map { $0 - mean }, from: sampleRate, to: targetRate)
        for s in sos { Self.filter(&y, section: s) }
        return y.map { Float($0) }
    }

    /// Transposed direct form II, zero initial state (scipy.signal.sosfilt).
    static func filter(_ x: inout [Double], section s: [Double]) {
        var z1 = 0.0
        var z2 = 0.0
        for i in x.indices {
            let v = x[i]
            let o = s[0] * v + z1
            z1 = s[1] * v - s[4] * o + z2
            z2 = s[2] * v - s[5] * o
            x[i] = o
        }
    }

    /// scipy.signal.resample_poly with its default Kaiser(5.0) window and zero padding.
    static func resample(_ x: [Double], from source: Int, to target: Int) -> [Double] {
        if source == target { return x }
        let g = gcd(source, target)
        let up = target / g
        let down = source / g
        let m = max(up, down)
        let half = 10 * m
        var h = (0...(2 * half)).map { i -> Double in
            let d = Double(i - half)
            let a = Double.pi * d / Double(m)
            let sinc = i == half ? 1.0 : sin(a) / a
            let r = d / Double(half)
            return sinc * besselI0(5.0 * max(0, 1 - r * r).squareRoot())
        }
        let gain = Double(up) / h.reduce(0, +)
        for i in h.indices { h[i] *= gain }

        let count = (x.count * up + down - 1) / down
        var out = [Double](repeating: 0, count: count)
        for n in 0..<count {
            let c = n * down + half
            let first = c - 2 * half
            let lo = first <= 0 ? 0 : (first + up - 1) / up
            let hi = min(x.count - 1, c / up)
            if lo > hi { continue }
            var acc = 0.0
            for j in lo...hi { acc += x[j] * h[c - j * up] }
            out[n] = acc
        }
        return out
    }

    private static func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }

    private static func besselI0(_ x: Double) -> Double {
        var sum = 1.0
        var term = 1.0
        var k = 1.0
        while term > 1e-17 * sum {
            term *= (x / (2 * k)) * (x / (2 * k))
            sum += term
            k += 1
        }
        return sum
    }
}

/// Overlapping windows covering the whole signal; short signals are tiled (dsp.windows).
public enum Windowing {
    public static func starts(length: Int, window: Int, hop: Int) -> [Int] {
        guard length > window else { return [0] }
        var s = Array(stride(from: 0, through: length - window, by: hop))
        if s[s.count - 1] != length - window { s.append(length - window) }
        return s
    }

    public static func windows(_ x: [Float], window: Int, hop: Int) -> [[Float]] {
        guard !x.isEmpty else { return [] }
        var signal = x
        while signal.count < window { signal += x }
        if x.count < window { signal = Array(signal.prefix(window)) }
        return starts(length: signal.count, window: window, hop: hop).map { Array(signal[$0..<($0 + window)]) }
    }
}
