import XCTest
@testable import CardioCore

private struct Fixture: Decodable {
    struct Case: Decodable {
        let sampleRate: Int
        let input: [Double]
        let output: [Double]
    }
    struct WindowCase: Decodable {
        let length: Int
        let count: Int
    }
    let sos: [[Double]]
    let window: Int
    let hop: Int
    let cases: [Case]
    let windows: [WindowCase]

    static func load() throws -> Fixture {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "dsp", withExtension: "json", subdirectory: "Fixtures"))
        return try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }
}

final class DSPParityTests: XCTestCase {
    func testConditioningMatchesPython() throws {
        let f = try Fixture.load()
        let c = SignalConditioner(sos: f.sos, targetRate: 2000)
        XCTAssertFalse(f.cases.isEmpty)
        for k in f.cases {
            let y = c.condition(k.input, sampleRate: k.sampleRate)
            XCTAssertEqual(y.count, k.output.count, "\(k.sampleRate)")
            for (a, b) in zip(y, k.output) { XCTAssertEqual(Double(a), b, accuracy: 1e-6, "\(k.sampleRate)") }
        }
    }

    func testWindowsMatchPython() throws {
        let f = try Fixture.load()
        for w in f.windows {
            let got = Windowing.windows([Float](repeating: 0, count: w.length), window: f.window, hop: f.hop)
            XCTAssertEqual(got.count, w.count, "\(w.length)")
            XCTAssertTrue(got.allSatisfy { $0.count == f.window })
        }
    }
}

final class ScreeningTests: XCTestCase {
    let thr = ModelMetadata.Thresholds(present: 0.5, unknown: 0.4)

    func testOneLoudPointIsEnough() {
        let r = Screening.conclude([.init(present: 0.1, unknown: 0.1, abnormal: 0), .init(present: 0.6, unknown: 0.1, abnormal: 1)], thresholds: thr)
        XCTAssertEqual(r?.verdict, .murmur)
        XCTAssertEqual(r?.score.abnormal ?? -1, 0.5, accuracy: 1e-9)
    }

    func testPoorQualityIsUncertainNotHealthy() {
        XCTAssertEqual(Screening.conclude([.init(present: 0.2, unknown: 0.7, abnormal: 0)], thresholds: thr)?.verdict, .uncertain)
    }

    func testQuietHeart() {
        XCTAssertEqual(Screening.conclude([.init(present: 0.2, unknown: 0.1, abnormal: 0)], thresholds: thr)?.verdict, .noMurmur)
    }

    func testNoDataGivesNoConclusion() {
        XCTAssertNil(Screening.conclude([], thresholds: thr))
    }
}

final class QualityTests: XCTestCase {
    private func heart(bpm: Double, seconds: Double, rate: Int = 2000) -> [Float] {
        let period = 60 / bpm
        return (0..<Int(seconds * Double(rate))).map { i in
            let t = Double(i) / Double(rate)
            let phase = t.truncatingRemainder(dividingBy: period)
            let s1 = exp(-pow((phase - 0.05) / 0.02, 2))
            let s2 = 0.5 * exp(-pow((phase - 0.36) / 0.015, 2))
            return Float((s1 + s2) * sin(2 * .pi * 60 * t) * 0.1)
        }
    }

    func testHeartRate() throws {
        for bpm in [60.0, 75, 90, 100] {
            let r = try XCTUnwrap(SignalQuality.rhythm(heart(bpm: bpm, seconds: 15), rate: 2000))
            XCTAssertEqual(r.beatsPerMinute, bpm, accuracy: 3)
        }
    }

    func testGoodRecordingPasses() {
        let x = heart(bpm: 70, seconds: 15)
        XCTAssertTrue(SignalQuality.assess(raw: x.map(Double.init), rawRate: 2000, conditioned: x, rate: 2000).isAcceptable)
    }

    func testBadRecordingsAreRejected() {
        var g = SystemRandomNumberGenerator()
        let noise = (0..<30000).map { _ in Float.random(in: -0.1...0.1, using: &g) }
        func issues(_ x: [Float]) -> [QualityIssue] {
            SignalQuality.assess(raw: x.map(Double.init), rawRate: 2000, conditioned: x, rate: 2000).issues
        }
        XCTAssertTrue(issues(noise).contains(.noHeartbeat))
        XCTAssertTrue(issues([Float](repeating: 0, count: 30000)).contains(.tooQuiet))
        XCTAssertTrue(issues(heart(bpm: 70, seconds: 4)).contains(.tooShort))
        XCTAssertTrue(issues([Float](repeating: 1, count: 30000)).contains(.clipped))
    }
}
