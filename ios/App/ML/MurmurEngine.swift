import CardioCore
import CoreML
import Foundation

struct PointAnalysis {
    let score: PointScore
    /// Relative model attention over the recording, 0...1 per bin.
    let attention: [Double]
}

/// Runs the trained network on the device. There is no fallback: without a model the app gives no result at all.
actor MurmurEngine {
    enum Failure: LocalizedError {
        case modelMissing, badOutput

        var errorDescription: String? {
            switch self {
            case .modelMissing: return "В этой сборке нет обученной модели. Анализ невозможен."
            case .badOutput: return "Модель вернула неожиданный результат."
            }
        }
    }

    static let shared = MurmurEngine()
    static let attentionBins = 120

    private var loaded: (model: MLModel, meta: ModelMetadata)?

    static var isModelBundled: Bool {
        Bundle.main.url(forResource: "CardioModel", withExtension: "mlmodelc") != nil
            && Bundle.main.url(forResource: "metadata", withExtension: "json") != nil
    }

    func metadata() throws -> ModelMetadata { try load().meta }

    private func load() throws -> (model: MLModel, meta: ModelMetadata) {
        if let loaded { return loaded }
        guard let modelURL = Bundle.main.url(forResource: "CardioModel", withExtension: "mlmodelc"),
              let metaURL = Bundle.main.url(forResource: "metadata", withExtension: "json") else { throw Failure.modelMissing }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly // full float32 precision; the network is small enough
        let pair = (model: try MLModel(contentsOf: modelURL, configuration: config), meta: try ModelMetadata.load(from: metaURL))
        loaded = pair
        return pair
    }

    func analyze(_ signal: [Float]) throws -> PointAnalysis {
        let (model, meta) = try load()
        let windows = Windowing.windows(signal, window: meta.window, hop: meta.hop)
        let starts = Windowing.starts(length: max(signal.count, meta.window), window: meta.window, hop: meta.hop)
        let total = Double(max(signal.count, meta.window))
        var scores: [PointScore] = []
        var sum = [Double](repeating: 0, count: Self.attentionBins)
        var hits = [Double](repeating: 0, count: Self.attentionBins)

        for (window, start) in zip(windows, starts) {
            let input = try MLMultiArray(shape: [1, NSNumber(value: meta.window)], dataType: .float32)
            input.withUnsafeMutableBytes { raw, _ in
                window.withUnsafeBytes { raw.copyMemory(from: $0) }
            }
            let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["wave": input]))
            guard let murmur = out.featureValue(for: "murmur")?.multiArrayValue, murmur.count == 3,
                  let abnormal = out.featureValue(for: "abnormal")?.multiArrayValue, abnormal.count == 1,
                  let attention = out.featureValue(for: "attention")?.multiArrayValue, attention.count > 0 else { throw Failure.badOutput }
            let score = PointScore(present: murmur[1].doubleValue, unknown: murmur[2].doubleValue, abnormal: abnormal[0].doubleValue)
            guard score.present.isFinite, score.unknown.isFinite, score.abnormal.isFinite else { throw Failure.badOutput }
            scores.append(score)
            for k in 0..<attention.count {
                let time = Double(start) + (Double(k) + 0.5) / Double(attention.count) * Double(meta.window)
                let bin = min(Self.attentionBins - 1, Int(time / total * Double(Self.attentionBins)))
                sum[bin] += attention[k].doubleValue
                hits[bin] += 1
            }
        }
        guard let score = PointScore.average(scores) else { throw Failure.badOutput }
        var map = zip(sum, hits).map { $1 > 0 ? $0 / $1 : 0 }
        for i in map.indices where hits[i] == 0 && i > 0 { map[i] = map[i - 1] }
        let peak = map.max() ?? 0
        return PointAnalysis(score: score, attention: peak > 0 ? map.map { $0 / peak } : map)
    }
}
