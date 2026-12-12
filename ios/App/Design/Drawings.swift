import AuscultKit
import SwiftUI

/// The chest from the front with the four auscultation points (the person's right side is on the left), as in the mockup.
struct ChestDiagram: View {
    var done: Set<Site> = []
    var width: CGFloat = 170

    static let points: [Site: CGPoint] = [.AV: CGPoint(x: 92, y: 72), .PV: CGPoint(x: 128, y: 72), .TV: CGPoint(x: 119, y: 118), .MV: CGPoint(x: 148, y: 134)]

    var body: some View {
        let k = width / 220
        ZStack(alignment: .topLeading) {
            Canvas { ctx, _ in
                func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * k, y: y * k) }
                let soft = Palette.ink
                var neck = Path()
                neck.move(to: p(94, 8)); neck.addLine(to: p(94, 28)); neck.move(to: p(126, 8)); neck.addLine(to: p(126, 28))
                ctx.stroke(neck, with: .color(soft.opacity(0.18)), lineWidth: 1.5)
                var body = Path()
                body.move(to: p(44, 56))
                body.addCurve(to: p(94, 28), control1: p(50, 40), control2: p(76, 32))
                body.addCurve(to: p(126, 28), control1: p(102, 35), control2: p(118, 35))
                body.addCurve(to: p(176, 56), control1: p(144, 32), control2: p(170, 40))
                body.addLine(to: p(186, 196)); body.addLine(to: p(34, 196)); body.closeSubpath()
                ctx.fill(body, with: .linearGradient(Gradient(colors: [Color(hex: 0xE3EAF3), Color(hex: 0xF3F6FA)]), startPoint: p(110, 0), endPoint: p(110, 200)))
                ctx.stroke(body, with: .color(soft.opacity(0.16)), lineWidth: 1.5)
                var collar = Path()
                collar.move(to: p(66, 48)); collar.addQuadCurve(to: p(104, 50), control: p(86, 56))
                collar.move(to: p(116, 50)); collar.addQuadCurve(to: p(154, 48), control: p(134, 56))
                ctx.stroke(collar, with: .color(soft.opacity(0.16)), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
                var sternum = Path()
                sternum.move(to: p(110, 46)); sternum.addLine(to: p(110, 150))
                ctx.stroke(sternum, with: .color(soft.opacity(0.14)), style: StrokeStyle(lineWidth: 5 * k, lineCap: .round))
                var ribs = Path()
                for (a, b, c) in [((70, 92), (104, 98), (90, 102)), ((116, 98), (152, 92), (132, 102)), ((72, 120), (104, 126), (90, 130)), ((116, 126), (150, 120), (132, 130))] {
                    ribs.move(to: p(CGFloat(a.0), CGFloat(a.1))); ribs.addQuadCurve(to: p(CGFloat(b.0), CGFloat(b.1)), control: p(CGFloat(c.0), CGFloat(c.1)))
                }
                ctx.stroke(ribs, with: .color(soft.opacity(0.07)), lineWidth: 1.5)
            }
            ForEach(Site.allCases) { site in
                let on = done.contains(site)
                let c = Self.points[site]!
                ZStack {
                    if on { Circle().stroke(Palette.brand.opacity(0.18), lineWidth: 5 * k).frame(width: 34 * k, height: 34 * k) }
                    Circle().fill(on ? Palette.brand : Palette.card).frame(width: 22 * k, height: 22 * k)
                    Circle().stroke(on ? Palette.brand : Palette.ink.opacity(0.35), style: StrokeStyle(lineWidth: 1.5, dash: on ? [] : [3, 2.5]))
                        .frame(width: 22 * k, height: 22 * k)
                    Text("\(site.number)").font(Typo.mono(11 * k)).foregroundStyle(on ? .white : Palette.ink.opacity(0.6))
                }
                .position(x: c.x * k, y: c.y * k)
            }
        }
        .frame(width: width, height: width * 200 / 220)
        .accessibilityElement()
        .accessibilityLabel(L("Схема груди: {0} из 4 точек с записью", done.count))
    }
}

/// A recording as bars of loudness. Highlighted: where the children's model listened most closely, but only between the heart tones
/// (a murmur), never the tones themselves.
struct Waveform: View {
    let envelope: [Double]
    var attention: [Double] = []
    var murmur = false
    var height: CGFloat = 44

    var body: some View {
        Canvas { ctx, size in
            let n = 120
            let bw = size.width / CGFloat(n) * 0.6, step = size.width / CGFloat(n)
            for i in 0..<n {
                let lo = i * envelope.count / n, hi = max(lo + 1, (i + 1) * envelope.count / n)
                let v = envelope.isEmpty ? 0.05 : envelope[lo..<min(hi, envelope.count)].max() ?? 0
                let h = max(3, CGFloat(v) * size.height)
                let frac = Double(i) / Double(n)
                let a = attention.isEmpty ? 0 : attention[min(attention.count - 1, Int(frac * Double(attention.count)))]
                let hot = murmur && a > 0.5 && v < 0.6            // loud peaks are tones; the quieter sound between them is the murmur
                let rect = CGRect(x: CGFloat(i) * step, y: (size.height - h) / 2, width: bw, height: h)
                ctx.fill(Path(roundedRect: rect, cornerRadius: bw / 2), with: .color(hot ? Palette.signs : Palette.ink4))
            }
        }
        .frame(height: height)
        .accessibilityHidden(true)
    }
}

/// The scale under a child's verdict: green part up to the threshold, orange after it, the mark where the score sits.
struct VerdictScale: View {
    let score: Double
    let threshold: Double
    let color: Color
    var markBorder: Color = Palette.card

    var body: some View {
        VStack(spacing: 6) {
            GeometryReader { g in
                let w = g.size.width
                ZStack(alignment: .leading) {
                    HStack(spacing: 0) {
                        Rectangle().fill(Palette.ok.opacity(0.35)).frame(width: w * threshold)
                        Rectangle().fill(Palette.signs.opacity(0.38))
                    }
                    .frame(height: 8).clipShape(Capsule())
                    Rectangle().fill(Palette.ink3).frame(width: 2, height: 16).offset(x: w * threshold - 1)
                    Circle().fill(color).frame(width: 18, height: 18).overlay(Circle().stroke(markBorder, lineWidth: 3))
                        .shadow(color: .black.opacity(0.18), radius: 3, y: 2)
                        .offset(x: min(max(w * score - 9, -2), w - 16))
                }
                .frame(height: 18)
            }
            .frame(height: 18)
            HStack {
                Text(L("признаков нет"))
                Spacer()
                Text(L("есть признаки"))
            }
            .font(Typo.sans(11, relativeTo: .caption2)).foregroundStyle(Palette.ink3)
        }
        .accessibilityElement()
        .accessibilityLabel(L("Оценка модели {0} из 100, порог {1}", Int(score * 100), Int(threshold * 100)))
    }
}

/// Text from the assistant: paragraphs, **bold** and numbered lists, as Claude writes them.
struct RichText: View {
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                if let n = block.number {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text("\(n).").font(Typo.sans(16, .semibold)).foregroundStyle(Palette.brand)
                        Text(inline(block.text)).font(Typo.body).foregroundStyle(Palette.ink).fixedSize(horizontal: false, vertical: true)
                    }
                } else {
                    Text(inline(block.text)).font(Typo.body).foregroundStyle(Palette.ink).fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .textSelection(.enabled)
    }

    private struct Block { var number: Int?; var text: String }

    private var blocks: [Block] {
        text.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }.map { line in
            if let dot = line.firstIndex(of: "."), let n = Int(line[..<dot]), n < 100 {
                return Block(number: n, text: String(line[line.index(after: dot)...]).trimmingCharacters(in: .whitespaces))
            }
            if line.hasPrefix("- ") || line.hasPrefix("• ") { return Block(number: nil, text: "•  " + String(line.dropFirst(2))) }
            return Block(number: nil, text: line)
        }
    }

    private func inline(_ s: String) -> AttributedString {
        (try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(s)
    }
}
