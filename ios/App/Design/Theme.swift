import AuscultKit
import SwiftUI

/// The palette of the mark (Tyńda: a white shield on blue): cool light paper, navy ink, one brand colour (the mark's blue),
/// verdict colours reserved for verdicts, red only for "urgent".
enum Palette {
    static let paper = Color(hex: 0xF4F6F9)
    static let paper2 = Color(hex: 0xE8EDF3)
    static let card = Color(hex: 0xFFFFFF)
    static let ink = Color(hex: 0x0F1B2A)
    static let ink2 = Color(hex: 0x0F1B2A).opacity(0.74)
    static let ink3 = Color(hex: 0x0F1B2A).opacity(0.54)
    static let ink4 = Color(hex: 0x0F1B2A).opacity(0.14)
    static let line = Color(hex: 0x0F1B2A).opacity(0.08)
    static let brand = Color(hex: 0x1D5FC2)
    static let brand2 = Color(hex: 0x2F80ED)
    static let brandSoft = Color(hex: 0x1D5FC2).opacity(0.07)
    static let shadow = Color(hex: 0x0F2A4A)          // shadows tinted with the navy of the ink, never brown or pure black
    static let ok = Color(hex: 0x2E7A5F)
    static let unclear = Color(hex: 0x5A6E86)
    static let signs = Color(hex: 0xC4581B)
    static let urgent = Color(hex: 0xD2232A)
    static let wa = Color(hex: 0x1FAF5A)

    static func tone(_ t: Texts.Tone) -> Color {
        switch t {
        case .ok: return ok
        case .unclear: return unclear
        case .signs: return signs
        case .urgent: return urgent
        }
    }
}

extension Color {
    init(hex: UInt32) {
        self.init(red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255, blue: Double(hex & 0xFF) / 255)
    }
}

/// Literata for headings and the verdict, Onest for text (made for Cyrillic), JetBrains Mono for numbers. They follow Dynamic Type.
enum Typo {
    static func serif(_ size: CGFloat, _ weight: Font.Weight = .medium, relativeTo style: Font.TextStyle = .title) -> Font {
        .custom("Literata", size: size, relativeTo: style).weight(weight)
    }
    static func serifItalic(_ size: CGFloat, relativeTo style: Font.TextStyle = .largeTitle) -> Font {
        .custom("Literata-Italic", size: size, relativeTo: style).weight(.medium)
    }
    static func sans(_ size: CGFloat, _ weight: Font.Weight = .regular, relativeTo style: Font.TextStyle = .body) -> Font {
        .custom("Onest", size: size, relativeTo: style).weight(weight)
    }
    static func mono(_ size: CGFloat, _ weight: Font.Weight = .regular, relativeTo style: Font.TextStyle = .body) -> Font {
        .custom("JetBrains Mono", size: size, relativeTo: style).weight(weight)
    }
    static let body = sans(16)
    static let small = sans(13, relativeTo: .footnote)
    static let kicker = sans(12, .medium, relativeTo: .caption)
}

/// The app's mark (Tyńda): a shield, for protection and trust, with a stethoscope inside. Drawn from the approved SVG
/// (макет/logo/index.html, "Белый щит на синем"): inside the app, on light paper, the shield is blue and the stethoscope white.
struct Logo: View {
    var size: CGFloat = 40

    var body: some View {
        Canvas { ctx, s in
            let k = s.width / 100
            func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * k, y: y * k) }
            var shield = Path()
            shield.move(to: p(50, 8))
            shield.addLine(to: p(84, 21))
            shield.addLine(to: p(84, 47))
            shield.addCurve(to: p(50, 93), control1: p(84, 70), control2: p(70, 84))
            shield.addCurve(to: p(16, 47), control1: p(30, 84), control2: p(16, 70))
            shield.addLine(to: p(16, 21))
            shield.closeSubpath()
            ctx.fill(shield, with: .linearGradient(Gradient(colors: [Color(hex: 0x2F80ED), Color(hex: 0x1D4E89)]),
                                                   startPoint: p(50, 8), endPoint: p(50, 93)))
            let white = GraphicsContext.Shading.color(.white)
            let line = StrokeStyle(lineWidth: 4.6 * k, lineCap: .round, lineJoin: .round)
            for x in [37.0, 63.0] {
                ctx.fill(Path(ellipseIn: CGRect(x: (x - 3.6) * k, y: (27 - 3.6) * k, width: 7.2 * k, height: 7.2 * k)), with: white)
            }
            var tubes = Path()
            tubes.move(to: p(37, 30))
            tubes.addCurve(to: p(50, 52), control1: p(35, 44), control2: p(41, 50))
            tubes.addCurve(to: p(63, 30), control1: p(59, 50), control2: p(65, 44))
            tubes.move(to: p(50, 52))
            tubes.addLine(to: p(50, 61))
            tubes.addCurve(to: p(57.5, 70), control1: p(50, 67), control2: p(53, 70))
            ctx.stroke(tubes, with: white, style: line)
            ctx.stroke(Path(ellipseIn: CGRect(x: (64 - 6.8) * k, y: (70 - 6.8) * k, width: 13.6 * k, height: 13.6 * k)), with: white, style: line)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

// ---------- buttons: the whole drawn shape is the tap area

struct FilledButton: ButtonStyle {
    var color: Color = Palette.brand
    var foreground: Color = .white
    var height: CGFloat = 56

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Typo.sans(17, .semibold, relativeTo: .headline))
            .foregroundStyle(foreground)
            .frame(maxWidth: .infinity, minHeight: height)
            .background(color, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).strokeBorder(.white.opacity(0.18), lineWidth: 1).blendMode(.overlay))
            .shadow(color: color.opacity(0.28), radius: 12, y: 8)
            .contentShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
            .opacity(configuration.isPressed ? 0.85 : 1)
            .scaleEffect(configuration.isPressed ? 0.99 : 1)
    }
}

struct GhostButton: ButtonStyle {
    var height: CGFloat = 44
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Typo.sans(15, .medium))
            .lineLimit(1).minimumScaleFactor(0.75)          // «Жүйе туралы» once wrapped onto two lines
            .foregroundStyle(Palette.ink)
            .frame(maxWidth: .infinity, minHeight: height)
            .padding(.horizontal, 12)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Palette.ink4))
            .contentShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .opacity(configuration.isPressed ? 0.7 : 1)
    }
}

struct ChipStyle: ButtonStyle {
    var on = false
    var dashed = false
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Typo.sans(14))
            .foregroundStyle(on ? Palette.paper : Palette.ink)
            .padding(.horizontal, 14)
            .frame(minHeight: 36)
            .background(on ? Palette.ink : Palette.card, in: Capsule())
            .overlay(Capsule().strokeBorder(on ? Palette.ink : Palette.ink4, style: StrokeStyle(lineWidth: 1, dash: dashed ? [4, 3] : [])))
            .contentShape(Capsule())
            .opacity(configuration.isPressed ? 0.7 : 1)
    }
}

struct IconButton: View {
    let symbol: String
    let label: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 19, weight: .medium)).foregroundStyle(Palette.ink)
                .frame(width: 44, height: 44).contentShape(Rectangle())
        }
        .accessibilityLabel(label)
    }
}

// ---------- surfaces

extension View {
    func cardStyle(radius: CGFloat = 22, padding: CGFloat = 16) -> some View {
        self.padding(padding)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .shadow(color: Palette.shadow.opacity(0.07), radius: 12, y: 6)
            .shadow(color: Palette.shadow.opacity(0.05), radius: 1, y: 1)
    }

    func kicker() -> some View {
        self.font(Typo.kicker).textCase(.uppercase).tracking(0.3).foregroundStyle(Palette.ink3)
    }
}

struct Avatar: View {
    let name: String?
    var size: CGFloat = 40
    var relation: String = "self"

    var body: some View {
        let colors: [Color] = relation == "child" ? [Color(hex: 0xD5F1EC), Color(hex: 0xA8DDD4)]
            : relation == "other" ? [Color(hex: 0xF5E7CC), Color(hex: 0xE8CFA0)] : [Color(hex: 0xDCE8F9), Color(hex: 0xB8CFF0)]
        Text(Texts.initial(name))
            .font(size > 60 ? Typo.serif(size * 0.38) : Typo.sans(size * 0.38, .semibold))
            .foregroundStyle(relation == "child" ? Color(hex: 0x0B5E57) : relation == "other" ? Color(hex: 0x6B4A12) : Color(hex: 0x1D4E89))
            .frame(width: size, height: size)
            .background(LinearGradient(colors: colors, startPoint: .topLeading, endPoint: .bottomTrailing), in: Circle())
            .accessibilityHidden(true)
    }
}

struct ModelTag: View {
    let person: Person
    var body: some View {
        Text(person.model)
            .font(Typo.sans(11, .semibold, relativeTo: .caption2))
            .padding(.horizontal, 8).padding(.vertical, 3)
            .foregroundStyle(person.branch == .adult ? Palette.unclear : Palette.brand)
            .background((person.branch == .adult ? Palette.unclear.opacity(0.12) : Palette.brandSoft), in: Capsule())
    }
}

struct QualityTag: View {
    let text: String
    let good: Bool
    var body: some View {
        Text(text)
            .font(Typo.sans(11, .semibold, relativeTo: .caption2))
            .lineLimit(1)
            .padding(.horizontal, 8).padding(.vertical, 3)
            .foregroundStyle(good ? Palette.ok : Palette.signs)
            .background((good ? Palette.ok : Palette.signs).opacity(0.1), in: Capsule())
    }
}

/// A row of a white list (profile, details).
struct ListRow<Trailing: View>: View {
    var icon: String?
    var tint: Color = Palette.ink2
    let title: String
    var subtitle: String?
    @ViewBuilder var trailing: () -> Trailing

    var body: some View {
        HStack(spacing: 12) {
            if let icon {
                Image(systemName: icon).font(.system(size: 16, weight: .medium)).foregroundStyle(tint)
                    .frame(width: 34, height: 34).background(tint == Palette.urgent ? Palette.urgent.opacity(0.08) : Palette.paper2,
                                                             in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(Typo.sans(16)).foregroundStyle(tint == Palette.urgent ? Palette.urgent : Palette.ink)
                if let subtitle { Text(subtitle).font(Typo.small).foregroundStyle(tint == Palette.urgent ? Palette.urgent.opacity(0.7) : Palette.ink3) }
            }
            Spacer(minLength: 8)
            trailing()
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .frame(minHeight: 56)
        .contentShape(Rectangle())
    }
}

struct WhiteList<Content: View>: View {
    @ViewBuilder var content: () -> Content
    var body: some View {
        VStack(spacing: 0) { content() }
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            .shadow(color: Palette.shadow.opacity(0.07), radius: 12, y: 6)
    }
}

struct SectionTitle: View {
    let text: String
    var body: some View {
        Text(text).kicker().padding(.horizontal, 4).frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct Divider1: View {
    var body: some View { Rectangle().fill(Palette.line).frame(height: 1) }
}

// ---------- motion and sheets

extension View {
    /// A bottom sheet as tall as what it holds: measured, not a number, so large text or a long line never cuts the last button.
    /// Only for sheets without their own scrolling.
    func fitSheet(estimate: CGFloat = 320) -> some View {
        modifier(FitSheet(estimate: estimate))
    }

    /// Appears once: rises a little and fades in; with "Reduce Motion" only fades.
    func riseIn(delay: Double = 0) -> some View {
        modifier(RiseIn(delay: delay))
    }

    /// The card a screen grows out of (iOS 18 zoom transition); on iOS 17 nothing changes.
    @ViewBuilder
    func zoomSource(_ id: String, in ns: Namespace.ID?) -> some View {
        if #available(iOS 18.0, *), let ns { matchedTransitionSource(id: id, in: ns) } else { self }
    }

    /// The screen that grows out of the card `id` and shrinks back into it when closed.
    @ViewBuilder
    func zoomFrom(_ id: String, in ns: Namespace.ID?) -> some View {
        if #available(iOS 18.0, *), let ns { navigationTransition(.zoom(sourceID: id, in: ns)) } else { self }
    }
}

private struct FitSheet: ViewModifier {
    let estimate: CGFloat
    @State private var height: CGFloat = 0

    func body(content: Content) -> some View {
        content
            .fixedSize(horizontal: false, vertical: true)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
            .frame(maxHeight: .infinity, alignment: .top)
            .presentationDetents([.height(height > 0 ? height.rounded(.up) : estimate)])
            .presentationDragIndicator(.visible)
    }
}

private struct RiseIn: ViewModifier {
    let delay: Double
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var shown = false

    func body(content: Content) -> some View {
        content
            .opacity(shown ? 1 : 0)
            .offset(y: shown || reduceMotion ? 0 : 12)
            .onAppear {
                guard !shown else { return }
                withAnimation(reduceMotion ? .easeOut(duration: 0.2) : .spring(duration: 0.55).delay(delay)) { shown = true }
            }
    }
}

private struct ZoomNamespaceKey: EnvironmentKey {
    static let defaultValue: Namespace.ID? = nil
}

extension EnvironmentValues {
    /// Shared by the verdict cards in the chat and the result screen they open.
    var zoomNamespace: Namespace.ID? {
        get { self[ZoomNamespaceKey.self] }
        set { self[ZoomNamespaceKey.self] = newValue }
    }
}

/// The shape of a screen that is about to appear: blocks breathe softly where the content will be.
struct SkeletonBlock: View {
    var height: CGFloat
    var radius: CGFloat = 16
    var body: some View {
        RoundedRectangle(cornerRadius: radius, style: .continuous).fill(Palette.ink.opacity(0.06)).frame(height: height)
    }
}

struct Breathing: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dim = false
    func body(content: Content) -> some View {
        content
            .opacity(dim ? 0.45 : 1)
            .onAppear { if !reduceMotion { withAnimation(.easeInOut(duration: 0.9).repeatForever()) { dim = true } } }
            .accessibilityLabel(L("Загрузка"))
    }
}

/// A square box with a tick: the whole row is the tap area.
struct CheckRow<Content: View>: View {
    @Binding var on: Bool
    @ViewBuilder var label: () -> Content

    var body: some View {
        Button { on.toggle() } label: {
            HStack(alignment: .top, spacing: 12) {
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(on ? Palette.brand : Palette.card)
                    .overlay(RoundedRectangle(cornerRadius: 7, style: .continuous).strokeBorder(on ? Palette.brand : Palette.ink.opacity(0.3), lineWidth: 1.5))
                    .overlay { if on { Image(systemName: "checkmark").font(.system(size: 13, weight: .bold)).foregroundStyle(.white) } }
                    .frame(width: 24, height: 24)
                label().frame(maxWidth: .infinity, alignment: .leading)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .sensoryFeedback(.selection, trigger: on)
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}
