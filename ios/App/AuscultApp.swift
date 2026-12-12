import AuscultKit
import SwiftUI

@main
struct AuscultApp: App {
    @State private var model: AppModel
    @State private var lock = AppLock()
    @State private var language = LanguageSetting()
    @Environment(\.scenePhase) private var phase

    init() {
        // -mock: the server in memory (previews, screenshots in CI). Never chosen by a person.
        let mock = ProcessInfo.processInfo.arguments.contains("-mock")
        let api: API = mock
            ? API(transport: MockServer(), tokens: MemoryTokenStore(Demo.screen == "login" ? nil : "mock-token"))
            : API(transport: URLSessionTransport(base: { ServerAddress.current }), tokens: KeychainTokenStore())
        _model = State(initialValue: AppModel(api: api))
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .id(language.current)                  // a new language: every screen is built again in it
                .environment(model)
                .environment(lock)
                .environment(language)
                .tint(Palette.brand)
                .preferredColorScheme(.light)
                .task { await model.launch() }
                .onChange(of: phase) { _, now in lock.scene(now) }
        }
    }
}

struct RootView: View {
    @Environment(AppModel.self) private var model
    @Environment(AppLock.self) private var lock
    @Environment(\.scenePhase) private var phase

    var body: some View {
        ZStack {
            Palette.paper.ignoresSafeArea()
            switch model.stage {
            case .launching:
                Logo(size: 56).transition(.opacity)
            case .signedOut:
                LoginFlow().transition(.opacity)
            case .signedIn:
                MainView().transition(.opacity)
            }
            if lock.locked && model.stage == .signedIn { LockView() }
            // with Face ID on, the app switcher shows the mark, not someone's results
            if lock.enabled && phase != .active && model.stage == .signedIn { PrivacyCover() }
        }
        .animation(.easeInOut(duration: 0.3), value: model.stage)
    }
}

private struct PrivacyCover: View {
    var body: some View {
        ZStack {
            Palette.paper.ignoresSafeArea()
            Logo(size: 64)
        }
    }
}


/// Which language the interface speaks. Kazakh by default, Russian if chosen; kept on the phone. The kit reads Lang.current, which is
/// set before the observable value changes, so the rebuilt screens already speak the new language.
@MainActor @Observable
final class LanguageSetting {
    private static let key = "app.language"
    private(set) var current: Language

    init() {
        let saved = UserDefaults.standard.string(forKey: Self.key).flatMap(Language.init(rawValue:)) ?? .kk
        Lang.current = saved
        current = saved
    }

    func choose(_ language: Language) {
        guard language != current else { return }
        Lang.current = language
        UserDefaults.standard.set(language.rawValue, forKey: Self.key)
        current = language
    }
}

/// «Қазақша | Русский»: the same switch on the login screen and in the profile.
struct LanguageSwitch: View {
    @Environment(LanguageSetting.self) private var language

    var body: some View {
        HStack(spacing: 2) {
            ForEach(Language.allCases) { l in
                let on = language.current == l
                Button { language.choose(l) } label: {
                    Text(l.name).font(Typo.sans(13, on ? .semibold : .regular))
                        .foregroundStyle(on ? Palette.paper : Palette.ink2)
                        .padding(.horizontal, 12).frame(minHeight: 32)
                        .background(on ? Palette.ink : .clear, in: Capsule())
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }
        .padding(3)
        .background(Palette.card, in: Capsule())
        .overlay(Capsule().strokeBorder(Palette.ink4))
        .sensoryFeedback(.selection, trigger: language.current)
    }
}
