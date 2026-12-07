import AuscultKit
import SwiftUI

@main
struct AuscultApp: App {
    @State private var model: AppModel
    @State private var lock = AppLock()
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
                .environment(model)
                .environment(lock)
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
