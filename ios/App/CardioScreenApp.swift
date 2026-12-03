import SwiftData
import SwiftUI

@main
struct CardioScreenApp: App {
    @AppStorage("acceptedDisclaimer") private var accepted = false
    private let store = Result { try Storage.makeContainer() }

    var body: some Scene {
        WindowGroup {
            switch store {
            case .success(let container):
                Group {
                    if accepted { HomeView() } else { DisclaimerView { accepted = true } }
                }
                .tint(Theme.accent)
                .modelContainer(container)
            case .failure(let error):
                ContentUnavailableView("Не удалось открыть хранилище", systemImage: "externaldrive.badge.exclamationmark",
                                       description: Text(error.localizedDescription))
            }
        }
    }
}

enum Theme {
    static let accent = Color(red: 0.07, green: 0.36, blue: 0.55)
    static let alert = Color(red: 0.75, green: 0.16, blue: 0.20)
    static let caution = Color(red: 0.72, green: 0.46, blue: 0.05)
    static let calm = Color(red: 0.10, green: 0.48, blue: 0.40)
}
