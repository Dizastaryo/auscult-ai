// swift-tools-version:5.9
// Everything of the app that is not drawing: talking to the server, login, chat, family, texts, audio files, the doctor's report.
// Builds and tests on any platform (swift test), so the logic is checked without a Mac.
import PackageDescription

let package = Package(
    name: "AuscultKit",
    defaultLocalization: "ru",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "AuscultKit", targets: ["AuscultKit"])],
    targets: [
        .target(name: "AuscultKit"),
        .testTarget(name: "AuscultKitTests", dependencies: ["AuscultKit"], resources: [.copy("Fixtures")]),  // real answers of the server
    ]
)
