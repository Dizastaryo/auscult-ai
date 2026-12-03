// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "CardioCore",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "CardioCore", targets: ["CardioCore"])],
    targets: [
        .target(name: "CardioCore"),
        .testTarget(name: "CardioCoreTests", dependencies: ["CardioCore"], resources: [.copy("Fixtures")])
    ]
)
