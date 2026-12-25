// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "SaafMic",
    platforms: [.macOS(.v15)],
    targets: [
        .target(name: "SaafCore", swiftSettings: [.swiftLanguageMode(.v5), .unsafeFlags(["-Ounchecked"], .when(configuration: .release))]),
        .executableTarget(name: "SaafMic", dependencies: ["SaafCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(name: "saaf-cli", dependencies: ["SaafCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
