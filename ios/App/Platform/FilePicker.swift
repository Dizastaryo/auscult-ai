import UIKit
import UniformTypeIdentifiers

/// The Files picker, from UIKit, in copy mode: the system puts the picked files into the app's own tmp folder and hands over those copies.
///
/// Not SwiftUI's .fileImporter: it opens files in place, and for that the system makes the app a File Provider bookmark for its bundle
/// ID. An app signed on the phone (ESign and the like) with a certificate made out to another app ID carries a signature that names
/// that other app: the bookmark does not resolve, and «Открыть» does nothing. The picker stays, nothing reaches the app, and the app
/// cannot even tell. A copy needs no bookmark, so it works under any signature; and the app only sends the bytes to the server, so a
/// copy is all it ever needed.
@MainActor
final class FilePicker: NSObject, UIDocumentPickerDelegate {
    static let shared = FilePicker()
    private var done: (([URL]) -> Void)?

    /// Shows the picker over whatever is on screen: any file (the format, and whether it is a heart at all, are checked later, with words
    /// a person understands), several at once. `done` gets the copies; it is not called if the person closes the picker.
    func present(_ done: @escaping ([URL]) -> Void) {
        guard let top = Self.topController(), !(top is UIDocumentPickerViewController) else { return }
        let picker = UIDocumentPickerViewController(forOpeningContentTypes: [.data], asCopy: true)
        picker.allowsMultipleSelection = true
        picker.shouldShowFileExtensions = true
        picker.delegate = self                      // held weakly by the picker: the shared instance outlives it
        self.done = done
        top.present(picker, animated: true)
    }

    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        let done = self.done
        self.done = nil
        done?(urls)
    }

    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        done = nil
    }

    /// The screen on top: the window's root, or what it presents (a sheet), but not one already on its way out.
    private static func topController() -> UIViewController? {
        let windows = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.flatMap(\.windows)
        var top = (windows.first(where: \.isKeyWindow) ?? windows.first)?.rootViewController
        while let next = top?.presentedViewController, !next.isBeingDismissed { top = next }
        return top
    }
}

/// The picked copies: read in the background (never on the main thread), then deleted, since they live in tmp only to be sent.
enum FileReading {
    static func readAll(_ urls: [URL]) async -> [(name: String, data: Data)] {
        await Task.detached(priority: .userInitiated) { urls.compactMap(read) }.value
    }

    nonisolated static func read(_ url: URL) -> (name: String, data: Data)? {
        defer { try? FileManager.default.removeItem(at: url) }
        guard let data = try? Data(contentsOf: url) else { return nil }
        return (url.lastPathComponent, data)
    }
}
