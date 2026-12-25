import SaafCore
import SwiftUI

@main
struct SaafMicApp: App {
    @NSApplicationDelegateAdaptor(Delegate.self) var delegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        Window("Saaf Mic", id: "main") {
            MainView(m: model)
                .onAppear { let m = model; delegate.quit = { m.shutDown() } }
        }
        .windowResizability(.contentSize)

        MenuBarExtra {
            MenuContent(m: model)
        } label: {
            Image(systemName: model.phase == .on ? (model.bypass ? "mic" : "waveform.badge.mic") : "mic.slash")
        }
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    var quit: () -> Void = {}
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }   // lives on in the menu bar
    func applicationWillTerminate(_ notification: Notification) { quit() }
}

struct MenuContent: View {
    @ObservedObject var m: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button(m.isOn ? "Turn Off" : "Turn On") { m.toggle() }.disabled(m.phase == .loading)
        Toggle("Send Original Sound", isOn: $m.bypass).disabled(!m.isOn)
        Divider()
        Button("Open Saaf Mic") { openWindow(id: "main"); NSApp.activate() }
        Button("Quit") { NSApp.terminate(nil) }.keyboardShortcut("q")
    }
}
