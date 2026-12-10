import AppKit

final class Launcher: NSObject, NSApplicationDelegate {
    private var child: Process?
    func applicationDidFinishLaunching(_ notification: Notification) {
        let project = Bundle.main.bundleURL.deletingLastPathComponent()
        let python = project.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            let alert = NSAlert()
            alert.messageText = "実行環境が見つかりません"
            alert.informativeText = "アプリを ZundaAudioMac プロジェクトフォルダ内に置いてください。"
            alert.runModal()
            NSApp.terminate(nil)
            return
        }
        let process = Process()
        process.executableURL = python
        process.currentDirectoryURL = project
        process.arguments = ["-m", "zundaaudiomac.cli", "file-gui"]
        var environment = ProcessInfo.processInfo.environment
        environment["PATH"] = "/opt/homebrew/bin:" + (environment["PATH"] ?? "/usr/bin:/bin")
        process.environment = environment
        process.terminationHandler = { _ in DispatchQueue.main.async { NSApp.terminate(nil) } }
        do { try process.run(); child = process } catch { NSApp.terminate(nil) }
    }
    func applicationWillTerminate(_ notification: Notification) { if let child, child.isRunning { child.terminate() } }
}
let app = NSApplication.shared
let launcher = Launcher()
app.setActivationPolicy(.accessory)
app.delegate = launcher
app.run()
