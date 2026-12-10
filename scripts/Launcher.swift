import AppKit
import AVFoundation

final class Launcher: NSObject, NSApplicationDelegate {
    private var child: Process?

    func applicationDidFinishLaunching(_ notification: Notification) {
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized:
            start()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                DispatchQueue.main.async {
                    if granted {
                        self.start()
                    } else {
                        self.accessRequired()
                    }
                }
            }
        default:
            accessRequired()
        }
    }

    private func accessRequired() {
        alert(
            "BlackHole の入力にアクセスできません",
            "システム設定の「プライバシーとセキュリティ」→「マイク」で ZundaAudioMac を許可し、再度開いてください。",
            settings: true
        )
    }

    private func start() {
        let project = Bundle.main.bundleURL.deletingLastPathComponent()
        let python = project.appendingPathComponent(".venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            alert("実行環境が見つかりません", "プロジェクトフォルダを開き、scripts/setup.sh を実行してください。")
            return
        }
        let process = Process()
        process.executableURL = python
        process.currentDirectoryURL = project
        process.arguments = ["-m", "zundaaudiomac.cli", "gui"]
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:\(env["HOME"] ?? "")/.local/bin:\(env["PATH"] ?? "/usr/bin:/bin")"
        process.environment = env
        process.terminationHandler = { _ in
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
        }
        do {
            try process.run()
            child = process
        } catch {
            alert("ZundaAudioMac を開けません", error.localizedDescription)
        }
    }

    private func alert(_ message: String, _ detail: String, settings: Bool = false) {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = message
        alert.informativeText = detail
        alert.addButton(withTitle: settings ? "システム設定を開く" : "閉じる")
        if settings {
            alert.addButton(withTitle: "閉じる")
        }
        let choice = alert.runModal()
        if settings && choice == .alertFirstButtonReturn,
           let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
        NSApp.terminate(nil)
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let child, child.isRunning {
            child.terminate()
        }
    }
}

let app = NSApplication.shared
let launcher = Launcher()
app.setActivationPolicy(.accessory)
app.delegate = launcher
app.run()
