import AVFoundation
import AppKit
import SaafCore
import SwiftUI

/// Changes 20 times a second, so it is separate from AppModel: only the small views that show it redraw.
@MainActor
final class Meter: ObservableObject {
    @Published var stats = LiveEngine.Stats()
    var trace = [SIMD2<Float>](repeating: .zero, count: 150)      // (original, sent) peaks
    func clear() { trace = .init(repeating: .zero, count: trace.count); stats = .init() }
}

@MainActor
final class AppModel: ObservableObject {
    enum Phase: Equatable { case loading, off, starting, on, problem(String) }

    @Published var phase: Phase = .loading
    @Published var inputs = [AudioDevice]()
    @Published var outputs = [AudioDevice]()
    @Published var inputUID: String { didSet { save("input", inputUID); if inputUID != oldValue { restart() } } }
    @Published var outputUID: String { didSet { save("output", outputUID); if outputUID != oldValue { restart() } } }
    @Published var strength: Double { didSet { save("strength", strength); engine?.strength = Float(strength) } }
    @Published var lowCut: Bool { didSet { save("lowCut", lowCut); engine?.lowCut = lowCut } }
    @Published var bypass = false { didSet { engine?.bypass = bypass } }
    let meter = Meter()
    @Published var processor = ""
    @Published var recording = false
    @Published var takeReady = false
    @Published var playing: Playing? = nil
    enum Playing { case original, cleaned }

    private var wanted: Bool { didSet { save("on", wanted) } }
    private var engine: LiveEngine?
    private let control = DispatchQueue(label: "saaf.control")
    private var listener: HAL.Listener?, timer: Timer?, player: AVAudioPlayer?
    private var takes: (Data, Data)?
    private var generation = 0

    var isOn: Bool { phase == .on || phase == .starting }
    var hasVirtualMic: Bool { outputs.contains(where: \.isLoopback) }
    var output: AudioDevice? { outputs.first { $0.id == outputUID } }

    init() {
        let d = UserDefaults.standard
        d.register(defaults: ["strength": 0.85, "lowCut": true, "on": true])
        strength = d.double(forKey: "strength"); lowCut = d.bool(forKey: "lowCut"); wanted = d.bool(forKey: "on")
        inputUID = d.string(forKey: "input") ?? ""; outputUID = d.string(forKey: "output") ?? ""
        refreshDevices()
        listener = HAL.Listener { [weak self] in MainActor.assumeIsolated { self?.devicesChanged() } }
        load()
        timer = .scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.tick() } }
    }

    private func save(_ k: String, _ v: Any) { UserDefaults.standard.set(v, forKey: k) }

    private func load() {
        guard let url = Bundle.main.url(forResource: "DeepFilterNet3Stream", withExtension: "mlmodelc") else {
            phase = .problem("The noise model is missing from the app. Rebuild it with scripts/build-app.sh."); return
        }
        control.async {
            let r = Result { try LiveEngine(modelURL: url) }
            DispatchQueue.main.async {
                switch r {
                case .success(let e):
                    self.engine = e
                    e.strength = Float(self.strength); e.lowCut = self.lowCut; e.bypass = self.bypass
                    e.onDeviceChanged = { [weak self = self] in MainActor.assumeIsolated { self?.restart() } }
                    self.phase = .off
                    if self.wanted { self.turnOn() }
                case .failure(let x): self.phase = .problem("The noise model could not be loaded: \(x.localizedDescription)")
                }
            }
        }
        Task.detached {
            let plan = (try? await Denoiser.computePlan(modelURL: url)) ?? [:]
            let top = plan.max { $0.value < $1.value }?.key ?? "CPU"
            await MainActor.run { self.processor = top }
        }
    }

    // MARK: devices

    private func refreshDevices() {
        let all = HAL.devices()
        outputs = all.filter { $0.outputs > 0 }
        if !outputs.contains(where: { $0.id == outputUID }) {
            if let b = outputs.first(where: \.isLoopback) { outputUID = b.id }
        }
        inputs = all.filter { $0.inputs > 0 && !$0.isLoopback }
        if inputUID.isEmpty {
            let def = HAL.defaultInputUID()
            inputUID = (inputs.first { $0.id == def } ?? inputs.first { !$0.isVirtual } ?? inputs.first)?.id ?? ""
        }
    }

    private func devicesChanged() {
        let hadIn = inputs.contains { $0.id == inputUID }, hadOut = output != nil
        refreshDevices()
        let hasIn = inputs.contains { $0.id == inputUID }, hasOut = output != nil
        if wanted, engine != nil, hadIn != hasIn || hadOut != hasOut { restart() }
    }

    // MARK: on / off

    func toggle() { isOn ? turnOff() : turnOn() }

    func turnOff() {
        wanted = false; generation += 1
        phase = .off; recording = false
        let e = engine
        control.async { e?.stop() }
        meter.clear()
    }

    private func restart() { if engine != nil, wanted { turnOn() } }

    func turnOn() {
        guard engine != nil else { return }
        wanted = true; generation += 1; recording = false
        let g = generation
        phase = .starting
        AVCaptureDevice.requestAccess(for: .audio) { ok in
            DispatchQueue.main.async {
                guard g == self.generation else { return }
                ok ? self.begin(g) : self.halt("Saaf Mic has no microphone access. Turn it on in System Settings › Privacy & Security › Microphone.")
            }
        }
    }

    private func halt(_ why: String) {
        phase = .problem(why)
        let e = engine
        control.async { e?.stop() }
    }

    private func begin(_ g: Int) {
        guard let e = engine else { return }
        guard let i = inputs.first(where: { $0.id == inputUID }) else { return halt("The chosen microphone is not connected. It starts again when you plug it in.") }
        guard let o = output else { return halt("No virtual microphone found. Install BlackHole 2ch, then choose it below.") }
        control.async {
            let r = Result { try e.start(input: i, output: o) }
            DispatchQueue.main.async {
                guard g == self.generation else { return }
                switch r {
                case .success: self.phase = .on
                case .failure(let x): self.phase = .problem(x.localizedDescription)
                }
            }
        }
    }

    private func tick() {
        guard phase == .on, let e = engine else { return }
        guard NSApp.windows.contains(where: { $0.title == "Saaf Mic" && $0.occlusionState.contains(.visible) }) else { return }
        let s = e.stats()
        meter.trace.removeFirst(); meter.trace.append([s.inputPeak, s.outputPeak])
        meter.stats = s
    }

    // MARK: listen test

    func recordTake() {
        guard phase == .on, let e = engine else { return }
        player?.stop(); playing = nil; recording = true; takeReady = false
        let g = generation
        e.record(seconds: 5) { dry, clean in
            MainActor.assumeIsolated {
                guard g == self.generation else { return }
                self.recording = false
                self.takes = (Self.wav(dry), Self.wav(clean))
                self.takeReady = true
            }
        }
    }

    func play(_ p: Playing) {
        guard let t = takes else { return }
        let at = player?.isPlaying == true ? player!.currentTime : 0      // switch between the two mid-sentence
        player?.stop()
        if playing == p { playing = nil; return }
        player = try? AVAudioPlayer(data: p == .original ? t.0 : t.1)
        player?.currentTime = at
        player?.play(); playing = p
        let mine = player
        DispatchQueue.main.asyncAfter(deadline: .now() + (player?.duration ?? 0) - at + 0.1) {
            if self.player === mine { self.playing = nil }
        }
    }

    private static func wav(_ x: [Float]) -> Data {
        var d = Data()
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: Int) { withUnsafeBytes(of: UInt16(v).littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8)); u32(36 + x.count * 2); d.append(contentsOf: Array("WAVEfmt ".utf8))
        u32(16); u16(1); u16(1); u32(48000); u32(96000); u16(2); u16(16)
        d.append(contentsOf: Array("data".utf8)); u32(x.count * 2)
        for v in x { withUnsafeBytes(of: Int16(max(-1, min(1, v)) * 32767).littleEndian) { d.append(contentsOf: $0) } }
        return d
    }

    func shutDown() { engine?.stop() }
}
