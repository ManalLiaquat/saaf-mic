import SaafCore
import SwiftUI

private let amber = Color(red: 1.0, green: 0.68, blue: 0.26)
private let screen = Color(red: 0.09, green: 0.10, blue: 0.11)

struct MainView: View {
    @ObservedObject var m: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            header
            Scope(meter: m.meter, bypass: m.bypass, live: m.phase == .on)
                .frame(height: 132)
            strength
            Divider()
            devices
            Divider()
            listen
            Footer(meter: m.meter, processor: m.processor, live: m.phase == .on)
        }
        .padding(22)
        .frame(width: 440)
    }

    private var header: some View {
        HStack(alignment: .top) {
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.title2.weight(.semibold))
                Text(detail).font(.callout).foregroundStyle(isProblem ? Color.red : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 16)
            Toggle("Noise removal", isOn: Binding(get: { m.isOn }, set: { _ in m.toggle() }))
                .toggleStyle(.switch).controlSize(.large).labelsHidden().tint(amber)
                .disabled(m.phase == .loading)
        }
    }

    private var isProblem: Bool { if case .problem = m.phase { true } else { false } }

    private var title: String {
        switch m.phase {
        case .loading: "Loading the noise model…"
        case .off: "Off"
        case .starting: "Starting…"
        case .on: m.bypass ? "Sending the original sound" : "Removing noise"
        case .problem: "Not running"
        }
    }

    private var detail: String {
        switch m.phase {
        case .loading: "The first start can take a few seconds."
        case .off, .starting: "Meeting apps hear silence from the virtual microphone while this is off."
        case .on:
            if let o = m.output, o.isLoopback { "In Zoom, Meet or Teams, choose “\(o.name)” as the microphone." }
            else { "Playing through \(m.output?.name ?? "the output"). Meeting apps can’t pick this up." }
        case .problem(let s): s
        }
    }

    private var strength: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Strength").font(.headline)
                Spacer()
                Text(m.strength, format: .percent.precision(.fractionLength(0))).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(value: $m.strength, in: 0...1).tint(amber).accessibilityLabel("Strength")
            HStack {
                Toggle("Cut rumble below 80 Hz", isOn: $m.lowCut)
                Spacer()
                Toggle("Send original", isOn: $m.bypass).disabled(!m.isOn)
            }
            .toggleStyle(.checkbox)
        }
    }

    private var devices: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
            GridRow {
                Text("Microphone")
                Picker("Microphone", selection: $m.inputUID) {
                    ForEach(m.inputs) { Text($0.name).tag($0.id) }
                    if !m.inputs.contains(where: { $0.id == m.inputUID }) { Text("Not connected").tag(m.inputUID) }
                }.labelsHidden()
            }
            GridRow {
                Text("Send to")
                Picker("Send to", selection: $m.outputUID) {
                    ForEach(m.outputs) { Text($0.isLoopback ? "\($0.name) (for meetings)" : $0.name).tag($0.id) }
                    if m.output == nil { Text("Choose…").tag(m.outputUID) }
                }.labelsHidden()
            }
            if !m.hasVirtualMic {
                GridRow {
                    Color.clear.gridCellUnsizedAxes([.horizontal, .vertical])
                    Link("Get BlackHole 2ch, the free virtual microphone", destination: URL(string: "https://existential.audio/blackhole/")!)
                }
            }
        }
    }

    private var listen: some View {
        HStack(spacing: 10) {
            Button { m.recordTake() } label: {
                Label(m.recording ? "Recording…" : "Record 5 s test", systemImage: "record.circle")
            }.disabled(m.phase != .on || m.recording)
            Spacer()
            Button { m.play(.original) } label: { Label("Original", systemImage: m.playing == .original ? "stop.fill" : "play.fill") }
                .disabled(!m.takeReady)
            Button { m.play(.cleaned) } label: { Label("Cleaned", systemImage: m.playing == .cleaned ? "stop.fill" : "play.fill") }
                .disabled(!m.takeReady)
        }
    }
}

struct Footer: View {
    @ObservedObject var meter: Meter
    let processor: String, live: Bool

    var body: some View {
        HStack(spacing: 14) {
            Label(processor.isEmpty ? "…" : processor, systemImage: "cpu")
            if live {
                Text("\(meter.stats.frameMs, specifier: "%.1f") of 20 ms used")
                Text(verbatim: "\(Int(meter.stats.latencyMs.rounded())) ms delay")
                Spacer()
                Text("\(meter.stats.glitches) dropouts").foregroundStyle(meter.stats.glitches > 0 ? Color.orange : .secondary)
            }
        }
        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
    }
}

/// Scrolling level trace: what the microphone hears behind what the meeting hears.
struct Scope: View {
    @ObservedObject var meter: Meter
    let bypass: Bool, live: Bool

    var body: some View {
        let trace = meter.trace
        return Canvas { ctx, size in
            let w = size.width / CGFloat(trace.count), mid = size.height / 2
            func h(_ v: Float) -> CGFloat {       // -60...0 dBFS -> 0...full height
                CGFloat(max(0, 1 + 20 * log10(max(v, 1e-6)) / 60)) * (mid - 10)
            }
            var back = Path(), front = Path()
            for (i, v) in trace.enumerated() {
                let x = CGFloat(i) * w, a = max(h(v.x), 0.5), b = max(h(v.y), 0.5)
                back.addRect(CGRect(x: x, y: mid - a, width: w * 0.7, height: 2 * a))
                front.addRect(CGRect(x: x, y: mid - b, width: w * 0.7, height: 2 * b))
            }
            ctx.fill(back, with: .color(.white.opacity(0.24)))
            ctx.fill(front, with: .color(bypass ? .white.opacity(0.6) : amber.opacity(live ? 1 : 0.35)))
        }
        .background(screen)
        .overlay(alignment: .topLeading) {
            HStack(spacing: 12) {
                key(.white.opacity(0.4), "Microphone")
                key(bypass ? .white.opacity(0.7) : amber, "Sent to meeting")
            }.padding(10)
        }
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .accessibilityElement().accessibilityLabel("Level of the microphone and of the cleaned sound")
    }

    private func key(_ c: Color, _ s: String) -> some View {
        HStack(spacing: 5) { Circle().fill(c).frame(width: 7, height: 7); Text(s).font(.caption).foregroundStyle(.white.opacity(0.75)) }
    }
}
