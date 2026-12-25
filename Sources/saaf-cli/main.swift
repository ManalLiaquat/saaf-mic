import AVFoundation
import CoreML
import Foundation
import SaafCore

// Developer tool: offline processing, benchmarks and end-to-end checks of the same code the app runs.
func fail(_ s: String) -> Never { FileHandle.standardError.write(Data((s + "\n").utf8)); exit(1) }

func readWav(_ path: String) throws -> [Float] {
    let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    guard f.processingFormat.sampleRate == 48000 else { fail("\(path): needs 48 kHz") }
    let b = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
    try f.read(into: b)
    return Array(UnsafeBufferPointer(start: b.floatChannelData![0], count: Int(b.frameLength)))
}

func writeWav(_ path: String, _ x: [Float]) throws {
    let fmt = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
    let f = try AVAudioFile(forWriting: URL(fileURLWithPath: path), settings: [
        AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 1,
        AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true])
    let b = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(max(x.count, 1)))!
    b.frameLength = AVAudioFrameCount(x.count)
    x.withUnsafeBufferPointer { b.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
    try f.write(from: b)
}

let a = Array(CommandLine.arguments.dropFirst())
switch a.first {
case "devices":
    for d in HAL.devices() { print("\(d.id)\t\(d.name)\tin \(d.inputs) out \(d.outputs)\(d.isVirtual ? " virtual" : "")") }

case "file" where a.count >= 4:       // file model.mlmodelc in.wav out.wav [strength] ; output is delay compensated
    let dn = try Denoiser(modelURL: URL(fileURLWithPath: a[1]))
    dn.strength = a.count > 4 ? Float(a[4])! : 1
    let x = try readWav(a[2]) + [Float](repeating: 0, count: Denoiser.latency + 960)
    var out = [Float](), o = [Float](repeating: 0, count: 960)
    for i in stride(from: 0, to: x.count - 959, by: 960) {
        x[i..<i + 960].withUnsafeBufferPointer { dn.process($0.baseAddress!, &o) }
        out += o
    }
    try writeWav(a[3], Array(out.dropFirst(Denoiser.latency)))
    if dn.failures > 0 { fail("\(dn.failures) model failures") }

case "bench" where a.count >= 2:      // bench model.mlmodelc [seconds] ; paced like live audio
    let url = URL(fileURLWithPath: a[1]), secs = a.count > 2 ? Double(a[2])! : 10
    for (name, u) in [("Neural Engine", MLComputeUnits.cpuAndNeuralEngine), ("CPU only", .cpuOnly)] {
        let plan = try await Denoiser.computePlan(modelURL: url, units: u)
        let dn = try Denoiser(modelURL: url, units: u)
        let x = (0..<960).map { _ in Float.random(in: -0.1...0.1) }
        var o = x, t = [Double]()
        var c0 = rusage(); getrusage(RUSAGE_SELF, &c0)
        let begin = DispatchTime.now().uptimeNanoseconds
        for i in 0..<Int(secs * 50) {
            let due = begin + UInt64(i) * 20_000_000, now = DispatchTime.now().uptimeNanoseconds
            if due > now { usleep(UInt32((due - now) / 1000)) }
            let s = DispatchTime.now().uptimeNanoseconds
            dn.process(x, &o)
            t.append(Double(DispatchTime.now().uptimeNanoseconds - s) / 1e6)
        }
        var c1 = rusage(); getrusage(RUSAGE_SELF, &c1)
        func cpu(_ r: rusage) -> Double { Double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) + Double(r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6 }
        t.sort()
        print(String(format: "%@: median %.2f ms, p99 %.2f ms, max %.2f ms per 20 ms block; CPU %.1f%% of one core; plan %@; failures %d",
                     name, t[t.count / 2], t[t.count * 99 / 100], t.last!, (cpu(c1) - cpu(c0)) / secs * 100, "\(plan)", dn.failures))
    }

case "live" where a.count >= 5:       // live model.mlmodelc inUID outUID seconds [prefix] ; prefix: also save the app's 5 s test recording
    let ds = HAL.devices()
    guard let i = ds.first(where: { $0.id == a[2] }), let o = ds.first(where: { $0.id == a[3] }) else { fail("no such device") }
    let e = try LiveEngine(modelURL: URL(fileURLWithPath: a[1]))
    try e.start(input: i, output: o)
    if a.count > 5 {
        e.record(seconds: 5) { dry, clean in
            try? writeWav(a[5] + "_original.wav", dry); try? writeWav(a[5] + "_cleaned.wav", clean)
            print("saved the test recording")
        }
    }
    for _ in 0..<Int(a[4])! {
        RunLoop.main.run(until: .now + 1)
        let s = e.stats()
        print(String(format: "in %.4f out %.4f | %.2f ms (worst %.2f) | latency %.0f ms | frames %d glitches %d failures %d snr %.0f",
                     s.inputPeak, s.outputPeak, s.frameMs, s.worstMs, s.latencyMs, s.frames, s.glitches, s.modelFailures, s.snr))
        fflush(stdout)
    }
    e.stop()

default: fail("usage: saaf-cli devices | file MODEL IN OUT [STRENGTH] | bench MODEL [SECONDS] | live MODEL IN_UID OUT_UID SECONDS [TAKE_PREFIX]")
}
