import AVFoundation
import CoreAudio
import Synchronization

public struct EngineError: LocalizedError {
    public let errorDescription: String?
    init(_ s: String) { errorDescription = s }
}

/// Microphone -> 48 kHz mono -> Denoiser -> output device (normally a virtual microphone).
///
///   mic IO thread --Ring--> worker thread (real-time priority) --Ring--> output IO thread
///
/// The IO threads never lock or allocate. The two devices run on different clocks, so the output side
/// resamples by a tiny, slowly varying ratio that holds the second ring at a constant fill.
public final class LiveEngine: @unchecked Sendable {
    public struct Stats: Sendable {
        public init() {}
        public var inputPeak: Float = 0, outputPeak: Float = 0
        public var frameMs: Double = 0, worstMs: Double = 0
        public var glitches = 0, modelFailures = 0, frames = 0
        public var latencyMs: Double = 0
        public var snr: Float = 0
    }

    private let denoiser: Denoiser
    private var inDev: AudioObjectID = 0, outDev: AudioObjectID = 0
    private var inProc: AudioDeviceIOProcID?, outProc: AudioDeviceIOProcID?
    private var rateListeners = [HAL.Listener]()
    private let wake = DispatchSemaphore(value: 0)
    private let finished = DispatchSemaphore(value: 0)
    private let alive = Atomic<Bool>(false)
    public private(set) var running = false

    // controls
    private let strengthBits = Atomic<UInt32>(Float(0.85).bitPattern)
    private let bypassFlag = Atomic<Bool>(false), lowCutFlag = Atomic<Bool>(true)
    public var strength: Float { didSet { strengthBits.store(strength.bitPattern, ordering: .relaxed) } }
    public var bypass = false { didSet { bypassFlag.store(bypass, ordering: .relaxed) } }
    public var lowCut = true { didSet { lowCutFlag.store(lowCut, ordering: .relaxed) } }

    // statistics, guarded by a lock that no IO thread touches
    private let statsLock = Mutex(Stats())
    private let glitchCount = Atomic<Int>(0)

    // optional test recording (worker thread only appends while `recordLeft` > 0)
    private struct Take { var dry = [Float](), clean = [Float](), left = 0, done: (([Float], [Float]) -> Void)? }
    private let take = Mutex(Take())

    /// Called on the main queue when a device's sample rate changes; the owner should restart the engine.
    public var onDeviceChanged: (() -> Void)?

    public init(modelURL: URL) throws {
        denoiser = try Denoiser(modelURL: modelURL)
        strength = 0.85
    }
    deinit { stop() }

    public func stats() -> Stats {
        statsLock.withLock { s in
            var r = s
            r.glitches = glitchCount.load(ordering: .relaxed)
            s.inputPeak = 0; s.outputPeak = 0; s.worstMs = 0      // peaks are "since the last call"
            return r
        }
    }

    /// Records `seconds` of the original and the cleaned microphone, time aligned.
    public func record(seconds: Double, _ done: @escaping ([Float], [Float]) -> Void) {
        take.withLock { $0 = Take(left: Int(seconds * 48000), done: done) }
    }

    public func start(input: AudioDevice, output: AudioDevice) throws {
        stop()
        guard input.id != output.id else { throw EngineError("The microphone and the output must be different devices.") }
        inDev = input.object; outDev = output.object
        let inRate = HAL.sampleRate(inDev), outRate = HAL.sampleRate(outDev)
        guard inRate > 0, outRate > 0 else { throw EngineError("A device is not available.") }

        let inRing = Ring(capacityPowerOf2: 1 << 15), outRing = Ring(capacityPowerOf2: 1 << 14)
        HAL.setBuffer(inDev, 256); HAL.setBuffer(outDev, 256)
        denoiser.reset()
        glitchCount.store(0, ordering: .relaxed)
        statsLock.withLock { $0 = Stats() }

        // --- microphone IO thread
        let mono = UnsafeMutablePointer<Float>.allocate(capacity: 8192)
        let wake = self.wake
        var e = AudioDeviceCreateIOProcIDWithBlock(&inProc, inDev, nil) { _, data, _, _, _ in
            let l = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: data))
            guard l.count > 0, let p = l[0].mData?.assumingMemoryBound(to: Float.self) else { return }
            let ch = Int(l[0].mNumberChannels)
            guard ch > 0 else { return }
            let n = min(Int(l[0].mDataByteSize) / 4 / ch, 8192)
            if ch == 1 { inRing.write(p, n) } else {
                for i in 0..<n { mono[i] = 0.5 * (p[i * ch] + p[i * ch + 1]) }
                inRing.write(mono, n)
            }
            wake.signal()
        }
        guard e == noErr, inProc != nil else { mono.deallocate(); throw EngineError("Could not open \(input.name) (error \(e)).") }
        scratch = mono

        // --- output IO thread
        let play = Playout(ring: outRing, step: 48000 / outRate)
        let glitches = GlitchSink { [unowned self] in _ = glitchCount.wrappingAdd(1, ordering: .relaxed) }
        e = AudioDeviceCreateIOProcIDWithBlock(&outProc, outDev, nil) { _, _, _, data, _ in
            let l = UnsafeMutableAudioBufferListPointer(data)
            guard l.count > 0, let p = l[0].mData?.assumingMemoryBound(to: Float.self) else { return }
            let ch = Int(l[0].mNumberChannels)
            guard ch > 0 else { return }
            if !play.render(p, frames: Int(l[0].mDataByteSize) / 4 / ch, channels: ch) { glitches.hit() }
        }
        guard e == noErr, outProc != nil else { teardown(); throw EngineError("Could not open \(output.name) (error \(e)).") }

        alive.store(true, ordering: .releasing)
        let thread = Thread { [unowned self] in work(inRing, outRing, inRate, play); finished.signal() }
        thread.name = "saaf.denoise"
        thread.qualityOfService = .userInteractive
        thread.start()
        running = true

        let a = AudioDeviceStart(outDev, outProc), b = AudioDeviceStart(inDev, inProc)
        guard a == noErr, b == noErr else {
            stop()
            throw EngineError("Could not start \(a != noErr ? output.name : input.name) (error \(a != noErr ? a : b)).")
        }
        rateListeners = [(inDev, inRate), (outDev, outRate)].map { dev, rate in
            HAL.Listener(dev, kAudioDevicePropertyNominalSampleRate) { [weak self] in
                if HAL.sampleRate(dev) != rate { self?.onDeviceChanged?() }
            }
        }
    }

    private var scratch: UnsafeMutablePointer<Float>?

    public func stop() {
        rateListeners = []
        if running {
            alive.store(false, ordering: .releasing)
            wake.signal()
            finished.wait()
            running = false
        }
        teardown()
        take.withLock { $0 = Take() }
    }

    private func teardown() {
        // AudioDeviceStop returns after the last callback has finished, so the buffers can go afterwards
        if let p = inProc { AudioDeviceStop(inDev, p); AudioDeviceDestroyIOProcID(inDev, p); inProc = nil }
        if let p = outProc { AudioDeviceStop(outDev, p); AudioDeviceDestroyIOProcID(outDev, p); outProc = nil }
        scratch?.deallocate(); scratch = nil
    }

    // MARK: worker

    private func work(_ inRing: Ring, _ outRing: Ring, _ inRate: Double, _ play: Playout) {
        Self.makeRealtime()
        let hop = Denoiser.block
        let mic = MicConverter(ring: inRing, rate: inRate)
        var frame = [Float](repeating: 0, count: hop), out = frame
        var delay = [Float](repeating: 0, count: Denoiser.latency), pos = 0
        var dry = frame
        var hp = HighPass(hz: 80), mix: Float = 0       // mix: 0 = clean, 1 = bypass, ramped to avoid clicks
        var avgMs = 0.0, frames = 0

        while true {
            _ = wake.wait(timeout: .now() + .milliseconds(100))
            guard alive.load(ordering: .acquiring) else { return }
            if inRing.count > Int(inRate / 5) { inRing.skip(inRing.count - Int(inRate / 50)); _ = glitchCount.wrappingAdd(1, ordering: .relaxed) }
            while mic.next(&frame) {
                let t0 = DispatchTime.now().uptimeNanoseconds
                var pkIn: Float = 0, pkOut: Float = 0
                for i in 0..<hop {
                    pkIn = max(pkIn, abs(frame[i]))
                    dry[i] = delay[pos]; delay[pos] = frame[i]; pos = (pos + 1) % delay.count
                }
                if lowCutFlag.load(ordering: .relaxed) { hp.run(&frame) }
                denoiser.strength = Float(bitPattern: strengthBits.load(ordering: .relaxed))
                denoiser.process(frame, &out)
                let clean = out
                let goal: Float = bypassFlag.load(ordering: .relaxed) ? 1 : 0
                for i in 0..<hop {
                    mix += max(-1 / 480, min(1 / 480, goal - mix))
                    out[i] = max(-1, min(1, out[i] + (dry[i] - out[i]) * mix))
                    pkOut = max(pkOut, abs(out[i]))
                }
                outRing.write(out, hop)
                let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                frames += 1
                avgMs = frames == 1 ? ms : avgMs * 0.98 + ms * 0.02
                // a sample waits for its block, the model's lookahead, the ring, and one buffer in each device
                let latency = (Double(Denoiser.latency + hop / 2) + play.averageFill) / 48 + 256 / inRate * 1000 + 256 / 48
                statsLock.withLock { s in
                    s.inputPeak = max(s.inputPeak, pkIn); s.outputPeak = max(s.outputPeak, pkOut)
                    s.frameMs = avgMs; s.worstMs = max(s.worstMs, ms); s.frames = frames
                    s.modelFailures = denoiser.failures; s.latencyMs = latency; s.snr = denoiser.lastSNR
                }
                take.withLock { t in
                    guard t.left > 0 else { return }
                    t.dry += dry; t.clean += clean; t.left -= hop
                    if t.left <= 0, let done = t.done { let (d, c) = (t.dry, t.clean); t = Take(); DispatchQueue.main.async { done(d, c) } }
                }
            }
        }
    }

    /// Ask for the scheduling class Core Audio uses: 20 ms period, up to 5 ms of work.
    private static func makeRealtime() {
        var tb = mach_timebase_info(); mach_timebase_info(&tb)
        let ms = 1e6 * Double(tb.denom) / Double(tb.numer)
        var p = thread_time_constraint_policy(period: UInt32(20 * ms), computation: UInt32(5 * ms), constraint: UInt32(12 * ms), preemptible: 1)
        let n = mach_msg_type_number_t(MemoryLayout<thread_time_constraint_policy>.size / MemoryLayout<integer_t>.size)
        _ = withUnsafeMutablePointer(to: &p) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) {
                thread_policy_set(pthread_mach_thread_np(pthread_self()), thread_policy_flavor_t(THREAD_TIME_CONSTRAINT_POLICY), $0, n)
            }
        }
    }
}

private final class GlitchSink { let hit: () -> Void; init(_ f: @escaping () -> Void) { hit = f } }

/// Reads the clean 48 kHz ring at the output device's own pace.
final class Playout: @unchecked Sendable {
    static let target = 1100.0         // average ring fill to hold; it swings by half a block (480) either way
    private let ring: Ring, step: Double
    private var frac = 0.0, primed = false, fill = target
    private let fillBits = Atomic<UInt64>(Playout.target.bitPattern)
    var averageFill: Double { Double(bitPattern: fillBits.load(ordering: .relaxed)) }

    init(ring: Ring, step: Double) { self.ring = ring; self.step = step }

    /// Returns false when the ring ran dry (an audible gap).
    func render(_ out: UnsafeMutablePointer<Float>, frames: Int, channels: Int) -> Bool {
        let have = ring.count
        let goal = max(Self.target, Double(frames) * step + 840)     // big device buffers need a deeper cushion
        if !primed {
            for i in 0..<frames * channels { out[i] = 0 }
            if Double(have) >= goal + 480 { ring.skip(have - Int(goal + 480)); primed = true; fill = goal }
            return true
        }
        fill += (Double(have) - fill) * 0.005
        fillBits.store(fill.bitPattern, ordering: .relaxed)
        if Double(have) > goal * 4 { ring.skip(have - Int(goal)); fill = goal }      // the output stalled: catch up
        let ratio = step * (1 + max(-0.003, min(0.003, (fill - goal) * 2e-6)))

        let need = Int(frac + ratio * Double(frames)) + 4
        guard ring.count >= need else {
            for i in 0..<frames * channels { out[i] = 0 }
            primed = false
            return false
        }
        var x = frac
        for i in 0..<frames {
            let k = Int(x), t = Float(x - Double(k))
            let a = ring.peek(k), b = ring.peek(k + 1), c = ring.peek(k + 2), d = ring.peek(k + 3)
            let v = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))   // Catmull-Rom
            for ch in 0..<channels { out[i * channels + ch] = v }
            x += ratio
        }
        ring.skip(Int(x)); frac = x - Double(Int(x))
        return true
    }
}

/// Turns whatever rate the microphone runs at into 960-sample blocks at 48 kHz.
final class MicConverter {
    private let ring: Ring, conv: AVAudioConverter?, src: AVAudioPCMBuffer, dst: AVAudioPCMBuffer
    private var queue = [Float]()

    init(ring: Ring, rate: Double) {
        self.ring = ring
        let a = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
        let b = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
        conv = rate == 48000 ? nil : AVAudioConverter(from: a, to: b)
        conv?.primeMethod = .none
        src = AVAudioPCMBuffer(pcmFormat: a, frameCapacity: 1024)!
        dst = AVAudioPCMBuffer(pcmFormat: b, frameCapacity: 8192)!
        queue.reserveCapacity(1 << 14)
    }

    func next(_ frame: inout [Float]) -> Bool {
        let hop = frame.count
        guard let conv else {
            guard ring.count >= hop else { return false }
            return ring.read(&frame, hop) == hop
        }
        while queue.count < hop {
            let n = ring.read(src.floatChannelData![0], 512)
            if n == 0 { return false }
            src.frameLength = AVAudioFrameCount(n)
            var given = false
            conv.convert(to: dst, error: nil) { _, status in
                status.pointee = given ? .noDataNow : .haveData
                defer { given = true }
                return given ? nil : self.src
            }
            queue += UnsafeBufferPointer(start: dst.floatChannelData![0], count: Int(dst.frameLength))
        }
        for i in 0..<hop { frame[i] = queue[i] }
        queue.removeFirst(hop)
        return true
    }
}

/// Second-order Butterworth high-pass.
public struct HighPass {
    private var b0: Float, b1: Float, b2: Float, a1: Float, a2: Float, z1: Float = 0, z2: Float = 0
    public init(hz: Double, rate: Double = 48000) {
        let w = 2 * Double.pi * hz / rate, al = sin(w) / 2.squareRoot(), c = cos(w), a0 = 1 + al
        b0 = Float((1 + c) / 2 / a0); b1 = Float(-(1 + c) / a0); b2 = b0
        a1 = Float(-2 * c / a0); a2 = Float((1 - al) / a0)
    }
    public mutating func run(_ x: inout [Float]) {
        for i in x.indices {
            let v = x[i], y = b0 * v + z1
            z1 = b1 * v - a1 * y + z2; z2 = b2 * v - a2 * y
            x[i] = y
        }
        if abs(z1) < 1e-20 { z1 = 0 }; if abs(z2) < 1e-20 { z2 = 0 }
    }
}
