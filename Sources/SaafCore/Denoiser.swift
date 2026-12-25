import Accelerate
import CoreML
import Foundation

/// Real-time DeepFilterNet3: 48 kHz mono, `block` samples (20 ms) in, `block` out, `latency` samples late.
/// Signal processing follows libDF (Hendrik Schroeter, MIT / Apache-2.0).
/// Not thread safe: call `process` from one thread.
public final class Denoiser {
    public static let block = 960
    /// 480 samples of STFT overlap + 2 frames of model lookahead.
    public static let latency = 480 + 2 * 480

    /// 0...1. Uses the same perceptual curve as the Awaz studio: wet = 1 - (1 - s)^2.
    public var strength: Float = 0.85
    public private(set) var lastSNR: Float = -15
    public private(set) var failures = 0

    static let bins = 481
    static let alpha: Float = 0.99          // exp(-hop / sr / 1 s), rounded like libDF

    private let model: MLModel
    private let erbWidths: [Int]
    private let fwd: vDSP_DFT_Setup, inv: vDSP_DFT_Setup
    private var window = [Float](repeating: 0, count: 960)
    private var analysisMem = [Float](repeating: 0, count: 480)
    private var synthesisMem = [Float](repeating: 0, count: 480)
    private var erbMean = [Float](), unitNorm = [Float]()
    // last 6 noisy spectra, oldest first
    private var specRe = [Float](repeating: 0, count: 6 * 481)
    private var specIm = [Float](repeating: 0, count: 6 * 481)
    private var time = [Float](repeating: 0, count: 960)
    private var ar = [Float](repeating: 0, count: 480), ai = [Float](repeating: 0, count: 480)
    private var br = [Float](repeating: 0, count: 480), bi = [Float](repeating: 0, count: 480)
    private var outRe = [Float](repeating: 0, count: 481), outIm = [Float](repeating: 0, count: 481)

    // Fixed Core ML buffers. The recurrent state ping-pongs between two arrays, so nothing is copied.
    private let erbIn, specIn, mask, coefs, lsnr: MLMultiArray
    private let state: [MLMultiArray]
    private let inputs: [MLDictionaryFeatureProvider]
    private let options: [MLPredictionOptions]
    private var flip = 0

    public init(modelURL: URL, units: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        model = try MLModel(contentsOf: modelURL, configuration: cfg)

        func array(_ s: [Int]) throws -> MLMultiArray {
            let a = try MLMultiArray(shape: s.map { NSNumber(value: $0) }, dataType: .float16)
            memset(a.dataPointer, 0, a.count * 2)
            return a
        }
        erbIn = try array([1, 1, 4, 32]); specIn = try array([1, 2, 8, 96])
        mask = try array([1, 1, 2, 32]); coefs = try array([1, 10, 2, 96]); lsnr = try array([1, 1, 1, 1])
        state = [try array([1, 1280, 1, 1]), try array([1, 1280, 1, 1])]
        var ins = [MLDictionaryFeatureProvider](), opts = [MLPredictionOptions]()
        for i in 0..<2 {
            ins.append(try MLDictionaryFeatureProvider(dictionary: ["erb": erbIn, "spec": specIn, "h": state[i]]))
            let o = MLPredictionOptions()
            o.outputBackings = ["mask": mask, "coefs": coefs, "lsnr": lsnr, "h_out": state[1 - i]]
            opts.append(o)
        }
        inputs = ins; options = opts

        erbWidths = Self.erbFilterbank()
        fwd = vDSP_DFT_zrop_CreateSetup(nil, 960, .FORWARD)!
        inv = vDSP_DFT_zrop_CreateSetup(nil, 960, .INVERSE)!
        for i in 0..<960 {
            let s = sin(0.5 * Double.pi * (Double(i) + 0.5) / 480)
            window[i] = Float(sin(0.5 * Double.pi * s * s))
        }
        reset()
        for _ in 0..<20 { _ = predict() }   // load the network onto the Neural Engine before audio starts
        reset()
    }

    deinit { vDSP_DFT_DestroySetup(fwd); vDSP_DFT_DestroySetup(inv) }

    public func reset() {
        for a in [erbIn, specIn] + state { memset(a.dataPointer, 0, a.count * 2) }
        for i in 0..<480 { analysisMem[i] = 0; synthesisMem[i] = 0 }
        for i in specRe.indices { specRe[i] = 0; specIm[i] = 0 }
        erbMean = (0..<32).map { -60 + Float($0) * (-30 / 31) }
        unitNorm = (0..<96).map { 0.001 + Float($0) * ((0.0001 - 0.001) / 95) }
        flip = 0; failures = 0
    }

    static func erbFilterbank() -> [Int] {
        let q: Float = 9.265, w: Float = 24.7
        let step = q * log1p(Float(24000) / (w * q)) / 32
        var out = [Int](), prev = 0, over = 0
        for i in 1...32 {
            let fb = Int((w * q * (exp(Float(i) * step / q) - 1) / 50).rounded())
            var n = fb - prev - over
            if n < 2 { over = 2 - n; n = 2 } else { over = 0 }
            out.append(n); prev = fb
        }
        out[31] += 1
        out[31] -= out.reduce(0, +) - 481
        return out
    }

    private func predict() -> Bool {
        do {
            _ = try model.prediction(from: inputs[flip], options: options[flip])
            flip = 1 - flip
            return true
        } catch { return false }
    }

    /// `input` and `output` hold `block` samples each and may be the same buffer.
    public func process(_ input: UnsafePointer<Float>, _ output: UnsafeMutablePointer<Float>) {
        analyse(input, 0)
        analyse(input + 480, 1)
        let ok = predict()
        if ok { lastSNR = Float(lsnr.dataPointer.assumingMemoryBound(to: Float16.self)[0]) } else { failures += 1 }
        filter(0, ok); synthesise(output)
        filter(1, ok); synthesise(output + 480)
    }

    /// Spectrum and network features of new frame `f` (0 or 1).
    private func analyse(_ input: UnsafePointer<Float>, _ f: Int) {
        let B = Self.bins
        for i in 0..<480 {
            time[i] = analysisMem[i] * window[i]
            time[480 + i] = input[i] * window[480 + i]
            analysisMem[i] = input[i]
        }
        for i in 0..<480 { ar[i] = time[2 * i]; ai[i] = time[2 * i + 1] }
        vDSP_DFT_Execute(fwd, ar, ai, &br, &bi)
        let e = erbIn.dataPointer.assumingMemoryBound(to: Float16.self)
        let s = specIn.dataPointer.assumingMemoryBound(to: Float16.self)
        if f == 0 {     // make room for both new frames
            specRe.withUnsafeMutableBufferPointer { p in _ = memmove(p.baseAddress!, p.baseAddress! + 2 * B, 4 * B * 4) }
            specIm.withUnsafeMutableBufferPointer { p in _ = memmove(p.baseAddress!, p.baseAddress! + 2 * B, 4 * B * 4) }
            memmove(e, e + 64, 2 * 32 * 2)
            for c in 0..<2 { memmove(s + c * 768, s + c * 768 + 192, 6 * 96 * 2) }
        }
        let n = (4 + f) * B, scale: Float = 0.5 / 960     // vDSP's real DFT is scaled by 2
        for k in 1..<480 { specRe[n + k] = br[k] * scale; specIm[n + k] = bi[k] * scale }
        specRe[n] = br[0] * scale; specIm[n] = 0
        specRe[n + 480] = bi[0] * scale; specIm[n + 480] = 0

        var k = 0
        for b in 0..<32 {
            var p: Float = 0
            for _ in 0..<erbWidths[b] { p += specRe[n + k] * specRe[n + k] + specIm[n + k] * specIm[n + k]; k += 1 }
            let db = 10 * log10(p / Float(erbWidths[b]) + 1e-10)
            erbMean[b] = db * (1 - Self.alpha) + erbMean[b] * Self.alpha
            e[(2 + f) * 32 + b] = Float16((db - erbMean[b]) / 40)
        }
        let at = (6 + f) * 96
        for k in 0..<96 {
            let re = specRe[n + k], im = specIm[n + k]
            // the floor keeps pure digital silence (muted mic) from dividing by a denormal
            unitNorm[k] = max(hypotf(re, im) * (1 - Self.alpha) + unitNorm[k] * Self.alpha, 1e-12)
            let g = 1 / unitNorm[k].squareRoot()
            s[at + k] = Float16(re * g); s[768 + at + k] = Float16(im * g)
        }
    }

    /// Applies the network's result `f` to the spectrum two frames before new frame `f`.
    private func filter(_ f: Int, _ ok: Bool) {
        let B = Self.bins, c = (2 + f) * B
        guard ok else {
            for k in 0..<B { outRe[k] = specRe[c + k]; outIm[k] = specIm[c + k] }
            return
        }
        let s = min(max(strength, 0), 1), dry = (1 - s) * (1 - s), wet = 1 - dry
        let m = mask.dataPointer.assumingMemoryBound(to: Float16.self) + f * 32
        let w = coefs.dataPointer.assumingMemoryBound(to: Float16.self) + f * 96     // [10, 2, 96]
        var k = 0
        for b in 0..<32 {       // above 4.8 kHz: one gain per ERB band
            let g = Float(m[b]) * wet + dry
            for _ in 0..<erbWidths[b] { outRe[k] = specRe[c + k] * g; outIm[k] = specIm[c + k] * g; k += 1 }
        }
        for k in 0..<96 {       // below 4.8 kHz: a complex 5-tap filter over time for every bin
            var re: Float = 0, im: Float = 0
            for t in 0..<5 {
                let xr = specRe[(f + t) * B + k], xi = specIm[(f + t) * B + k]
                let cr = Float(w[2 * t * 192 + k]), ci = Float(w[(2 * t + 1) * 192 + k])
                re += xr * cr - xi * ci; im += xr * ci + xi * cr
            }
            outRe[k] = re * wet + specRe[c + k] * dry
            outIm[k] = im * wet + specIm[c + k] * dry
        }
    }

    private func synthesise(_ output: UnsafeMutablePointer<Float>) {
        ar[0] = outRe[0]; ai[0] = outRe[480]
        for k in 1..<480 { ar[k] = outRe[k]; ai[k] = outIm[k] }
        vDSP_DFT_Execute(inv, ar, ai, &br, &bi)
        for i in 0..<480 { time[2 * i] = br[i]; time[2 * i + 1] = bi[i] }
        for i in 0..<480 {
            output[i] = time[i] * window[i] + synthesisMem[i]
            synthesisMem[i] = time[480 + i] * window[480 + i]
        }
    }

    /// Share of the network's operations that Core ML plans to run on each processor.
    public static func computePlan(modelURL: URL, units: MLComputeUnits = .cpuAndNeuralEngine) async throws -> [String: Int] {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: cfg)
        guard case .program(let p) = plan.modelStructure, let main = p.functions["main"] else { return [:] }
        var out = [String: Int]()
        for op in main.block.operations {
            guard let d = plan.deviceUsage(for: op)?.preferred else { continue }   // constants have none
            switch d {
            case .neuralEngine: out["Neural Engine", default: 0] += 1
            case .gpu: out["GPU", default: 0] += 1
            case .cpu: out["CPU", default: 0] += 1
            @unknown default: break
            }
        }
        return out
    }
}
