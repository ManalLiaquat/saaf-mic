import CoreAudio
import Foundation

public struct AudioDevice: Identifiable, Hashable, Sendable {
    public let id: String          // Core Audio UID, stable across reboots
    public let object: AudioObjectID
    public let name: String
    public let inputs: Int, outputs: Int
    public let transport: UInt32
    public var isVirtual: Bool { transport == kAudioDeviceTransportTypeVirtual }
    /// A device that hands what is played into it to other apps as a microphone.
    public var isLoopback: Bool { inputs > 0 && outputs > 0 && name.localizedCaseInsensitiveContains("blackhole") }
}

public enum HAL {
    static func address(_ s: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal)
        -> AudioObjectPropertyAddress { .init(mSelector: s, mScope: scope, mElement: kAudioObjectPropertyElementMain) }

    static func get<T>(_ o: AudioObjectID, _ s: AudioObjectPropertySelector, _ initial: T) -> T? {
        var a = address(s), v = initial, n = UInt32(MemoryLayout<T>.size)
        return withUnsafeMutablePointer(to: &v) { AudioObjectGetPropertyData(o, &a, 0, nil, &n, $0) } == noErr ? v : nil
    }

    static func string(_ o: AudioObjectID, _ s: AudioObjectPropertySelector) -> String? {
        var a = address(s), v: Unmanaged<CFString>?, n = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard withUnsafeMutablePointer(to: &v, { AudioObjectGetPropertyData(o, &a, 0, nil, &n, $0) }) == noErr else { return nil }
        return v?.takeRetainedValue() as String?
    }

    static func channels(_ o: AudioObjectID, _ scope: AudioObjectPropertyScope) -> Int {
        var a = address(kAudioDevicePropertyStreamConfiguration, scope), n: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(o, &a, 0, nil, &n) == noErr, n > 0 else { return 0 }
        let p = UnsafeMutableRawPointer.allocate(byteCount: Int(n), alignment: 16)
        defer { p.deallocate() }
        guard AudioObjectGetPropertyData(o, &a, 0, nil, &n, p) == noErr else { return 0 }
        return UnsafeMutableAudioBufferListPointer(p.assumingMemoryBound(to: AudioBufferList.self))
            .reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    public static func devices() -> [AudioDevice] {
        var a = address(kAudioHardwarePropertyDevices), n: UInt32 = 0
        let sys = AudioObjectID(kAudioObjectSystemObject)
        guard AudioObjectGetPropertyDataSize(sys, &a, 0, nil, &n) == noErr else { return [] }
        var ids = [AudioObjectID](repeating: 0, count: Int(n) / 4)
        guard AudioObjectGetPropertyData(sys, &a, 0, nil, &n, &ids) == noErr else { return [] }
        return ids.compactMap { (o: AudioObjectID) -> AudioDevice? in
            guard let uid = string(o, kAudioDevicePropertyDeviceUID), let name = string(o, kAudioObjectPropertyName) else { return nil }
            return AudioDevice(id: uid, object: o, name: name,
                               inputs: channels(o, kAudioObjectPropertyScopeInput), outputs: channels(o, kAudioObjectPropertyScopeOutput),
                               transport: get(o, kAudioDevicePropertyTransportType, UInt32(0)) ?? 0)
        }
    }

    public static func defaultInputUID() -> String? {
        guard let o = get(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, AudioObjectID(0)) else { return nil }
        return string(o, kAudioDevicePropertyDeviceUID)
    }

    static func sampleRate(_ o: AudioObjectID) -> Double { get(o, kAudioDevicePropertyNominalSampleRate, Double(0)) ?? 0 }

    static func setBuffer(_ o: AudioObjectID, _ frames: UInt32) {
        var a = address(kAudioDevicePropertyBufferFrameSize), v = frames
        AudioObjectSetPropertyData(o, &a, 0, nil, 4, &v)       // best effort: devices may refuse small buffers
    }

    /// Calls `f` on `queue` whenever `selector` changes on `object`. Keep the token to keep listening.
    public final class Listener {
        private var a: AudioObjectPropertyAddress
        private let o: AudioObjectID, q: DispatchQueue, block: AudioObjectPropertyListenerBlock
        public init(_ o: AudioObjectID = AudioObjectID(kAudioObjectSystemObject),
                    _ s: AudioObjectPropertySelector = kAudioHardwarePropertyDevices, queue: DispatchQueue = .main, _ f: @escaping () -> Void) {
            self.o = o; q = queue; a = HAL.address(s); block = { _, _ in f() }
            AudioObjectAddPropertyListenerBlock(o, &a, q, block)
        }
        deinit { AudioObjectRemovePropertyListenerBlock(o, &a, q, block) }
    }
}
