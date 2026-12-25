import Synchronization

/// Lock-free single-producer / single-consumer float ring. Safe to use from Core Audio IO threads.
public final class Ring: @unchecked Sendable {
    private let buf: UnsafeMutablePointer<Float>
    private let mask: Int
    private let head = Atomic<Int>(0)   // written by the producer
    private let tail = Atomic<Int>(0)   // written by the consumer

    public init(capacityPowerOf2 n: Int) {
        precondition(n > 0 && n & (n - 1) == 0)
        buf = .allocate(capacity: n)
        buf.initialize(repeating: 0, count: n)
        mask = n - 1
    }
    deinit { buf.deallocate() }

    public var count: Int { head.load(ordering: .acquiring) - tail.load(ordering: .acquiring) }

    /// Producer. Returns false (and writes nothing) when there is no room.
    @discardableResult
    public func write(_ p: UnsafePointer<Float>, _ n: Int) -> Bool {
        let h = head.load(ordering: .relaxed)
        guard n <= mask + 1 - (h - tail.load(ordering: .acquiring)) else { return false }
        for i in 0..<n { buf[(h + i) & mask] = p[i] }
        head.store(h + n, ordering: .releasing)
        return true
    }

    /// Consumer: look at a sample without taking it. `i` must be below `count`.
    @inline(__always) public func peek(_ i: Int) -> Float { buf[(tail.load(ordering: .relaxed) + i) & mask] }

    /// Consumer: drop samples.
    public func skip(_ n: Int) { tail.store(tail.load(ordering: .relaxed) + n, ordering: .releasing) }

    /// Consumer: take up to `n` samples.
    public func read(_ p: UnsafeMutablePointer<Float>, _ n: Int) -> Int {
        let t = tail.load(ordering: .relaxed)
        let k = min(n, head.load(ordering: .acquiring) - t)
        for i in 0..<k { p[i] = buf[(t + i) & mask] }
        tail.store(t + k, ordering: .releasing)
        return k
    }
}
