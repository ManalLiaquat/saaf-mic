import AppKit
// Draws the app icon: a level trace that goes from noisy to clean.
let out = CommandLine.arguments[1]
for (pt, sc) in [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)] {
    let px = pt * sc, s = CGFloat(px) / 1024
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4,
                               hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let t = NSAffineTransform(); t.scale(by: s); t.concat()
    NSColor(red: 0.09, green: 0.10, blue: 0.11, alpha: 1).setFill()
    NSBezierPath(roundedRect: NSRect(x: 100, y: 100, width: 824, height: 824), xRadius: 186, yRadius: 186).fill()
    let clean: [CGFloat] = [90, 220, 420, 560, 420, 220, 90]
    for (i, h) in clean.enumerated() {
        let x = 217 + CGFloat(i) * 90
        NSColor(white: 1, alpha: 0.2).setFill()
        let n = min(620, h + 170)
        NSBezierPath(roundedRect: NSRect(x: x, y: 512 - n / 2, width: 50, height: n), xRadius: 25, yRadius: 25).fill()
        NSColor(red: 1, green: 0.68, blue: 0.26, alpha: 1).setFill()
        NSBezierPath(roundedRect: NSRect(x: x, y: 512 - h / 2, width: 50, height: h), xRadius: 25, yRadius: 25).fill()
    }
    try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(out)/icon_\(pt)x\(pt)\(sc == 2 ? "@2x" : "").png"))
}
