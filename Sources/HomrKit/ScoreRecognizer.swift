// Swift interface of the homr C++ port. Based on homr (https://github.com/liebharc/homr),
// licensed under AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
import CoreGraphics
import Foundation
import HomrCore
import PDFKit

public enum ScoreRecognizerError: Error, Sendable {
    /// The page has no staff, e.g. a title page.
    case noStaff
    case failed(String)
}

public enum ScoreRecognizer {
    /// Folder with the .onnx models. Call once before recognize.
    public static func configure(modelDirectory: URL) {
        homr_set_model_directory(modelDirectory.path)
    }

    /// Recognizes one page and returns MusicXML. Slow (seconds): call it off the main thread.
    public static func recognize(_ image: CGImage) throws -> String {
        let width = image.width, height = image.height
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 255, count: bytesPerRow * height)
        let drawn: Bool = pixels.withUnsafeMutableBytes { buffer in
            guard let ctx = CGContext(
                data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                bytesPerRow: bytesPerRow, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
            ) else { return false }
            // Transparent areas become white paper
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw ScoreRecognizerError.failed("Cannot draw the image") }
        var noStaff: Int32 = 0
        var error: UnsafeMutablePointer<CChar>?
        let result = pixels.withUnsafeBufferPointer { buffer in
            homr_recognize(buffer.baseAddress, Int32(width), Int32(height), Int32(bytesPerRow), 0, &noStaff, &error)
        }
        if let result {
            defer { homr_free(result) }
            return String(cString: result)
        }
        let message = error.map { String(cString: $0) } ?? "unknown error"
        if let error { homr_free(error) }
        throw noStaff != 0 ? ScoreRecognizerError.noStaff : ScoreRecognizerError.failed(message)
    }

    /// Renders the pages of a PDF on white paper, at 300 dpi like homr.
    public static func renderPDF(at url: URL, dpi: CGFloat = 300, maxPages: Int = 20) -> [CGImage] {
        guard let document = PDFDocument(url: url) else { return [] }
        var images: [CGImage] = []
        for index in 0..<min(document.pageCount, maxPages) {
            guard let page = document.page(at: index) else { continue }
            let box = page.bounds(for: .mediaBox)
            let scale = dpi / 72
            let width = Int((box.width * scale).rounded()), height = Int((box.height * scale).rounded())
            guard width > 0, height > 0,
                  let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { continue }
            ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.scaleBy(x: scale, y: scale)
            page.draw(with: .mediaBox, to: ctx)
            if let image = ctx.makeImage() { images.append(image) }
        }
        return images
    }
}
