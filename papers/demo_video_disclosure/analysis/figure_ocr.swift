// macOS Vision 프레임워크로 그림 비트맵의 글자를 읽는다(판독 보조용, 결과는 .scratch에만 둔다).
// 사용: swift ocr.swift <png> ...   출력: 파일, 글자, 상자 중심 x, y(0-1, 아래가 0)
import Foundation
import Vision
import AppKit

for path in CommandLine.arguments.dropFirst() {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("FAIL\t\(path)"); continue
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(cgImage: cg, options: [:])
    try? handler.perform([req])
    for obs in (req.results ?? []) {
        guard let top = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox
        print(String(format: "%@\t%@\t%.3f\t%.3f\t%.3f", (path as NSString).lastPathComponent, top.string, b.midX, b.midY, b.width))
    }
}
