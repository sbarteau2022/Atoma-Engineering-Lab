// Provenance: written in this repository for packet SV-7b, 2026-12-15 (ONE_MIND.md §8.4.9). Run by run.sh beside it.
// SHA-256 with the CPU's instructions and the AES-GCM tag, through CryptoKit, over the last <bytes> of a file.
import Foundation
import CryptoKit
let a = [UInt8](FileManager.default.contents(atPath: CommandLine.arguments[1])!)
let snap = Int(CommandLine.arguments[2])!, iters = 15
let d = Data(a[(a.count - snap)...]); let key = SymmetricKey(size: .bits256)
func med(_ name: String, _ f: () -> Void) { f(); var t: [Double] = []
  for _ in 0..<iters { let s = DispatchTime.now().uptimeNanoseconds; f(); t.append(Double(DispatchTime.now().uptimeNanoseconds - s)/1e6) }
  t.sort(); print(String(format: "%@ %.2f ms  %.1f GB/s", name, t[iters/2], Double(snap)/t[iters/2]/1e6)) }
func par(_ f: @escaping (Data) -> Void) { let k = 4, n = d.count / k
  DispatchQueue.concurrentPerform(iterations: k) { i in f(d[(d.startIndex + i*n)..<(i == k-1 ? d.endIndex : d.startIndex + (i+1)*n)]) } }
let nonce = AES.GCM.Nonce()
med("sha256 cpu instructions, 1 thread ") { _ = SHA256.hash(data: d) }
med("sha256 cpu instructions, 4 blocks ") { par { _ = SHA256.hash(data: $0) } }
med("aes-gcm tag only (GMAC), 1 thread ") { _ = try! AES.GCM.seal(Data(), using: key, nonce: nonce, authenticating: d) }
med("aes-gcm tag only (GMAC), 4 blocks ") { par { _ = try! AES.GCM.seal(Data(), using: key, nonce: nonce, authenticating: $0) } }
