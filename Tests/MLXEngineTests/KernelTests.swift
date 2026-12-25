import Foundation
import Metal
import Testing
@testable import MLXEngine

// GPU kernels are checked against straightforward CPU references.

struct RNG {
    var s: UInt64
    mutating func next() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
    mutating func float(_ lo: Float = -1, _ hi: Float = 1) -> Float {
        lo + (hi - lo) * Float(next() % 1_000_000) / 1_000_000
    }
}

func makeBuffer<T>(_ a: [T]) -> MTLBuffer {
    a.withUnsafeBytes { GPU.shared.device.makeBuffer(bytes: $0.baseAddress!, length: max(16, $0.count), options: .storageModeShared)! }
}

func readFloats(_ b: MTLBuffer, _ n: Int) -> [Float] {
    Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: Float.self, capacity: n), count: n))
}

func runGPU(_ body: (MTLComputeCommandEncoder) throws -> Void) rethrows {
    let cb = GPU.shared.queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
    try body(enc)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}

/// Packs unsigned `bits`-wide values little-endian into a byte stream (MLX layout).
func pack(_ q: [Int], bits: Int) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: (q.count * bits + 7) / 8)
    for (i, v) in q.enumerated() {
        for b in 0..<bits where (v >> b) & 1 == 1 {
            let bit = i * bits + b
            out[bit / 8] |= UInt8(1 << (bit % 8))
        }
    }
    return out
}

func bf16(_ f: Float) -> UInt16 { UInt16(f.bitPattern >> 16) }
func fromBF16(_ u: UInt16) -> Float { Float(bitPattern: UInt32(u) << 16) }

struct QuantFixture {
    let linear: Linear
    let dense: [[Float]]          // dequantized reference weights [O][K]
    let bias: [Float]?

    init(O: Int, K: Int, bits: Int, gs: Int, scaleType: DType = .f16, withBias: Bool = false, seed: UInt64 = 7) throws {
        var rng = RNG(s: seed)
        let groups = K / gs
        var q = [Int](), scales = [Float](), biases = [Float]()
        for _ in 0..<(O * K) { q.append(Int(rng.next() % UInt64(1 << bits))) }
        for _ in 0..<(O * groups) {
            scales.append(rng.float(0.001, 0.05))
            biases.append(rng.float(-0.2, 0.2))
        }
        // Round scale/bias to the storage precision so the reference sees the same values.
        func store(_ v: [Float]) -> (MTLBuffer, [Float]) {
            switch scaleType {
            case .bf16:
                let u = v.map(bf16)
                return (makeBuffer(u), u.map(fromBF16))
            case .f32:
                return (makeBuffer(v), v)
            default:
                let h = v.map { Float16($0) }
                return (makeBuffer(h), h.map { Float($0) })
            }
        }
        let (sBuf, sRef) = store(scales)
        let (bBuf, bRef) = store(biases)
        var packed: [UInt8] = []
        for r in 0..<O { packed += pack(Array(q[(r * K)..<((r + 1) * K)]), bits: bits) }
        let wT = Tensor(buffer: makeBuffer(packed), offset: 0, dtype: .u32, shape: [O, K * bits / 32])
        let sT = Tensor(buffer: sBuf, offset: 0, dtype: scaleType, shape: [O, groups])
        let bT = Tensor(buffer: bBuf, offset: 0, dtype: scaleType, shape: [O, groups])
        var biasT: Tensor?
        var biasRef: [Float]?
        if withBias {
            let raw = (0..<O).map { _ in rng.float(-0.5, 0.5) }
            let (buf, ref) = store(raw)
            biasT = Tensor(buffer: buf, offset: 0, dtype: scaleType, shape: [O])
            biasRef = ref
        }
        linear = try Linear(weight: wT, scales: sT, biases: bT, bias: biasT, inDim: K, name: "test")
        var d = [[Float]]()
        for r in 0..<O {
            d.append((0..<K).map { k in
                let g = r * groups + k / gs
                return sRef[g] * Float(q[r * K + k]) + bRef[g]
            })
        }
        dense = d
        bias = biasRef
    }

    func reference(_ x: [Float], T: Int, K: Int) -> [Float] {
        let O = dense.count
        var y = [Float](repeating: 0, count: T * O)
        for t in 0..<T {
            for o in 0..<O {
                var acc: Double = 0
                for k in 0..<K { acc += Double(dense[o][k]) * Double(x[t * K + k]) }
                y[t * O + o] = Float(acc) + (bias?[o] ?? 0)
            }
        }
        return y
    }
}

func assertClose(_ a: [Float], _ b: [Float], tol: Float = 2e-3, _ label: String) {
    #expect(a.count == b.count)
    var worst: Float = 0
    for (x, y) in zip(a, b) {
        let err = abs(x - y) / max(1, abs(y))
        worst = max(worst, err)
    }
    #expect(worst < tol, "\(label): max relative error \(worst)")
}

@Suite("Quantized and dense matmul kernels")
struct MatmulKernelTests {
    @Test(arguments: [2, 3, 4, 5, 6, 8])
    func quantizedMatchesReference(bits: Int) throws {
        let K = 512, O = 40
        for gs in [32, 64, 128] {
            for scaleType in [DType.f16, .bf16] {
                let fx = try QuantFixture(O: O, K: K, bits: bits, gs: gs, scaleType: scaleType)
                // decode (qmv), small batch (qmm / qmvb4), short-prompt tiles (qgemms 8 / 16), prefill tiles (qgemm)
                for T in [1, 2, 3, 4, 5, 8, 9, 15, 16, 17, 33] {
                    var rng = RNG(s: UInt64(T * 31 + bits))
                    let x = (0..<(T * K)).map { _ in rng.float() }
                    let xb = makeBuffer(x)
                    let yb = try GPU.shared.buffer(T * O * 4)
                    runGPU { fx.linear.encode($0, x: xb, xStride: K, y: yb, yStride: O, T: T) }
                    assertClose(readFloats(yb, T * O), fx.reference(x, T: T, K: K),
                                "bits \(bits) gs \(gs) \(scaleType) T \(T)")
                }
            }
        }
    }

    /// Prefill GEMM tiles on long batches: the 32 × 32 tile (few output rows, or T just past a
    /// multiple of 64) and the 64 × 64 tile (many rows), with odd O and K % 64 != 0.
    @Test(arguments: [3, 4, 8])
    func prefillTilesMatchReference(bits: Int) throws {
        // (T, O, K, uses the 64 × 64 tile)
        let shapes = [(64, 41, 1056, false), (128, 41, 544, false), (517, 41, 544, false), (96, 2050, 544, false),
                      (128, 2050, 544, true), (517, 520, 544, true)]
        for (T, O, K, big) in shapes {
            #expect(Linear.useGemm64(T: T, outDim: O) == big, "tile choice T \(T) O \(O)")
            let fx = try QuantFixture(O: O, K: K, bits: bits, gs: 32, seed: UInt64(T + O))
            var rng = RNG(s: UInt64(T * 7 + bits))
            let x = (0..<(T * K)).map { _ in rng.float() }
            let yb = try GPU.shared.buffer(T * O * 4)
            runGPU { fx.linear.encode($0, x: makeBuffer(x), xStride: K, y: yb, yStride: O, T: T) }
            assertClose(readFloats(yb, T * O), fx.reference(x, T: T, K: K), "bits \(bits) T \(T) O \(O) K \(K)")
        }
    }

    /// All prefill tiles (short-prompt 8/16, 32×32, 32×64, 64×64 and 128×64 including edge tiles)
    /// compute every output with the same chain of operations, so a token's output does not depend
    /// on the batch it was computed in.
    @Test func prefillTilesAgreeBitwise() throws {
        let O = 3074, K = 512
        let fx = try QuantFixture(O: O, K: K, bits: 4, gs: 64, seed: 3)
        var rng = RNG(s: 11)
        let x = (0..<(260 * K)).map { _ in rng.float() }
        let xb = makeBuffer(x)
        func run(_ T: Int) throws -> [UInt32] {
            let yb = try GPU.shared.buffer(T * O * 4)
            runGPU { fx.linear.encode($0, x: xb, xStride: K, y: yb, yStride: O, T: T) }
            return readFloats(yb, T * O).map(\.bitPattern)
        }
        #expect(Linear.useGemm128(T: 260, outDim: O) && Linear.useGemm128(T: 256, outDim: O))
        #expect(Linear.useGemm64(T: 128, outDim: O) && !Linear.useGemm128(T: 128, outDim: O))
        #expect(!Linear.useGemm64(T: 96, outDim: O))
        let full = try run(260)
        for T in [9, 16, 33, 96, 128, 256] {
            #expect(try run(T) == Array(full[..<(T * O)]), "T \(T) vs T 260")
        }
    }

    /// Group sizes >= 32 that are not multiples of 32 (e.g. gs = 48) cross group boundaries inside
    /// a 32-element K-tile and must still match the reference in qgemm and qgemm128x64.
    @Test func prefillNonMultipleOf32GroupSizeMatchesReference() throws {
        let K = 192, O = 3072, T = 256
        let fx = try QuantFixture(O: O, K: K, bits: 4, gs: 48, seed: 17)
        #expect(Linear.useGemm128(T: T, outDim: O))
        var rng = RNG(s: 23)
        let x = (0..<(T * K)).map { _ in rng.float() }
        let xb = makeBuffer(x)
        for batch in [33, 128, T] {
            let yb = try GPU.shared.buffer(batch * O * 4)
            runGPU { fx.linear.encode($0, x: xb, xStride: K, y: yb, yStride: O, T: batch) }
            assertClose(readFloats(yb, batch * O), fx.reference(Array(x[..<(batch * K)]), T: batch, K: K),
                        "gs=48 T=\(batch)")
        }
    }

    /// Fused prefill GEMM ([q|k|v] and [gate|up]) agrees bitwise with separate projections across
    /// every tile size (32×32, 32×64, 64×64, 128×64, and edge T).
    @Test func fusedPrefillGemmMatchesSeparateBitwise() throws {
        let K = 256
        let parts = try [(2048, 1), (512, 2), (512, 3)].map {
            try QuantFixture(O: $0.0, K: K, bits: 4, gs: 64, seed: UInt64($0.1))
        }
        let linears = parts.map(\.linear)
        let total = linears.reduce(0) { $0 + $1.outDim }
        var rng = RNG(s: 71)
        let x = (0..<(260 * K)).map { _ in rng.float() }
        let xb = makeBuffer(x)
        for T in [33, 96, 128, 260] {
            #expect(Linear.canFuseGemm(linears, T: T), "canFuseGemm T=\(T)")
            let yf = try GPU.shared.buffer(T * total * 4)
            let ys = try GPU.shared.buffer(T * total * 4)
            runGPU { enc in
                Linear.encodeFusedGemm(enc, linears, x: xb, xStride: K, y: yf, yStride: total, T: T)
                var col = 0
                for p in linears {
                    p.encode(enc, x: xb, xStride: K, y: ys, yOffset: col * 4, yStride: total, T: T)
                    col += p.outDim
                }
            }
            #expect(readFloats(yf, T * total).map(\.bitPattern) == readFloats(ys, T * total).map(\.bitPattern),
                    "fused vs separate prefill T=\(T)")
        }
    }

    /// Low-register 4-bit decode kernel (qmv16, K >= 2048, O >= 2048): single matrix with odd tail
    /// rows, f16/bf16 scales, multiple group sizes, and fused [A|B|C] with bias.
    @Test func qmv16DecodeMatchesReference() throws {
        let K = 2048
        var rng = RNG(s: 83)
        let x = (0..<K).map { _ in rng.float() }
        let xb = makeBuffer(x)
        for (gs, st) in [(32, DType.f16), (64, .bf16), (128, .f16)] {
            let fx = try QuantFixture(O: 2050, K: K, bits: 4, gs: gs, scaleType: st, withBias: true, seed: UInt64(gs))
            #expect(fx.linear.qmv16PSO != nil)
            let yb = try GPU.shared.buffer(2050 * 4)
            runGPU { fx.linear.encode($0, x: xb, xStride: K, y: yb, yStride: 2050, T: 1) }
            assertClose(readFloats(yb, 2050), fx.reference(x, T: 1, K: K), tol: 5e-3, "qmv16 gs=\(gs) \(st)")
        }
        let parts = try [(1024, 1), (512, 2), (512, 3)].map {
            try QuantFixture(O: $0.0, K: K, bits: 4, gs: 64, withBias: true, seed: UInt64(100 + $0.1))
        }
        let yb = try GPU.shared.buffer(2048 * 4)
        runGPU { Linear.encodeFusedDecode($0, parts.map(\.linear), x: xb, y: yb) }
        assertClose(readFloats(yb, 2048), parts.flatMap { $0.reference(x, T: 1, K: K) }, tol: 5e-3, "qmv16 fused bias")
    }

    /// K values that are not a multiple of the 4-bit decode kernel's 1024-wide pass: the 128/256/512
    /// remainders are spread over all lanes, others fall back to a partial pass (Gemma, Qwen2.5).
    @Test(arguments: [1152, 1536, 2304, 2560, 896, 1664, 6912])
    func fourBitDecodeWithPartialPass(K: Int) throws {
        let O = 24
        for gs in [32, 64, 128] where K % gs == 0 {
            let fx = try QuantFixture(O: O, K: K, bits: 4, gs: gs, seed: UInt64(K))
            var rng = RNG(s: UInt64(K))
            let x = (0..<K).map { _ in rng.float() }
            let yb = try GPU.shared.buffer(O * 4)
            runGPU { fx.linear.encode($0, x: makeBuffer(x), xStride: K, y: yb, yStride: O, T: 1) }
            assertClose(readFloats(yb, O), fx.reference(x, T: 1, K: K), "K \(K) gs \(gs)")
        }
    }

    /// y = act(x · Wᵀ) · e (the per-layer input gate of Gemma 4).
    @Test func gatedOutputMatchesReference() throws {
        let O = 40, K = 1536
        let fx = try QuantFixture(O: O, K: K, bits: 4, gs: 64, seed: 21)
        var rng = RNG(s: 6)
        let x = (0..<K).map { _ in rng.float() * 4 }
        let e = (0..<(2 * O)).map { _ in rng.float() }
        let yb = try GPU.shared.buffer(O * 4)
        runGPU { fx.linear.encodeGated($0, x: makeBuffer(x), y: yb, e: makeBuffer(e), eOffset: O * 4, act: 1) }
        let ref = zip(fx.reference(x, T: 1, K: K), e[O...]).map { g, e in 0.5 * g * (1 + tanh(0.7978845608 * (g + 0.044715 * g * g * g))) * e }
        assertClose(readFloats(yb, O), ref, tol: 5e-3, "gated output")
    }

    @Test func fusedDecodeWithBiasMatchesSeparate() throws {
        let K = 256
        let parts = try [(64, 1), (16, 2), (16, 3)].map {
            try QuantFixture(O: $0.0, K: K, bits: 4, gs: 64, withBias: true, seed: UInt64($0.1))
        }
        #expect(Linear.fusable(parts.map(\.linear)))
        var rng = RNG(s: 99)
        let x = (0..<K).map { _ in rng.float() }
        let xb = makeBuffer(x)
        let yb = try GPU.shared.buffer(96 * 4)
        runGPU { Linear.encodeFusedDecode($0, parts.map(\.linear), x: xb, y: yb) }
        let ref = parts.flatMap { $0.reference(x, T: 1, K: K) }
        assertClose(readFloats(yb, 96), ref, "fused q/k/v")
    }

    /// The small-batch 4-bit kernel (qmvx4, T = 2..8 on simdgroup matrices): K with and without a
    /// partial 128-wide block (544, 1056) or 512-wide staging chunk (1152), rows that fill a
    /// threadgroup only partly (40) or end inside a simdgroup (44), strided x / y.
    @Test(arguments: [512, 1152, 544, 1056])
    func smallBatchFourBitMatchesReference(K: Int) throws {
        for (O, gs) in [(40, 64), (44, 32), (40, 128)] where K % gs == 0 {
            for scaleType in [DType.f16, .bf16] {
                let fx = try QuantFixture(O: O, K: K, bits: 4, gs: gs, scaleType: scaleType, seed: UInt64(K + O))
                for T in [2, 3, 4, 5, 8] {
                    #expect(Linear.canFuse([fx.linear], T: T))
                    var rng = RNG(s: UInt64(T * 131 + K))
                    let xStride = K + 4, yStride = O + 3
                    var xs = [Float](repeating: .nan, count: T * xStride)   // padding must not be read
                    var x: [Float] = []
                    for t in 0..<T { for k in 0..<K { let v = rng.float(); xs[t * xStride + k] = v; x.append(v) } }
                    let yb = try GPU.shared.buffer(T * yStride * 4)
                    runGPU { fx.linear.encode($0, x: makeBuffer(xs), xStride: xStride, y: yb, yStride: yStride, T: T) }
                    let y = readFloats(yb, T * yStride)
                    let got = (0..<T).flatMap { t in y[(t * yStride)..<(t * yStride + O)] }
                    assertClose(got, fx.reference(x, T: T, K: K), "K \(K) O \(O) gs \(gs) \(scaleType) T \(T)")
                }
            }
        }
    }

    /// qmvx4 over a fused [A | B | C] layout with per-row bias, as the q/k/v projection uses it.
    @Test func smallBatchFusedWithBiasMatchesSeparate() throws {
        let K = 1152
        let parts = try [(64, 1), (16, 2), (16, 3)].map {
            try QuantFixture(O: $0.0, K: K, bits: 4, gs: 64, withBias: true, seed: UInt64($0.1))
        }
        for T in [2, 7, 8] {
            var rng = RNG(s: UInt64(T))
            let x = (0..<(T * K)).map { _ in rng.float() }
            let yb = try GPU.shared.buffer(T * 96 * 4)
            runGPU { Linear.encodeFusedDecode($0, parts.map(\.linear), x: makeBuffer(x), xStride: K, y: yb, yStride: 96, T: T) }
            let refs = parts.map { $0.reference(x, T: T, K: K) }
            let ref = (0..<T).flatMap { t in refs.flatMap { r in r[(t * r.count / T)..<((t + 1) * r.count / T)] } }
            assertClose(readFloats(yb, T * 96), ref, "fused q/k/v T \(T)")
        }
    }

    @Test func denseHalfMatchesReference() throws {
        let K = 128, O = 24
        var rng = RNG(s: 5)
        let w = (0..<(O * K)).map { _ in Float16(rng.float()) }
        let lin = try Linear(weight: Tensor(buffer: makeBuffer(w), offset: 0, dtype: .f16, shape: [O, K]),
                             scales: nil, biases: nil, bias: nil, inDim: K, name: "dense")
        for T in [1, 3, 40] {
            let x = (0..<(T * K)).map { _ in rng.float() }
            let yb = try GPU.shared.buffer(T * O * 4)
            runGPU { lin.encode($0, x: makeBuffer(x), xStride: K, y: yb, yStride: O, T: T) }
            var ref = [Float](repeating: 0, count: T * O)
            for t in 0..<T { for o in 0..<O { for k in 0..<K { ref[t * O + o] += Float(w[o * K + k]) * x[t * K + k] } } }
            assertClose(readFloats(yb, T * O), ref, "dense T \(T)")
        }
    }

    @Test func quantizedEmbeddingLookup() throws {
        let K = 128, V = 16
        let fx = try QuantFixture(O: V, K: K, bits: 4, gs: 64)
        let ids: [Int32] = [3, 0, 15, 7]
        let out = try GPU.shared.buffer(ids.count * K * 4)
        try runGPU { try fx.linear.encodeLookup($0, ids: makeBuffer(ids), out: out, T: ids.count) }
        let got = readFloats(out, ids.count * K)
        let ref = ids.flatMap { fx.dense[Int($0)] }
        assertClose(got, ref, tol: 1e-5, "embedding")
    }
}

@Suite("GPU token selection")
struct SampleKernelTests {
    /// Runs `sample_token` `draws` times over the same logits and history; returns the drawn tokens
    /// and the final pool size / attempt count.
    /// Token selection as `Transformer.encodeSample` encodes it: `sample_blocks` (block maxima of 256
    /// logits) into `blocks`, then the one-threadgroup `sample_token`.
    func encodeSample(_ enc: MTLComputeCommandEncoder, logits: MTLBuffer, hist: MTLBuffer, state: MTLBuffer, status: MTLBuffer,
                      diag: MTLBuffer, blocks: MTLBuffer, _ sp: SampleParams, threads: Int) throws {
        let n = (Int(sp.V) + 255) / 256
        enc.setComputePipelineState(try GPU.shared.pipeline("sample_blocks"))
        enc.set(logits, 0, 0); enc.params(sp, 4); enc.set(blocks, 0, 6); enc.set(blocks, n * 4, 7)
        enc.dispatchThreadgroups(MTLSize(width: (n + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(try GPU.shared.pipeline("sample_token"))
        enc.set(logits, 0, 0); enc.set(hist, 0, 1); enc.set(state, 0, 2); enc.set(status, 0, 3)
        enc.params(sp, 4)
        enc.set(diag, 0, 5); enc.set(blocks, 0, 6); enc.set(blocks, n * 4, 7)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    func gpuSample(_ logits: [Float], _ params: SamplingParameters, history: [Int32] = [], draws: Int = 1,
                   seed: UInt64 = 1) throws -> (tokens: [Int], pool: Int, attempts: Int) {
        let pso = try GPU.shared.pipeline("sample_token")
        let threads = min(1024, pso.maxTotalThreadsPerThreadgroup) / 32 * 32
        let blocks = try GPU.shared.buffer(2 * ((logits.count + 255) / 256) * 4)
        let hist = try GPU.shared.buffer((history.count + 2) * 4)
        history.withUnsafeBytes { hist.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let state = try GPU.shared.buffer(16)
        state.contents().storeBytes(of: seed, as: UInt64.self)
        state.contents().storeBytes(of: Float(8), toByteOffset: 8, as: Float.self)
        let status = try GPU.shared.buffer((history.count + 2) * 4)
        let diag = try GPU.shared.buffer(32)
        var tokens: [Int] = []
        let pos = max(0, history.count - 1)
        for _ in 0..<draws {
            let lb = makeBuffer(logits)   // the penalty edits logits in place: fresh copy per draw
            var sp = SampleParams(params, vocab: logits.count)
            sp.pos = Int32(pos)
            runGPU { enc in
                try! encodeSample(enc, logits: lb, hist: hist, state: state, status: status, diag: diag, blocks: blocks, sp, threads: threads)
            }
            #expect(status.contents().load(fromByteOffset: (pos + 1) * 4, as: Int32.self) == 0, "status")
            tokens.append(Int(hist.contents().load(fromByteOffset: (pos + 1) * 4, as: Int32.self)))
        }
        let d = diag.contents().bindMemory(to: Int32.self, capacity: 2)
        return (tokens, Int(d[0]), Int(d[1]))
    }

    /// Peaked logits with a long tail and a few exact ties, like a language model's.
    func testLogits(_ V: Int, seed: UInt64 = 3) -> [Float] {
        var rng = RNG(s: seed)
        var l = (0..<V).map { _ in -12 + 6 * rng.float() }
        for i in stride(from: 0, to: V, by: 97) { l[i] += 8 + 4 * rng.float() }
        l[5] = 7.25; l[777] = 7.25; l[V - 1] = 7.25
        return l
    }

    @Test func greedyMatchesCPUArgmaxIncludingTiesAndPenalty() throws {
        var params = SamplingParameters()
        params.temperature = 0
        for V in [1000, 32768, 151936] {
            var l = testLogits(V)
            l[300] = 30; l[9] = 30   // tie at the max: the lowest index wins
            params.repetitionPenalty = 1
            #expect(try gpuSample(l, params).tokens == [9])
            // Penalising token 9 (recent) hands the win to 300.
            params.repetitionPenalty = 1.3
            params.repetitionWindow = 64
            let history: [Int32] = [1, 2, 9, 9, 4]
            let cpu = { () -> Int in
                let p = UnsafeMutablePointer<Float>.allocate(capacity: V); p.initialize(from: l, count: V)
                var s = Sampler(params: params, rng: XorShift(seed: 1))
                return s.sample(p, count: V, recent: history.map { Int($0) }.suffix(64))
            }()
            #expect(cpu == 300)
            #expect(try gpuSample(l, params, history: history).tokens == [cpu])
        }
    }

    @Test func nonFiniteLogitsAreReported() throws {
        var l = testLogits(4096)
        l[7] = .infinity
        let hist = try GPU.shared.buffer(64), state = try GPU.shared.buffer(16), status = try GPU.shared.buffer(64), diag = try GPU.shared.buffer(32)
        let blocks = try GPU.shared.buffer(2 * ((l.count + 255) / 256) * 4)
        var sp = SampleParams(SamplingParameters(), vocab: l.count)
        sp.pos = 0
        let lb = makeBuffer(l)
        runGPU { enc in
            try! encodeSample(enc, logits: lb, hist: hist, state: state, status: status, diag: diag, blocks: blocks, sp, threads: 256)
        }
        #expect(status.contents().load(fromByteOffset: 4, as: Int32.self) == 1)
        #expect(hist.contents().load(fromByteOffset: 4, as: Int32.self) == 0, "a valid id is left for the queued next step")
    }

    /// The GPU draws follow the CPU sampler's distribution: same support (top-k, min-p and top-p
    /// cuts) and matching frequencies.
    @Test(arguments: [(40, Float(0.95), Float(0)), (0, Float(1), Float(0)), (200, Float(0.8), Float(0.05)), (5, Float(1), Float(0))])
    func sampledDistributionMatchesCPU(topK: Int, topP: Float, minP: Float) throws {
        var params = SamplingParameters()
        params.temperature = 0.9
        params.topK = topK; params.topP = topP; params.minP = minP
        params.repetitionPenalty = 1.1
        let V = 32768
        let l = testLogits(V, seed: 11)
        let history: [Int32] = (0..<40).map { Int32($0 * 97) }   // penalise some of the peaks
        let p = UnsafeMutablePointer<Float>.allocate(capacity: V); p.initialize(from: l, count: V)
        var s = Sampler(params: params, rng: XorShift(seed: 1))
        let distOpt = s.distribution(p, count: V, recent: history.map { Int($0) }.suffix(64))
        let dist = try #require(distOpt)
        let cpu = Dictionary(uniqueKeysWithValues: dist.map { ($0.id, $0.p) })
        let draws = 3000
        let r = try gpuSample(l, params, history: history, draws: draws)
        #expect(r.pool >= dist.count && r.pool <= 1024, "pool \(r.pool) after \(r.attempts) attempts")
        var freq: [Int: Int] = [:]
        for t in r.tokens { freq[t, default: 0] += 1 }
        for (t, n) in freq { #expect(cpu[t] != nil, "token \(t) drawn \(n) times is outside the CPU distribution") }
        for (t, pr) in cpu where pr > 0.01 {
            let f = Float(freq[t] ?? 0) / Float(draws)
            let sigma = (pr * (1 - pr) / Float(draws)).squareRoot()
            #expect(abs(f - pr) < 4.5 * sigma + 0.002, "token \(t): p \(pr) drawn \(f)")
        }
    }

    @Test func hugeTopKIsCappedWithoutExtraPasses() throws {
        var params = SamplingParameters()
        params.temperature = 1; params.topK = 5000; params.topP = 1; params.repetitionPenalty = 1
        let r = try gpuSample(testLogits(40000), params, draws: 5)
        #expect(r.pool >= 1024 && r.pool <= 1024 * 2, "pool \(r.pool)")
        #expect(r.attempts <= 12, "attempts \(r.attempts)")
    }

    @Test func tiesAtTheTopAndTinyVocabularies() throws {
        var params = SamplingParameters()
        params.temperature = 1; params.topK = 3; params.topP = 1; params.repetitionPenalty = 1
        // 2000 logits tied at the max: the top 3 are the three lowest ids, drawn with equal probability.
        let l = [Float](repeating: 1, count: 2000)
        let r = try gpuSample(l, params, draws: 60)
        #expect(Set(r.tokens) == [0, 1, 2], "\(Set(r.tokens))")
        #expect(r.attempts < 40, "attempts \(r.attempts)")
        // Fewer logits than k.
        params.topK = 40
        let small: [Float] = [0.5, 2, -1]
        let r2 = try gpuSample(small, params, draws: 200)
        #expect(Set(r2.tokens).isSubset(of: [0, 1, 2]))
        #expect(r2.tokens.filter { $0 == 1 }.count > 100)
    }
}

/// Attention kernels (decode, split decode, prefill and flash prefill) against a CPU reference,
/// including Gemma's sliding window and attention-score soft-capping.
@Suite("Attention kernels")
struct AttentionKernelTests {
    struct Case { let D: Int; let window: Int; let softcap: Float; var nH = 4; var nKV = 2 }
    static let cases: [Case] = [
        Case(D: 128, window: 0, softcap: 0), Case(D: 128, window: 20, softcap: 0), Case(D: 128, window: 20, softcap: 5),
        Case(D: 256, window: 0, softcap: 0), Case(D: 256, window: 9, softcap: 5),
        Case(D: 256, window: 0, softcap: 0, nH: 8, nKV: 1),   // split attention in two sub-groups of 4 heads
        Case(D: 512, window: 0, softcap: 0), Case(D: 512, window: 9, softcap: 0),
        Case(D: 512, window: 0, softcap: 0, nH: 8, nKV: 2),   // sub-groups of 2
        Case(D: 128, window: 0, softcap: 0, nH: 10, nKV: 2),  // 5 query heads per KV head (Qwen3 14B)
    ]

    /// CPU attention for queries at positions offset..<offset+T over cache rows 0...pos.
    func reference(q: [Float], k: [Float], v: [Float], D: Int, nH: Int, nKV: Int, maxSeq: Int,
                   offset: Int, T: Int, scale: Float, window: Int, softcap: Float) -> [Float] {
        var out = [Float](repeating: 0, count: T * nH * D)
        for t in 0..<T {
            let pos = offset + t
            let first = window > 0 ? max(0, pos - window + 1) : 0
            for h in 0..<nH {
                let kvh = h / (nH / nKV)
                var s = [Float]()
                for j in first...pos {
                    var d: Float = 0
                    for e in 0..<D { d += q[t * nH * D + h * D + e] * scale * k[(kvh * maxSeq + j) * D + e] }
                    s.append(softcap > 0 ? tanh(d / softcap) * softcap : d)
                }
                let m = s.max()!
                let p = s.map { exp($0 - m) }
                let z = p.reduce(0, +)
                for e in 0..<D {
                    var acc: Float = 0
                    for (i, j) in (first...pos).enumerated() { acc += p[i] * v[(kvh * maxSeq + j) * D + e] }
                    out[t * nH * D + h * D + e] = acc / z
                }
            }
        }
        return out
    }

    /// Decode over a ring cache: 64 rows hold positions 81...100 at row j mod 64, with a window
    /// of 20; the result equals attention over the positions themselves.
    @Test(arguments: [128, 256])
    func decodeOverRingCacheMatchesReference(D: Int) throws {
        let nH = 4, nKV = 2, rows = 64, window = 20, offset = 100, e = D / 32
        var rng = RNG(s: UInt64(D))
        // Logical K/V by position (only the window's positions are ever read).
        let k = (0..<(nKV * (offset + 1) * D)).map { _ in Float(Float16(rng.float())) }
        let v = (0..<(nKV * (offset + 1) * D)).map { _ in Float(Float16(rng.float())) }
        var kc = [Float16](repeating: 9, count: nKV * rows * D), vc = kc   // junk outside the window
        for h in 0..<nKV {
            for j in (offset - window + 1)...offset {
                for d in 0..<D {
                    kc[(h * rows + j % rows) * D + d] = Float16(k[(h * (offset + 1) + j) * D + d])
                    vc[(h * rows + j % rows) * D + d] = Float16(v[(h * (offset + 1) + j) * D + d])
                }
            }
        }
        let q = (0..<(nH * D)).map { _ in rng.float() }
        let scale = 3 / Float(D).squareRoot()
        let ref = reference(q: q, k: k, v: v, D: D, nH: nH, nKV: nKV, maxSeq: offset + 1, offset: offset, T: 1,
                            scale: scale, window: window, softcap: 0)
        let p = AttnParams(D: Int32(D), nH: Int32(nH), nKV: Int32(nKV), qStride: Int32(nH * D), maxSeq: Int32(rows),
                           offset: Int32(offset), scale: scale, outStride: Int32(nH * D), T: 1, window: Int32(window), softcap: 0)
        let sg = e >= 8 ? 16 : 32
        let out = try GPU.shared.buffer(nH * D * 4)
        try runGPU { enc in
            enc.setComputePipelineState(try GPU.shared.pipeline("attention_\(e)_\(sg)"))
            enc.set(makeBuffer(q), 0, 0); enc.set(makeBuffer(kc), 0, 1); enc.set(makeBuffer(vc), 0, 2); enc.set(out, 0, 3); enc.params(p, 4)
            enc.dispatchThreadgroups(MTLSize(width: nH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: sg * 32, height: 1, depth: 1))
        }
        assertClose(readFloats(out, nH * D), ref, "ring decode D=\(D)")
        // Split decode over the same ring.
        let G = nH / nKV, gSub = e <= 4 ? G : min(G, 2)
        let V = Transformer.attnSplitVirtualSG, NSG = Transformer.attnSplitSG
        let part = try GPU.shared.buffer(nH * V * (D + 2) * 4), out2 = try GPU.shared.buffer(nH * D * 4)
        try runGPU { enc in
            enc.setComputePipelineState(try GPU.shared.pipeline("attention_split_\(e)_\(gSub)"))
            enc.set(makeBuffer(q), 0, 0); enc.set(makeBuffer(kc), 0, 1); enc.set(makeBuffer(vc), 0, 2); enc.set(part, 0, 3); enc.params(p, 4)
            enc.dispatchThreadgroups(MTLSize(width: nKV, height: V / NSG, depth: G / gSub), threadsPerThreadgroup: MTLSize(width: NSG * 32, height: 1, depth: 1))
            enc.setComputePipelineState(try GPU.shared.pipeline("attention_combine_\(e)"))
            enc.set(part, 0, 0); enc.set(out2, 0, 1); enc.params(p, 2)
            enc.dispatchThreadgroups(MTLSize(width: nH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        assertClose(readFloats(out2, nH * D), ref, "ring split decode D=\(D)")
    }

    @Test(arguments: cases)
    func kernelsMatchReference(c: Case) throws {
        let D = c.D, nH = c.nH, nKV = c.nKV, maxSeq = 128, e = D / 32
        let cap = c.softcap > 0 ? "_cap" : ""
        var rng = RNG(s: UInt64(D * 31 + c.window))
        let kh = (0..<(nKV * maxSeq * D)).map { _ in Float16(rng.float()) }
        let vh = (0..<(nKV * maxSeq * D)).map { _ in Float16(rng.float()) }
        let kBuf = makeBuffer(kh), vBuf = makeBuffer(vh)
        let k = kh.map { Float($0) }, v = vh.map { Float($0) }
        let scale = 1 / Float(D).squareRoot() * 3   // sharpen so the window and cap matter
        func run(_ name: String, threads: Int, grid: (Int, Int), T: Int, offset: Int, q: [Float]) throws -> [Float] {
            let pso = try GPU.shared.pipeline(name)
            let out = try GPU.shared.buffer(T * nH * D * 4)
            let p = AttnParams(D: Int32(D), nH: Int32(nH), nKV: Int32(nKV), qStride: Int32(nH * D), maxSeq: Int32(maxSeq),
                               offset: Int32(offset), scale: scale, outStride: Int32(nH * D), T: Int32(T),
                               window: Int32(c.window), softcap: c.softcap)
            runGPU { enc in
                enc.setComputePipelineState(pso)
                enc.set(makeBuffer(q), 0, 0); enc.set(kBuf, 0, 1); enc.set(vBuf, 0, 2); enc.set(out, 0, 3)
                enc.params(p, 4)
                enc.dispatchThreadgroups(MTLSize(width: grid.0, height: grid.1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            return readFloats(out, T * nH * D)
        }
        // Decode at a long position (window active).
        let offset = 100
        let q1 = (0..<(nH * D)).map { _ in rng.float() }
        let ref1 = reference(q: q1, k: k, v: v, D: D, nH: nH, nKV: nKV, maxSeq: maxSeq, offset: offset, T: 1, scale: scale, window: c.window, softcap: c.softcap)
        let sg = e >= 16 ? 8 : e >= 8 ? 16 : 32
        let decoded = try run("attention_\(e)_\(sg)\(cap)", threads: sg * 32, grid: (nH, 1), T: 1, offset: offset, q: q1)
        assertClose(decoded, ref1, "decode D=\(D)")
        do {
            // Split decode: attention_split + attention_combine (query-head sub-groups and 2 simdgroups/TG for D >= 256).
            let G = nH / nKV, gSub = e <= 4 ? G : min(G, 2)
            let V = Transformer.attnSplitVirtualSG, NSG = D >= 256 ? 2 : Transformer.attnSplitSG
            let part = try GPU.shared.buffer(nH * V * (D + 2) * 4)
            let out = try GPU.shared.buffer(nH * D * 4)
            let p = AttnParams(D: Int32(D), nH: Int32(nH), nKV: Int32(nKV), qStride: Int32(nH * D), maxSeq: Int32(maxSeq),
                               offset: Int32(offset), scale: scale, outStride: Int32(nH * D), T: 1, window: Int32(c.window), softcap: c.softcap)
            let split = try GPU.shared.pipeline("attention_split_\(e)_\(gSub)\(cap)"), combine = try GPU.shared.pipeline("attention_combine_\(e)")
            runGPU { enc in
                enc.setComputePipelineState(split)
                enc.set(makeBuffer(q1), 0, 0); enc.set(kBuf, 0, 1); enc.set(vBuf, 0, 2); enc.set(part, 0, 3); enc.params(p, 4)
                enc.dispatchThreadgroups(MTLSize(width: nKV, height: V / NSG, depth: G / gSub), threadsPerThreadgroup: MTLSize(width: NSG * 32, height: 1, depth: 1))
                enc.setComputePipelineState(combine)
                enc.set(part, 0, 0); enc.set(out, 0, 1); enc.params(p, 2)
                enc.dispatchThreadgroups(MTLSize(width: nH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            let splitOut = readFloats(out, nH * D)
            assertClose(splitOut, ref1, "split decode D=\(D)")
            // Up to head size 128 the split kernel reproduces the single-threadgroup kernel exactly.
            if D <= 128 { #expect(splitOut.map(\.bitPattern) == decoded.map(\.bitPattern), "split vs decode D=\(D) G=\(G)") }
        }
        // Prefill: 45 queries after 10 cached positions.
        let T = 45, off = 10
        let qT = (0..<(64 * nH * D)).map { _ in rng.float() }   // whole 32-row tiles (flash_prefill loads them)
        let refT = reference(q: qT, k: k, v: v, D: D, nH: nH, nKV: nKV, maxSeq: maxSeq, offset: off, T: T, scale: scale, window: c.window, softcap: c.softcap)
        let qb = e >= 16 ? 2 : e > 4 ? 4 : 8
        // (Head size 128 prefills with flash_prefill: there is no soft-capped attention_prefill_4.)
        if cap.isEmpty || D > 128 { assertClose(try run("attention_prefill_\(e)\(cap)", threads: 256, grid: (nH, (T + qb - 1) / qb), T: T, offset: off, q: qT), refT, "prefill D=\(D)") }
        if D <= 256 {
            assertClose(try run("flash_prefill_\(D / 8)\(cap)", threads: 128, grid: (nH, (T + 31) / 32), T: T, offset: off, q: qT), refT, "flash prefill D=\(D)")
        }
    }
}
