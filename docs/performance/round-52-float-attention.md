# Results, round 52: attention in float32

Part of [performance.md](../performance.md)'s measurement history.

[Round 51](round-51-small-width-encoder.md) left the managed encoder at 1.19× ONNX Runtime's time on one thread
(all-MiniLM-L6-v2), mostly because attention ran in double. The owner chose float32 on 2026-12-28, knowing that it
changes the low bits of every state and embedding, on the condition that no discrete output changes.

**Machine:** a cloud session's 4-core AVX-512 Xeon, Linux, .NET 10. Before = 88e39fd (attention in double), after = this
change. **Method:** `embedding-profile run` and `attention` of round 51 (935 texts, 25,259 pieces, batches of 32; median of
2–3 runs, before and after alternately).

## What changed

`SelfAttention` replaces the double kernels (rows, blocks, and the widening of keys and values). Sixteen float lanes on
every path: one `Vector512`, two `Vector256`, four `Vector128` (also Arm64), or a loop on Scalar.

- **Scores:** keys are stored sixteen to a panel, element by element. One broadcast query element serves sixteen scores,
  four query rows against two panels at a time; each score is one chain of fused multiply-adds over the head's elements.
- **Softmax:** minus the row's maximum, then a float exp (degree-7 polynomial, within two ulps, 0 below −87); the sum is
  taken per lane, then over the lanes in order.
- **Weighted sum:** sixteen columns at a time, one chain over the keys in order.

Each element's operations and their order don't depend on the path, the four-row blocks or the batch, so the bits don't
either.

## Speed

| MiniLM, whole encoder | before | after | ONNX Runtime | after / ONNX Runtime |
|---|---:|---:|---:|---:|
| 1 thread, Vector512 | 6.10, 6.42 s | 5.14 s | 5.22 s | 0.99× |
| 4 threads, Vector512 | 1.75 s | 1.51 s | 1.45 s | 1.04× |
| 1 thread, Vector256 (forced) | 8.00 s | 6.97 s | | |

| one head, ns per query–key pair | before | after |
|---|---:|---:|
| 256 pieces × 32, Vector512 | 6.46 | 2.15 |
| 256 × 32, Vector256 | 7.40 | 2.73 |
| 256 × 32, Vector128 | 10.64 | 4.91 |
| 64 × 64, Vector512 | 13.69 | 5.99 |
| 64 × 64, Vector256 | 14.68 | 6.70 |
| 64 × 64, Vector128 | 20.23 | 11.20 |

A large encoder gains less, since its dense layers dominate: a prototype of this change took 10–15% off
BERTimbau-large (4 threads, a noisy measurement).

## Exactness

- **The same bits:** the SHA-256 of all output states is `1F81377C3264152B` on Vector512, Vector256 and Vector128, at batch
  32 and one text at a time, on 1 and 4 threads (before: `5DB9D5712A129655`).
- **Against the model in float64** (every fifth text, per state value):

  | | mean | max |
  |---|---:|---:|
  | PyTorch float32 | 2.09e-7 | 5.0e-6 |
  | managed, attention in double | 2.40e-7 | 5.8e-6 |
  | managed, attention in float32 | 2.46e-7 | 6.9e-6 |

  The dense layers' float32 rounding dominates either way.

(Golden-test results: to be filled in when the runs finish.)
