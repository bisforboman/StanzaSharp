# Results, round 52: attention in float32

Part of [performance.md](../performance.md)'s measurement history.

[Round 51](round-51-small-width-encoder.md) left the managed encoder at 1.19× ONNX Runtime's time on one thread
(all-MiniLM-L6-v2), mostly because attention ran in double. In float32 it reaches ONNX Runtime's speed, with other low
bits. The owner's condition for shipping it was that no discrete output changes. In pipelines three coreference chains
did, so **only the sentence embeddings use it** (owner, 2026-12-28); a pipeline's encoder keeps attention in double.

**Machine:** a cloud session's 4-core AVX-512 Xeon, Linux, .NET 10. Before = 88e39fd (attention in double), after = this
change. **Method:** `embedding-profile run` and `attention` of round 51 (935 texts, 25,259 pieces, batches of 32; median of
2–3 runs, before and after alternately).

## What changed

`FloatAttention`, next to the double kernels; `ManagedTransformer.Load(..., floatAttention: true)` chooses it, which
`SentenceEmbeddingGenerator` does. Sixteen float lanes on every path: one `Vector512`, two `Vector256`, four `Vector128` (also Arm64), or a loop on Scalar.

- **Scores:** keys are stored sixteen to a panel, element by element. One broadcast query element serves sixteen scores,
  four query rows against two panels at a time (one panel below Vector512, whose registers two would overflow); each score is one chain of fused multiply-adds over the head's elements.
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

The Vector256 and Vector128 rows were measured with two key panels at a time on every path. One panel, which those paths
ship with, against two (256 × 32, alternately, a slower moment of the same machine): Vector256 without AVX-512 3.1 against
3.2–3.5 ns, with it 3.1 against 3.0; Vector128 6.6 against 6.9 and 4.7 against 5.3.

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

- **Embeddings:** the token ids are equal and the largest difference from sentence-transformers' float32 vectors is
  3.4e-7 (MiniLM), 1.9e-7 (e5-small), 4.6e-7 (e5-base), 3.4e-7 (e5-large) and 4.0e-7 (sentence-bert-swedish-cased).

## In a pipeline: tried, not kept

With float32 attention in every managed pipeline, the golden tests of the transformer models (English, German,
`default_accurate` of es, it, pt, fr and nl, and the coreference models) all passed but two rows of
`RobertaCorefTests.Pipeline_ReproducesStanzasChains`. Three words' "starts a chain" scores changed sign:

| model, text | Stanza | attention in double | in float32 |
|---|---:|---:|---:|
| gum-speakers, validation_news | +0.017 | +0.022 | −0.107 |
| gum-nospeakers, validation_tech | −0.030 | −0.009 | +0.079 |
| gum-nospeakers, validation_multilingual | −0.098 | −0.366 | +0.028 |

Stanza decides all three within 0.1 of zero. The typical (median) drift from Stanza's scores in these texts is the same
with either attention, about 1e-4, but single scores move by up to 1 or more, because the order of a word's 50 candidates
changes with the last bits. So float32 is not less accurate here; it falls on the other side of ties that attention in
double happens to decide as Stanza does. Large encoders would have gained less anyway: a prototype took 10–15% off
BERTimbau-large (4 threads, a noisy measurement).
