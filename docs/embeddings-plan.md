# Sentence embeddings: the public API plan (issue #268)

The spike (docs/embedding-spike.md, #270, #288; speed in #289/#290) showed that `ManagedTransformer` gives
sentence-transformers' vectors (within 5.4e-7 of its float32 output on every measured model) at 1.07–1.45× ONNX
Runtime's time, with less memory, the same bits on x64, Arm64 and Native AOT `x86-64-v3`/`-v4`, and no native library.

**The owner's decision (2026-12-06):** a public sentence-embedding generator goes in an add-on package in this
repository, like StanzaSharp.DataIngestion, and exposes Microsoft.Extensions.AI's
`IEmbeddingGenerator<string, Embedding<float>>` on the managed encoder.

This page is the design for that package. Each section ends with a recommendation; the owner's answers (all the
recommended options) are under "Decisions" at the end.

## 1. Package and dependencies

- **Name:** `StanzaSharp.Embeddings`, project `src/StanzaSharp.Embeddings`, namespace `StanzaSharp.Embeddings`.
- **Depends on:**
  - `StanzaSharp`, at the same version. It carries Nn (the encoder, the tokenizers) and Core (checkpoint loading), as
    DataIngestion and TasmanianDevil use it.
  - `Microsoft.Extensions.AI.Abstractions` (10.11.0, stable): `IEmbeddingGenerator`, `Embedding<float>`,
    `GeneratedEmbeddings`, `EmbeddingGeneratorMetadata`.
  - `Microsoft.ML.Tokenizers` (1.0.1, stable, the version DataIngestion already brings): only for the token counter
    (section 5).
- **Not:** TorchSharp, ONNX Runtime, Microsoft.Extensions.DataIngestion. With no prerelease dependency the package
  is a stable version, StanzaSharp's own (DataIngestion has to be `-preview` because DataIngestion is).
- `IsAotCompatible` like every `src/*` project; CS1591 as an error; the security analyzers.
- `release.yml` packs it with the other packages. Dependabot leaves the two Microsoft.Extensions/ML packages to be
  moved by hand, like Logging.Abstractions, because the package exposes their types.
- Managed backend only. A TorchSharp/CUDA path is out of scope: the spike measured only the managed encoder, and an
  embedding user's reason to pick this package is that it has no native library.

**Recommendation:** as above. Alternatives: putting the generator into StanzaSharp.DataIngestion (it would become a
`-preview` package and tie embeddings to a prerelease of DataIngestion), or into the StanzaSharp package itself
(adds Microsoft.Extensions.AI.Abstractions and ML.Tokenizers to every Stanza user's dependencies).

## 2. Public types and members

New types are few; everything else (the encoder, the tokenizers, the counter class) stays internal.

```csharp
namespace StanzaSharp.Embeddings;

/// Sentence embeddings from a sentence-transformers model on StanzaSharp's managed transformer encoder.
public sealed class SentenceEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>
{
    // Loading: never downloads (like Pipeline.Load).
    public static SentenceEmbeddingGenerator Load(string directory, SentenceEmbeddingOptions? options = null);

    // Downloads a pinned model into directory (files that already match are kept), checking each file's SHA-256.
    public static Task DownloadAsync(SentenceEmbeddingModel model, string directory,
        IProgress<string>? progress = null, CancellationToken cancellationToken = default);

    public int Dimensions { get; }          // the vectors' length (the encoder's hidden size)
    public int MaxTokens { get; }           // sentence-transformers' max_seq_length; longer texts are truncated
    public string? ModelId { get; }         // "owner/name@commit" for a catalogue model, else the directory's name
    public Tokenizer Tokenizer { get; }     // Microsoft.ML.Tokenizers: counts tokens as GenerateAsync encodes them (section 5)
    public IEmbeddingGenerator<string, Embedding<float>> Queries { get; } // the query role (section 4)

    // IEmbeddingGenerator: embeds documents/passages (the passage role).
    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values,
        EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default);
    public object? GetService(Type serviceType, object? serviceKey = null); // itself, EmbeddingGeneratorMetadata
    public void Dispose();
}

/// Options for SentenceEmbeddingGenerator.Load.
public sealed class SentenceEmbeddingOptions
{
    public int? Threads { get; init; }        // like PipelineOptions.Threads / LanguageIdentifierOptions.Threads
    public int BatchSize { get; init; } = 32; // texts per encoder call, which bounds memory
    public string? QueryPrefix { get; init; }   // null: the catalogue's (E5: "query: "), else none
    public string? PassagePrefix { get; init; } // null: the catalogue's (E5: "passage: "), else none
    public bool VerifyChecksums { get; init; }  // a catalogue model's files against their SHA-256 before loading
}

/// A sentence-transformers model with pinned files, measured in docs/embedding-spike.md.
public sealed class SentenceEmbeddingModel
{
    public static SentenceEmbeddingModel AllMiniLmL6V2 { get; }       // English, 384 dims, Apache 2.0, 91 MB
    public static SentenceEmbeddingModel MultilingualE5Small { get; } // ~100 languages, 384 dims, MIT, 488 MB
    public static SentenceEmbeddingModel MultilingualE5Base { get; }  // ~100 languages, 768 dims, MIT, 1.1 GB
    public static SentenceEmbeddingModel MultilingualE5Large { get; } // ~100 languages, 1024 dims, MIT, 2.24 GB
    public static SentenceEmbeddingModel SwedishSentenceBert { get; } // Swedish/English, 768 dims, Apache 2.0, 500 MB
    public static IReadOnlyList<SentenceEmbeddingModel> All { get; }

    public string Repository { get; }   // e.g. "intfloat/multilingual-e5-small"
    public string Revision { get; }     // the pinned commit
    public int Dimensions { get; }
    public string QueryPrefix { get; }
    public string PassagePrefix { get; }
    public long DownloadBytes { get; }
}
```

Behaviour:

- `GenerateAsync` runs on the calling thread (CPU work, like `Pipeline.Process`) and returns a completed task. It
  splits `values` into batches of `BatchSize`; a text's vector doesn't depend on its batch, the batch size or the
  thread count (the encoder runs each text unpadded and row-invariant; the pooling is per text). It checks the
  `CancellationToken` per batch and inside the encoder.
- `EmbeddingGenerationOptions.Dimensions` other than `Dimensions` throws `ArgumentException` (no Matryoshka
  truncation: none of the models is trained for it). `ModelId` there is ignored. Each `Embedding<float>` carries
  `ModelId` and `CreatedAt`.
- Thread safety: one generator may be called from many threads at once; the model is read-only after Load, all
  per-call state is per call (CLAUDE.md's rule).
- `Load` sets `ManagedThreads.Count` when `Threads` is given, as `Pipeline.Load` and `LanguageIdentifier.Load` do;
  CLAUDE.md's rule naming the three is updated. `Gemm.Path` stays detected at startup.
- `Load` with the `Pipeline` already loaded is not needed: the generator stands alone.
- `Dispose` frees the encoder; later calls throw `ObjectDisposedException`. `Queries` shares the encoder and is
  disposed with it.

**Recommendation:** these three types. Smaller alternative: only `SentenceEmbeddingGenerator` with `Load(directory)`,
and no catalogue or download (users fetch the files themselves).

## 3. Loading a sentence-transformers directory

`Load(directory)` reads what sentence-transformers reads, and refuses (`InvalidDataException`, naming the file and the
setting) anything it would compute differently:

| File | What is used | Refused |
|---|---|---|
| `modules.json` | the module list: `Transformer` (path ""), `Pooling`, optionally `Normalize` | any other module (`Dense`, `LayerNorm`, `WordEmbeddings`, ...) or another order |
| `config.json` | `TransformerConfig.Load`: bert, roberta, xlm-roberta, electra (exact GELU, absolute positions) | everything `TransformerConfig.Load` refuses today |
| `model.safetensors` or `pytorch_model.bin` | the bare encoder's state dict (no prefix) through Core's hardened readers; safetensors first when both exist | as `Checkpoint.Load`: bounded in time, memory and stack by the file's size |
| `tokenizer.json` | `WordPiece` or `Unigram` (incl. the older converted layout), picked from its `model.type` | byte-level BPE (`ByteLevelBpe` forces Stanza's `add_prefix_space`, and no measured model uses it), and what the two loaders refuse |
| `sentence_bert_config.json` | `max_seq_length` (required: every pinned model has it), at least 2 and at most the encoder's positions; `do_lower_case` must be false or absent | `do_lower_case: true` (not measured; the tokenizer's own normalizer lowercases where the model does) |
| `1_Pooling/config.json` | `pooling_mode_mean_tokens` | any other mode (CLS, max, weighted, last token, `include_prompt: false`) |

- **Truncation** is sentence-transformers': the whole text is one input; when its pieces with the two special tokens
  pass `MaxTokens`, the last pieces go and the closing special token stays (the spike's rule, which matched on every
  truncated text).
- **Pooling and normalization** in double, as the spike did: the mean over all pieces (special tokens included, as the
  attention mask covers them), then `x / max(‖x‖, 1e-12)` where `modules.json` has `Normalize`.
- **An empty text** gives the special tokens only, as in sentence-transformers (an `EDGE_TEXTS` case).
- `model.safetensors` is new to the loader (Core reads safetensors today only as a `.json` + `.safetensors` pair): a
  small addition to `Checkpoint` with its own crafted-input cases in `CheckpointFuzzTests`. The catalogue pins
  `model.safetensors` for all five models (no pickle at all on the download path); every repository has one at its
  pinned commit. The pins' vectors are checked equal to `pytorch_model.bin`'s (the spike's files) before the switch.

**Recommendation:** mean pooling only, `Normalize` optional, everything else refused; safetensors pinned. Adding CLS
pooling later is a few lines, but no measured model needs it and there would be no golden data for it.

## 4. Query and passage roles

E5 is trained with `query: ` and `passage: ` before the text; `IEmbeddingGenerator` has no notion of a role, and a
Microsoft.Extensions.VectorData collection embeds both its records and its search text with the one generator it is
given.

Options:

- **A. Two generators over one model (recommended).** The generator itself embeds passages (with
  `PassagePrefix`): that is what a vector store's collection and DataIngestion's writers call. `generator.Queries` is a
  second `IEmbeddingGenerator` sharing the encoder that adds `QueryPrefix`. An app embeds the question with `Queries`
  and searches by vector. For models without prefixes (MiniLM, the Swedish model) both give the same vectors.
- B. A role per call through `EmbeddingGenerationOptions.AdditionalProperties["role"]`. Untyped, and no vector store
  passes it, so a store's own search would silently use the wrong role.
- C. No roles: the caller writes `query: ` / `passage: ` into the text. Easy to forget, and then E5's quality drops
  without an error.

With A, a vector store's built-in text search (`SearchAsync(string)`) would embed the question as a passage for E5;
the docs say to search with a vector from `Queries` instead (what the Rag sample does today).

## 5. A token counter for SentenceChunker

`SentenceChunker` sizes chunks with an `IngestionChunkerOptions.Tokenizer` (Microsoft.ML.Tokenizers' `Tokenizer`).
The Rag sample showed ML.Tokenizers' own `BertTokenizer` doesn't give transformers' ids (it counted "Tomas" as two
pieces, accented words as `[UNK]`), so the right counter is the model's own tokenizer.

Options:

- **A. A `Tokenizer` property typed as ML.Tokenizers' `Tokenizer` (recommended).** Behind it is the sample's
  `PieceCounter`, internal: `CountTokens` and `EncodeToIds` give exactly the ids `GenerateAsync` encodes (with the
  two special tokens, before truncation, so a chunk that fits `MaxTokens` is never cut); `Decode` throws
  `NotSupportedException`, and `EncodeToTokens` gives ids with empty texts and offsets. No new public type.
- B. A full public tokenizer class (decode, offsets, normalization): much more API, for uses nobody has asked for.
- C. Nothing public: users pass `BertTokenizer` or tiktoken and get wrong sizes.

## 6. Model downloads

- **Source:** huggingface.co at a pinned commit, the URL `https://huggingface.co/{repo}/resolve/{commit}/{file}`,
  each file checked against its SHA-256 before it replaces anything, through ModelDownloader's existing internal fetch
  (keep-matching-files, `.download` then move); the package gets ModelDownloader's internals through the existing
  InternalsVisibleTo list (StanzaSharp.Embeddings is added to it).
- **The catalogue:** the five measured models (section 2), each with its commit and the SHA-256 of `modules.json`,
  `config.json`, `model.safetensors`, `tokenizer.json`, `sentence_bert_config.json` and `1_Pooling/config.json`. The
  directory layout is the repository's own, so `Load(directory)` works on the result and on a `huggingface-cli
  download` of the same commit.
- `Load` never downloads (like `Pipeline.Load`). `VerifyChecksums` on Load checks a catalogue model's files, matched by
  the directory's `config.json` hash, as `PipelineOptions.VerifyChecksums` does.
- Any other directory loads too, unverified, if section 3's checks pass: what the user brings is theirs to pin. The
  docs say that only the catalogue's models are tested against sentence-transformers.
- Moving a pin to a newer commit is an output change: new golden data and a changelog entry, as for Stanza's models.
- Licences (the model cards'): MiniLM and the Swedish model Apache 2.0, E5 MIT. Model files are never redistributed;
  the docs name each licence.

**Recommendation:** the five models, pinned to safetensors and SHA-256 as above. Alternative: MiniLM and E5-small
only (the two CI tests, section 7), adding others when asked.

## 7. Exactness tests

- **The target:** sentence-transformers' float32 vectors at pinned versions (`tools/requirements-embedding.txt`:
  sentence-transformers 6.2.0, transformers 5.20.1, tokenizers 0.23.3, torch 2.14.1), within the transformer
  tolerance 1e-4 (the spike's largest difference is 5.4e-7), and the ids equal transformers' for every text.
- **The golden data:** from `tools/make_golden.py` (CLAUDE.md: golden data only from it), a new `embeddings` step that
  moves `tools/embedding_spike.py`'s reference code there and keeps the spike script for timing only. The same 70
  texts for every model (`embedding_texts`): pipeline.conllu's 10 sentences and validation.conllu's first 20, 5
  paragraphs, 2 texts past every `MaxTokens`, a sentence of each of 10 languages (all 5 Swedish ones) and the 19 edge
  texts; E5 also its first 10 as queries. The reference loads each repository at its pinned commit from Hugging Face
  (as a sentence-transformers user would). Written as `tests/golden/embeddings/<model>.safetensors` (ids, float32
  vectors) + `.json` (texts, prefixes, the versions): 0.15–0.35 MB per model.
- **Tests** (`EmbeddingGoldenTests`, `EmbeddingNightlyTests`, `EmbeddingLoadTests`):
  - golden theories per catalogue model: ids equal, every value within 1e-4, `Queries` with the query prefix;
  - invariance: a text's vector has the same bits alone, in a batch of 32, with `BatchSize` 1 and on 1 vs 4 threads;
    concurrent callers (`ConcurrencyTests`' pattern);
  - `Tokenizer.CountTokens` equals the ids' length for every golden text;
  - Load's refusals: each row of section 3's table with a crafted directory (no models needed), and
    `CheckpointFuzzTests` cases for the standalone safetensors read;
  - a `DownloadAsync` test against a local HTTP handler (wrong SHA-256 keeps the old file), as `ModelDownloaderTests`;
  - ManagedCheck: the generator loads no TorchSharp assembly, and `verify-aot.sh` publishes and runs it.
- No new kernel: pooling is scalar double code over the encoder's output, so there is no per-`Gemm.Path` test beyond the
  encoder's existing ones; the spike already showed equal bits on all paths.

**Recommendation:** as above.

## 8. CI cost

| Model | Files | Where its golden test runs |
|---|---|---|
| all-MiniLM-L6-v2 | 91 MB | required CI, golden shard 4 (with the other `Transformer*`/`Embedding*` classes) |
| multilingual-e5-small | 470 MB | required CI, golden shard 4 |
| multilingual-e5-base, -large, Swedish | 1.1 GB, 2.24 GB, 500 MB | nightly only (a new `embedding-models` job, its own cache) |

- `tools/ci-models.sh embeddings` downloads MiniLM + E5-small (~560 MB) in golden shard 4 on every run, with retries,
  like the transformers it already downloads there: not cached, since the model caches are near GitHub's 10 GB (the
  owner's decision of 2026-10-17 for the transformers; implementation detail, 2026-12-07). `EmbeddingGoldenTests` joins
  `SHARD_FOUR`, and shard 4 also runs on PRs touching `src/StanzaSharp.Embeddings/**`, `tests/golden/embeddings/**` or
  the `Embedding*` test classes. The tests take about 15 s (70 texts per model, load 0.2–0.4 s).
- The no-models tests (Load refusals, download, counter on a tiny crafted tokenizer) run wherever their class lands;
  the cross-os shards exempt the golden class by name (bits are identical across OSes, measured on three runners).
- nightly.yml's `embedding-models` job downloads the three larger models (~3.9 GB, `tools/ci-models.sh
  embedding-models`, no cache) and runs `EmbeddingNightlyTests` (in `SHARD_NIGHTLY`, so no ci.yml shard runs it).
- No new required job; build-test packs the new package (and validates it, section 10).

**Recommendation:** MiniLM + E5-small in required CI, the other three nightly.

## 9. The Rag sample

- `samples/StanzaSharp.Rag` references the package's project and uses `SentenceEmbeddingGenerator`,
  `SentenceEmbeddingModel` and `Queries`; `SentenceEmbeddingGenerator.cs` goes, and so does `StanzaSharp.Rag` from
  Directory.Build.props's `InternalsVisibleTo` (the sample then uses only public API, so a user can copy it).
- `--model minilm|e5-small|e5-base|e5-large|swedish` maps to the catalogue. Its printed output stays as today for each
  model (checked before and after the move).

## 10. Docs, changes and API validation

- `src/StanzaSharp.Embeddings/PACKAGE.md` (the package readme: install, download, load, chunk with `Tokenizer`, the
  query role, licences, `IlcInstructionSet` for AOT).
- README.md (the packages table and a short example), docs/aot.md (the `x86-64-v3`/`-v4` note: vectors are bit-identical
  there, `x86-64-v2` has no FMA and differs by ≤ 3.8e-7 and runs 2.8× slower), docs/verification.md (the golden data
  and tolerance), docs/ci.md (the cache group, shard 4, the nightly job), docs/decisions/packaging-and-releases.md (the
  package, its dependencies, the catalogue, these decisions), docs/embedding-spike.md (a pointer here),
  samples/StanzaSharp.Rag/README.md.
- CLAUDE.md: the layout line for `src/StanzaSharp.Embeddings`, the public API list (`SentenceEmbeddingGenerator`,
  `SentenceEmbeddingOptions`, `SentenceEmbeddingModel`), the `ManagedThreads.Count` rule (three loaders), and the Rag
  line in the layout.
- `changes/added/sentence-embeddings.md`.
- **Package validation:** `EnablePackageValidation` for StanzaSharp.Embeddings from its first pack, without a baseline
  (it checks the package's own consistency); `tools/changelog.py release` sets its baseline from the first release after
  it is published, like StanzaSharp's and StanzaSharp.Cuda's. build-test packs it with the `999.0.0-apicheck` version.
  DataIngestion and TasmanianDevil have no validation today; adding it to them too is a separate question, not part of
  this.

## Delivery

Stacked draft PRs, after the owner's answers:

1. The package and its tests (the loader's safetensors read, the generator, the catalogue, the golden step in
   make_golden.py and the golden data, the CI cache group and shard 4).
2. The Rag sample moved onto it.
3. Docs and `changes/` entries, CLAUDE.md's API list.
4. Package validation and release packing.

## Decisions

The owner's decisions (2026-12-07, asked with the question prompt, one question per point; every answer was the
recommended option):

1. Package: `StanzaSharp.Embeddings`, stable, on StanzaSharp, Microsoft.Extensions.AI.Abstractions and
   Microsoft.ML.Tokenizers; managed backend only (section 1).
2. Public API: the three types of section 2 (`SentenceEmbeddingGenerator`, `SentenceEmbeddingOptions`,
   `SentenceEmbeddingModel`).
3. Loading: mean pooling only, optional `Normalize`, everything else refused; the catalogue pins `model.safetensors`
   (section 3).
4. Roles: two generators over one model, the generator for passages and `Queries` for queries (section 4, A).
5. Token counter: the `Tokenizer` property typed as ML.Tokenizers' `Tokenizer`, no new public type (section 5, A).
6. Downloads: all five measured models, pinned to their commits and SHA-256s on huggingface.co (section 6).
7. Exactness: golden data from a new `embeddings` step of `tools/make_golden.py`, 1e-4 of sentence-transformers'
   float32, plus the invariance, counter, refusal, download and ManagedCheck/AOT tests (section 7).
8. CI: MiniLM and E5-small in golden shard 4, the other three nightly; no new required job; package validation from
   the first pack, its baseline from the first release (sections 8 and 10).
