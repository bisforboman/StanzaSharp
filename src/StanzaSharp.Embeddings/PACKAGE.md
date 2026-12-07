# StanzaSharp.Embeddings

Local sentence embeddings for .NET with no native library: sentence-transformers models as a
[Microsoft.Extensions.AI](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai)
`IEmbeddingGenerator<string, Embedding<float>>`, on [StanzaSharp](https://www.nuget.org/packages/StanzaSharp)'s managed
transformer encoder. There is no ONNX Runtime, no service and no API key, and it is Native AOT-compatible.

- **The vectors are sentence-transformers'**: within 1e-4 of its float32 vectors (4.6e-7 or less on the test texts) for
  every pinned model, with the same token ids.
- **The same bits everywhere**: a text's vector doesn't depend on the other texts in the call, the batch size, the
  thread count or concurrent callers, and is bit-identical on x64 (AVX-512, AVX2) and Arm64.
- **Pinned downloads**: `DownloadAsync` fetches a model from Hugging Face at a pinned commit and checks each file's
  SHA-256.

## Use

```csharp
using Microsoft.Extensions.AI;
using StanzaSharp.Embeddings;

var model = SentenceEmbeddingModel.MultilingualE5Small;
await SentenceEmbeddingGenerator.DownloadAsync(model, "models/multilingual-e5-small"); // once; files that match are kept
using var embedder = SentenceEmbeddingGenerator.Load("models/multilingual-e5-small");

// Texts to store (E5 gets "passage: " before each).
var vectors = await embedder.GenerateAsync(["The cold store opens in May.", "Kylhuset öppnar i maj."]);

// A question to search with (E5 gets "query: ").
ReadOnlyMemory<float> query = await embedder.Queries.GenerateVectorAsync("When does the cold store open?");
```

Give `embedder` to a vector store or DataIngestion's `VectorStoreWriter`: they embed stored texts with it. Search with a
vector from `embedder.Queries`, because a store's own text search would embed the question as a passage.

Size chunks with the model's own tokenizer. `embedder.Tokenizer` is a Microsoft.ML.Tokenizers `Tokenizer` that counts
exactly what the encoder is given (the passage prefix and the special tokens included). Use it with StanzaSharp.DataIngestion's
`SentenceChunker`:

```csharp
var chunker = new SentenceChunker(nlp, new IngestionChunkerOptions(embedder.Tokenizer) { MaxTokensPerChunk = embedder.MaxTokens });
```

## Models

| `SentenceEmbeddingModel` | Languages | Dimensions | Tokens | Download | Licence |
|---|---|---|---|---|---|
| `AllMiniLmL6V2` ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) | English | 384 | 256 | 91 MB | Apache 2.0 |
| `MultilingualE5Small` ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)) | about 100 | 384 | 512 | 471 MB | MIT |
| `MultilingualE5Base` ([multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base)) | about 100 | 768 | 512 | 1.1 GB | MIT |
| `MultilingualE5Large` ([multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large)) | about 100 | 1024 | 512 | 2.24 GB | MIT |
| `SwedishSentenceBert` ([sentence-bert-swedish-cased](https://huggingface.co/KBLab/sentence-bert-swedish-cased)) | Swedish, English | 768 | 384 | 500 MB | Apache 2.0 |

The licences are the model cards'. The model files are not part of this package.

`Load` also takes another sentence-transformers directory if it is built the same way: a BERT, RoBERTa or XLM-RoBERTa
encoder, a WordPiece or SentencePiece Unigram `tokenizer.json`, mean pooling and an optional `Normalize`. Anything it
would compute differently from sentence-transformers throws `InvalidDataException`, for example CLS pooling, a `Dense`
module or a BPE tokenizer. Only the pinned models are tested against sentence-transformers. For your own model, set
`SentenceEmbeddingOptions.QueryPrefix`/`PassagePrefix` if it was trained with prefixes.

## Notes

- `GenerateAsync` runs on the calling thread. `SentenceEmbeddingOptions.Threads` sets the encoder's threads, shared
  process-wide with StanzaSharp pipelines. `BatchSize` (32 by default) bounds one call's memory and doesn't change the
  vectors.
- Texts longer than `MaxTokens` are truncated, as sentence-transformers does.
- For Native AOT on x64, set `<IlcInstructionSet>x86-64-v3</IlcInstructionSet>` (or `x86-64-v4`). The default target
  has no FMA: it runs about 2.8× slower and its vectors differ from the JIT's by up to 4e-7.
