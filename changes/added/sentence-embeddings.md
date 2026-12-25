- New package StanzaSharp.Embeddings (#268): local sentence embeddings as a Microsoft.Extensions.AI
  `IEmbeddingGenerator<string, Embedding<float>>`, on the managed transformer encoder, with no native library and Native
  AOT-compatible. `SentenceEmbeddingGenerator` loads a sentence-transformers directory (BERT or XLM-RoBERTa, WordPiece or
  Unigram, mean pooling, optional normalization). Its vectors are within 1e-4 of sentence-transformers' float32 vectors
  (4.6e-7 or less on the test texts) and bit-identical across batches, threads and CPUs. `Queries` embeds questions
  with the query prefix (E5's `query: `), and `Tokenizer` counts tokens for `SentenceChunker`.
  `SentenceEmbeddingModel` pins five models (all-MiniLM-L6-v2, multilingual-e5-small/-base/-large,
  KBLab/sentence-bert-swedish-cased), which `DownloadAsync` fetches from Hugging Face, checking each file's SHA-256.
