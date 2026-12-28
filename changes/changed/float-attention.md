- StanzaSharp.Embeddings: the encoder computes attention in float32 instead of double, which takes about 15% less time on
  all-MiniLM-L6-v2 (now about ONNX Runtime's speed). The vectors' low bits differ from 1.18.0's: they are still within
  1e-4 of sentence-transformers', and still the same bits on every CPU, batch and thread count. Pipelines are unchanged.
