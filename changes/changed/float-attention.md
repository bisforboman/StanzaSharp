- The managed transformer encoder computes attention in float32 instead of double: sentence embeddings take about 15%
  less time and the managed encoder now matches ONNX Runtime's speed on all-MiniLM-L6-v2. The low bits of embeddings
  differ from 1.18.0's (still within 1e-4 of sentence-transformers', and still the same bits on every CPU, batch and
  thread count), so re-embed a store if you compare vectors bit for bit. Tags, heads, entities, trees and coreference
  chains are unchanged.
