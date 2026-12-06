- The managed backend's transformer encoder computes attention's exponentials with its own vectorized exp instead of
  the C runtime's: the encoder is about 10% faster on one thread (MiniLM), and attention no longer depends on the
  platform's libm. The results stay within the score tolerances; on the test texts no output changed.
