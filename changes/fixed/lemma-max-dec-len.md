- The lemmatizer no longer returns a runaway lemma when its seq2seq model never ends a word: a prediction as long as the
  model's `max_dec_len` falls back to the word, as in Stanza 1.15.1 (English `lemma=combined_charlm` lemmatized
  `19,250,000` as `1925` followed by 46 zeros, `atis` a URL as `Tttps:/weutoutout...`, German `default` cut a 65-letter
  compound at 50 letters). Contextual lemma classifiers no longer throw on a part-of-speech tag they
  never saw (only possible with pretagged non-UD tags); they read it as unknown, like Stanza 1.15.1.
