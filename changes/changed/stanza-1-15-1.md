- StanzaSharp now follows Python Stanza 1.15.1 (was 1.15.0), with the same models: `stanzasharp compare` and `benchmark`
  run against `pip install stanza==1.15.1`, and every golden test was regenerated with it. Two outputs move with it. A
  coreference chain's representative text (`CorefChain.RepresentativeText`) keeps the text's own spacing (`$4.50`,
  `HARBORVIEW, Ore.`; was `$ 4.50`, `HARBORVIEW , Ore.`). The contextual lemma classifiers of English
  `lemma=combined_charlm` (`'s`, `her`) no longer read past each sentence's end, so their scores no longer depend on the
  other sentences in the document (they moved by up to 0.06; none of the 33 decisions on the test texts changed). Stanza
  1.15.1's lemma result cache is not ported: StanzaSharp lemmatizes every word in every call, with the same lemmas.
