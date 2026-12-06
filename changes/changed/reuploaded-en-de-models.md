- `stanzasharp download` now fetches Stanford's re-uploaded English pos (`combined_charlm`, `combined_nocharlm`,
  `combined_electra-large`) and lemma (`combined_charlm`, `combined_nocharlm`) models and German lemma models
  (`combined_charlm`, `combined_nocharlm`), pinned at their new commits (en `03960e98`, de `e7acb8e5`) with new
  SHA-256s. Re-run `stanzasharp download` to update (it replaces only the changed files; older copies fail
  `VerifyChecksums`). Annotations move with the models, as they do in Stanza 1.15.1 with today's models: on the golden
  texts about 2.2% of English UPOS, 1.4% of lemmas and 1.7% of heads (default_fast about 3%), and 1.3% of German lemmas
  (German UPOS unchanged). NER and sentiment are unchanged; coref finds the same mentions (four chains choose another
  representative). English `lemma=combined_charlm`'s contextual classifiers are retrained (`'s`, `her`; one of their 35
  decisions on the test texts changed). Every other language keeps its models.
