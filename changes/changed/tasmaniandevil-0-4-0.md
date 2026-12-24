- StanzaSharp.TasmanianDevil uses TasmanianDevil 0.4.0 (was 0.3.0), whose API and detection changed: see
  [its changelog](https://github.com/filipw/tasmaniandevil/blob/main/CHANGELOG.md). `AnonymizerEngine.Anonymize` no
  longer takes a conflict-resolution strategy: with `PersonPlaceholders`, pass `mergeEntitiesWithSpaces: false`.
  `StanzaTokenNormalizer.Tokenize` returns words only (no punctuation; tokens split at punctuation and at a change of
  letter case), and it has the new `Fold`. A context word is found inside a longer word only from five letters, so the
  Swedish recognizers no longer take `bild`, `mobil` or `sport` as context for a plate or postal code; compounds such as
  `tjänstebil`, `hyrbil` and `bostadsort`, and `bgnr` and `pgnr`, are now context words of their own. A personnummer
  written with an en dash is found.
