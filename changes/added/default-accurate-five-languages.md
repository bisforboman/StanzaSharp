- `Package = "default_accurate"` for Spanish, French, Italian, Portuguese and Dutch: Stanza's most accurate models of each,
  on both backends, byte for byte with Python Stanza. They read a transformer (BERTIN, CamemBERT-large, dbmdz's Italian
  ELECTRA, BERTimbau-large, RobBERT-2023-large), which `stanzasharp download` fetches from Hugging Face: 1 to 2 GB in all per
  language.
