- `Pipeline.Load` throws `NotSupportedException` for a depparse model of Stanza 1.16 that reads the UFeats embedding
  (`ufeats_embedding_fixed`) and for a constituency model with `max_label_composition`. They loaded before and parsed
  wrongly. No model `ModelDownloader` fetches is affected.
