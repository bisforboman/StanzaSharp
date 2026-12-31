# Checkpoint findings

What each ported checkpoint actually uses (Stanza 1.15.0), so only those code paths are ported. Moved from CLAUDE.md on 2026-10-31; add a new model family's findings here.

What the English checkpoints actually use (Stanza 1.15.0). Port only these paths.

- **tokenize** (`combined_nocharlm`): `models/tokenization/model.py`.
  - Char embedding 32, plus 9 feature functions (`feat_funcs` in the config).
  - A 1-layer biLSTM with hidden size 64. `conv_res` is null, so there are no conv layers;
    `conv_filters` and `residual` are unused by the model.
  - `hierarchical`: a second biLSTM (`rnn2`) and `*_clf2` heads, with `hier_invtemp` 0.5.
  - `use_mwt`, so the output has 5 classes.
  - No dictionary and no charlm.
- **mwt** (`combined`): a dictionary (`dict`, consulted first because `ensemble_dict`), then
  `models/mwt/character_classifier.py`. This is **not a seq2seq model**: it is a per-character
  binary split classifier with a 2-layer biLSTM (50 per direction) and an MLP.
- **charlm** (forward/backward `1billion`): char embedding 100, a 1-layer LSTM with hidden size 1024,
  and learned `h_init`/`c_init`. The decoder is unused at inference.
- **pretrain** (`conll17`): `emb` [250000, 100] plus a vocabulary.
- **pos** (`combined_charlm`):
  - Inputs: word embedding 75, pretrain → `trans_pretrained` 125, and both charlms (2048).
    There is no own char model and no BERT.
  - A 2-layer highway biLSTM with hidden size 200 and learned `h_init`/`c_init`.
  - Outputs: UPOS through an MLP. XPOS and the 21 feats use biaffine classifiers conditioned on
    UPOS (`tag_columns`).
- **lemma** (`combined_nocharlm`): `models/lemma/trainer.py`, `models/common/seq2seq_model.py`.
  - `dicts` (v3: gzip + JSON) `{upos: {word: lemma}}`, `"*"` POS-independent. With `ensemble_dict`,
    words found by (UPOS, word) then `*` skip the model.
  - Seq2seq: char embedding 50 (vocab 234), UPOS embedding 50 prepended as an extra encoder step,
    1-layer biLSTM 2×100, `LSTMCell` decoder 200 with `soft` (dot) attention, greedy (`beam_size` 1),
    `max_dec_len` 50. No charlm, not caseless, no contextual lemmatizers.
  - The alternative `combined_charlm` (`Lemma.LemmaClassifier`): the `_charlm` seq2seq (below) plus two `contextual`
    `LemmaClassifierLSTM`s (stanza/models/lemma_classifier/lstm_model.py, trainer.predict_contextual), applied last
    first after the dictionary/seq2seq lemmas: `'s` AUX → be/have, `her` PRON → she/her (`target_words` matched
    lowercased, `target_upos`). Each runs **once per document**, every target word a row with its whole sentence,
    padded (ids 0) to the longest; argmax replaces the lemma. Per word [conll17 row of the lowercased word +
    `delta_embedding` row | `upos_emb` 20 | forward charlm | backward charlm] (2168; build_char_representation over the
    word texts, no simplify_punct), a 1-layer biLSTM 2×128 packed at each row's sentence length (Stanza 1.15.1,
    `enforce_sorted=False`; 1.15.0 packed every row at the padded width, since its `lengths` iterated the padded tensor,
    so padding reached the backward direction and a row's logits depended on its batch), the output at the target, MLP
    256 → 64 → ReLU → 2. Delta ids: a classifier whose `known_words` start with `VOCAB_PREFIX` (`<PAD>`, `<UNK>`,
    `<EMPTY>`, `<ROOT>`; the ones trained since 1.15.1) maps the words after it and gives unknown words `UNK_ID`; an older
    one numbers them from 0 (`enumerate(known_words)`, so the first word shares the padding row with unknowns). A
    repeated word's last index wins. A UPOS tag the classifier never saw (`convert_tags`, 1.15.1) gets `<UNK>`'s id, or
    in an older classifier, which has none, the padding id 0; 1.15.0 raised a `KeyError` and StanzaSharp threw. The
    pinned classifiers (en `03960e98`, adopted 2026-12-06, #279) are the new kind: `VOCAB_PREFIX` words and a `<UNK>`
    UPOS; they know all 17 UD tags, so only pretagged non-UD tags reach `<UNK>`. The lemma model's resources.json
    dependencies add conll17, so `BackendModels.Lemma` takes a pretrain. Net seam `ILemmaClassifierNet`
    (`LemmaClassifierNet`: `Rnn.RunPackedAt`; `ManagedLemmaClassifierNet`: `ManagedLstm.ForwardPacked`, `Gemm`; no new
    kernel). Not ported (unused): attention (`num_heads` > 0), no-charlm, the transformer variant.
  - `copy`: a copy gate mixes the vocab distribution with attention over the source chars (minus the
    POS step), scattered onto char ids. Characters missing from the vocab get ids past it (DeltaVocab,
    built per document over the model's words in code point order), so they can be copied.
  - `edit`: a 3-way classifier on the final encoder state (`cat(hn[-1], hn[-2])`): 0 use the decoded
    string, 1 the word, 2 the lowercased word. Empty or `<UNK>`-containing output falls back to the word.
  - Stanza's LemmaProcessor only requires tokenize; we require pos too since the model reads UPOS.
- **constituency** (`ptb3-revised_charlm`):
  - `IN_ORDER` transitions, with LSTM transition and constituent stacks.
  - `MAX` composition (`reduce_linear`), ReLU, and 2 output layers. ReLU is applied *before*
    every output layer, including the first.
  - No attention: `use_lattn` is false and `pattn_num_layers` is 0. No BERT.
  - Word input is 2268 = delta 100 + pretrain 100 + tag 20 + charlm 2048. It feeds a 2-layer
    biLSTM with hidden size 512.
  - `combined_dummy_embedding` is on, and `unary_limit` is 4.
  - The parser consumes **XPOS** tags (`retag_method: xpos`) from the POS stage.
  - Stanza prints bracket words as `-LRB-`/`-RRB-` in trees, so `(` and `)` appear that way in
    golden trees.
- **depparse** (`combined_charlm`): `models/depparse/model.py` `GraphParser`.
  - A ROOT word (id 3 in every vocab, `"\n"` for the charlms) is prepended to each sentence.
  - Input 2423 = trans_pretrained 125 + word 75 + lemma 75 + (UPOS+XPOS) 50 *twice* + charlm 2048.
    Stanza appends the tag embedding a second time where it computes the UFeats one, so the
    `ufeats_emb` weights are never used. Models trained with Stanza 1.16
    (`ufeats_embedding_fixed`) take the UFeats embedding there; not ported yet, so Load refuses them (#315).
    Words and lemmas are lowercased for their vocabs and `simplify_punct`ed, as in the tagger.
  - A 3-layer highway biLSTM, hidden 400, learned `h_init`/`c_init` (the tagger's `HighwayLstm`).
  - Deep biaffine (pairwise) arc and label scorers (hidden 400, 49 labels), plus `linearization`
    and `distance` terms added to the arc scores. No arc embedding.
  - Decoding: log-softmax over heads, then `chuliu_edmonds_one_root` in float64. The log-softmax
    includes the batch's padding columns, so batches must match Stanza's: sorted longest first,
    5000 words (with ROOT) per batch, over 150 alone. `resolve_head_constraints` is false.
- **ner** (`ontonotes-ww-multi_charlm`): `models/ner/model.py` `NERTagger`, `trainer.py` `predict`.
  - Works on **tokens** (`doc.get(TEXT, from_token=True)`), so an MWT is tagged once.
  - Input 2148 = word 100 + charlm 2048, through `input_transform` (Linear 2148→2148). The word
    embedding is the pretrain matrix (the checkpoint's `word` vocab is conll17's) plus a fine-tuned
    `delta_emb` (48309 words); both look up the lowercased token. A word the pretrain knows but delta
    doesn't uses delta's PAD row (zeros). The charlm input is built exactly like `build_char_representation`.
  - A 1-layer biLSTM, hidden 256, `h_init`/`c_init` (zeros).
  - "multi": two tag sets, each a Linear + CRF: OntoNotes (77 BIOES tags, 18 types) and WorldWide
    (41 tags). `predict_tagset` is 0, and Stanza unmaps both but keeps only column 0, so only the
    OntoNotes head is run.
  - Decoding: numpy `viterbi_decode` in float32 (ties to the lowest id), ids < 4 become `O`, then
    `fix_singleton_tags`. `merge_tags` is the identity with one model. Batches of 32 sentences in
    document order; everything is packed, so batching only moves the last float bits.
- **sentiment** (`sstplus_charlm`): `models/classifiers/cnn_classifier.py` `CNNClassifier`
  (`model_type` CNN), in `params` of the checkpoint with `extra_vocab` and `labels` `0,1,2`.
  - Input: the sentence's **token** texts (`extract_sentences`), not words, with no lowercasing or
    `simplify_punct`. Each batch is padded at the end to its longest sentence, at least 5 (the widest filter).
  - Per token 2148 = pretrain 100 + delta embedding 100 summed (`extra_wordvec_method` SUM) + charlm
    2048. Pretrain lookup (`map_word`): the token, else without a trailing `'`, else lowercased;
    still unknown gets the learned `unk` vector (padding keeps row 0). The delta vocab (31014) looks
    the token up as written, else id 1. The charlms run over the tokens like the tagger's.
  - A 2-layer biLSTM (300 per direction) over the **unpacked** padded batch, then Conv2d filters 3, 4
    and 5 tokens × 600 (1000 channels each) and one (5, 5) filter with stride (1, 5) (8 channels ×
    120 = 960), each ReLU then max over all positions (`maxpool_width` 1): 3960 → FC 400 → 100 → 3,
    ReLU between. Dropout is off at inference.
  - `label_sentences`: sentences sorted longest first (stable), `split_into_batches` of 5000 tokens
    (longer alone), argmax.
- **The `_nocharlm` models** (`default_fast`). Each config differs from its `_charlm` twin only in
  `charlm: false`; vocabularies, batching and every other layer are the same. Instead of the charlms they
  carry `charmodel.*`, a `common/char_model.py` `CharacterModel` (`Nn.CharacterModel`):
  - Its own char vocab (`vocab.char`, not lowercased, `char_lowercase` false), code points, unknown → UNK 1.
    Char embedding 100 (padding_idx 0), a 1-layer LSTM with learned `charlstm_h_init`/`c_init`, run over
    every word of the batch as its own packed sequence (sorted by length), so batching only moves float bits.
  - **pos** (`combined_nocharlm`): unidirectional (`char_bidirectional` false), hidden 400, attention
    pooling `sum_t sigmoid(char_attn(h_t)) * h_t`, then `trans_char` (Linear 400→125, no bias). Input
    325 = word 75 + trans_pretrained 125 + char 125, in that order. Same `simplify_punct`ed words.
  - **depparse** (`combined_nocharlm`): the same character model (always unidirectional with attention in
    `GraphParser`) + `trans_char` 400→125. ROOT's characters are the single id `ROOT_ID` (3). Input 500 =
    trans_pretrained 125 + word 75 + lemma 75 + tags 50 twice + char 125.
  - **ner** (`ontonotes-ww-multi_nocharlm`): bidirectional, hidden 100, **no** attention: the final forward
    and backward states (`h[-2:]`), 200. Input 300 = word 100 + char 200 → `input_transform` 300→300.
    Reads tokens, as the charlm model does.

## Checkpoint findings (German)

What the German `default`/`default_fast` checkpoints use (Stanza 1.15.0; docs/german-plan.md has the full diff). Every
model but MWT is English's architecture with other vocabularies and sizes, read from the checkpoint:
- **tokenize** (`combined_nocharlm`): 5 `feat_funcs` (no `labeled_field`/`phone_id`/`date_pattern`/`currency`), so
  `rnn.weight_ih_l0` is [256, 37]; `max_seqlen` 400 (tokens over 400 code points become `<UNK>`, windows stay 1000).
- **mwt** (`combined`): a `Seq2SeqModel` (`force_exact_pieces` null), not the classifier. `MwtExpander` runs it through
  the lemmatizer's net, now `Nn.ISeq2SeqNet` (`Seq2SeqNet` in StanzaSharp.Cuda / `ManagedSeq2SeqNet` in Nn; a POS step
  and the edit head are optional, `Seq2SeqConfig.UsesPos`/`Edit`), decoded by `Seq2SeqConfig.Beam` (the lemmatizer:
  `Greedy`):
  - emb 50, vocab 25, biLSTM 2×50, `LSTMCell` 100, soft attention, copy (over every source position: no POS step to
    skip), `max_dec_len` 10 (hdt 12), `never_decode_unk` (`<UNK>` is -inf).
  - A beam search of 5, though the config says `beam_size` 1: mwt/trainer.py passes it positionally where
    `Seq2SeqModel.predict` takes `pos`, so predict's default 5 applies. Rows are beam k · batch + b (h_in, mask, h, c
    repeated); the first step expands beam 0 alone; scores are float32 sums, torch.topk (ties to the lower index here);
    update_state reorders h and c (`ISeq2SeqDecoder.Reorder`). decode scatters the *unrepeated* source into the repeated
    rows, so only beam 0 (rows below batch) mixes in the copy distribution; the other beams keep vocab + log(1 − σ(copy)).
    Greedy decoding had matched German's golden by luck; English partut's `'90s'` needed the beam (found 2026-10-15).
  - Input `<SOS>` + code points + `<EOS>`; DeltaVocab over all the document's candidates (code point order); batches
    of `batch_size` 50 in document order, each sorted like `sort_all`. **Every** candidate goes through the model,
    then the dictionary (17 entries: `im`, `zum`, `ins`, ...) overrides it (`trainer.ensemble`), as in Stanza.
  - Output ids < 4 dropped, unmapped; blank or space-less output keeps the token. Model-only output can be odd: `IM`
    → `In deM` (mwt.json).
- **pos/lemma/depparse** (`combined_charlm`/`combined_nocharlm`, newswiki charlms): as English. STTS XPOS, 23 feats
  (Conllu.Write sorts feats case-insensitively, like Stanza's writer: the tagger's raw order differs).
- **constituency** (`spmrl_charlm`): `retag_method: upos` (the parser reads UPOS), `unary_limit` 8, SPMRL labels,
  trees `(ROOT (VROOT ...))`.
- **ner** (`germeval2014_charlm`, also in `default_fast`; since #215, 2026-10-24: Stanford's re-upload of 2026-10-20 replaced
  the old-format `germeval2014` on fasttextwiki): English's format, conll17 [250000, 100] plus a lowercased delta (71,930
  words), one tag set of 21 BIOES tags over PER/LOC/ORG/MISC (`tag_clfs.0`/`crits.0`), input 2148 = 100 + 2048. The old
  format (no `delta` vocab or `delta_emb`, a plain `TagVocab`, heads `tag_clf.*`/`crit._transitions` that Stanza renames on
  load, `NerTagger.HeadPrefix`) is still read for the alternative `conll03` (fasttextwiki [250000, 300], input 2348) and
  English's `i2b2`. The pipeline loads every pretrain `Pipeline.Dependencies` names (`_pretrains`), and each processor gets
  its model's own.
- **sentiment** (`sb10k_charlm`): as English, `extra_vocab` 24,235.
- **gsd / hdt** (treebank packages: tokenize, mwt, pos, lemma, depparse; `<pkg>_nocharlm` tokenizers with their own
  vocabularies, `gsd`/`hdt` seq2seq MWT, hdt's with `max_dec_len` 12 and 33 dictionary entries):
  - Their taggers predate `tag_columns`: config without `tag_columns`/`tag_column_link` (Stanza's defaults: the three
    native columns, `tag_emb`) and heads named `xpos_hid`/`xpos_clf`/`ufeats_hid`/`ufeats_clf`, which `PosTagger`
    renames like model.py's `remap_legacy_state_dict` before either net reads them.
  - hdt's depparse batches are 1300 words (`batch_size` in its checkpoint, read like every other parser's).
  - `tests/golden/de/gsd/`, `hdt/` (`make_golden.py --lang de --treebank-only`): corpus + validation and `mwt.json`;
    `TreebankPackageTests`.
- **UD divergence study** (2026-10-16, docs/german-divergence.md; `default` and `default_fast` on UD GSD + HDT test,
  652k words): Stanza f32, TorchSharp and managed give identical CoNLL-U (every field), trees, lemmas (also vs Stanza
  float64). Smallest parser margin 1.9e-5, smallest margin / backend difference 11 (EWT 15); lemma margins ≥ 1.8e-3.
  The tools take `--lang`/`--package`/`--processors` and diff whole-pipeline CoNLL-U (`constituency_divergence.py`).
  Benchmark: docs/performance/round-33-german-benchmark.md (2.4–7.4x Stanza; the macOS smoke run's 0.90x was quick-mode
  noise).

## Checkpoint findings (English treebank packages)

What the English treebank packages' checkpoints add to the default package's paths (Stanza 1.15.0; each package is
`<pkg>_nocharlm` tokenizer and lemmatizer, `<pkg>` MWT, `<pkg>_charlm` tagger and parser on conll17 + 1billion):
- **tokenize**: `max_seqlen` 300 (ewt, lines), 400 (partut), 100 (childes); vocabularies of their own. eslspok has
  `use_mwt` false: no `mwt_clf`/`mwt_clf2`, three classes; both nets pad the two MWT classes with -inf, so the shared
  decoding sees five as before.
- **mwt**: ewt, gum, lines, atis, childes are character classifiers like combined; partut's is a seq2seq (1 layer,
  `max_dec_len` 19), decoded by the beam search German's needs too (see German's mwt above).
- **pos**: all predate `tag_columns` (legacy heads, like gsd/hdt). lines and partut have a composite XPOS vocabulary
  (`XPOSVocab`: a CompositeVocab, not keyed; lines `sep` "-", 3 parts; partut `sep` "", one part per character, 4 parts),
  so `tag_hid.xpos` has `composite_deep_biaff_hidden_dim` (100) outputs and `tag_clf.xpos.{i}` one biaffine per part;
  the tag is the parts' argmaxes joined with `sep` without `<EMPTY>` ones, "" or "_" stored as null (`Nn.XposVocab`;
  `PosOutput.Xpos` is one id array per part). A WordVocab's `<EMPTY>` id is "_" (its `ignore`), null too.
- **lemma**: atis is `caseless`: the seq2seq input, DeltaVocab and dictionary lookups use the lowercased word; the edits
  and the fallback use the word as written (trainer.postprocess). eslspok's lemma is `identity` (LemmaProcessor's
  use_identity): lemma = the word's text, no model file (`Pipeline.IdentityLemma`, skipped by `Pipeline.ModelFiles`),
  requiring only tokenize, as in Stanza.
- **depparse**: lines and partut embed the composite XPOS one table per part (`xpos_emb.{i}`), added after UPOS in part
  order (pos_emb += ...); `DepparseBatch.Xpos` is [size, width, `XposParts`], ROOT all ROOT; an unknown part is UNK, a
  missing one EMPTY (CompositeVocab.unit2id). Everything else as combined (5000-word batches).
- **biomedical** (craft, genia: `_nocharlm` tagger and parser on `pretrain/biomed` [100000, 200]; mimic: `_charlm` on
  `pretrain/mimic` [100000, 200] and its own forward/backward charlms, 1024 hidden, 101-char vocab): no mwt; tokenizers
  without `use_mwt` and with 5 `feat_funcs` (like German), `max_seqlen` 400 (craft, genia) and 300 (mimic). Their
  lemmatizers are older: no `copy` key (Seq2SeqModel's default False: no copy gate, `Seq2SeqConfig.Copy`, log-probs
  over the vocabulary alone), no `SOS_tensor`, no `contextual`. Their parsers lack `resolve_head_constraints`, and
  depparse_processor's default is True: after Chu-Liu/Edmonds, head_constraints.py's repair runs
  (`DependencyParser.ResolveHeadConstraints`: labels by each arc's best float32 log_softmax label; while a head has two
  dependents of one group — nsubj/csubj/nsubj:pass/csubj:pass, nsubj:outer/csubj:outer, obj — each choice of the one
  that keeps it reruns CLE with the others' rows plus their best allowed label, and the best tree by float32 summed
  arc + label log-prob wins; at most 5 rounds, exclusions kept). The parser then asks the net for label scores
  (`labelScores`), [size, width, width, relations] per batch. The default package's parsers say false.
- `SelectModels` requires only the processors the package has (eslspok's pos and depparse need no mwt).
- **The `_charlm` tokenizers and lemmatizers** (Alternatives; English and German): the `_nocharlm` twin's config and
  weights plus `CharacterLanguageModelWordAdapter`, whose `per_char_representation` gives the charlm's state after every
  unit (`Nn.IPerCharLanguageModel.PerChar`, both backends), each sequence from (h_init, c_init) **left to right even for the
  backward charlm** (no reversal there), packed (padding `" "`), zeros past its length.
  - tokenize (forward charlm only, `Dependencies`): input `[emb 32 | charlm 1024 | feats]` (English `rnn.weight_ih_l0`
    [256, 1065], German 1061). The charlm reads trainer.predict's raw units, the normalized `Paragraph` units: per row the
    units, then charlm `<PAD>` units (id 0) up to the row's packed length (collate's one, advance_old_batch's fill;
    `Tokenizer.Run`), zeros past it.
  - lemma (both charlms): encoder input `[emb 50 | forward 1024 | backward 1024]` (2098). Per word the states over
    `"\n" + word + " "` (the source text: lowercased for caseless atis), n + 2 of them, at encoder steps 0 to n + 1: the
    UPOS step gets the state after `"\n"`, `<SOS>` the next, and the last step (`<EOS>`) zeros (embed appends its
    raw_zeros row at the end, not where the UPOS step is). `Seq2SeqConfig.Contextual`, `ISeq2SeqNet.Encode`'s `contextual`.
- `tests/golden/<package>/` (`make_golden.py --treebank-only [--packages ...]`): corpus + validation (13 files) and
  `mwt.json` where the package has mwt; `combined` is checked against `depparse/` (same models). The tests read the .pt
  files from `Repo.StanzaModels` (`Repo.ModelsFor(lang, package)`); rows skip when a package's files are missing.

## Checkpoint findings (English coref on roberta-large, #210)

`gum-nospeakers_roberta-large-lora`, `gum-speakers_roberta-large-lora` and `ontonotes-singletons_roberta-large-lora`
(2026-11-05, read from their configs and Stanza 1.15.0's `models/coref`). Same keys, shapes and head as
`udcoref_xlm-roberta-lora` (docs/coref-plan.md); their configs differ from it only in:

- `bert_model` `roberta-large` (byte-level BPE, `add_prefix_space` from `tokenizer_kwargs`; tokenizer.json is
  roberta-base's). `build_doc` applies `TOKENIZER_MAPS["roberta-large"]`: the words `.` `,` `!` `?` `:` `;` `'s` become
  that one token, without the `Ġ` the tokenizer would add (`CorefResolver.MapTokens`). `TOKENIZER_FILTERS` is albert's only.
- `use_zeros` false (gum-nospeakers, ontonotes-singletons): `CorefModel.__init__` zeroes the zeros predictor's last
  layer, then `load_state_dicts` loads the saved one, which is zero too (trained without zeros). Its score is exactly 0,
  never `> 0`, so no zero mention; no code path of its own.
- `full_pairwise` true (gum-speakers): `PairwiseEncoder` returns `cat((speaker_emb[same_speaker], distance_emb))`, so
  the anaphoricity layer reads 3 × 1024 + 40. `sentence.speaker` comes only from the tokenizer's `speaker_delim` or a
  `# speaker` comment, which StanzaSharp has neither of: every word's speaker is `_`, every pair the same speaker
  (`speaker_emb[1]`), folded into the per-bucket features (`ManagedCorefNet.PairFeatures`, both backends).
- `a_scoring_batch_size` 64 (gum-speakers; 128 otherwise): the TorchSharp net's pair blocks follow it, as `run` does.
- `train_epochs`, `bert_learning_rate`, data paths: training only.

## Checkpoint findings (Spanish and French coref, #282)

Spanish's and French's packages (`default`, `default_fast`, `default_accurate`) list the optional coref model
`udcoref_xlm-roberta-lora` (2026-11-16, read from resources.json, the checkpoint's config and Stanza 1.15.0's
`models/coref`). It is the **same file** as English's and German's: resources.json gives all four languages MD5
`952f55dad09d2350249ed1e2a15a34f8`, and the downloaded `es/coref/` and `fr/coref/` files hash alike (135,847,428 bytes).
One multilingual model, trained on `gerrom_udcoref` (CorefUD's Germanic and Romance treebanks together):

- `bert_model` `FacebookAI/xlm-roberta-large` (the same 2.24 GB `pytorch_model.bin` and Unigram tokenizer.json),
  `lora` true (rank 64, alpha 128), `bert_finetune` true, `use_zeros` true, `full_pairwise` false,
  `a_scoring_batch_size` 128, `rough_k` 50, `max_span_len` 64, `singletons` true; no `lang`/`langs`, so nothing
  language-specific in the net. `TOKENIZER_MAPS` and `TOKENIZER_FILTERS` have no entry for XLM-R.
- **No code path the English port lacks.** What differs is the input: Spanish and French MWT expansion (`del`, `al`,
  `du`, `au`, clitics such as `Dámelo`) gives coref more words than tokens, which German's `zum`/`im` already covers.
- `stanzasharp compare` (Python Stanza 1.15.0; es and fr enabled locally in `Alternatives` and `Transformers`, not
  committed) on `tests/golden/languages/{es,fr}/text.txt` and a coref text per language (pronouns, possessives, dialogue,
  MWTs; 16–17 sentences, about 250 words): **byte-identical CoNLL-U** with every processor of es `default` (with
  constituency and sentiment), fr `default` and fr `default_fast`, all with coref; the TorchSharp backend's CoNLL-U equals
  the managed one's on every run. About 35 chains per text; no zero mention predicted on these texts (the zero path is
  language-independent and covered by `coref/zeros/`).
- Offered (owner's decision, 2026-12-06, #282): an `Alternatives` and `Transformers` entry each; golden data on three
  texts per language (`tests/golden/languages/{es,fr}/coref/`: es 16 chains, 97 mentions; fr 46 chains, 126 mentions;
  no zero mentions), golden shard 4. CI links the coref `.pt` to en's, which showed that `TorchCheckpoint.Load` took a
  symbolic link's own length as the file's (fixed: it reads the target's).

## Checkpoint findings (Odia, `or`)

Odia's `default` package (2026-11-05, read from its configs and Stanza 1.15.0's `models/common/bert_embedding.py`):
tokenize and lemma `odtb_nocharlm`, ner `ilner_nocharlm` (paths the other languages already use), and pos and depparse
`odtb_muril-large-cased`, on `google/muril-large-cased` (BertModel: 24 layers, hidden 1024, 16 heads, FFN 4096, 512
positions, two token types; `bert.` weights in a zip `pytorch_model.bin`, 2.0 GB):

- Both frozen (`bert_finetune` false, `use_peft` false, no LoRA keys); `pretrain` false, so no word vectors though
  resources.json lists `fasttext157` (`PretrainIfAny`, as for the `_nopretrain` languages); no charlm.
- pos: `bert_hidden_layers` null, so the legacy mix (no `bert_layer_mix` weights); depparse: `bert_hidden_layers` 4
  with its `bert_layer_mix.weight`. Both paths already ported for ELECTRA.
- config.json has no `layer_norm_eps`: transformers' BertConfig default, 1e-12 (`TransformerConfig`).
- tokenizer_config.json has no `model_max_length`: Stanza's `update_max_length` sets 512 for this name
  (`TransformerEmbedder.ReadMaxLength`). It goes by the name, so make_golden.py and the tool's compare.py, which load
  the transformer from a local path, apply it themselves.
- vocab.txt (197,285 lines) is read by the tokenizers library's `WordPiece::read_file`, which trims each line's trailing
  white space: 27 lines end in U+00A0 or U+202F (`ମନ୍ଦିର `), and the trimmed word takes that later line's id, 169822
  instead of 3643 (`WordPiece.LoadDirectory`; `compare` found it as one changed head). The whitespace-only lines become
  the empty key, which no piece reaches. `tests/golden/languages/or/tokenizer_google_muril-large-cased.json` holds the
  cases (`LanguageGoldenTests` checks it in Odia's rows).
- Not in `BAD_TOKENIZERS` (only `google/muril-base-cased` is), so fix_blank_tokens behaves as for ELECTRA.

## Checkpoint findings (`default_accurate`: es, it, pt, fr, nl)

Read 2026-12-28 from the checkpoints, Stanza 1.15.1 and transformers 5.20.1. Every tagger, parser and NER model is frozen
(`bert_finetune` and `use_peft` false) with `pretrain` and `charlm`; `bert_hidden_layers` is null for pos and ner, 4 with
its mix for depparse and constituency. LoRA adapters (`use_peft`): es sentiment `tass2020_bertin-roberta`, it constituency
`vit_electra` and pt constituency `cintil_bertimbau` (both TOP_DOWN); es constituency `combined_bertin-roberta` (IN_ORDER)
has none (`bert_lora` null). Paths already ported.

| | transformer | architecture | tokenizer |
|---|---|---|---|
| es | bertin-project/bertin-roberta-base-spanish | RobertaModel, 12 × 768 | byte-level BPE |
| it | dbmdz/electra-base-italian-xxl-cased-discriminator | ElectraModel, 12 × 768 | vocab.txt WordPiece, cased |
| pt | neuralmind/bert-large-portuguese-cased | BertModel, 24 × 1024 | vocab.txt WordPiece, cased; no `model_max_length` |
| fr | camembert/camembert-large (now almanach/camembert-large) | CamembertModel = RobertaModel, 24 × 1024 | Unigram |
| nl | DTAI-KULeuven/robbert-2023-dutch-large | RobertaModel, 24 × 1024 | byte-level BPE |

- transformers rebuilds fr's and nl's tokenizers from the vocabulary (and charsmap or merges) and ignores the rest of
  tokenizer.json: CamemBERT's `Precompiled` + `Strip` + `Replace` and lone `Metaspace` run as XLM-R's steps, RobBERT's
  `Whitespace` + `ByteLevel` + `Punctuation` as `ByteLevel` alone.
- RobBERT's vocabulary lacks the symbols of some bytes and its BPE has no `unk_token`: the library leaves such a symbol out
  before merging, so a word of them alone has no piece (then Stanza's fix_blank_tokens). StanzaSharp threw.
- On 10,399 words (the golden texts' and random Unicode) es, fr and nl gave transformers' ids on all. it and pt differed on
  11 random strings, each with a rare symbol: the ones looked at are characters newer than the tokenizers library's
  Unicode tables, which .NET counts as punctuation. `WordPiece` is the other languages' too; not changed.

## Checkpoint findings (Swedish, `sv`)

Swedish's packages beyond `default` (2026-11-09, read from their configs and Stanza 1.15.0's
`models/common/bert_embedding.py`): `default_fast` (pos, depparse `talbanken_nocharlm`), `lines` and `talbanken`
(tokenize, pos, lemma, depparse), and `default_accurate` (tokenize, lemma `talbanken_charlm`; pos, depparse
`talbanken_kb-swedish-bert`; ner `suc3shuffle`). Every model's dependencies are `pretrain/conll17` and the `conll17`
charlms, as `default`'s. All of them, and the alternatives `lines_charlm` (tokenize, lemma), `lines_nocharlm` and
`lines_kb-swedish-bert` (pos, depparse), matched Python Stanza byte for byte in `compare` on a 25-sentence text with no
code change, except KB-BERT's maximum length:

- pos and depparse `*_kb-swedish-bert` read `KBLab/bert-base-swedish-cased` (BertModel: 12 layers, hidden 768, 12
  heads, FFN 3072, 512 positions, two token types; `bert.` weights and an MLM head in a zip `pytorch_model.bin`, 501 MB;
  CC0 1.0). Both frozen (`bert_finetune` false, `use_peft` false, no LoRA keys); `pretrain` and `charlm` true. pos:
  `bert_hidden_layers` null (the legacy mix); depparse: 4 with its `bert_layer_mix.weight`. Paths already ported.
- vocab.txt WordPiece, cased: tokenizer_config.json is `{"do_lower_case": false, "strip_accents": false}`, and
  added_tokens.json is empty. No vocab.txt line ends in white space.
- tokenizer_config.json has no `model_max_length`, and `update_max_length` doesn't list this name, so transformers'
  limit is its VERY_LARGE_INTEGER: Stanza never runs a sentence in windows and crashes (`RuntimeError: The expanded size
  of the tensor (603) must match the existing size (512)`) on one of more than 512 pieces. StanzaSharp throws an
  `ArgumentException` there instead (owner's decision, 2026-11-09; `TransformerEmbedder.TokenizerMaxLength` null).
- `tests/golden/languages/sv/tokenizer_KBLab_bert-base-swedish-cased.json` holds the tokenizer cases (å, ä, ö, combining
  accents, abbreviations, numbers and units; `LanguageGoldenTests` checks it in Swedish's rows).
- Not offered: ner `suc3licensed` (withheld 2026-11-09 until its licence was checked; findings 2026-11-16 in
  docs/swedish.md, #280; not offered, owner's decision 2026-12-06). Same architecture and config as `suc3shuffle`
  (charlm, word_emb_dim 100,
  hidden_dim 256, one layer, BIOES; only `shorthand` `sv_suc3` and the train/dev files differ). Its tag vocabulary holds
  SUC's manual name types in lower case (`person`, `place`, `inst`, `work`, `product`, `event`, `animal`, `myth`,
  `other`; no TME or MSR), so its output layer is wider. It ran with no new code: `stanzasharp compare` was byte for
  byte on 12 texts.
