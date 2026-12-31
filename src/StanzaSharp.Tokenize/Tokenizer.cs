using System.Buffers;
using System.Text;
using System.Text.RegularExpressions;
using StanzaSharp.Nn;
using StanzaSharp.Nn.Managed;
using Postprocessor = System.Func<
    System.Collections.Generic.IReadOnlyList<System.Collections.Generic.IReadOnlyList<StanzaSharp.PostprocessorToken>>,
    System.Collections.Generic.IEnumerable<System.Collections.Generic.IEnumerable<StanzaSharp.PostprocessorToken>>>;

namespace StanzaSharp.Tokenize;

/// <summary>
/// Splits raw text into sentences and tokens, following Stanza's TokenizeProcessor
/// (stanza/models/tokenization/data.py and utils.py).
/// </summary>
/// <remarks>
/// The model sees one unit per Unicode code point, like Python's <c>str</c>. Offsets
/// (<c>StartChar</c>/<c>EndChar</c>) are UTF-16 indices into the input string, so they differ from
/// Stanza's code-point offsets only after characters outside the BMP (e.g. emoji).
/// </remarks>
internal sealed partial class Tokenizer : IDisposable
{
    // TokenizeProcessor.MAX_SEQ_LENGTH_DEFAULT, used when the config has no max_seqlen. output_predictions windows
    // paragraphs at max(1000, max_seqlen); TokenizeProcessor.process then replaces tokens longer than max_seqlen.
    private const int MaxSeqLenDefault = 1000;
    private const string LongTokenReplacement = "<UNK>";

    // data.py: NEWLINE_WHITESPACE_RE, WHITESPACE_RE. Python's \s also matches \x1c-\x1f; .NET's doesn't.
    [GeneratedRegex(@"\n[\s\x1c-\x1f\u0080-\u009f]*\n")]
    private static partial Regex ParagraphBreak();

    // Python's \b: its word characters are str.isalnum() plus '_', so superscript digits and other
    // No/Nl characters count (3/14/2023² has no boundary after 2023) and combining marks do not,
    // unlike .NET's \w (L, Mn, Nd, Pc, and ZWJ/ZWNJ for \b). B stands for Python's \b in the patterns below.
    private const string PyWord = @"[\p{L}\p{N}_]";
    private const string B = "(?:(?<=" + PyWord + ")(?!" + PyWord + ")|(?<!" + PyWord + ")(?=" + PyWord + "))";

    // data.py: STRUCTURAL_FEATURES, in the order features are appended. Source-generated: the interpreter took ~5% of
    // the tokenizer's time (docs/performance/round-14-avx-512-kernels.md).
    [GeneratedRegex(B + @"[A-Z][a-zA-Z]*(?:\s[A-Z][a-zA-Z]*){0,2}\s*:")]
    private static partial Regex LabeledField();

    [GeneratedRegex(@"\(\d{3}\)\s?\d{3}-\d{4}|" + B + @"\d{3}-\d{3}-\d{4}" + B + "|" + B + @"x\d{3,5}" + B)]
    private static partial Regex PhoneId();

    [GeneratedRegex(B + @"\d{1,2}/\d{1,2}/\d{2,4}" + B + "|" + B
        + @"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}" + B)]
    private static partial Regex DatePattern();

    [GeneratedRegex(@"\$\s?\d[\d,]*(?:\.\d+)?")]
    private static partial Regex Currency();

    private static readonly (string Name, Regex Re)[] StructuralFeatures =
    [
        ("labeled_field", LabeledField()),
        ("phone_id", PhoneId()),
        ("date_pattern", DatePattern()),
        ("currency", Currency()),
    ];

    // utils.py: EMAIL_RAW_RE and URL_RAW_RE, combined as MASK_RE. Matches are forced into one token.
    private const string EmailUnquotedRe = """"[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*"""";
    private const string EmailQuotedRe = """"(?:"(?:[\x01-\x08\x0b\x0c\x0e-\x1f\x21\x23-\x5b\x5d-\x7f]|\\[\x01-\x09\x0b\x0c\x0e-\x7f])*")"""";
    private const string EmailDomainRe = """"(?:(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]*[a-z0-9])?|\[(?:(?:(?:2(?:5[0-5]|[0-4][0-9])|1[0-9][0-9]|[1-9]?[0-9]))\.){3}(?:(?:2(?:5[0-5]|[0-4][0-9])|1[0-9][0-9]|[1-9]?[0-9])|[a-z0-9-]*[a-z0-9]:(?:[\x01-\x08\x0b\x0c\x0e-\x1f\x21-\x5a\x53-\x7f]|\\[\x01-\x09\x0b\x0c\x0e-\x7f])+)\])"""";
    private const string UrlPrefixedRe = """"(?:https?:\/\/(?:www\.|(?!www))[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s"]{2,}|www\.[a-zA-Z0-9][a-zA-Z0-9-]+[a-zA-Z0-9]\.[^\s"]{2,}|https?:\/\/(?:www\.|(?!www))[a-zA-Z0-9]+\.[^\s"]{2,}|www\.[a-zA-Z0-9]+\.[^\s"]{2,})"""";
    private const string UrlDomainRe = """"[a-zA-Z0-9]+\.(?:gov|org|edu|net|com|co)(?:\.[^\s"]{2,})"""";

    /// <summary>Stanza's MASK_RE. Searching with it is quadratic on long runs (<c>aaaa...</c>, <c>a.a.a...</c>), so <see cref="NextMask"/> finds its matches.</summary>
    internal const string MaskPattern = "(?:(?:" + EmailUnquotedRe + "|" + EmailQuotedRe + ")@" + EmailDomainRe + "|" + UrlPrefixedRe + "|" + UrlDomainRe + ")";

    [GeneratedRegex(@"\G" + MaskPattern)]
    private static partial Regex MaskAtRe();

    // MASK_RE whose unquoted local part and bare domain start only where a run of their characters does (Stanza 1.16's
    // MASK_SEARCH_RE): the rest of a run isn't tried again from each of its positions.
    [GeneratedRegex("(?:(?:" + EmailStartGuard + EmailUnquotedRe + "|" + EmailQuotedRe + ")@" + EmailDomainRe + "|" + UrlPrefixedRe + "|(?<![a-zA-Z0-9])" + UrlDomainRe + ")")]
    private static partial Regex MaskSearchRe();

    private const string EmailStartGuard = """"(?<![a-z0-9!#$%&'*+/=?^_`{|}~-])(?<![a-z0-9!#$%&'*+/=?^_`{|}~-]\.)"""";

    /// <summary>
    /// The first match of <see cref="MaskPattern"/> at or after <paramref name="pos"/>, which is 0 or the end of the match
    /// before (Stanza 1.16's find_masks). A match starting inside a run also matches from the run's start, unless the match
    /// before took that start: so the pattern itself is tried at <paramref name="pos"/> first (and after a <c>.</c> there,
    /// which can separate two parts of a local part).
    /// </summary>
    internal static bool NextMask(string text, int pos, out int start, out int end)
    {
        (start, end) = (0, 0);
        if (pos >= text.Length)
            return false;
        var match = MaskAtRe().Match(text, pos);
        if (!match.Success && text[pos] == '.')
            match = MaskAtRe().Match(text, pos + 1);
        if (!match.Success)
            match = MaskSearchRe().Match(text, pos);
        (start, end) = (match.Index, match.Index + match.Length);
        return match.Success;
    }

    /// <summary>
    /// Every match of <see cref="MaskPattern"/> contains one of these (the pattern is case-sensitive), so a paragraph without
    /// any is skipped. Read off the pattern's alternatives: an e-mail has a literal <c>@</c> after its local part; the
    /// four URL forms start <c>https?:\/\/</c> (<c>://</c>) or <c>www\.</c>; the last one has
    /// <c>\.(?:gov|org|edu|net|com|co)</c>, and ".com" contains ".co". <c>MaskLiterals_*</c> tests check it.
    /// </summary>
    internal static readonly SearchValues<string> MaskLiterals =
        SearchValues.Create(["@", "://", "www.", ".gov", ".org", ".edu", ".net", ".co"], StringComparison.Ordinal);

    private readonly ITokenizerNet _net;
    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>> _vocabBySpan;
    private readonly int _unkId, _padId, _featDim, _maxSeqLen, _window;
    private int _batchSize; // set once: the constructor or WithBatchSize's copy
    private readonly string[] _featFuncs;
    private readonly Regex?[] _featRes; // per feature: its structural pattern, or null for a per-unit one
    private readonly IPerCharLanguageModel? _charlm; // a _charlm model's forward charlm, run over the raw units
    private readonly int _charlmPad;
    private readonly int _numDictFeat;        // num_dict_feat with use_dictionary, else 0
    private readonly LexiconDictionary? _dictionary;
    private readonly bool _skipNewline;       // config skip_newline (zh): a newline inside a paragraph is no unit
    private readonly bool _replacesSpaces;    // Vocab.lang_replaces_spaces (zh, ja, ko): a token's spaces are removed
    private readonly bool _ittbShorthand;     // output_predictions' la_ittb hack: ':' and ';' end a sentence

    /// <param name="net">Builds the network from the checkpoint (a backend's, e.g. <see cref="ManagedTokenizerNet"/>).</param>
    /// <param name="charlm">The forward charlm a <c>_charlm</c> model reads (config <c>charlm</c>); else null.</param>
    internal Tokenizer(Checkpoint ckpt, Func<Checkpoint, ITokenizerNet> net, IPerCharLanguageModel? charlm = null)
    {
        var config = ckpt.Root["config"]!;

        // A charlm the model doesn't read is ignored, as the tagger and the parsers do (a model of the caller's own may
        // replace a _charlm one: PipelineOptions.ModelPaths).
        bool readsCharlm = config["charlm"]?.GetValue<bool>() == true;
        if (readsCharlm && charlm == null)
            throw new ArgumentException("This tokenizer reads a forward charlm; none was given", nameof(charlm));
        _charlm = readsCharlm ? charlm : null;
        _charlmPad = charlm?.Id("<PAD>") ?? 0;
        _net = net(ckpt);
        _vocab = Checkpoint.UnitToId(ckpt.Root["vocab"]);
        _vocabBySpan = _vocab.GetAlternateLookup<ReadOnlySpan<char>>();
        _unkId = _vocab["<UNK>"];
        _padId = _vocab["<PAD>"];
        _batchSize = config["batch_size"]!.GetValue<int>();
        _featDim = config["feat_dim"]!.GetValue<int>();
        _maxSeqLen = config["max_seqlen"]?.GetValue<int>() ?? MaxSeqLenDefault;
        _window = Math.Max(MaxSeqLenDefault, _maxSeqLen);
        _skipNewline = config["skip_newline"]?.GetValue<bool>() == true;
        _ittbShorthand = config["shorthand"]?.GetValue<string>() == "la_ittb";
        var lang = ckpt.Root["vocab"]?["lang"]?.GetValue<string>() ?? "";
        _replacesSpaces = lang.StartsWith("zh", StringComparison.Ordinal) || lang.StartsWith("ja", StringComparison.Ordinal)
            || lang.StartsWith("ko", StringComparison.Ordinal);

        // trainer.load: a model with a lexicon builds create_dictionary from it; data.py reads it when use_dictionary.
        if (config["use_dictionary"]?.GetValue<bool>() == true)
        {
            _numDictFeat = config["num_dict_feat"]!.GetValue<int>();
            _dictionary = new LexiconDictionary(Checkpoint.Strings(ckpt.Root["lexicon"]
                ?? throw new InvalidDataException("use_dictionary is set but the checkpoint has no lexicon")));
        }

        // data.py para_to_sentences: per-character features in config order, then the
        // position features, then the structural features in STRUCTURAL_FEATURES order.
        var funcs = config["feat_funcs"]!.AsArray().Select(f => f!.GetValue<string>()).ToHashSet();
        string[] perChar = ["space_before", "capitalized", "numeric"];
        _featFuncs =
        [
            .. config["feat_funcs"]!.AsArray().Select(f => f!.GetValue<string>()).Where(perChar.Contains),
            .. new[] { "end_of_para", "start_of_para" }.Where(funcs.Contains),
            .. StructuralFeatures.Select(s => s.Name).Where(funcs.Contains),
        ];
        var unknown = funcs.Except(_featFuncs).ToList();
        if (unknown.Count > 0)
            throw new NotSupportedException($"Unknown tokenizer feature functions: {string.Join(", ", unknown)}");
        if (_featFuncs.Length + 2 * _numDictFeat != _featDim)
            throw new InvalidOperationException($"feat_dim is {_featDim} but {_featFuncs.Length} features and {2 * _numDictFeat} dictionary features are configured");
        _featRes = [.. _featFuncs.Select(name => StructuralFeatures.FirstOrDefault(s => s.Name == name).Re)];
    }

    /// <summary>Loads <c>basePath.json</c> + <c>basePath.safetensors</c> (or <c>basePath.pt</c>), e.g. <c>models/converted/en/tokenize/combined_nocharlm</c>, on the managed backend.</summary>
    /// <param name="charlm">The forward charlm of a <c>_charlm</c> model; null for the others.</param>
    public static Tokenizer LoadManaged(string basePath, ManagedCharLanguageModel? charlm = null) =>
        new(Checkpoint.Load(basePath), ckpt => new ManagedTokenizerNet(ckpt), charlm);

    /// <param name="splitSentences">False is Stanza's <c>tokenize_no_ssplit</c>: each paragraph is one sentence.</param>
    /// <param name="postprocessor">Stanza's <c>tokenize_postprocessor</c> (see <see cref="Postprocess"/>), or null.</param>
    public Document Process(string text, bool splitSentences = true, CancellationToken cancellationToken = default,
        Postprocessor? postprocessor = null)
    {
        var paragraphs = SplitParagraphs(text);
        var preds = Predict(paragraphs, cancellationToken);

        var doc = new Document { Text = text };
        for (int i = 0; i < paragraphs.Count; i++)
            Decode(paragraphs[i], preds[i], doc, splitSentences, keepLongTokens: postprocessor != null);
        if (postprocessor != null)
            doc = Postprocess(doc, postprocessor);
        MarkWhitespace(doc);
        return doc;
    }

    /// <summary>
    /// utils.postprocess_doc: <paramref name="postprocessor"/> gets every sentence's token texts with their multi-word flags
    /// and returns the sentences it wants; each token is found in the text after the previous one
    /// (reassemble_doc_from_tokens), a hand-given expansion becomes the token's words, and only then are tokens over
    /// <c>max_seqlen</c> replaced, as TokenizeProcessor.process does.
    /// </summary>
    /// <remarks>
    /// Stanza shifts a hand-expanded token's word ids by the number of automatic MWT expansions earlier in the whole
    /// document (set_mwt_expansions' SKIP branch adds idx_e), which breaks its dependency trees; here the words are
    /// numbered as written.
    /// </remarks>
    internal Document Postprocess(Document doc, Postprocessor postprocessor)
    {
        var text = doc.Text!;
        List<IReadOnlyList<PostprocessorToken>> input =
            [.. doc.Sentences.Select(s => (IReadOnlyList<PostprocessorToken>)[.. s.Tokens.Select(t => new PostprocessorToken(t.Text, t.IsMwtCandidate))])];
        var output = postprocessor(input) ?? throw new InvalidOperationException("The tokenize postprocessor returned null");
        var result = new Document { Text = text };
        int offset = 0;
        foreach (var tokens in output)
        {
            var sent = NewSentence(result);
            foreach (var given in tokens ?? throw new InvalidOperationException("The tokenize postprocessor returned a null sentence"))
            {
                var word = given?.Text ?? throw new InvalidOperationException("The tokenize postprocessor returned a null token");
                int start = word.Length == 0 ? -1 : text.IndexOf(word, offset, StringComparison.Ordinal);
                if (start < 0)
                {
                    int from = Math.Max(0, offset - 20), to = Math.Min(text.Length, offset + 20);
                    throw new InvalidOperationException($"Could not find word |{word}| starting from char_offset {offset}. Surrounding text: |{text[from..to]}|. "
                        + "Did the tokenize postprocessor add or remove a character such as a space when combining tokens?");
                }

                int end = start + word.Length;
                var token = new Token { Text = word, StartChar = start, EndChar = end, IsMwtCandidate = given.IsMultiWord && given.Expansion == null };
                if (given.Expansion != null)
                {
                    token.SetWords(string.Join(" ", given.Expansion));
                }
                else
                {
                    token.Words.Add(new Word { Text = word, StartChar = start, EndChar = end });
                }

                sent.Tokens.Add(token);
                offset = end;
            }

            if (sent.Tokens.Count == 0)
                throw new InvalidOperationException("The tokenize postprocessor returned an empty sentence");
            int id = 1;
            foreach (var w in sent.Words)
                w.Id = id++;
            FinishSentence(sent, result);
        }

        // TokenizeProcessor.process: len(token['text']) > max_seqlen, in code points.
        foreach (var token in result.Sentences.SelectMany(s => s.Tokens))
        {
            if (token.Text.EnumerateRunes().Count() > _maxSeqLen)
            {
                token.Text = LongTokenReplacement;
                if (token.Words.Count == 1)
                    token.Words[0].Text = LongTokenReplacement;
            }
        }

        return result;
    }

    /// <summary>
    /// TokenizeProcessor.bulk_process: tokenizes <paramref name="texts"/> joined by <c>"\n\n"</c> in one call, then
    /// gives each text its own document, with offsets relative to that text.
    /// </summary>
    public List<Document> Process(IReadOnlyList<string> texts, bool splitSentences = true, CancellationToken cancellationToken = default,
        Postprocessor? postprocessor = null) =>
        Split(Process(string.Join("\n\n", texts), splitSentences, cancellationToken, postprocessor), texts);

    /// <summary>
    /// The second half of bulk_process: deals out <paramref name="combined"/>'s sentences (tokenized from
    /// <paramref name="texts"/> joined by <c>"\n\n"</c>) to one document per text, as Stanza does: a sentence goes to the
    /// current text while its last token ends inside it. Sentence ids continue across documents, as in Stanza.
    /// </summary>
    internal static List<Document> Split(Document combined, IReadOnlyList<string> texts)
    {
        var docs = new List<Document>(texts.Count);
        int offset = 0, next = 0;
        foreach (var text in texts)
        {
            var doc = new Document { Text = text };
            while (next < combined.Sentences.Count && combined.Sentences[next].Tokens[^1].EndChar - offset <= text.Length)
                doc.Sentences.Add(combined.Sentences[next++]);
            foreach (var token in doc.Sentences.SelectMany(s => s.Tokens))
            {
                token.StartChar -= offset;
                token.EndChar -= offset;
                foreach (var word in token.Words)
                {
                    word.StartChar -= offset;
                    word.EndChar -= offset;
                }
            }

            // The joining "\n\n" is not part of either text.
            if (doc.Sentences.Count > 0)
            {
                var last = doc.Sentences[^1].Tokens[^1];
                last.SpaceAfter = text[last.EndChar!.Value..];
                var first = doc.Sentences[0].Tokens[0];
                first.SpacesBefore = text[..first.StartChar!.Value];
            }

            docs.Add(doc);
            offset += text.Length + 2;
        }

        return docs;
    }

    /// <summary>
    /// TokenizeProcessor.process_pre_tokenized_text: one sentence per list, the tokens kept as given. The document's
    /// text is every token joined by single spaces, and the offsets point into it. Nothing is marked for MWT expansion.
    /// </summary>
    public static Document Pretokenized(IReadOnlyList<IReadOnlyList<string>> sentences)
    {
        var doc = new Document { Text = string.Join(" ", sentences.Select(s => string.Join(" ", s))) };
        int start = 0;
        foreach (var tokens in sentences)
        {
            var sent = NewSentence(doc);
            foreach (var text in tokens)
            {
                int end = start + text.Length;
                var token = new Token { Text = text, StartChar = start, EndChar = end };
                token.Words.Add(new Word { Id = sent.Tokens.Count + 1, Text = text, StartChar = start, EndChar = end });
                sent.Tokens.Add(token);
                start = end + 1;
            }

            FinishSentence(sent, doc);
        }

        MarkWhitespace(doc);
        return doc;
    }

    /// <summary>Document.mark_whitespace: the text between tokens, from the original string.</summary>
    private static void MarkWhitespace(Document doc)
    {
        var text = doc.Text!;
        var tokens = doc.Sentences.SelectMany(s => s.Tokens).ToList();
        for (int i = 0; i < tokens.Count; i++)
        {
            int end = tokens[i].EndChar!.Value;
            int next = i + 1 < tokens.Count ? tokens[i + 1].StartChar!.Value : text.Length;

            // One shared " " for the usual case, not a new string per token (24 bytes each on large documents).
            tokens[i].SpaceAfter = text.AsSpan(end, next - end) is " " ? " " : text[end..next];
        }

        if (tokens.Count > 0)
            tokens[0].SpacesBefore = text[..tokens[0].StartChar!.Value];
    }

    /// <summary>Log-probabilities [len + 1, 5] for one paragraph run alone, as Stanza pads it. For tests.</summary>
    internal float[] ParagraphLogits(string paragraph, out long[] shape)
    {
        var para = SplitParagraphs(paragraph).Single();
        shape = [para.Length + 1, Classes];
        RentInputs(para);
        try
        {
            return Run([para], [0], para.Length + 1, [para.Length + 1], default);
        }
        finally
        {
            ReturnInputs(para);
        }
    }

    // ----- input: paragraphs of code-point units -----

    /// <summary>
    /// A paragraph's units, one code point each, whitespace normalized to " " (runs of it kept once), as one string and
    /// each unit's place in it. The model's inputs are built per batch (<see cref="RentInputs"/>), not kept for the call.
    /// </summary>
    private sealed class Paragraph
    {
        public required string Text;     // the units, concatenated
        public required int[] UnitStart; // [Length + 1]: unit i is Text[UnitStart[i]..UnitStart[i + 1]]
        public required int[] Starts;    // UTF-16 offset of each unit in the original text, where it has the same length
        public bool MayHaveMask;         // contains one of MaskLiterals, so MaskPattern may match

        // While its batch runs: rented, the first Length (ids, charlm ids) and Length * featDim (features) elements valid.
        public long[]? Ids;
        public float[]? Feats;
        public int[]? CharlmIds; // with a charlm

        public int Length => UnitStart.Length - 1;

        /// <summary>Unit i is " " (no other unit starts with a space).</summary>
        public bool IsSpace(int i) => Text[UnitStart[i]] == ' ';

        public int End(int i) => Starts[i] + UnitStart[i + 1] - UnitStart[i];

        /// <summary>
        /// The units as one char each, for the regexes Stanza runs over code points (STRUCTURAL_FEATURES, MASK_RE), so a
        /// match's index is a unit index. A unit outside the BMP becomes a BMP char of its kind for those patterns (none
        /// names a non-BMP char): ٠ (Nd: \d and a word character) for a decimal digit, ª (Lo: a word character) for
        /// another letter or number, U+FFFD otherwise. As a surrogate pair, a non-BMP letter was no word character for
        /// \b (so "𠀁C:" matched labeled_field) and counted twice for [^\s"]{2,}.
        /// </summary>
        public string CodePoints => _codePoints ??= Text.Length == Length ? Text : string.Create(Length, this, static (span, p) =>
        {
            for (int i = 0; i < span.Length; i++)
            {
                var rune = Rune.GetRuneAt(p.Text, p.UnitStart[i]);
                span[i] = rune.IsBmp ? (char)rune.Value
                    : Rune.IsDigit(rune) ? '٠'
                    : Rune.IsLetter(rune) || Rune.IsNumber(rune) ? 'ª'
                    : '�';
            }
        });

        private string? _codePoints;
    }

    private List<Paragraph> SplitParagraphs(string text)
    {
        var result = new List<Paragraph>();
        int pos = 0;
        foreach (Match m in ParagraphBreak().Matches(text))
        {
            AddParagraph(text, pos, m.Index, result);
            pos = m.Index + m.Length;
        }

        AddParagraph(text, pos, text.Length, result);
        return result;
    }

    private void AddParagraph(string text, int start, int end, List<Paragraph> result)
    {
        while (end > start && PyString.IsSpace(text[end - 1]))
            end--;
        if (end == start)
            return;

        // At most one unit and one char per UTF-16 char of the input: rented scratch, then exact copies.
        int max = end - start;
        var offsets = ArrayPool<int>.Shared.Rent(2 * max + 1); // unit starts in the text [0, max], then in the input
        var chars = ArrayPool<char>.Shared.Rent(max);
        try
        {
            int n = 0, length = 0, pos = start;
            foreach (var rune in text.AsSpan(start, end - start).EnumerateRunes())
            {
                // DataLoader: with skip_newline a newline inside the paragraph is dropped before anything else.
                if (_skipNewline && rune.Value == '\n')
                {
                    pos++;
                    continue;
                }

                bool space = rune.IsBmp && (PyString.IsSpace((char)rune.Value) || rune.Value is >= 0x80 and <= 0x9f);

                // filter_consecutive_whitespaces: keep the first of a run of spaces.
                if (!(space && length > 0 && chars[length - 1] == ' '))
                {
                    offsets[n] = length;
                    offsets[max + 1 + n] = pos;
                    n++;
                    if (space)
                        chars[length++] = ' ';
                    else
                        length += rune.EncodeToUtf16(chars.AsSpan(length));
                }

                pos += rune.Utf16SequenceLength;
            }

            offsets[n] = length;
            var units = new string(chars, 0, length);
            result.Add(new Paragraph
            {
                Text = units,
                UnitStart = offsets.AsSpan(0, n + 1).ToArray(),
                Starts = offsets.AsSpan(max + 1, n).ToArray(),
                MayHaveMask = units.AsSpan().ContainsAny(MaskLiterals),
            });
        }
        finally
        {
            ArrayPool<int>.Shared.Return(offsets);
            ArrayPool<char>.Shared.Return(chars);
        }
    }

    /// <summary>Rents and fills <paramref name="para"/>'s ids and features; <see cref="ReturnInputs"/> gives them back.</summary>
    private void RentInputs(Paragraph para)
    {
        int n = para.Length;
        var ids = para.Ids = ArrayPool<long>.Shared.Rent(n);
        var feats = para.Feats = ArrayPool<float>.Shared.Rent(n * _featDim);
        for (int i = 0; i < n; i++)
            ids[i] = _vocabBySpan.TryGetValue(para.Text.AsSpan(para.UnitStart[i], para.UnitStart[i + 1] - para.UnitStart[i]), out int id) ? id : _unkId;
        if (_charlm != null)
        {
            var charIds = para.CharlmIds = ArrayPool<int>.Shared.Rent(n);
            for (int i = 0; i < n; i++)
                charIds[i] = _charlm.Id(para.Text.AsSpan(para.UnitStart[i], para.UnitStart[i + 1] - para.UnitStart[i]));
        }

        Features(para, feats.AsSpan(0, n * _featDim));
    }

    private static void ReturnInputs(Paragraph para)
    {
        ArrayPool<long>.Shared.Return(para.Ids!);
        ArrayPool<float>.Shared.Return(para.Feats!);
        if (para.CharlmIds != null)
            ArrayPool<int>.Shared.Return(para.CharlmIds);
        (para.Ids, para.Feats, para.CharlmIds) = (null, null, null);
    }

    private void Features(Paragraph para, Span<float> feats)
    {
        int n = para.Length;
        feats.Clear();
        for (int k = 0; k < _featFuncs.Length; k++)
        {
            if (_featRes[k] is { } structural)
            {
                foreach (var m in structural.EnumerateMatches(para.CodePoints))
                {
                    for (int u = m.Index; u < m.Index + m.Length; u++)
                        feats[u * _featDim + k] = 1;
                }

                continue;
            }

            var name = _featFuncs[k];
            for (int i = 0; i < n; i++)
            {
                var rune = Rune.GetRuneAt(para.Text, para.UnitStart[i]);
                bool on = name switch
                {
                    "space_before" => para.IsSpace(i),
                    "capitalized" => PyString.IsUpper(rune),
                    "numeric" => Rune.IsDigit(rune), // NUMERIC_RE on a single code point
                    "end_of_para" => i == n - 1,
                    "start_of_para" => i == 0,
                    _ => throw new NotSupportedException(name),
                };
                if (on)
                    feats[i * _featDim + k] = 1;
            }
        }

        if (_dictionary != null)
            DictionaryFeatures(para, feats);
    }

    /// <summary>
    /// data.py extract_dict_feat, appended after every other feature: for windows 1 to num_dict_feat, whether the unit
    /// plus the next (forward) or previous (backward) units is a lexicon word, stopping a direction once the string is
    /// no prefix (suffix) of one. The unit itself is taken as written, the others lowercased, as Stanza does.
    /// </summary>
    private void DictionaryFeatures(Paragraph para, Span<float> feats)
    {
        int n = para.Length, first = _featFuncs.Length;
        var lower = new string[n];
        for (int i = 0; i < n; i++)
            lower[i] = PyString.Lower(para.Text[para.UnitStart[i]..para.UnitStart[i + 1]]);
        var words = _dictionary!.Words;
        var builder = new StringBuilder();
        for (int i = 0; i < n; i++)
        {
            var unit = para.Text.AsSpan(para.UnitStart[i], para.UnitStart[i + 1] - para.UnitStart[i]);
            var row = feats.Slice(i * _featDim + first, 2 * _numDictFeat);
            bool prefix = true, suffix = true;
            var forward = builder.Clear().Append(unit).ToString();
            var backward = forward;
            for (int window = 1; window <= _numDictFeat; window++)
            {
                if (i + window <= n - 1 && prefix)
                {
                    forward += lower[i + window];
                    if (words.Contains(forward))
                        row[window - 1] = 1;
                    if (!_dictionary.Prefixes.Contains(forward))
                        prefix = false;
                }

                if (i - window >= 0 && suffix)
                {
                    backward = lower[i - window] + backward;
                    if (words.Contains(backward))
                        row[_numDictFeat + window - 1] = 1;
                    if (!_dictionary.Suffixes.Contains(backward))
                        suffix = false;
                }

                if (!prefix && !suffix)
                    break;
            }
        }
    }

    /// <summary>
    /// utils.create_dictionary: the lexicon's words of more than one code point, and every proper prefix and suffix of
    /// them (per code point).
    /// </summary>
    private sealed class LexiconDictionary
    {
        public readonly HashSet<string> Words = new(StringComparer.Ordinal);
        public readonly HashSet<string> Prefixes = new(StringComparer.Ordinal);
        public readonly HashSet<string> Suffixes = new(StringComparer.Ordinal);

        public LexiconDictionary(IEnumerable<string> lexicon)
        {
            foreach (var word in lexicon)
            {
                // Python's len and indexing: code points.
                int length = 0;
                foreach (var _ in word.EnumerateRunes())
                    length++;
                if (length <= 1 || !Words.Add(word))
                    continue;
                int start = 0;
                var bounds = new int[length + 1];
                int k = 0;
                foreach (var rune in word.EnumerateRunes())
                {
                    bounds[k++] = start;
                    start += rune.Utf16SequenceLength;
                }

                bounds[length] = word.Length;
                for (int j = 1; j < length; j++)
                {
                    Prefixes.Add(word[..bounds[j]]);
                    Suffixes.Add(word[bounds[length - j]..]);
                }
            }
        }
    }

    // ----- prediction, batched exactly like utils.predict -----
    private int[][] Predict(List<Paragraph> paragraphs, CancellationToken ct)
    {
        // SortedDataset sorts by length, longest first (stable), then batches of batch_size.
        // SortedDataset.collate appends one <PAD> to each row's raw units, and the model packs each
        // row at that length (trainer.predict: lengths = len(raw)), so a row's own length + 1.
        var order = Enumerable.Range(0, paragraphs.Count).OrderByDescending(i => paragraphs[i].Length).ToArray();
        var preds = new int[paragraphs.Count][];
        for (int b = 0; b < order.Length; b += _batchSize)
        {
            ct.ThrowIfCancellationRequested();
            var rows = order[b..Math.Min(b + _batchSize, order.Length)].Select(i => paragraphs[i]).ToList();
            int maxLen = rows.Max(r => r.Length);
            int[][] rowPreds;
            foreach (var r in rows)
                RentInputs(r);
            try
            {
                if (maxLen + 1 <= _window)
                {
                    var p = Argmax(Run(rows, new int[rows.Count], maxLen + 1, rows.Select(r => r.Length + 1).ToArray(), ct), rows.Count);
                    rowPreds = rows.Select((r, j) => p[j][..r.Length]).ToArray();
                }
                else
                {
                    rowPreds = PredictWindowed(rows, ct);
                }
            }
            finally
            {
                foreach (var r in rows)
                    ReturnInputs(r);
            }

            for (int j = 0; j < rows.Count; j++)
            {
                FixLabels(rows[j], rowPreds[j]);
                preds[order[b + j]] = rowPreds[j];
            }
        }

        return preds;
    }

    /// <summary>Paragraphs over the window length run in windows that restart after the last predicted sentence end.</summary>
    private int[][] PredictWindowed(List<Paragraph> rows, CancellationToken ct)
    {
        var idx = new int[rows.Count];
        var output = rows.Select(_ => new List<int>()).ToArray();
        for (bool first = true; ; first = false)
        {
            ct.ThrowIfCancellationRequested();
            var ens = rows.Select((r, j) => Math.Min(r.Length - idx[j], _window)).ToArray();
            int width = ens.Max();

            // The first window keeps collate's raw units (own length + 1, cut to the window);
            // advance_old_batch pads every row's raw units to the batch width, so later windows
            // run every row at full width and padding reaches the backward LSTM.
            var lengths = rows.Select(r => first ? Math.Min(r.Length + 1, width) : width).ToArray();
            var run = first ? [.. Enumerable.Range(0, rows.Count)] : LiveRows(rows, idx, width);
            var runPreds = Argmax(Run([.. run.Select(j => rows[j])], [.. run.Select(j => idx[j])], width, [.. run.Select(j => lengths[j])], ct), run.Length);
            var p = new int[rows.Count][];
            for (int i = 0; i < run.Length; i++)
                p[run[i]] = runPreds[i];
            for (int j = 0; j < rows.Count; j++)
            {
                if (idx[j] >= rows[j].Length)
                    continue;
                int lastBreak = Array.FindLastIndex(p[j], x => x is 2 or 4);
                int advance = lastBreak < 0 || idx[j] >= rows[j].Length - _window ? ens[j] : lastBreak + 1;
                output[j].AddRange(p[j][..advance]);
                idx[j] += advance;
            }

            if (rows.Select((r, j) => idx[j] >= r.Length).All(x => x))
                return output.Select(o => o.ToArray()).ToArray();
        }
    }

    /// <summary>
    /// The rows a window after the first runs: those not finished (a finished row is all padding and its output is
    /// unused), plus as few finished ones as keep every live row's bits. Every row runs at the full width, so only the
    /// last row of the call can differ: Gemm.Run gives row m − 1 its single-row kernel when m % MR is 1
    /// (m = rows × width, in the LSTMs' input GEMMs and the heads). That row must use it exactly when it did with all
    /// rows: if it is the batch's last row and the batch's m % MR was 1. Finished rows go before it to make it so.
    /// </summary>
    private static int[] LiveRows(List<Paragraph> rows, int[] idx, int width)
    {
        var live = Enumerable.Range(0, rows.Count).Where(j => idx[j] < rows[j].Length).ToList();
        var finished = Enumerable.Range(0, rows.Count).Where(j => idx[j] >= rows[j].Length);
        bool singleRow = live[^1] == rows.Count - 1 && rows.Count * width % Gemm.MR == 1;
        int count = live.Count;
        while (count * width % Gemm.MR == 1 != singleRow)
            count++;
        return [.. live[..^1], .. finished.Take(count - live.Count), live[^1]];
    }

    /// <summary>Runs rows[j] from unit offsets[j], padded/truncated to width, packed at lengths[j]. Returns [rows, width, 5].</summary>
    private float[] Run(List<Paragraph> rows, int[] offsets, int width, int[] lengths, CancellationToken ct)
    {
        var ids = new long[rows.Count * width];
        Array.Fill(ids, _padId);
        var feats = new float[rows.Count * width * _featDim];
        for (int j = 0; j < rows.Count; j++)
        {
            int count = Math.Clamp(rows[j].Length - offsets[j], 0, width);
            Array.Copy(rows[j].Ids!, offsets[j], ids, j * width, count);
            Array.Copy(rows[j].Feats!, offsets[j] * _featDim, feats, j * width * _featDim, count * _featDim);
        }

        if (_charlm == null)
            return _net.Forward(ids, feats, null, rows.Count, width, lengths.Select(l => (long)l).ToArray(), ct);

        // The charlm reads each row's raw units as the model gets them (trainer.predict's text): the units, then <PAD>
        // units up to the row's length (collate's one, advance_old_batch's fill), each unit a charlm character. Past the
        // length, zeros (CharacterLanguageModelWordAdapter's padding; the LSTMs never read them).
        int dim = _charlm.HiddenDim;
        var sequences = new int[rows.Count][];
        var firstRow = new int[rows.Count];
        for (int j = 0; j < rows.Count; j++)
        {
            int count = Math.Clamp(rows[j].Length - offsets[j], 0, Math.Min(width, lengths[j]));
            var seq = sequences[j] = new int[lengths[j]];
            Array.Copy(rows[j].CharlmIds!, offsets[j], seq, 0, count);
            seq.AsSpan(count).Fill(_charlmPad);
            firstRow[j] = j * width;
        }

        var charlm = ArrayPool<float>.Shared.Rent(rows.Count * width * dim);
        try
        {
            var used = charlm.AsSpan(0, rows.Count * width * dim);
            used.Clear();
            _charlm.PerChar(sequences, firstRow, used, dim, ct);
            return _net.Forward(ids, feats, charlm, rows.Count, width, lengths.Select(l => (long)l).ToArray(), ct);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(charlm);
        }
    }

    private const int Classes = 5;

    /// <summary>Per row and position, the class with the highest log-probability (the first on a tie, like torch.argmax).</summary>
    private static int[][] Argmax(float[] logits, int rows)
    {
        int width = logits.Length / (rows * Classes);
        var result = new int[rows][];
        for (int j = 0; j < rows; j++)
        {
            result[j] = new int[width];
            for (int i = 0; i < width; i++)
            {
                var v = logits.AsSpan((j * width + i) * Classes, Classes);
                int best = 0;
                for (int c = 1; c < Classes; c++)
                {
                    if (v[c] > v[best])
                        best = c;
                }

                result[j][i] = best;
            }
        }

        return result;
    }

    /// <summary>The paragraph always ends a sentence; e-mail addresses and URLs are kept whole.</summary>
    private static void FixLabels(Paragraph para, int[] pred)
    {
        int last = para.Length - 1;
        pred[last] = pred[last] < 2 ? 2 : pred[last] > 2 ? 4 : 2;
        if (!para.MayHaveMask)
            return;

        for (int pos = 0; NextMask(para.CodePoints, pos, out int first, out int after); pos = after)
        {
            int end = after - 1;
            for (int i = first; i < end; i++)
                pred[i] = 0;
            if (pred[end] == 0)
                pred[end] = 1;
        }
    }

    // ----- output: utils.decode_predictions -----
    // keepLongTokens: a postprocessor sees the tokens as written, so Postprocess replaces the long ones after it.
    private void Decode(Paragraph para, int[] pred, Document doc, bool splitSentences, bool keepLongTokens = false)
    {
        Sentence? sent = null;
        int tokStart = 0;
        for (int i = 0; i < para.Length; i++)
        {
            int label = pred[i];

            // decode_predictions' la_ittb hack: ':' and ';' end a sentence.
            if (_ittbShorthand && para.Text.AsSpan(para.UnitStart[i], para.UnitStart[i + 1] - para.UnitStart[i]) is ":" or ";")
                label = 2;
            if (label < 1)
                continue;

            // The token is units [tokStart, i] minus leading spaces; all-space tokens are dropped.
            int first = tokStart;
            while (first <= i && para.IsSpace(first))
                first++;
            tokStart = i + 1;
            if (first > i)
                continue;

            var text = para.Text[para.UnitStart[first]..para.UnitStart[i + 1]];
            int codePoints = i + 1 - first;

            // Vocab.normalize_token: zh, ja and ko drop the spaces inside a token.
            if (_replacesSpaces && text.Contains(' '))
            {
                codePoints -= text.Count(c => c == ' ');
                text = text.Replace(" ", "", StringComparison.Ordinal);
            }

            // TokenizeProcessor.process: len(token['text']) > max_seqlen, in code points (one per unit). Only the
            // text changes; offsets and the MWT flag stay.
            if (codePoints > _maxSeqLen && !keepLongTokens)
                text = LongTokenReplacement;
            int start = para.Starts[first], end = para.End(i);

            sent ??= NewSentence(doc);
            var token = new Token { Text = text, StartChar = start, EndChar = end, IsMwtCandidate = label >= 3 };
            token.Words.Add(new Word { Id = sent.Tokens.Count + 1, Text = text, StartChar = start, EndChar = end });
            sent.Tokens.Add(token);

            // no_ssplit: only the paragraph's end (below) ends the sentence.
            if (label is 2 or 4 && splitSentences)
            {
                FinishSentence(sent, doc);
                sent = null;
            }
        }

        if (sent != null)
            FinishSentence(sent, doc);
    }

    private static Sentence NewSentence(Document doc)
    {
        var sent = new Sentence { SentId = doc.Sentences.Count.ToString() };
        doc.Sentences.Add(sent);
        return sent;
    }

    private static void FinishSentence(Sentence sent, Document doc) =>
        sent.Text = doc.Text![sent.Tokens[0].StartChar!.Value..sent.Tokens[^1].EndChar!.Value];

    /// <summary>
    /// A copy batching <paramref name="batchSize"/> paragraphs per batch (the checkpoint's <c>batch_size</c> otherwise;
    /// Stanza ignores <c>tokenize_batch_size</c>). It shares the networks (the pipeline keeps only the copy), so it is
    /// made at Load, before any call.
    /// </summary>
    internal Tokenizer WithBatchSize(int batchSize)
    {
        var copy = (Tokenizer)MemberwiseClone();
        copy._batchSize = batchSize;
        return copy;
    }

    public void Dispose() => _net.Dispose();
}
