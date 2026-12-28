using System.Buffers;
using Microsoft.Extensions.AI;
using Microsoft.ML.Tokenizers;
using StanzaSharp.Nn;
using StanzaSharp.Nn.Managed;

namespace StanzaSharp.Embeddings;

/// <summary>
/// Sentence embeddings from a sentence-transformers model on StanzaSharp's managed transformer encoder: offline, with no
/// native library, and Native AOT-compatible. Each text is tokenized with the model's own tokenizer, truncated to
/// <see cref="MaxTokens"/>, encoded, mean-pooled and L2-normalized where the model has it, as sentence-transformers
/// runs it; the vectors are within 1e-4 of sentence-transformers' float32 vectors for the pinned models
/// (<see cref="SentenceEmbeddingModel"/>).
/// </summary>
/// <remarks>
/// <para>
/// The generator embeds texts to store (passages); <see cref="Queries"/> embeds questions. Only models trained with roles
/// (multilingual E5: <c>query: </c> and <c>passage: </c>) tell the two apart. A vector store given this generator embeds
/// its records as passages; search it with a vector from <see cref="Queries"/>.
/// </para>
/// <para>
/// One generator may be called from many threads at once. A text's vector doesn't depend on the other texts in the call,
/// the batch size or the thread count: the same bits in every case, and on every kernel path (x64, Arm64).
/// </para>
/// </remarks>
public sealed class SentenceEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>
{
    private readonly ManagedTransformer _encoder;
    private readonly ITransformerTokenizer _pieces;
    private readonly bool _normalize;
    private readonly int _batchSize;
    private readonly string _passagePrefix;
    private readonly EmbeddingGeneratorMetadata _metadata;
    private int _disposed;

    private SentenceEmbeddingGenerator(ManagedTransformer encoder, ITransformerTokenizer pieces, SentenceTransformerFiles files, string? modelId,
        SentenceEmbeddingOptions options, SentenceEmbeddingModel? pinned)
    {
        _encoder = encoder;
        _pieces = pieces;
        _normalize = files.Normalize;
        _batchSize = options.BatchSize;
        Dimensions = files.Config.Hidden;
        MaxTokens = files.MaxTokens;
        ModelId = modelId;
        _passagePrefix = options.PassagePrefix ?? pinned?.PassagePrefix ?? "";
        Tokenizer = new PieceCounter(pieces, _passagePrefix);
        _metadata = new EmbeddingGeneratorMetadata("StanzaSharp", null, modelId, Dimensions);
        Queries = new QueryGenerator(this, options.QueryPrefix ?? pinned?.QueryPrefix ?? "");
    }

    /// <summary>The vectors' length (the encoder's hidden size).</summary>
    public int Dimensions { get; }

    /// <summary>
    /// sentence-transformers' <c>max_seq_length</c>: the pieces a text keeps, the two special tokens included. Longer
    /// texts are truncated (the last pieces go), as sentence-transformers does.
    /// </summary>
    public int MaxTokens { get; }

    /// <summary><c>repository@commit</c> for a pinned model (<see cref="SentenceEmbeddingModel"/>), else the directory's name.</summary>
    public string? ModelId { get; }

    /// <summary>
    /// The model's own tokenizer as Microsoft.ML.Tokenizers' <see cref="Microsoft.ML.Tokenizers.Tokenizer"/>, for sizing
    /// chunks (StanzaSharp.DataIngestion's <c>SentenceChunker</c>, <c>IngestionChunkerOptions.Tokenizer</c>): it counts a
    /// text's tokens, the passage prefix's and the two special tokens included and before truncation, exactly as
    /// <see cref="GenerateAsync"/> encodes them, so a chunk of at most <see cref="MaxTokens"/> tokens is never cut. It counts and encodes to ids only:
    /// decoding throws <see cref="NotSupportedException"/>, and the tokens it returns have no text or offsets.
    /// </summary>
    public Tokenizer Tokenizer { get; }

    /// <summary>
    /// The query role: a generator sharing this one's model that puts the query prefix before each text
    /// (<see cref="SentenceEmbeddingOptions.QueryPrefix"/>). Embed search questions with it. Disposing it does nothing; it
    /// lives as long as this generator.
    /// </summary>
    public IEmbeddingGenerator<string, Embedding<float>> Queries { get; }

    /// <summary>
    /// Loads a sentence-transformers model directory: <c>modules.json</c> (Transformer, Pooling, optional Normalize),
    /// <c>config.json</c> (BERT, RoBERTa or XLM-RoBERTa), <c>model.safetensors</c> or <c>pytorch_model.bin</c>,
    /// <c>tokenizer.json</c> (WordPiece or SentencePiece Unigram), <c>sentence_bert_config.json</c> and the Pooling
    /// module's <c>config.json</c> (mean pooling). Never downloads: see <see cref="DownloadAsync"/>.
    /// </summary>
    /// <param name="directory">The model's directory, as <see cref="DownloadAsync"/> or a download of the Hugging Face repository leaves it.</param>
    /// <param name="options">Null for the defaults.</param>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="SentenceEmbeddingOptions.Threads"/> or <see cref="SentenceEmbeddingOptions.BatchSize"/> is below 1.</exception>
    /// <exception cref="FileNotFoundException">A file is missing.</exception>
    /// <exception cref="InvalidDataException">
    /// A file is malformed, or asks for something StanzaSharp doesn't compute as sentence-transformers does (another pooling
    /// mode, another module, another architecture or tokenizer); with <see cref="SentenceEmbeddingOptions.VerifyChecksums"/>,
    /// a file's SHA-256 differs from the pinned one.
    /// </exception>
    /// <exception cref="InvalidOperationException">With <see cref="SentenceEmbeddingOptions.VerifyChecksums"/>: the directory holds no pinned model.</exception>
    public static SentenceEmbeddingGenerator Load(string directory, SentenceEmbeddingOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(directory);
        options ??= new SentenceEmbeddingOptions();
        if (options.Threads < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "Threads must be at least 1, or null for the default");
        if (options.BatchSize < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "BatchSize must be at least 1");

        var files = SentenceTransformerFiles.Read(directory);
        var configSha256 = ModelDownloader.Sha256(Path.Combine(directory, "config.json"));
        var pinned = SentenceEmbeddingModel.All.FirstOrDefault(m => m.ConfigSha256 == configSha256);
        if (options.VerifyChecksums)
            Verify(directory, pinned);
        var pieces = SentenceTransformerFiles.Tokenizer(directory);

        // Like the managed backend's Configure: null caps the pool's current count at the default.
        ManagedThreads.Count = options.Threads ?? Math.Min(ManagedThreads.Count, ManagedThreads.Default);
        ManagedTransformer encoder;
        try
        {
            encoder = ManagedTransformer.Load(files.Config, SentenceTransformerFiles.Weights(directory), floatAttention: true);
        }
        catch (InvalidOperationException e)
        {
            throw new InvalidDataException($"{directory}: {e.Message}", e); // a tensor of another dtype
        }

        var modelId = pinned?.ToString() ?? Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory)));
        return new SentenceEmbeddingGenerator(encoder, pieces, files, modelId, options, pinned);
    }

    /// <summary>
    /// Downloads <paramref name="model"/>'s files from huggingface.co at its pinned commit into <paramref name="directory"/>,
    /// checking each against its SHA-256 before it replaces anything; files that already match are kept.
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="directory">Where its files go, in the repository's own layout (<see cref="Load"/> reads it).</param>
    /// <param name="progress">Receives a line per file.</param>
    /// <param name="cancellationToken">Cancels the download.</param>
    /// <exception cref="InvalidDataException">A downloaded file's SHA-256 differs from the pinned one (nothing is replaced).</exception>
    /// <exception cref="HttpRequestException">The download failed.</exception>
    public static Task DownloadAsync(SentenceEmbeddingModel model, string directory, IProgress<string>? progress = null,
        CancellationToken cancellationToken = default) =>
        DownloadCoreAsync(model, directory, ModelDownloader.Http, progress, cancellationToken);

    internal static async Task DownloadCoreAsync(SentenceEmbeddingModel model, string directory, HttpClient http, IProgress<string>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(directory);
        foreach (var (file, sha256, _) in model.Files)
        {
            await ModelDownloader.FetchAsync(Path.Combine(directory, file), $"{model.Repository}/{file}",
                $"https://huggingface.co/{model.Repository}/resolve/{model.Revision}/{file}", sha256, http, progress, cancellationToken);
        }
    }

    /// <summary>
    /// Embeds texts to store, each with the passage prefix (<see cref="SentenceEmbeddingOptions.PassagePrefix"/>). Runs on
    /// the calling thread and returns a completed task.
    /// </summary>
    /// <param name="values">The texts.</param>
    /// <param name="options">Its <see cref="EmbeddingGenerationOptions.Dimensions"/>, if set, must be <see cref="Dimensions"/>; the rest is ignored.</param>
    /// <param name="cancellationToken">Checked per batch and inside the encoder.</param>
    /// <exception cref="ArgumentException"><see cref="EmbeddingGenerationOptions.Dimensions"/> is not <see cref="Dimensions"/>.</exception>
    public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null,
        CancellationToken cancellationToken = default) =>
        Task.FromResult(Generate(values, _passagePrefix, options, cancellationToken));

    /// <summary>This generator for its own type, and its <see cref="EmbeddingGeneratorMetadata"/>; null for anything else or a key.</summary>
    /// <param name="serviceType">The type asked for.</param>
    /// <param name="serviceKey">Must be null.</param>
    public object? GetService(Type serviceType, object? serviceKey = null) => Service(this, serviceType, serviceKey);

    /// <summary>Frees the model. Later calls, and calls to <see cref="Queries"/>, throw <see cref="ObjectDisposedException"/>.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
            _encoder.Dispose();
    }

    private object? Service(object generator, Type serviceType, object? serviceKey)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey != null)
            return null;
        if (serviceType == typeof(EmbeddingGeneratorMetadata))
            return _metadata;
        return serviceType.IsInstanceOfType(generator) ? generator : null;
    }

    private GeneratedEmbeddings<Embedding<float>> Generate(IEnumerable<string> values, string prefix, EmbeddingGenerationOptions? options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(values);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (options?.Dimensions is { } dimensions && dimensions != Dimensions)
            throw new ArgumentException($"This model's vectors have {Dimensions} dimensions, not {dimensions}.", nameof(options));

        var texts = values.ToList();
        var result = new GeneratedEmbeddings<Embedding<float>>(texts.Count);
        var created = DateTimeOffset.UtcNow;
        for (int start = 0; start < texts.Count; start += _batchSize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var ids = new List<int[]>(Math.Min(_batchSize, texts.Count - start));
            for (int i = start; i < Math.Min(start + _batchSize, texts.Count); i++)
                ids.Add(Encode(prefix + (texts[i] ?? throw new ArgumentException("A text is null.", nameof(values)))));

            var hidden = _encoder.Encode(ids, 1, cancellationToken); // per text: [pieces, Dimensions], the last layer
            try
            {
                for (int b = 0; b < ids.Count; b++)
                {
                    result.Add(new Embedding<float>(Pool(hidden[b].AsSpan(0, ids[b].Length * Dimensions), ids[b].Length))
                    {
                        ModelId = ModelId,
                        CreatedAt = created,
                    });
                }
            }
            finally
            {
                if (_encoder.RentsOutputs)
                {
                    foreach (var array in hidden)
                        ArrayPool<float>.Shared.Return(array);
                }
            }
        }

        return result;
    }

    // The whole text is one "word" to StanzaSharp's tokenizers: they split it at white space and punctuation themselves.
    // sentence-transformers' truncation: the last pieces go, the closing special token stays.
    internal int[] Encode(string text)
    {
        var ids = _pieces.Encode([text]).Ids;
        return ids.Length > MaxTokens ? [.. ids.AsSpan(0, MaxTokens - 1), ids[^1]] : ids;
    }

    // The mean of the pieces' states (the special tokens included, as the attention mask covers them), then
    // x / max(‖x‖, 1e-12) where the model normalizes; both in double, per text.
    private float[] Pool(ReadOnlySpan<float> states, int pieces)
    {
        var sum = new double[Dimensions];
        for (int t = 0; t < pieces; t++)
        {
            var row = states.Slice(t * Dimensions, Dimensions);
            for (int d = 0; d < Dimensions; d++)
                sum[d] += row[d];
        }

        double norm = 0;
        for (int d = 0; d < Dimensions; d++)
        {
            sum[d] /= pieces;
            norm += sum[d] * sum[d];
        }

        double scale = _normalize ? 1 / Math.Max(Math.Sqrt(norm), 1e-12) : 1;
        var vector = new float[Dimensions];
        for (int d = 0; d < Dimensions; d++)
            vector[d] = (float)(sum[d] * scale);
        return vector;
    }

    private static void Verify(string directory, SentenceEmbeddingModel? pinned)
    {
        if (pinned == null)
        {
            throw new InvalidOperationException($"VerifyChecksums: {directory} holds none of the pinned models (SentenceEmbeddingModel.All), "
                + "so there is nothing to check against. Turn VerifyChecksums off to load a model of your own.");
        }

        foreach (var (file, expected, _) in pinned.Files)
        {
            var path = Path.Combine(directory, file);
            var actual = ModelDownloader.Sha256(path);
            if (actual != expected)
            {
                throw new InvalidDataException($"{path}: sha256 {actual} does not match {pinned}'s {expected}. "
                    + "The file is corrupted or of another revision; download it again with SentenceEmbeddingGenerator.DownloadAsync.");
            }
        }
    }

    /// <summary>The query role over the same model (<see cref="Queries"/>).</summary>
    private sealed class QueryGenerator(SentenceEmbeddingGenerator owner, string prefix) : IEmbeddingGenerator<string, Embedding<float>>
    {
        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(owner.Generate(values, prefix, options, cancellationToken));

        public object? GetService(Type serviceType, object? serviceKey = null) => owner.Service(this, serviceType, serviceKey);

        public void Dispose()
        {
        }
    }
}
