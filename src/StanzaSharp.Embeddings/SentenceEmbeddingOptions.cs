namespace StanzaSharp.Embeddings;

/// <summary>Options for <see cref="SentenceEmbeddingGenerator.Load"/>.</summary>
public sealed class SentenceEmbeddingOptions
{
    /// <summary>
    /// The threads the encoder's math runs on, as <see cref="PipelineOptions.Threads"/> (process-wide, shared with
    /// pipelines); null for the default.
    /// </summary>
    public int? Threads { get; init; }

    /// <summary>
    /// The texts per encoder call; bounds the memory one <see cref="SentenceEmbeddingGenerator.GenerateAsync"/> call takes.
    /// It doesn't change the vectors: each text is encoded on its own, unpadded.
    /// </summary>
    public int BatchSize { get; init; } = 32;

    /// <summary>
    /// What to put before a query (<see cref="SentenceEmbeddingGenerator.Queries"/>). Null: the pinned model's
    /// <see cref="SentenceEmbeddingModel.QueryPrefix"/> when the directory holds one, else none. Set it for a model of your
    /// own that was trained with one.
    /// </summary>
    public string? QueryPrefix { get; init; }

    /// <summary>
    /// What to put before a stored text (<see cref="SentenceEmbeddingGenerator.GenerateAsync"/>). Null: the pinned model's
    /// <see cref="SentenceEmbeddingModel.PassagePrefix"/> when the directory holds one, else none.
    /// </summary>
    public string? PassagePrefix { get; init; }

    /// <summary>
    /// Whether to check every file of a pinned model (<see cref="SentenceEmbeddingModel"/>) against its SHA-256 before
    /// loading; a directory that holds no pinned model then throws.
    /// </summary>
    public bool VerifyChecksums { get; init; }
}
