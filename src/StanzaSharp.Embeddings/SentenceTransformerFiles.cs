using System.Text.Json;
using System.Text.Json.Nodes;
using StanzaSharp.Nn;

namespace StanzaSharp.Embeddings;

/// <summary>
/// What sentence-transformers reads from a model directory, checked to be what <see cref="SentenceEmbeddingGenerator"/>
/// computes exactly (docs/embeddings-plan.md, section 3): a <c>Transformer</c> module, mean <c>Pooling</c> and an optional
/// <c>Normalize</c>. Anything else throws <see cref="InvalidDataException"/>, naming the file and the setting.
/// </summary>
/// <param name="Config">The encoder's settings, with no weight prefix (the state dict is a bare BertModel's or XLMRobertaModel's).</param>
/// <param name="MaxTokens"><c>max_seq_length</c>: the pieces a text keeps, the two special tokens included.</param>
/// <param name="Normalize">Whether the module list ends in <c>Normalize</c> (L2).</param>
internal sealed record SentenceTransformerFiles(TransformerConfig Config, int MaxTokens, bool Normalize)
{
    private const string TransformerModule = "sentence_transformers.models.Transformer";
    private const string PoolingModule = "sentence_transformers.models.Pooling";
    private const string NormalizeModule = "sentence_transformers.models.Normalize";

    public static SentenceTransformerFiles Read(string directory)
    {
        var modulesJson = Path.Combine(directory, "modules.json");
        var modules = Parse(modulesJson) as JsonArray ?? throw Invalid(modulesJson, "not a list of modules");
        var types = modules.Select(m => Text(modulesJson, m, "type")).ToList();
        if (types.Count is < 2 or > 3 || types[0] != TransformerModule || Text(modulesJson, modules[0], "path") != "" || types[1] != PoolingModule
            || (types.Count == 3 && types[2] != NormalizeModule))
        {
            throw Invalid(modulesJson, $"the modules are {string.Join(", ", types)}; StanzaSharp runs Transformer (path \"\"), Pooling and an optional Normalize");
        }

        var configJson = Path.Combine(directory, "config.json");
        TransformerConfig config;
        try
        {
            config = TransformerConfig.Load(configJson) with { Prefix = "" };
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException)
        {
            throw Invalid(configJson, e.Message, e);
        }

        var stConfigJson = Path.Combine(directory, "sentence_bert_config.json");
        var stConfig = Parse(stConfigJson);
        var maxTokens = Int(stConfigJson, stConfig, "max_seq_length");
        if (maxTokens < 2 || maxTokens > config.MaxPositions)
            throw Invalid(stConfigJson, $"max_seq_length {maxTokens} is not between 2 and the encoder's {config.MaxPositions} positions");
        if (Bool(stConfigJson, stConfig, "do_lower_case"))
            throw Invalid(stConfigJson, "do_lower_case is true, which StanzaSharp doesn't run (the tokenizer's own normalizer lowercases where the model does)");

        var poolingPath = Text(modulesJson, modules[1], "path");
        if (poolingPath.Length == 0 || Path.IsPathRooted(poolingPath) || poolingPath.Split('/', '\\').Any(p => p is "" or "." or ".."))
            throw Invalid(modulesJson, $"the Pooling module's path \"{poolingPath}\" is not a folder of the model directory");
        var poolingJson = Path.Combine(directory, poolingPath, "config.json");
        var pooling = Parse(poolingJson) as JsonObject ?? throw Invalid(poolingJson, "not an object");
        if (Int(poolingJson, pooling, "word_embedding_dimension") != config.Hidden)
            throw Invalid(poolingJson, $"word_embedding_dimension is not the encoder's hidden size {config.Hidden}");
        foreach (var (key, value) in pooling)
        {
            bool on = value is JsonValue v && v.TryGetValue(out bool b) && b;
            bool off = value is JsonValue w && w.TryGetValue(out bool c) && !c;
            if ((key.StartsWith("pooling_mode_", StringComparison.Ordinal) && key != "pooling_mode_mean_tokens" && !off && value != null)
                || (key == "include_prompt" && !on && value != null))
            {
                throw Invalid(poolingJson, $"{key} is {value?.ToJsonString()}; StanzaSharp runs mean pooling only");
            }
        }

        if (!Bool(poolingJson, pooling, "pooling_mode_mean_tokens"))
            throw Invalid(poolingJson, "pooling_mode_mean_tokens is not true; StanzaSharp runs mean pooling only");

        return new SentenceTransformerFiles(config, maxTokens, types.Count == 3);
    }

    /// <summary>
    /// The model's tokenizer from its <c>tokenizer.json</c>: WordPiece (BERT) or SentencePiece Unigram (XLM-RoBERTa). Other
    /// tokenizers throw: no other has been measured against sentence-transformers.
    /// </summary>
    public static ITransformerTokenizer Tokenizer(string directory)
    {
        var path = Path.Combine(directory, "tokenizer.json");
        try
        {
            return Unigram.IsUnigram(path) ? Unigram.Load(path) : WordPiece.Load(path);
        }
        catch (Exception e) when (e is JsonException or KeyNotFoundException or InvalidOperationException or FormatException or ArgumentException)
        {
            throw Invalid(path, $"not a WordPiece or Unigram tokenizer StanzaSharp can run: {e.Message}", e);
        }
    }

    /// <summary>The weights: <c>model.safetensors</c>, else <c>pytorch_model.bin</c>, both read as untrusted input.</summary>
    public static Checkpoint Weights(string directory)
    {
        var safetensors = Path.Combine(directory, "model.safetensors");
        if (File.Exists(safetensors))
            return Checkpoint.LoadSafetensors(safetensors);
        var bin = Path.Combine(directory, "pytorch_model.bin");
        if (File.Exists(bin))
            return Checkpoint.Load(bin);
        throw new FileNotFoundException($"{directory} has neither model.safetensors nor pytorch_model.bin", safetensors);
    }

    private static JsonNode Parse(string path)
    {
        try
        {
            return JsonNode.Parse(File.ReadAllBytes(path)) ?? throw Invalid(path, "empty");
        }
        catch (JsonException e)
        {
            throw Invalid(path, e.Message, e);
        }
    }

    private static string Text(string path, JsonNode? node, string key) =>
        (node as JsonObject)?[key] is JsonValue v && v.TryGetValue(out string? s) ? s : throw Invalid(path, $"no text {key}");

    private static int Int(string path, JsonNode? node, string key) =>
        (node as JsonObject)?[key] is JsonValue v && v.TryGetValue(out int i) ? i : throw Invalid(path, $"no integer {key}");

    // Absent or null reads as false.
    private static bool Bool(string path, JsonNode? node, string key) => (node as JsonObject)?[key] switch
    {
        null => false,
        JsonValue v when v.TryGetValue(out bool b) => b,
        _ => throw Invalid(path, $"{key} is not true or false"),
    };

    private static InvalidDataException Invalid(string path, string message, Exception? inner = null) => new($"{path}: {message}", inner);
}
