using System.Net;
using StanzaSharp.Embeddings;

namespace StanzaSharp.Tests;

/// <summary>
/// <see cref="SentenceEmbeddingGenerator.Load"/>'s checks on a sentence-transformers directory (docs/embeddings-plan.md,
/// section 3), the download and the catalogue; no models needed.
/// </summary>
[Trait("Backend", "Managed")]
public class EmbeddingLoadTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "stanzasharp-emb-" + Guid.NewGuid().ToString("N"));

    public EmbeddingLoadTests() => WriteModel();

    public void Dispose()
    {
        if (Directory.Exists(_dir))
            Directory.Delete(_dir, recursive: true);
    }

    private const string Modules = """
        [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
         {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
         {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}]
        """;

    private const string Config = """
        {"model_type": "bert", "hidden_act": "gelu", "hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 1,
         "intermediate_size": 16, "max_position_embeddings": 16}
        """;

    private const string Pooling = """
        {"word_embedding_dimension": 8, "pooling_mode_cls_token": false, "pooling_mode_mean_tokens": true,
         "pooling_mode_max_tokens": false, "pooling_mode_mean_sqrt_len_tokens": false}
        """;

    // A directory that passes every check up to the tokenizer and the weights.
    private void WriteModel(string modules = Modules, string config = Config, string sentenceBert = """{"max_seq_length": 16, "do_lower_case": false}""",
        string pooling = Pooling)
    {
        Directory.CreateDirectory(Path.Combine(_dir, "1_Pooling"));
        File.WriteAllText(Path.Combine(_dir, "modules.json"), modules);
        File.WriteAllText(Path.Combine(_dir, "config.json"), config);
        File.WriteAllText(Path.Combine(_dir, "sentence_bert_config.json"), sentenceBert);
        File.WriteAllText(Path.Combine(_dir, "1_Pooling", "config.json"), pooling);
    }

    public static TheoryData<string, string, string> Refused => new()
    {
        { "modules.json", "", "modules.json" },
        { "modules.json", "{}", "not a list" },
        { "modules.json", "[1, 2]", "no text type" },
        { "modules.json", Modules.Replace("Normalize\"", "Dense\"", StringComparison.Ordinal), "Dense" },
        { "modules.json", Modules.Replace("\"path\": \"\"", "\"path\": \"0_Transformer\"", StringComparison.Ordinal), "Transformer (path" },
        { "modules.json", Modules.Replace("1_Pooling", "../1_Pooling", StringComparison.Ordinal), "not a folder" },
        { "modules.json", Modules.Replace("1_Pooling", "/tmp", StringComparison.Ordinal), "not a folder" },
        { "config.json", Config.Replace("bert", "gpt2", StringComparison.Ordinal), "architecture" },
        { "config.json", "{", "config.json" },
        { "sentence_bert_config.json", """{"do_lower_case": false}""", "no integer max_seq_length" },
        { "sentence_bert_config.json", """{"max_seq_length": 17}""", "between 2 and" },
        { "sentence_bert_config.json", """{"max_seq_length": 1}""", "between 2 and" },
        { "sentence_bert_config.json", """{"max_seq_length": 16, "do_lower_case": true}""", "do_lower_case" },
        { "sentence_bert_config.json", """{"max_seq_length": 16, "do_lower_case": "no"}""", "do_lower_case" },
        { "1_Pooling/config.json", Pooling.Replace("\"pooling_mode_cls_token\": false", "\"pooling_mode_cls_token\": true", StringComparison.Ordinal), "pooling_mode_cls_token" },
        { "1_Pooling/config.json", Pooling.Replace("\"pooling_mode_mean_tokens\": true", "\"pooling_mode_mean_tokens\": false", StringComparison.Ordinal), "mean" },
        { "1_Pooling/config.json", Pooling.Replace("}", ", \"pooling_mode_lasttoken\": true}", StringComparison.Ordinal), "pooling_mode_lasttoken" },
        { "1_Pooling/config.json", Pooling.Replace("}", ", \"pooling_mode_weightedmean_tokens\": 1}", StringComparison.Ordinal), "weightedmean" },
        { "1_Pooling/config.json", Pooling.Replace("}", ", \"include_prompt\": false}", StringComparison.Ordinal), "include_prompt" },
        { "1_Pooling/config.json", Pooling.Replace("8", "16", StringComparison.Ordinal), "word_embedding_dimension" },
    };

    [Theory]
    [MemberData(nameof(Refused))]
    public void Load_RefusesWhatItWouldComputeDifferently(string file, string content, string message)
    {
        File.WriteAllText(Path.Combine(_dir, file), content);
        var e = Assert.Throws<InvalidDataException>(() => SentenceEmbeddingGenerator.Load(_dir));
        Assert.Contains(message, e.Message, StringComparison.Ordinal);
        Assert.Contains(Path.GetFileName(file), e.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Load_RefusesAnotherTokenizerAndMissingFiles()
    {
        File.WriteAllText(Path.Combine(_dir, "tokenizer.json"), """{"model": {"type": "BPE", "vocab": {}, "merges": []}, "added_tokens": []}""");
        Assert.Contains("tokenizer.json", Assert.Throws<InvalidDataException>(() => SentenceEmbeddingGenerator.Load(_dir)).Message, StringComparison.Ordinal);
        File.WriteAllText(Path.Combine(_dir, "tokenizer.json"), "[");
        Assert.Throws<InvalidDataException>(() => SentenceEmbeddingGenerator.Load(_dir));
        File.Delete(Path.Combine(_dir, "tokenizer.json"));
        Assert.Throws<FileNotFoundException>(() => SentenceEmbeddingGenerator.Load(_dir));
        File.Delete(Path.Combine(_dir, "modules.json"));
        Assert.Throws<FileNotFoundException>(() => SentenceEmbeddingGenerator.Load(_dir));
    }

    [Fact]
    public void Load_ChecksItsOptions()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => SentenceEmbeddingGenerator.Load(_dir, new SentenceEmbeddingOptions { Threads = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => SentenceEmbeddingGenerator.Load(_dir, new SentenceEmbeddingOptions { BatchSize = 0 }));
        Assert.Contains("none of the pinned models",
            Assert.Throws<InvalidOperationException>(() => SentenceEmbeddingGenerator.Load(_dir, new SentenceEmbeddingOptions { VerifyChecksums = true })).Message,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(new byte[] { 1, 2, 3 })]
    [InlineData(new byte[] { 255, 255, 255, 255, 255, 255, 255, 0, (byte)'{' })]
    [InlineData(new byte[] { 2, 0, 0, 0, 0, 0, 0, 0, (byte)'{', (byte)'x' })]
    public void LoadSafetensors_ThrowsInvalidDataOnABrokenFile(byte[] bytes)
    {
        var path = Path.Combine(_dir, "model.safetensors");
        File.WriteAllBytes(path, bytes);
        Assert.Throws<InvalidDataException>(() => Checkpoint.LoadSafetensors(path));
    }

    [Fact]
    public void LoadSafetensors_MapsEveryTensorToItsName()
    {
        var path = Path.Combine(_dir, "model.safetensors");
        var header = """{"a.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"""u8.ToArray();
        File.WriteAllBytes(path, [.. BitConverter.GetBytes((long)header.Length), .. header, .. BitConverter.GetBytes(1f), .. BitConverter.GetBytes(2f), .. BitConverter.GetBytes(3f)]);
        var checkpoint = Checkpoint.LoadSafetensors(path);
        Assert.Equal([1f, 2f], checkpoint.Tensor<float>(checkpoint.Root["a.weight"]));
        Assert.Equal([3f], checkpoint.Tensor<float>(checkpoint.Root["b"]));
    }

    [Fact]
    public void Catalogue_PinsEveryFileItReads()
    {
        Assert.Equal(5, SentenceEmbeddingModel.All.Count);
        Assert.Equal(SentenceEmbeddingModel.All.Count, SentenceEmbeddingModel.All.Select(m => m.ConfigSha256).Distinct().Count()); // Load tells them apart
        foreach (var model in SentenceEmbeddingModel.All)
        {
            Assert.Matches("^[0-9a-f]{40}$", model.Revision);
            Assert.Equal(["1_Pooling/config.json", "config.json", "model.safetensors", "modules.json", "sentence_bert_config.json", "tokenizer.json"],
                model.Files.Select(f => f.File).Order(StringComparer.Ordinal));
            Assert.All(model.Files, f => Assert.Matches("^[0-9a-f]{64}$", f.Sha256));
            Assert.Equal(model.QueryPrefix.Length == 0, model.PassagePrefix.Length == 0);
            Assert.Equal($"{model.Repository}@{model.Revision}", model.ToString());
        }
    }

    [Fact]
    public async Task Download_ChecksEachFileAndKeepsAGoodOne()
    {
        var model = SentenceEmbeddingModel.AllMiniLmL6V2;
        var target = Path.Combine(_dir, "minilm");
        Directory.CreateDirectory(target);
        File.WriteAllText(Path.Combine(target, "modules.json"), "kept");
        var server = new FakeServer();
        using var http = new HttpClient(server);
        var e = await Assert.ThrowsAsync<InvalidDataException>(() => SentenceEmbeddingGenerator.DownloadCoreAsync(model, target, http, null, default));
        Assert.Contains("sha256", e.Message, StringComparison.Ordinal);
        Assert.Equal($"/sentence-transformers/all-MiniLM-L6-v2/resolve/{model.Revision}/modules.json", Assert.Single(server.Requested));
        Assert.Equal("kept", File.ReadAllText(Path.Combine(target, "modules.json"))); // a wrong download replaces nothing
        Assert.Equal(["modules.json"], Directory.GetFiles(target).Select(Path.GetFileName));
    }

    /// <summary>Serves the same wrong bytes for every path and records the paths.</summary>
    private sealed class FakeServer : HttpMessageHandler
    {
        public List<string> Requested { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requested.Add(request.RequestUri!.AbsolutePath);
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent("wrong"u8.ToArray()) });
        }
    }
}
