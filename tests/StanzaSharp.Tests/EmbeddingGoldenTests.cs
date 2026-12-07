using System.Collections.Concurrent;
using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using StanzaSharp.Embeddings;
using Xunit.Sdk;

namespace StanzaSharp.Tests;

/// <summary>
/// StanzaSharp.Embeddings against sentence-transformers (tests/golden/embeddings, tools/make_golden.py --embeddings-only):
/// the same ids and every value within 1e-4 of its float32 vectors, and the same bits in any batch, batch size, thread
/// count or with concurrent callers. MiniLM and E5-small, which golden shard 4 downloads (tools/ci-models.sh embeddings);
/// the larger models are <see cref="EmbeddingNightlyTests"/>.
/// </summary>
/// <remarks>In <see cref="ManagedKernelsCollection"/>: <see cref="SentenceEmbeddingGenerator.Load"/> sets <c>ManagedThreads.Count</c>.</remarks>
[Collection(ManagedKernelsCollection.Name)]
[Trait("Backend", "Managed")]
public class EmbeddingGoldenTests
{
    public const string MiniLm = "minilm";
    public const string E5Small = "e5-small";

    [EmbeddingTheory(MiniLm, E5Small)]
    [InlineData(MiniLm)]
    [InlineData(E5Small)]
    public Task IdsAndVectors_AreSentenceTransformers(string name) => Embeddings.CheckGolden(name);

    [EmbeddingTheory(MiniLm, E5Small)]
    [InlineData(MiniLm)]
    [InlineData(E5Small)]
    public async Task Vectors_DoNotDependOnBatchBatchSizeOrThreads(string name)
    {
        var texts = Embeddings.Golden(name).Texts;
        using var reference = Embeddings.Load(name, new SentenceEmbeddingOptions { Threads = 4 });
        var all = await reference.GenerateAsync(texts);
        using var single = Embeddings.Load(name, new SentenceEmbeddingOptions { Threads = 1, BatchSize = 1 });
        for (int i = 0; i < texts.Count; i++)
        {
            var alone = await single.GenerateAsync([texts[i]]);
            Assert.True(all[i].Vector.Span.SequenceEqual(alone[0].Vector.Span), $"text {i}: batch of 32 on 4 threads vs alone on 1 thread");
        }

        // The other order, in batches of 7, on 4 threads: still the same bits.
        using var seven = Embeddings.Load(name, new SentenceEmbeddingOptions { Threads = 4, BatchSize = 7 });
        var reversed = await seven.GenerateAsync(Enumerable.Reverse(texts));
        for (int i = 0; i < texts.Count; i++)
            Assert.True(all[i].Vector.Span.SequenceEqual(reversed[texts.Count - 1 - i].Vector.Span), $"text {i}: reversed, batches of 7");
    }

    [EmbeddingFact(MiniLm)]
    public async Task ConcurrentCallers_GetTheSameBits()
    {
        var texts = Embeddings.Golden(MiniLm).Texts;
        using var generator = Embeddings.Load(MiniLm);
        var expected = await generator.GenerateAsync(texts);
        var results = new ConcurrentBag<(int Caller, GeneratedEmbeddings<Embedding<float>> Vectors)>();
        await Task.WhenAll(Enumerable.Range(0, 4).Select(c => Task.Run(async () =>
            results.Add((c, await generator.GenerateAsync(texts.Skip(c).Concat(texts.Take(c)))))))); // each caller in its own order
        foreach (var (caller, vectors) in results)
        {
            for (int i = 0; i < texts.Count; i++)
                Assert.True(expected[i].Vector.Span.SequenceEqual(vectors[(i - caller + texts.Count) % texts.Count].Vector.Span), $"caller {caller}, text {i}");
        }
    }

    [EmbeddingTheory(MiniLm, E5Small)]
    [InlineData(MiniLm)]
    [InlineData(E5Small)]
    public void Tokenizer_CountsWhatTheEncoderIsGiven(string name)
    {
        var golden = Embeddings.Golden(name);
        using var generator = Embeddings.Load(name);
        for (int i = 0; i < golden.Texts.Count; i++)
        {
            var text = golden.Texts[i];
            var count = generator.Tokenizer.CountTokens(text);
            var ids = generator.Tokenizer.EncodeToIds(text);
            Assert.Equal(count, ids.Count);
            var encoded = generator.Encode(golden.PassagePrefix + text); // the counter adds the passage prefix, as GenerateAsync does
            if (count <= generator.MaxTokens)
                Assert.Equal(encoded, ids);
            else
                Assert.Equal(generator.MaxTokens, encoded.Length); // truncated: the counter counts it all, so a chunker cuts the text
        }
    }

    [EmbeddingFact(E5Small)]
    public async Task Metadata_OptionsAndDispose()
    {
        var model = SentenceEmbeddingModel.MultilingualE5Small;
        var generator = Embeddings.Load(E5Small);
        Assert.Equal(384, generator.Dimensions);
        Assert.Equal(512, generator.MaxTokens);
        Assert.Equal(model.ToString(), generator.ModelId);
        var metadata = Assert.IsType<EmbeddingGeneratorMetadata>(generator.GetService(typeof(EmbeddingGeneratorMetadata)));
        Assert.Equal(("StanzaSharp", model.ToString(), 384), (metadata.ProviderName, metadata.DefaultModelId, metadata.DefaultModelDimensions));
        Assert.Same(metadata, generator.Queries.GetService(typeof(EmbeddingGeneratorMetadata)));
        Assert.Same(generator, generator.GetService(typeof(SentenceEmbeddingGenerator)));
        Assert.Same(generator.Queries, generator.Queries.GetService(typeof(IEmbeddingGenerator<string, Embedding<float>>)));
        Assert.Null(generator.GetService(typeof(SentenceEmbeddingGenerator), "key"));

        var vector = (await generator.GenerateAsync(["a"], new EmbeddingGenerationOptions { Dimensions = 384 }))[0];
        Assert.Equal(model.ToString(), vector.ModelId);
        Assert.NotNull(vector.CreatedAt);
        await Assert.ThrowsAsync<ArgumentException>(() => generator.GenerateAsync(["a"], new EmbeddingGenerationOptions { Dimensions = 128 }));
        Assert.Empty(await generator.GenerateAsync([]));

        // A prefix of the caller's own replaces the pinned one.
        using (var own = Embeddings.Load(E5Small, new SentenceEmbeddingOptions { QueryPrefix = "passage: ", PassagePrefix = "query: " }))
        {
            Assert.True((await own.Queries.GenerateAsync(["a"]))[0].Vector.Span.SequenceEqual(vector.Vector.Span));
        }

        // VerifyChecksums: the downloaded directory is the pinned model.
        Embeddings.Load(E5Small, new SentenceEmbeddingOptions { VerifyChecksums = true }).Dispose();

        generator.Queries.Dispose(); // does nothing
        await generator.Queries.GenerateAsync(["a"]);
        generator.Dispose();
        generator.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => generator.GenerateAsync(["a"]));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => generator.Queries.GenerateAsync(["a"]));
    }

    [EmbeddingFact(MiniLm)]
    public async Task Cancellation_Throws()
    {
        using var generator = Embeddings.Load(MiniLm);
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => generator.GenerateAsync(["a", "b"], cancellationToken: cts.Token));
    }
}

/// <summary>
/// The larger pinned models' golden tests (E5-base, E5-large, the Swedish model: 3.9 GB together), run by nightly.yml's
/// embedding-models job only (SHARD_NIGHTLY in ci.yml).
/// </summary>
[Collection(ManagedKernelsCollection.Name)]
[Trait("Backend", "Managed")]
public class EmbeddingNightlyTests
{
    [EmbeddingTheory("e5-base", "e5-large", "swedish")]
    [InlineData("e5-base")]
    [InlineData("e5-large")]
    [InlineData("swedish")]
    public Task IdsAndVectors_AreSentenceTransformers(string name) => Embeddings.CheckGolden(name);
}

/// <summary>The embedding golden data and models (models/embeddings/&lt;repository&gt;, next to models/stanza).</summary>
internal static class Embeddings
{
    public static readonly string Root = Path.GetFullPath(Path.Combine(Repo.StanzaModels, "..", "..", "embeddings"));

    private static readonly ConcurrentDictionary<string, GoldenSet> Sets = new();

    public sealed record GoldenSet(string Repository, string Revision, string QueryPrefix, string PassagePrefix, IReadOnlyList<string> Texts, int Queries, Checkpoint Tensors);

    /// <summary>The golden sets' names (tools/make_golden.py's EMBEDDING_MODELS) and their models.</summary>
    public static readonly Dictionary<string, SentenceEmbeddingModel> Models = new()
    {
        ["minilm"] = SentenceEmbeddingModel.AllMiniLmL6V2,
        ["e5-small"] = SentenceEmbeddingModel.MultilingualE5Small,
        ["e5-base"] = SentenceEmbeddingModel.MultilingualE5Base,
        ["e5-large"] = SentenceEmbeddingModel.MultilingualE5Large,
        ["swedish"] = SentenceEmbeddingModel.SwedishSentenceBert,
    };

    public static string Directory(string name) => Path.Combine(Root, Path.Combine(Models[name].Repository.Split('/')));

    public static GoldenSet Golden(string name) => Sets.GetOrAdd(name, n =>
    {
        var path = Path.Combine(Repo.Golden, "embeddings", n);
        var json = JsonNode.Parse(File.ReadAllText(path + ".json"))!;
        return new GoldenSet(json["repository"]!.GetValue<string>(), json["revision"]!.GetValue<string>(), json["query_prefix"]!.GetValue<string>(), json["passage_prefix"]!.GetValue<string>(),
            [.. json["texts"]!.AsArray().Select(t => t!.GetValue<string>())], json["queries"]!.GetValue<int>(),
            Checkpoint.LoadSafetensors(path + ".safetensors"));
    });

    public static SentenceEmbeddingGenerator Load(string name, SentenceEmbeddingOptions? options = null) =>
        SentenceEmbeddingGenerator.Load(Directory(name), options);

    /// <summary>The ids equal sentence-transformers', and every value is within 1e-4 of its float32 vectors, passages and queries.</summary>
    public static async Task CheckGolden(string name)
    {
        var golden = Golden(name);
        using var generator = Load(name);
        var model = Models[name];
        Assert.Equal((model.Repository, model.Revision), (golden.Repository, golden.Revision));
        Assert.Equal(model.ToString(), generator.ModelId);
        Assert.Equal(model.Dimensions, generator.Dimensions);
        Assert.Equal((model.QueryPrefix, model.PassagePrefix), (golden.QueryPrefix, golden.PassagePrefix));

        double worst = 0;
        async Task Check(IEmbeddingGenerator<string, Embedding<float>> role, string prefix, string key, int count)
        {
            var texts = golden.Texts.Take(count).ToList();
            var vectors = await role.GenerateAsync(texts);
            for (int i = 0; i < texts.Count; i++)
            {
                var expectedIds = golden.Tensors.Tensors.Read<long>($"{key}{i}.ids").Select(id => (int)id).ToArray();
                Assert.True(expectedIds.SequenceEqual(generator.Encode(prefix + texts[i])), $"{name} {key}{i}: ids differ for {texts[i]}");
                var expected = golden.Tensors.Tensors.Read<float>($"{key}{i}.emb");
                var actual = vectors[i].Vector.Span;
                Assert.Equal(expected.Length, actual.Length);
                for (int d = 0; d < expected.Length; d++)
                {
                    var diff = Math.Abs(expected[d] - actual[d]);
                    worst = Math.Max(worst, diff);
                    if (diff > 1e-4)
                        throw new XunitException($"{name} {key}{i}[{d}]: {actual[d]} vs sentence-transformers' {expected[d]} for {texts[i]}");
                }
            }
        }

        await Check(generator, golden.PassagePrefix, "s", golden.Texts.Count);
        if (golden.Queries > 0)
            await Check(generator.Queries, golden.QueryPrefix, "q", golden.Queries);
        Console.WriteLine($"{name}: largest difference from sentence-transformers' float32 {worst:E2}");
    }
}

/// <summary>A theory skipped, not failed, without a pinned embedding model in models/embeddings (tools/ci-models.sh embeddings).</summary>
public sealed class EmbeddingTheoryAttribute : TheoryAttribute
{
    public EmbeddingTheoryAttribute(params string[] names) => Skip = EmbeddingFactAttribute.SkipReason(names);
}

/// <summary>A fact skipped, not failed, without a pinned embedding model in models/embeddings.</summary>
public sealed class EmbeddingFactAttribute : FactAttribute
{
    public EmbeddingFactAttribute(params string[] names) => Skip = SkipReason(names);

    internal static string? SkipReason(string[] names)
    {
        var missing = names.FirstOrDefault(n => !File.Exists(Path.Combine(Embeddings.Directory(n), "model.safetensors")));
        return missing == null
            ? null
            : $"{Embeddings.Directory(missing)} not found; run StanzaSharp.Cli download-embedding {Embeddings.Root} {Embeddings.Models[missing].Repository}";
    }
}
