// RAG ingestion with StanzaSharp.DataIngestion (#233): Markdown files → SentenceChunker (whole sentences, sized with the
// embedding model's tokenizer) → EntityEnricher (named entities as metadata) → an in-memory vector store, embedded with
// a sentence-transformers model on StanzaSharp's managed transformer encoder. Then a semantic search, unfiltered and
// filtered to chunks naming an entity. Everything runs locally: no service, no API key and no native library.
//
//   dotnet run --project samples/StanzaSharp.Rag -- [DOCS] [--query TEXT] [--entity NAME] [--model NAME] [--models DIR]
//
// --entity "" skips the filtered search. --model is minilm (the default: all-MiniLM-L6-v2, English), e5-small, e5-base or
// e5-large (multilingual E5) or swedish (KBLab's sentence-bert-swedish-cased): StanzaSharp.Embeddings' pinned models.
//
// DOCS defaults to the sample's own docs/ (fictional notes). DIR defaults to models; the first run downloads English
// tokenize and ner (about 210 MB) to DIR/stanza/en and the embedding model (91 MB for minilm) to its folder in DIR.

using Microsoft.Extensions.AI;
using Microsoft.Extensions.DataIngestion;
using Microsoft.Extensions.VectorData;
using Microsoft.SemanticKernel.Connectors.InMemory;
using StanzaSharp;
using StanzaSharp.DataIngestion;
using StanzaSharp.Embeddings;

var docs = Path.Combine(AppContext.BaseDirectory, "docs");
var models = "models";

// Similarity alone ranks the notes about the building first and misses the customer's request; the entity filter finds it.
var query = "What does the customer want in the new building?";
var entity = "Nordlys Seafood";
var embeddingModels = new Dictionary<string, SentenceEmbeddingModel>
{
    ["minilm"] = SentenceEmbeddingModel.AllMiniLmL6V2,
    ["e5-small"] = SentenceEmbeddingModel.MultilingualE5Small,
    ["e5-base"] = SentenceEmbeddingModel.MultilingualE5Base,
    ["e5-large"] = SentenceEmbeddingModel.MultilingualE5Large,
    ["swedish"] = SentenceEmbeddingModel.SwedishSentenceBert,
};
var model = SentenceEmbeddingModel.AllMiniLmL6V2;
for (var i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--query": query = args[++i]; break;
        case "--entity": entity = args[++i]; break;
        case "--models": models = args[++i]; break;
        case "--model":
            var name = args[++i];
            model = embeddingModels.GetValueOrDefault(name)
                ?? throw new ArgumentException($"--model {name}: expected one of {string.Join(", ", embeddingModels.Keys)}");
            break;
        default: docs = args[i]; break;
    }
}

// NER reads only the tokens, so tokenize and ner are all both StanzaSharp steps need.
var stanzaDir = Path.Combine(models, "stanza", "en");
var options = new PipelineOptions { Processors = "tokenize,ner" };
await ModelDownloader.DownloadAsync(stanzaDir, options, new Progress<string>(line => Console.Error.WriteLine(line)));
using var nlp = Pipeline.Load(stanzaDir, options);

// The embedding model: downloaded at its pinned commit (each file checked by sha256; files that match are kept), then loaded.
var embeddingDir = Path.Combine(models, model.Repository[(model.Repository.IndexOf('/') + 1)..]);
await SentenceEmbeddingGenerator.DownloadAsync(model, embeddingDir, new Progress<string>(line => Console.Error.WriteLine(line)));
using var embedder = SentenceEmbeddingGenerator.Load(embeddingDir);

// Chunks are sized with the embedding model's own tokenizer, under its limit (256 tokens for minilm, the lowest).
var chunker = new SentenceChunker(nlp, new IngestionChunkerOptions(embedder.Tokenizer) { MaxTokensPerChunk = 200, OverlapTokens = 40 });
var store = new InMemoryVectorStore(new InMemoryVectorStoreOptions { EmbeddingGenerator = embedder });
var writer = new VectorStoreWriter<string>(store, embedder.Dimensions, new VectorStoreWriterOptions { CollectionName = "docs" });
using var ingestion = new IngestionPipeline<string>(new MarkdownReader(), chunker, writer);
ingestion.ChunkProcessors.Add(new EntityEnricher(nlp, new HashSet<string> { "PERSON", "ORG", "GPE", "LOC", "FAC" }));

await foreach (var result in ingestion.ProcessAsync(new DirectoryInfo(docs), "*.md"))
    Console.WriteLine(result.Succeeded ? $"Ingested {Path.GetFileName(result.DocumentId)}" : $"Failed {result.DocumentId}: {result.Exception?.Message}");

// The writer disposes the store with the pipeline, so search inside this scope.
var collection = writer.VectorStoreCollection;
var counts = new Dictionary<string, int>();
await foreach (var record in collection.GetAsync(_ => true, 10_000))
{
    foreach (var name in (string[])record[EntityEnricher.MetadataKey]!)
        counts[name] = counts.GetValueOrDefault(name) + 1;
}

Console.WriteLine();
Console.WriteLine("Entities (chunks): " + string.Join(", ", counts.OrderByDescending(c => c.Value).ThenBy(c => c.Key).Take(12).Select(c => $"{c.Key} ({c.Value})")));

await Search($"\"{query}\"", null);
if (entity.Length > 0)
    await Search($"\"{query}\", only chunks naming {entity}", r => ((string[])r[EntityEnricher.MetadataKey]!).Contains(entity));
return 0;

async Task Search(string title, System.Linq.Expressions.Expression<Func<Dictionary<string, object?>, bool>>? filter)
{
    Console.WriteLine();
    Console.WriteLine(title);

    // The question is embedded here with the query role, not by the store (which embeds as a stored text): E5 wants
    // another prefix on a question.
    var vector = await embedder.Queries.GenerateVectorAsync(query);
    await foreach (var hit in collection.SearchAsync(vector, 3, new VectorSearchOptions<Dictionary<string, object?>> { Filter = filter }))
    {
        var content = ((string)hit.Record["content"]!).ReplaceLineEndings(" ");
        Console.WriteLine($"  {hit.Score:F3}  [{Path.GetFileName((string)hit.Record["documentid"]!)}] {(content.Length > 160 ? content[..160] + "..." : content)}");
        Console.WriteLine($"         entities: {string.Join(", ", (string[])hit.Record[EntityEnricher.MetadataKey]!)}");
    }
}
