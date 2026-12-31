using System.Text.Json.Nodes;
using StanzaSharp.Constituency;
using StanzaSharp.Depparse;

namespace StanzaSharp.Tests;

/// <summary>Checkpoints of Stanza 1.16 that would load and give wrong results are refused at Load (#315); no models needed.</summary>
public class UnsupportedCheckpointTests
{
    [Theory]
    [InlineData("null", false)]
    [InlineData("false", false)]
    [InlineData("true", true)]
    public void Depparse_RefusesTheUFeatsEmbedding(string flag, bool refused)
    {
        var root = JsonNode.Parse("""{"vocab": {"word": {"lower": true}, "lemma": {"lower": true}, "upos": {"lower": false}, "xpos": {"lower": false}}}""")!;
        var config = JsonNode.Parse("""{"char": true, "char_emb_dim": 100, "word_emb_dim": 75, "tag_emb_dim": 50}""")!;
        DependencyParser.CheckSupported(root, config);
        config["ufeats_embedding_fixed"] = JsonNode.Parse(flag);
        Check(() => DependencyParser.CheckSupported(root, config), refused, "ufeats_embedding_fixed");
    }

    [Theory]
    [InlineData("null", false)]
    [InlineData("\"none\"", false)]
    [InlineData("\"bias\"", true)]
    [InlineData("\"film\"", true)]
    public void Constituency_RefusesLabelComposition(string value, bool refused)
    {
        var root = JsonNode.Parse("""{"model_type": "LSTM"}""")!;
        var config = JsonNode.Parse("""
            {"transition_scheme": "IN_ORDER", "constituency_composition": "MAX", "transition_stack": "LSTM", "constituent_stack": "LSTM",
             "sentence_boundary_vectors": "EVERYTHING", "nonlinearity": "relu", "num_tree_lstm_layers": 1, "reversed": false}
            """)!;
        ConstituencyParser.CheckSupported(root, config);
        config["max_label_composition"] = JsonNode.Parse(value);
        Check(() => ConstituencyParser.CheckSupported(root, config), refused, "max_label_composition");
    }

    private static void Check(Action load, bool refused, string named)
    {
        if (refused)
            Assert.Contains(named, Assert.Throws<NotSupportedException>(load).Message);
        else
            load();
    }
}
