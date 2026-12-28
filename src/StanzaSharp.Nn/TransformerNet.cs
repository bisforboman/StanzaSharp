using System.Text.Json.Nodes;

namespace StanzaSharp.Nn;

/// <summary>
/// A BERT-style transformer encoder's settings from its Hugging Face <c>config.json</c>: transformers' ElectraModel with
/// embedding_size = hidden_size (google/electra-large-discriminator, german-nlp-group's ELECTRA), BertModel
/// (dbmdz/bert-base-german-cased, google/muril-large-cased), RobertaModel (roberta-base) or XLMRobertaModel (FacebookAI/xlm-roberta-large, coref's), all
/// with absolute positions, exact GELU and post-LayerNorm. Anything else throws, so a new transformer
/// can't load into the wrong maths.
/// </summary>
/// <param name="MaxPositions">The pieces a sentence can have: <c>max_position_embeddings</c> less <paramref name="PositionOffset"/>.</param>
/// <param name="Prefix">The encoder's prefix in <c>pytorch_model.bin</c>'s state dict: <c>electra.</c> (ElectraForPreTraining),
/// <c>bert.</c> (BertForMaskedLM) or <c>roberta.</c> (RobertaForMaskedLM and XLMRobertaForMaskedLM).</param>
/// <param name="PositionOffset">The first position row a sentence uses: 0, or RoBERTa's <c>pad_token_id</c> + 1 (2), since
/// its create_position_ids_from_input_ids numbers the pieces from there. It skips a piece that is the pad token itself
/// (the text <c>&lt;pad&gt;</c>): that piece gets row <c>pad_token_id</c> and the count doesn't advance
/// (<see cref="PositionRow"/>).</param>
internal sealed record TransformerConfig(int Hidden, int Heads, int Layers, int Intermediate, int MaxPositions, double LayerNormEps, string Prefix = "electra.",
    int PositionOffset = 0)
{
    /// <summary>
    /// The position row of a piece, and the count for the next: transformers' create_position_ids_from_input_ids
    /// (cumsum of id != pad, plus pad) for RoBERTa, the piece's index otherwise.
    /// </summary>
    /// <param name="id">The piece's id.</param>
    /// <param name="next">The pieces counted so far in this sentence (0 before the first); advanced unless the piece is RoBERTa's pad token.</param>
    public int PositionRow(int id, ref int next) => PositionOffset > 0 && id == PositionOffset - 1 ? id : PositionOffset + next++;

    // BertConfig's, ElectraConfig's, RobertaConfig's and XLMRobertaConfig's default layer_norm_eps.
    private const double DefaultLayerNormEps = 1e-12;

    public static TransformerConfig Load(string configJson)
    {
        var c = JsonNode.Parse(File.ReadAllText(configJson)) ?? throw new InvalidDataException($"{configJson} is empty");
        string Text(string key) => c[key]?.GetValue<string>() ?? throw new InvalidDataException($"{configJson}: no {key}");
        int Int(string key) => c[key]?.GetValue<int>() ?? throw new InvalidDataException($"{configJson}: no {key}");

        // transformers' configs default position_embedding_type to absolute (german-nlp-group's and dbmdz's have none) and
        // layer_norm_eps to 1e-12 (google/muril-large-cased's has none);
        // only ElectraConfig has an embedding_size (BERT's and RoBERTa's embeddings are hidden_size wide).
        var type = Text("model_type");
        bool roberta = type is "roberta" or "xlm-roberta" or "camembert"; // XLMRobertaModel and CamembertModel are RobertaModel with other vocabularies
        if (type is not ("electra" or "bert" or "roberta" or "xlm-roberta" or "camembert") || Text("hidden_act") != "gelu"
            || (c["position_embedding_type"]?.GetValue<string>() ?? "absolute") != "absolute"
            || (type == "electra" && Int("embedding_size") != Int("hidden_size")))
        {
            throw new InvalidDataException($"{configJson}: an architecture StanzaSharp doesn't support (ElectraModel with embedding_size = hidden_size, "
                + "BertModel, RobertaModel, XLMRobertaModel or CamembertModel; exact GELU, absolute positions)");
        }

        int hidden = Int("hidden_size"), heads = Int("num_attention_heads");
        if (hidden % heads != 0)
            throw new InvalidDataException($"{configJson}: hidden_size {hidden} is not a multiple of num_attention_heads {heads}");
        int offset = roberta ? Int("pad_token_id") + 1 : 0;
        return new TransformerConfig(hidden, heads, Int("num_hidden_layers"), Int("intermediate_size"), Int("max_position_embeddings") - offset,
            c["layer_norm_eps"]?.GetValue<double>() ?? DefaultLayerNormEps, roberta ? "roberta." : type + ".", offset);
    }
}

/// <summary>
/// The transformer encoder (docs/transformer-plan.md), arrays in and out like the other nets: <c>ManagedTransformer</c>
/// (Nn.Managed) and <c>TransformerNet</c> (StanzaSharp.Cuda). Sentences are id sequences of at most
/// <see cref="TransformerConfig.MaxPositions"/>, run without padding, so a sentence's states don't depend on the others in
/// the call (bitwise on the managed backend).
/// </summary>
internal interface ITransformerNet : IDisposable
{
    TransformerConfig Config { get; }

    /// <summary>
    /// Per sentence, the last <paramref name="lastLayers"/> hidden states (transformers' hidden_states[-lastLayers:]), as
    /// one array [lastLayers, pieces, Hidden], the earliest layer first.
    /// </summary>
    float[][] Encode(IReadOnlyList<int[]> sentences, int lastLayers, CancellationToken ct = default);

    /// <summary>
    /// Whether <see cref="Encode"/>'s arrays come from <see cref="System.Buffers.ArrayPool{T}.Shared"/> (and may be longer than
    /// they need to be). Their reader returns them: <see cref="TransformerEmbedder.Embed"/> once mixed, or the call's
    /// <see cref="TransformerCache"/> when it ends.
    /// </summary>
    bool RentsOutputs => false;

    /// <summary>
    /// Whether <see cref="EncodeJoint"/> can encode this net's sentences together with those of the nets made from it by
    /// <see cref="WithLora"/> (the managed net); otherwise each net runs its own passes.
    /// </summary>
    bool EncodesJointly => false;

    /// <summary>
    /// <see cref="Encode"/> for several groups in one sweep over the layers (#169): each group is a net sharing this one's
    /// weights (this net or one of its <see cref="WithLora"/> nets) and its sentences, and gets exactly the states that net's
    /// own <see cref="Encode"/> gives them. A short call reads the weights once instead of once per net. Null if this net
    /// can't (<see cref="EncodesJointly"/> false, or a net of another transformer).
    /// </summary>
    float[][][]? EncodeJoint(IReadOnlyList<(ITransformerNet Net, IReadOnlyList<int[]> Sentences)> groups, int lastLayers, CancellationToken ct = default) => null;

    /// <summary>
    /// This encoder with <paramref name="lora"/>'s adapters added at run time. It shares this net's weights, so it must not
    /// outlive it; disposing it frees only the adapters.
    /// </summary>
    ITransformerNet WithLora(LoraWeights lora);
}
