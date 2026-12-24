namespace StanzaSharp.Embeddings;

/// <summary>
/// A sentence-transformers model whose files are pinned (a commit, and each file's SHA-256) and whose vectors are tested
/// against sentence-transformers': the models <see cref="SentenceEmbeddingGenerator.DownloadAsync"/> downloads.
/// </summary>
/// <remarks>
/// The model files are not part of StanzaSharp: they are downloaded from huggingface.co under each model's own licence
/// (all-MiniLM-L6-v2 and KBLab/sentence-bert-swedish-cased: Apache 2.0; multilingual E5: MIT).
/// </remarks>
public sealed class SentenceEmbeddingModel
{
    private SentenceEmbeddingModel(string repository, string revision, int dimensions, string queryPrefix, string passagePrefix,
        params (string File, string Sha256, long Bytes)[] files)
    {
        Repository = repository;
        Revision = revision;
        Dimensions = dimensions;
        QueryPrefix = queryPrefix;
        PassagePrefix = passagePrefix;
        Files = files;
        DownloadBytes = files.Sum(f => f.Bytes);
    }

    /// <summary>sentence-transformers/all-MiniLM-L6-v2: English, 384 dimensions, normalized, 256 tokens; Apache 2.0, 91 MB.</summary>
    public static SentenceEmbeddingModel AllMiniLmL6V2 { get; } = new("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        384, "", "",
        ("modules.json", "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf", 349),
        ("config.json", "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41", 612),
        ("sentence_bert_config.json", "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7", 53),
        ("1_Pooling/config.json", "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23", 190),
        ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037", 466_247),
        ("model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db", 90_868_376));

    /// <summary>
    /// intfloat/multilingual-e5-small: about 100 languages, 384 dimensions, normalized, 512 tokens, with the
    /// <c>query: </c> and <c>passage: </c> prefixes; MIT, 488 MB.
    /// </summary>
    public static SentenceEmbeddingModel MultilingualE5Small { get; } = new("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        384, "query: ", "passage: ",
        ("modules.json", "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04", 387),
        ("config.json", "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959", 655),
        ("sentence_bert_config.json", "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529", 57),
        ("1_Pooling/config.json", "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0", 200),
        ("tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39", 17_082_730),
        ("model.safetensors", "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477", 470_641_600));

    /// <summary>
    /// intfloat/multilingual-e5-base: about 100 languages, 768 dimensions, normalized, 512 tokens, with the
    /// <c>query: </c> and <c>passage: </c> prefixes; MIT, 1.1 GB.
    /// </summary>
    public static SentenceEmbeddingModel MultilingualE5Base { get; } = new("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a",
        768, "query: ", "passage: ",
        ("modules.json", "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04", 387),
        ("config.json", "9dab198f24c8c0879e481cf7822005d5ecbceedbacb390ffafa594e28d31bac4", 694),
        ("sentence_bert_config.json", "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529", 57),
        ("1_Pooling/config.json", "f586ab6c734af7b8d14d898bfa7faa886f23b46f86dd1730514309893af13d75", 200),
        ("tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626", 17_082_660),
        ("model.safetensors", "a18a44fad1d0b46ded15928144138cff1135d5cc8233bdd90be5f18822de09a7", 1_112_201_288));

    /// <summary>
    /// intfloat/multilingual-e5-large: about 100 languages, 1024 dimensions, normalized, 512 tokens, with the
    /// <c>query: </c> and <c>passage: </c> prefixes; MIT, 2.24 GB.
    /// </summary>
    public static SentenceEmbeddingModel MultilingualE5Large { get; } = new("intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        1024, "query: ", "passage: ",
        ("modules.json", "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04", 387),
        ("config.json", "e42d98d0c211928d788467aa951000391017f647c76ca8ce2ef6dd8d0c9ce5ca", 690),
        ("sentence_bert_config.json", "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529", 57),
        ("1_Pooling/config.json", "56c469dba9e31869bb7dfceb9b3d76ac06549d1ba869509d8eb4e8aeb31d62d1", 201),
        ("tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626", 17_082_660),
        ("model.safetensors", "020afdebf2762b29fcaf286629a96c3b3b65af241f6a08226b1cfee60a21def6", 2_239_611_368));

    /// <summary>
    /// KBLab/sentence-bert-swedish-cased: Swedish (and English), 768 dimensions, not normalized, 384 tokens; Apache 2.0,
    /// 500 MB.
    /// </summary>
    public static SentenceEmbeddingModel SwedishSentenceBert { get; } = new("KBLab/sentence-bert-swedish-cased", "6b5e83cd29c03729cfdc33d13b1423399b0efb5c",
        768, "", "",
        ("modules.json", "8f4b264b80206c830bebbdcae377e137925650a433b689343a63bdc9b3145460", 229),
        ("config.json", "f52dc6d1445b08f2b02910b100592932cef5696c34784eb7bb6386dacb39b9e1", 710),
        ("sentence_bert_config.json", "cabfacded9272091a06ff595a46ef027a76ddf4ac9e77d0fcf11c605748f1667", 53),
        ("1_Pooling/config.json", "a37f83ada23e7887be6b88f4998927dbeac0038af301553c7cd5461413bf1a56", 190),
        ("tokenizer.json", "0001cd9fd9ef17918f38ad084d7abd372ff0fa587d8b12298bf659154ad6f045", 1_196_141),
        ("model.safetensors", "1561e3731bd6e2bf8d6c9188ed26433f96ef53c6a51f169e4ddb8ad6dd81eba5", 498_790_336));

    /// <summary>Every pinned model.</summary>
    public static IReadOnlyList<SentenceEmbeddingModel> All { get; } =
        [AllMiniLmL6V2, MultilingualE5Small, MultilingualE5Base, MultilingualE5Large, SwedishSentenceBert];

    /// <summary>The Hugging Face repository, e.g. <c>intfloat/multilingual-e5-small</c>.</summary>
    public string Repository { get; }

    /// <summary>The pinned commit of <see cref="Repository"/>.</summary>
    public string Revision { get; }

    /// <summary>The vectors' length.</summary>
    public int Dimensions { get; }

    /// <summary>What the model expects before a query (E5: <c>query: </c>); empty for a model without roles.</summary>
    public string QueryPrefix { get; }

    /// <summary>What the model expects before a stored text (E5: <c>passage: </c>); empty for a model without roles.</summary>
    public string PassagePrefix { get; }

    /// <summary>The size of the download, all files together.</summary>
    public long DownloadBytes { get; }

    /// <summary>The files, their SHA-256 and sizes, paths relative to the model's directory.</summary>
    internal (string File, string Sha256, long Bytes)[] Files { get; }

    /// <summary>The SHA-256 of <c>config.json</c>, which tells the pinned models apart.</summary>
    internal string ConfigSha256 => Files.Single(f => f.File == "config.json").Sha256;

    /// <summary><see cref="Repository"/>@<see cref="Revision"/>.</summary>
    public override string ToString() => $"{Repository}@{Revision}";
}
