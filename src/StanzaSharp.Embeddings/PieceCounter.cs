using System.Buffers;
using Microsoft.ML.Tokenizers;
using StanzaSharp.Nn;

namespace StanzaSharp.Embeddings;

/// <summary>
/// A StanzaSharp transformer tokenizer behind Microsoft.ML.Tokenizers' <see cref="Tokenizer"/>, for counting (and ids)
/// only: the whole text is one input, after the passage prefix, as <see cref="SentenceEmbeddingGenerator.GenerateAsync"/>
/// encodes it, with the two special tokens and no truncation. The tokens carry their ids but no text or offsets, and nothing can be decoded.
/// </summary>
internal sealed class PieceCounter(ITransformerTokenizer pieces, string prefix) : Tokenizer
{
    public override OperationStatus Decode(IEnumerable<int> ids, Span<char> destination, out int idsConsumed, out int charsWritten) =>
        throw new NotSupportedException("This tokenizer counts tokens and encodes ids; it can't decode.");

    protected override EncodeResults<EncodedToken> EncodeToTokens(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings)
    {
        var ids = Ids(text, textSpan, settings, out var consumed);
        return new EncodeResults<EncodedToken> { Tokens = [.. ids.Select(id => new EncodedToken(id, "", default))], CharsConsumed = consumed };
    }

    protected override EncodeResults<int> EncodeToIds(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings)
    {
        var ids = Ids(text, textSpan, settings, out var consumed);
        return new EncodeResults<int> { Tokens = ids, CharsConsumed = consumed };
    }

    protected override int CountTokens(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings) =>
        Ids(text, textSpan, settings, out _).Length;

    // A cut at MaxTokenCount keeps the first ids; the characters consumed are then unknown, so the whole text is reported.
    private int[] Ids(string? text, ReadOnlySpan<char> textSpan, EncodeSettings settings, out int charsConsumed)
    {
        text ??= textSpan.ToString();
        charsConsumed = text.Length;
        var ids = pieces.Encode([prefix + text]).Ids;
        return ids.Length > settings.MaxTokenCount ? ids[..settings.MaxTokenCount] : ids;
    }
}
