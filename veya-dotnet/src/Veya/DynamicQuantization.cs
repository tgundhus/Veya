namespace Veya;

/// <summary>
/// Detects a graph that quantizes its activations at run time, as the INT8 copy from
/// <c>scripts/export_onnx.py --quantize</c> does.
/// </summary>
/// <remarks>
/// <para>
/// <c>DynamicQuantizeLinear</c> takes one scale and zero point per tensor from that tensor's minimum
/// and maximum, and the tensor spans the whole batch, padding positions included. The attention mask
/// keeps padding out of attention but not out of that range, so each row's arithmetic depends on the
/// other rows in the call and on how far they made it pad. Over the 29 questions of the English
/// golden parity cases, asked alone and again beside other questions, the INT8 graph moved
/// <c>answer_confidence</c> by up to 0.30 (choice), 0.23 (score) and 0.39 (noul), and changed 7
/// decisions. The fp32 graph moved none of them in the fourth decimal.
/// </para>
/// <para>
/// A row run on its own, unpadded, has a range that depends only on that row, so
/// <see cref="VeyaEngine"/> runs such a graph one question at a time.
/// </para>
/// </remarks>
internal static class DynamicQuantization
{
    // Also the prefix of DynamicQuantizeMatMul and DynamicQuantizeLSTM, which range the same way.
    private static ReadOnlySpan<byte> OpTypePrefix => "DynamicQuantize"u8;

    /// <summary>Whether the graph file at <paramref name="graphPath"/> names a dynamic-quantize op.</summary>
    /// <remarks>
    /// An op type is stored as plain ASCII in the protobuf, so a byte search finds it without a
    /// parser, inside subgraphs and functions too. A false positive only costs batching, never
    /// correctness. The file is read once, sequentially: 4 MB for a fused graph, whose weights sit in
    /// the <c>.data</c> sidecar, and the whole file for a graph exported with its weights inline.
    /// </remarks>
    internal static bool IsPresent(string graphPath)
    {
        using var stream = new FileStream(graphPath, FileMode.Open, FileAccess.Read, FileShare.Read,
                                          bufferSize: 1, FileOptions.SequentialScan);
        var buffer = new byte[1 << 20];
        var carried = 0;
        int read;
        while ((read = stream.Read(buffer, carried, buffer.Length - carried)) > 0)
        {
            var filled = carried + read;
            if (buffer.AsSpan(0, filled).IndexOf(OpTypePrefix) >= 0) return true;

            // Keep the tail, so a name straddling two reads is still found.
            carried = Math.Min(OpTypePrefix.Length - 1, filled);
            buffer.AsSpan(filled - carried, carried).CopyTo(buffer);
        }
        return false;
    }
}
