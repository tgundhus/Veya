using System.Text;

namespace Veya.Tests;

/// <summary>
/// Tier 1: recognising a run-time-quantized graph from its file, using synthetic bytes rather than
/// a real export. The engine decides from this whether questions may share an inference call.
/// </summary>
public sealed class DynamicQuantizationTests : IDisposable
{
    private readonly string _path =
        Path.Combine(Path.GetTempPath(), "veya-dynquant-" + Guid.NewGuid().ToString("N") + ".onnx");

    public void Dispose()
    {
        try { File.Delete(_path); }
        catch (IOException) { /* best effort */ }
    }

    private bool IsPresent(byte[] content)
    {
        File.WriteAllBytes(_path, content);
        return DynamicQuantization.IsPresent(_path);
    }

    private static byte[] Filler(int length, string? insert = null, int at = 0)
    {
        // 0xAB never occurs in the ASCII op name, so the filler cannot complete a match by accident.
        var bytes = new byte[length];
        Array.Fill(bytes, (byte)0xAB);
        if (insert is not null) Encoding.ASCII.GetBytes(insert).CopyTo(bytes, at);
        return bytes;
    }

    [Theory]
    [InlineData("DynamicQuantizeLinear")]
    [InlineData("DynamicQuantizeMatMul")]
    public void FindsADynamicQuantizeOp(string opType) =>
        Assert.True(IsPresent(Filler(4096, opType, at: 1000)));

    [Theory]
    [InlineData("MatMul")]
    [InlineData("QuantizeLinear")]   // static quantization: ranges are constants in the graph
    [InlineData("DequantizeLinear")]
    public void IgnoresGraphsWithoutOne(string opType) =>
        Assert.False(IsPresent(Filler(4096, opType, at: 1000)));

    [Fact]
    public void AnEmptyFileHasNone() => Assert.False(IsPresent([]));

    [Theory]
    [InlineData(-21)]   // ends exactly at the read boundary
    [InlineData(-20)]   // one byte past it
    [InlineData(-7)]    // cut inside the matched prefix
    [InlineData(-1)]    // one byte before it
    [InlineData(0)]     // starts exactly at it
    public void FindsAnOpNameCutByAReadBoundary(int startFromBoundary)
    {
        // The file is read 1 MiB at a time; an op name cut by that boundary must still be found.
        const int boundary = 1 << 20;
        Assert.True(IsPresent(Filler(boundary + 4096, "DynamicQuantizeLinear", boundary + startFromBoundary)));
    }

    [Fact]
    public void FindsAnOpNameInALaterRead() =>
        Assert.True(IsPresent(Filler((3 << 20) + 100, "DynamicQuantizeLinear", at: (3 << 20) + 10)));
}
