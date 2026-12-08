using BenchmarkDotNet.Attributes;

namespace TurboVector.Benchmarks;

[MemoryDiagnoser]
[ShortRunJob]
public class EncodeBenchmarks
{
    [Params(2, 4)]
    public int BitWidth { get; set; }

    [Params(256, 1536)]
    public int Dim { get; set; }

    private float[] _vectors = null!;
    private float[] _rotation = null!;
    private Rotation _blockRotation = null!;
    private float[] _boundaries = null!;
    private float[] _centroids = null!;

    [GlobalSetup]
    public void Setup()
    {
        _rotation = Rotation.MakeRotationMatrix(Dim);
        _blockRotation = Rotation.Create(Dim);
        (_boundaries, _centroids) = Codebook.Compute(BitWidth, Dim);
        _vectors = BenchmarkData.MakeVectors(1000, Dim);
    }

    [Benchmark]
    public int EncodeDenseRotation()
    {
        var (packedCodes, scales) = Encoder.Encode(_vectors, 1000, Dim, _rotation, _boundaries, _centroids, BitWidth);
        return packedCodes.Length + scales.Length;
    }

    [Benchmark]
    public int EncodeBlockHadamard()
    {
        var (packedCodes, scales) = Encoder.Encode(_vectors, 1000, Dim, _blockRotation, _boundaries, _centroids, BitWidth);
        return packedCodes.Length + scales.Length;
    }
}
