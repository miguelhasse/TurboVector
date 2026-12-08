using BenchmarkDotNet.Attributes;
using Hasseware.Extensions.VectorData.TurboQuant;
using Microsoft.Extensions.VectorData;

namespace TurboVector.Benchmarks;

[MemoryDiagnoser]
[ShortRunJob]
public class ProviderReadBenchmarks
{
    [Params(100, 1_000)]
    public int RecordCount { get; set; }

    private string _directory = null!;
    private VectorStoreCollection<object, Dictionary<string, object?>> _collection = null!;

    [GlobalSetup]
    public async Task Setup()
    {
        _directory = Path.Combine(Path.GetTempPath(), "TurboVector.Benchmarks", Guid.NewGuid().ToString("N"));
        var store = new TurboQuantFileSystemVectorStore(_directory);
        var definition = new VectorStoreCollectionDefinition
        {
            Properties =
            [
                new VectorStoreKeyProperty("Id", typeof(string)),
                new VectorStoreVectorProperty("Embedding", typeof(float[]), 8)
            ]
        };
        _collection = store.GetDynamicCollection("records", definition);
        var records = new Dictionary<string, object?>[RecordCount];
        for (var i = 0; i < records.Length; i++)
        {
            records[i] = new Dictionary<string, object?>
            {
                ["Id"] = $"record-{i}",
                ["Embedding"] = new float[] { i, 1, 2, 3, 4, 5, 6, 7 }
            };
        }

        await _collection.UpsertAsync(records);
    }

    [Benchmark]
    public Task<Dictionary<string, object?>?> GetExistingRecord()
        => _collection.GetAsync("record-0");

    [GlobalCleanup]
    public void Cleanup()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }
}
