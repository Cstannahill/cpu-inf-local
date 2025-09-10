using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Numerics;

namespace CPUInferenceServer.Services;

public class ModelOptions
{
    public string ModelPath { get; set; } = string.Empty;
    public string TokenizerPath { get; set; } = string.Empty;
}

public class OnnxRuntimeOptions
{
    public int IntraOpNumThreads { get; set; }
    public int InterOpNumThreads { get; set; }
    public bool EnableCpuMemArena { get; set; } = true;
    public string? ExecutionMode { get; set; }
}

public sealed class OnnxService : IDisposable
{
    private readonly InferenceSession _session;
    private readonly ILogger<OnnxService> _logger;

    private readonly string _inputIdsName;
    private readonly string? _attentionMaskName;
    private readonly string _logitsName;

    private sealed record KvInfo(string InputName, string OutputName, Type ElementType);
    private readonly List<KvInfo> _kvInfos = new();

    public OnnxService(IOptions<ModelOptions> modelOpts, IOptions<OnnxRuntimeOptions> ortOpts, ILogger<OnnxService> logger)
    {
        _logger = logger;
        var mo = modelOpts.Value;
        var oo = ortOpts.Value;

        var opts = new Microsoft.ML.OnnxRuntime.SessionOptions();

        if (oo.IntraOpNumThreads > 0) opts.IntraOpNumThreads = oo.IntraOpNumThreads;
        if (oo.InterOpNumThreads > 0) opts.InterOpNumThreads = oo.InterOpNumThreads;
        opts.EnableCpuMemArena = oo.EnableCpuMemArena;

        _session = new InferenceSession(mo.ModelPath, opts);

        // Probe names
        _inputIdsName = TryFind("input_ids", _session.InputMetadata.Keys) ?? _session.InputMetadata.Keys.First();
        _attentionMaskName = TryFind("attention_mask", _session.InputMetadata.Keys);
        _logitsName = TryFind("logits", _session.OutputMetadata.Keys) ?? _session.OutputMetadata.Keys.First();

        // Probe KV cache mappings
        BuildKvMappings();

        // Log model IO metadata for debugging / KV cache planning
        try
        {
            _logger.LogInformation("ONNX inputs:");
            foreach (var kv in _session.InputMetadata)
            {
                var md = kv.Value;
                _logger.LogInformation(" - {Name}: Type={ElemType} Shape=[{Shape}]", kv.Key, md.ElementType, string.Join(',', md.Dimensions ?? Array.Empty<int>()));
            }
            _logger.LogInformation("ONNX outputs:");
            foreach (var kv in _session.OutputMetadata)
            {
                var md = kv.Value;
                _logger.LogInformation(" - {Name}: Type={ElemType} Shape=[{Shape}]", kv.Key, md.ElementType, string.Join(',', md.Dimensions ?? Array.Empty<int>()));
            }

            if (_kvInfos.Count > 0)
            {
                _logger.LogInformation("KV cache detected: {Count} tensors", _kvInfos.Count);
                foreach (var kv in _kvInfos)
                    _logger.LogInformation(" - present:{Present} -> past:{Past} (Type={Type})", kv.OutputName, kv.InputName, kv.ElementType);
            }
            else
            {
                _logger.LogInformation("No KV cache I/O detected.");
            }
        }
        catch { }
    }

    private static string? TryFind(string desired, IEnumerable<string> names)
        => names.FirstOrDefault(n => string.Equals(n, desired, StringComparison.OrdinalIgnoreCase));

    private void BuildKvMappings()
    {
        var outNames = _session.OutputMetadata.Keys.ToList();
        var inNames = _session.InputMetadata.Keys.ToHashSet(StringComparer.OrdinalIgnoreCase);

        foreach (var outName in outNames)
        {
            var lower = outName.ToLowerInvariant();
            if (!(lower.Contains("present") || lower.Contains("kv") || lower.Contains("cache"))
                || lower.Contains("mask")) // skip attention_mask
                continue;

            // Try common patterns to map present->past input
            var candidates = new List<string>
            {
                outName.Replace("present_key_values", "past_key_values", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "past_key_values", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "past", StringComparison.OrdinalIgnoreCase),
                outName.Replace("cache_out", "cache", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "kv_cache", StringComparison.OrdinalIgnoreCase),
            };

            string? match = candidates.FirstOrDefault(c => inNames.Contains(c));
            if (match is null)
            {
                // Also try replacing ".key"/".value" without present->past change
                if (inNames.Contains(outName)) match = outName;
            }

            if (match is not null)
            {
                var elemType = _session.OutputMetadata[outName].ElementType;
                _kvInfos.Add(new KvInfo(match, outName, elemType));
            }
        }
    }

    public float[] RunLogits(int[] inputIds)
    {
        var inputs = BuildInputs(inputIds, totalTokens: inputIds.Length, cachedPast: null);
        using var results = _session.Run(inputs);
        var logits = results.First(r => r.Name == _logitsName).AsEnumerable<float>().ToArray();
        return logits;
    }

    public int[] GenerateGreedy(int[] initialIds, int maxTokens, int eos)
    {
        var tokens = initialIds.ToList();

        if (_kvInfos.Count == 0)
        {
            // Fallback: recompute on full prefix
            for (int i = 0; i < maxTokens; i++)
            {
                var logits = RunLogits(tokens.ToArray());
                int seqLen = tokens.Count;
                int vocab = logits.Length / seqLen;
                int start = (seqLen - 1) * vocab;
                int nextId = ArgMax(logits, start, vocab);
                if (nextId == eos) break;
                tokens.Add(nextId);
            }
            return tokens.ToArray();
        }

        // With KV cache
        List<object> pastTensors = new(_kvInfos.Count); // DenseTensor<Half|float>
        bool havePast = false;

        for (int i = 0; i < maxTokens; i++)
        {
            int[] stepIds = havePast ? new[] { tokens[^1] } : tokens.ToArray();
            int totalTokens = tokens.Count;

            var inputs = BuildInputs(stepIds, totalTokens, havePast ? pastTensors : null);
            using var results = _session.Run(inputs);

            var logits = results.First(r => r.Name == _logitsName).AsEnumerable<float>().ToArray();
            int vocab = logits.Length / stepIds.Length;
            int start = (stepIds.Length - 1) * vocab;
            int nextId = ArgMax(logits, start, vocab);
            if (nextId == eos) break;
            tokens.Add(nextId);

            // capture present -> next past
            pastTensors = ClonePresent(results);
            havePast = true;
        }

        return tokens.ToArray();
    }

    private List<NamedOnnxValue> BuildInputs(int[] inputIds, int totalTokens, List<object>? cachedPast)
    {
        var inputs = new List<NamedOnnxValue>(1 + (cachedPast?.Count ?? 0) + (_attentionMaskName != null ? 1 : 0));

        var inputTensor = new DenseTensor<int>(inputIds, new[] { 1, inputIds.Length });
        inputs.Add(NamedOnnxValue.CreateFromTensor(_inputIdsName, inputTensor));

        if (_attentionMaskName is not null)
        {
            // attention_mask length must match input length for many exports
            var mask = new int[inputIds.Length]; Array.Fill(mask, 1);
            var maskTensor = new DenseTensor<int>(mask, new[] { 1, inputIds.Length });
            inputs.Add(NamedOnnxValue.CreateFromTensor(_attentionMaskName, maskTensor));
        }

        if (cachedPast is not null && cachedPast.Count == _kvInfos.Count)
        {
            for (int i = 0; i < _kvInfos.Count; i++)
            {
                var info = _kvInfos[i];
                if (info.ElementType == typeof(Half))
                {
                    var t = (DenseTensor<Half>)cachedPast[i];
                    inputs.Add(NamedOnnxValue.CreateFromTensor(info.InputName, t));
                }
                else if (info.ElementType == typeof(float))
                {
                    var t = (DenseTensor<float>)cachedPast[i];
                    inputs.Add(NamedOnnxValue.CreateFromTensor(info.InputName, t));
                }
            }
        }

        return inputs;
    }

    private List<object> ClonePresent(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
    {
        var list = new List<object>(_kvInfos.Count);
        foreach (var info in _kvInfos)
        {
            var res = results.FirstOrDefault(r => r.Name == info.OutputName);
            if (res is null) continue;

            if (info.ElementType == typeof(Half))
            {
                var src = res.AsTensor<Half>();
                var dst = CloneTensor(src);
                list.Add(dst);
            }
            else if (info.ElementType == typeof(float))
            {
                var src = res.AsTensor<float>();
                var dst = CloneTensor(src);
                list.Add(dst);
            }
        }
        return list;
    }

    private static DenseTensor<T> CloneTensor<T>(Tensor<T> src)
    {
        var dims = src.Dimensions.ToArray();
        var dst = new DenseTensor<T>(dims);
        int idx = 0;
        foreach (var v in src)
            dst.Buffer.Span[idx++] = v!;
        return dst;
    }

    private static int ArgMax(float[] arr, int offset, int count)
    {
        int idx = 0; float best = float.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            float v = arr[offset + i];
            if (v > best) { best = v; idx = i; }
        }
        return idx;
    }

    public void Dispose() => _session.Dispose();
}
