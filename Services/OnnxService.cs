using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Numerics;
using System.Linq;

namespace CPUInferenceServer.Services;

public class ModelOptions
{
    public string ModelPath { get; set; } = string.Empty;
    public string TokenizerPath { get; set; } = string.Empty;

    public string ConfigPath { get; set; } = string.Empty;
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
    private readonly string? _positionIdsName;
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
        _positionIdsName = TryFind("position_ids", _session.InputMetadata.Keys);
        _logitsName = TryFind("logits", _session.OutputMetadata.Keys) ?? _session.OutputMetadata.Keys.First();

        // Probe KV cache mappings
        BuildKvMappings();

        // Log model IO metadata
        try
        {
            _logger.LogInformation("ONNX inputs ({Count}):", _session.InputMetadata.Count);
            foreach (var kv in _session.InputMetadata)
            {
                var md = kv.Value;
                _logger.LogInformation(" - {Name}: Type={ElemType} Shape=[{Shape}]", kv.Key, md.ElementType, string.Join(',', md.Dimensions ?? Array.Empty<int>()));
            }
            
            _logger.LogInformation("ONNX outputs ({Count}):", _session.OutputMetadata.Count);
            foreach (var kv in _session.OutputMetadata)
            {
                var md = kv.Value;
                _logger.LogInformation(" - {Name}: Type={ElemType} Shape=[{Shape}]", kv.Key, md.ElementType, string.Join(',', md.Dimensions ?? Array.Empty<int>()));
            }

            if (_kvInfos.Count > 0)
            {
                _logger.LogInformation("KV cache mappings: {Count}", _kvInfos.Count);
                foreach (var kv in _kvInfos)
                    _logger.LogInformation(" - {Input} -> {Output} (Type: {Type})", kv.InputName, kv.OutputName, kv.ElementType);
            }
            else
            {
                _logger.LogWarning("No KV cache mappings created!");
            }
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Failed to log model metadata");
        }
    }

    private static string? TryFind(string desired, IEnumerable<string> names)
        => names.FirstOrDefault(n => string.Equals(n, desired, StringComparison.OrdinalIgnoreCase));

    private void BuildKvMappings()
    {
        var outNames = _session.OutputMetadata.Keys.ToList();
        var inNames = _session.InputMetadata.Keys.ToList();

        _logger.LogInformation("Building KV mappings...");

        // Find ALL past_key_values inputs
        var pastKvInputs = inNames.Where(name => name.ToLowerInvariant().Contains("past_key_values")).ToList();
        
        if (pastKvInputs.Count > 0)
        {
            _logger.LogInformation("Found {Count} past_key_values inputs", pastKvInputs.Count);
            
            // Register ALL past_key_values inputs with CORRECT output mapping
            foreach (var inName in pastKvInputs)
            {
                // Map past_key_values.X.key/value -> present.X.key/value
                string outputName;
                if (inName.ToLowerInvariant().Contains("past_key_values"))
                {
                    // Convert: past_key_values.0.key -> present.0.key
                    outputName = inName.Replace("past_key_values", "present", StringComparison.OrdinalIgnoreCase);
                }
                else
                {
                    outputName = inName; // fallback
                }
                
                // Verify the output exists
                if (!outNames.Contains(outputName))
                {
                    _logger.LogWarning("Expected output {OutputName} not found, using input name as fallback", outputName);
                    outputName = inName;
                }
                
                var elemType = _session.InputMetadata[inName].ElementType;
                _kvInfos.Add(new KvInfo(inName, outputName, elemType));
                _logger.LogInformation("Mapped: {Input} -> {Output}", inName, outputName);
            }
        }
        else
        {
            _logger.LogWarning("No past_key_values inputs found!");
        }

        if (_kvInfos.Count > 0)
            _kvInfos.Sort((a, b) => string.Compare(a.InputName, b.InputName, StringComparison.OrdinalIgnoreCase));

        _logger.LogInformation("Final KV mappings count: {Count}", _kvInfos.Count);
    }

    public float[] RunLogits(int[] inputIds)
    {
        // Always provide empty KV cache for this model
        var emptyPast = CreateEmptyKvCache(pastSequenceLength: 0);
        var inputs = BuildInputs(inputIds, totalTokens: inputIds.Length, cachedPast: emptyPast);
        using var results = _session.Run(inputs);
        var logits = results.First(r => r.Name == _logitsName).AsEnumerable<float>().ToArray();
        return logits;
    }

    public int[] GenerateGreedy(int[] initialIds, int maxTokens, int eos)
    {
        var tokens = initialIds.ToList();
        
        _logger.LogInformation("Starting generation with {Count} initial tokens", initialIds.Length);

        if (_kvInfos.Count == 0)
        {
            _logger.LogError("No KV cache detected but model requires it!");
            throw new InvalidOperationException("Model requires KV cache but none detected");
        }

        // Start with zero-length past and ALWAYS feed KV inputs
        List<object>? pastTensors = CreateEmptyKvCache(pastSequenceLength: 0);
        
        for (int i = 0; i < maxTokens; i++)
        {
            // For first step: use all initial tokens
            // For subsequent steps: use only the last generated token
            int[] stepIds = i == 0 ? tokens.ToArray() : new[] { tokens[^1] };
            int totalTokens = tokens.Count;

            _logger.LogInformation("Step {Step}: processing {TokenCount} tokens", i + 1, stepIds.Length);

            var inputs = BuildInputs(stepIds, totalTokens, pastTensors);
            using var results = _session.Run(inputs);

            var logits = results.First(r => r.Name == _logitsName).AsEnumerable<float>().ToArray();
            int vocab = logits.Length / stepIds.Length;
            int start = (stepIds.Length - 1) * vocab;
            int nextId = ArgMax(logits, start, vocab);
            
            _logger.LogInformation("Selected token: {TokenId}", nextId);
            
            if (nextId == eos) 
            {
                _logger.LogInformation("EOS generated, stopping");
                break;
            }
            tokens.Add(nextId);

            // Capture present -> next past
            pastTensors = ClonePresent(results);
            _logger.LogInformation("Cloned {Count} present tensors for next step", pastTensors.Count);
        }
        
        return tokens.ToArray();
    }

    private List<object> CreateEmptyKvCache(int pastSequenceLength)
    {
        var emptyCache = new List<object>();

        foreach (var kvInfo in _kvInfos)
        {
            // Get shape from input metadata
            var inputMetadata = _session.InputMetadata[kvInfo.InputName];
            var inputDims = inputMetadata.Dimensions?.ToArray();

            if (inputDims == null || inputDims.Length == 0)
            {
                _logger.LogWarning("No dimensions for {Name}, using fallback", kvInfo.InputName);
                inputDims = new int[] { 1, 1, pastSequenceLength, 256 };
            }

            var shape = new int[inputDims.Length];
            for (int i = 0; i < inputDims.Length; i++)
            {
                if (inputDims[i] == -1)
                {
                    // Dynamic dimension
                    if (i == 0) shape[i] = 1; // batch_size
                    else if (i == 2) shape[i] = pastSequenceLength; // sequence_length 
                    else shape[i] = 1; // default
                }
                else
                {
                    if (i == 2) shape[i] = pastSequenceLength; // force sequence length
                    else shape[i] = inputDims[i];
                }
            }

            // Calculate size
            long totalSize = 1;
            foreach (int dim in shape)
                totalSize *= dim;

            int alloc = (int)totalSize;

            if (kvInfo.ElementType == typeof(Half) || kvInfo.ElementType.Name == "Float16")
            {
                emptyCache.Add(new DenseTensor<Half>(new Half[alloc], shape));
            }
            else if (kvInfo.ElementType == typeof(float))
            {
                emptyCache.Add(new DenseTensor<float>(new float[alloc], shape));
            }
            else
            {
                _logger.LogWarning($"Unsupported element type for KV cache: {kvInfo.ElementType}");
            }
        }

        return emptyCache;
    }

    private List<NamedOnnxValue> BuildInputs(int[] inputIds, int totalTokens, List<object>? cachedPast)
    {
        var inputs = new List<NamedOnnxValue>();

        // input_ids
        var inputTensor = new DenseTensor<long>(inputIds.Select(x => (long)x).ToArray(), new[] { 1, inputIds.Length });
        inputs.Add(NamedOnnxValue.CreateFromTensor(_inputIdsName, inputTensor));

        // attention_mask: should match totalTokens when using KV cache
        if (_attentionMaskName is not null)
        {
            bool hasValidCache = cachedPast is not null && cachedPast.Count == _kvInfos.Count;
            int maskLen = hasValidCache ? totalTokens : inputIds.Length;
            
            var mask = new long[maskLen]; 
            Array.Fill(mask, 1L);
            var maskTensor = new DenseTensor<long>(mask, new[] { 1, maskLen });
            inputs.Add(NamedOnnxValue.CreateFromTensor(_attentionMaskName, maskTensor));
        }

        // position_ids: absolute positions
        if (_positionIdsName is not null)
        {
            var positionIds = new long[inputIds.Length];
            bool hasValidCache = cachedPast is not null && cachedPast.Count == _kvInfos.Count;
            int startPos = hasValidCache ? totalTokens - inputIds.Length : 0;
            
            for (int i = 0; i < inputIds.Length; i++)
                positionIds[i] = startPos + i;

            var positionTensor = new DenseTensor<long>(positionIds, new[] { 1, positionIds.Length });
            inputs.Add(NamedOnnxValue.CreateFromTensor(_positionIdsName, positionTensor));
        }

        // Add ALL KV cache inputs
        if (cachedPast is not null && cachedPast.Count == _kvInfos.Count)
        {
            for (int i = 0; i < _kvInfos.Count; i++)
            {
                var info = _kvInfos[i];
                var tensor = cachedPast[i];
                
                if (tensor is null)
                {
                    _logger.LogWarning($"Null tensor at index {i} for {info.InputName}");
                    continue;
                }

                if (info.ElementType == typeof(Half) || info.ElementType.Name == "Float16")
                {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(info.InputName, (DenseTensor<Half>)tensor));
                }
                else if (info.ElementType == typeof(float))
                {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(info.InputName, (DenseTensor<float>)tensor));
                }
            }
        }
        else
        {
            _logger.LogError("KV cache validation failed - cachedPast: {HasPast}, count: {Count}, expected: {Expected}", 
                cachedPast != null, cachedPast?.Count ?? 0, _kvInfos.Count);
        }

        return inputs;
    }

    private List<object> ClonePresent(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
    {
        var list = new List<object>(_kvInfos.Count);
        foreach (var info in _kvInfos)
        {
            var res = results.FirstOrDefault(r => r.Name == info.OutputName);
            if (res is null) 
            {
                _logger.LogError("Output {OutputName} not found in results!", info.OutputName);
                continue;
            }

            if (info.ElementType == typeof(Half) || info.ElementType.Name == "Float16")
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
