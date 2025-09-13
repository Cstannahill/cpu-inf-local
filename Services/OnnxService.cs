using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Numerics;
using System.Linq;
using System.Text.RegularExpressions;
using System.Collections.Generic;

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
    private readonly HfTokenizer? _tokenizer;

    private readonly string _inputIdsName;
    private readonly string? _attentionMaskName;
    private readonly string? _positionIdsName;
    private readonly string _logitsName;

    private sealed record KvInfo(string InputName, string OutputName, Type ElementType);
    private readonly List<KvInfo> _kvInfos = new();

    public OnnxService(IOptions<ModelOptions> modelOpts, IOptions<OnnxRuntimeOptions> ortOpts, ILogger<OnnxService> logger, HfTokenizer? tokenizer = null)
    {
        _logger = logger;
        _tokenizer = tokenizer;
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
        return Generate(initialIds, maxTokens, eos, temperature: 1.0f, topK: null, topP: null);
    }

    public int[] Generate(int[] initialIds, int maxTokens, int eos, float temperature = 1.0f, int? topK = null, float? topP = null)
    {
        var tokens = initialIds.ToList();
        
        _logger.LogDebug("Starting generation with {Count} initial tokens, maxTokens={MaxTokens}, temp={Temperature}, topK={TopK}, topP={TopP}", 
            initialIds.Length, maxTokens, temperature, topK, topP);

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

            _logger.LogDebug("Step {Step}: processing {TokenCount} tokens", i + 1, stepIds.Length);

            var inputs = BuildInputs(stepIds, totalTokens, pastTensors);
            using var results = _session.Run(inputs);

            var logits = results.First(r => r.Name == _logitsName).AsEnumerable<float>().ToArray();
            int vocab = logits.Length / stepIds.Length;
            int start = (stepIds.Length - 1) * vocab;
            
            int nextId;
            if (temperature <= 0.0f || (topK.HasValue && topK.Value <= 1) || (topP.HasValue && topP.Value <= 0.0f))
            {
                // Greedy decoding
                nextId = ArgMax(logits, start, vocab);
            }
            else
            {
                // Apply sampling
                nextId = SampleToken(logits, start, vocab, temperature, topK, topP);
            }
            
            _logger.LogDebug("Selected token: {TokenId}", nextId);
            
            if (nextId == eos) 
            {
                _logger.LogDebug("EOS generated, stopping");
                break;
            }
            tokens.Add(nextId);

            // Check for natural stopping points (sentence boundaries)
            if (ShouldStopAtNaturalBoundary(tokens, i))
            {
                _logger.LogDebug("Stopping at natural sentence boundary");
                break;
            }

            // Capture present -> next past
            pastTensors = ClonePresent(results);
            _logger.LogDebug("Cloned {Count} present tensors for next step", pastTensors.Count);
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

    private int SampleToken(float[] logits, int offset, int count, float temperature, int? topK, float? topP)
    {
        // Apply temperature scaling
        var scaledLogits = new float[count];
        for (int i = 0; i < count; i++)
        {
            scaledLogits[i] = logits[offset + i] / temperature;
        }

        // Apply top-K filtering
        if (topK.HasValue && topK.Value > 0 && topK.Value < count)
        {
            var topKIndices = Enumerable.Range(0, count)
                .OrderByDescending(i => scaledLogits[i])
                .Take(topK.Value)
                .ToHashSet();
            
            for (int i = 0; i < count; i++)
            {
                if (!topKIndices.Contains(i))
                {
                    scaledLogits[i] = float.NegativeInfinity;
                }
            }
        }

        // Apply top-P (nucleus) filtering
        if (topP.HasValue && topP.Value > 0.0f && topP.Value < 1.0f)
        {
            ApplyTopP(scaledLogits, topP.Value);
        }

        // Convert to probabilities using softmax
        var probabilities = Softmax(scaledLogits);

        // Sample from the distribution
        return SampleFromDistribution(probabilities);
    }

    private static void ApplyTopP(float[] logits, float topP)
    {
        var sortedIndices = Enumerable.Range(0, logits.Length)
            .OrderByDescending(i => logits[i])
            .ToArray();

        var sortedLogits = sortedIndices.Select(i => logits[i]).ToArray();
        var cumulativeSum = 0.0f;
        var cutoffIndex = sortedLogits.Length;

        for (int i = 0; i < sortedLogits.Length; i++)
        {
            cumulativeSum += MathF.Exp(sortedLogits[i]);
            if (cumulativeSum >= topP)
            {
                cutoffIndex = i + 1;
                break;
            }
        }

        // Set logits below cutoff to negative infinity
        for (int i = cutoffIndex; i < sortedLogits.Length; i++)
        {
            logits[sortedIndices[i]] = float.NegativeInfinity;
        }
    }

    private static float[] Softmax(float[] logits)
    {
        var max = logits.Max();
        var exp = logits.Select(x => MathF.Exp(x - max)).ToArray();
        var sum = exp.Sum();
        return exp.Select(x => x / sum).ToArray();
    }

    private static int SampleFromDistribution(float[] probabilities)
    {
        var random = new Random();
        var value = random.NextSingle();
        var cumulative = 0.0f;

        for (int i = 0; i < probabilities.Length; i++)
        {
            cumulative += probabilities[i];
            if (value <= cumulative)
            {
                return i;
            }
        }

        return probabilities.Length - 1; // Fallback
    }

    private bool ShouldStopAtNaturalBoundary(List<int> tokens, int currentStep)
    {
        // Don't stop too early - need at least 20 tokens for meaningful content
        if (currentStep < 20) return false;

        // Convert recent tokens to text to check for natural boundaries
        var recentTokens = tokens.TakeLast(15).ToList();
        var recentText = _tokenizer?.Decode(recentTokens) ?? "";
        
        // Only stop at natural boundaries if we have a complete, meaningful response
        // Check for sentence endings
        if (recentText.EndsWith(".") || recentText.EndsWith("!") || recentText.EndsWith("?"))
        {
            // Only stop if the response is substantial (at least 20 tokens)
            if (tokens.Count >= 20)
            {
                _logger.LogDebug("Natural boundary detected: sentence ending after {TokenCount} tokens", tokens.Count);
                return true;
            }
        }
        
        // Check for paragraph breaks or double newlines - but only if response is substantial
        if ((recentText.Contains("\n\n") || recentText.Contains("  ")) && tokens.Count >= 25)
        {
            _logger.LogDebug("Natural boundary detected: paragraph break after {TokenCount} tokens", tokens.Count);
            return true;
        }
        
        // Check for common conversation endings - but only if response is substantial
        var endingPatterns = new[] { "thank you", "that's all", "hope this helps", "let me know", "any questions" };
        var lowerText = recentText.ToLower();
        if (endingPatterns.Any(pattern => lowerText.Contains(pattern)) && tokens.Count >= 20)
        {
            _logger.LogDebug("Natural boundary detected: conversation ending after {TokenCount} tokens", tokens.Count);
            return true;
        }
        
        return false;
    }

    /// <summary>
    /// Enhanced text generation with advanced controls and quality features.
    /// </summary>
    public (int[] tokens, GenerationMetrics metrics) GenerateEnhanced(
        int[] inputIds, 
        int maxNewTokens, 
        int eos,
        float temperature = 1.0f,
        int? topK = null,
        float? topP = null,
        float? repetitionPenalty = null,
        float? frequencyPenalty = null,
        float? presencePenalty = null,
        string[]? stopStrings = null,
        bool smartStop = true,
        bool detectTopicDrift = true,
        float? minConfidence = null,
        bool validateResponse = true)
    {
        var metrics = new GenerationMetrics();
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        
        var tokens = new List<int>(inputIds);
        var generatedTokens = new List<int>();
        var tokenFrequencies = new Dictionary<int, int>();
        var tokenPresence = new HashSet<int>();
        var confidenceScores = new List<float>();
        var topicDriftDetected = false;
        var stopReason = "max_tokens";
        
        // Initialize KV cache
        var pastTensors = CreateEmptyKvCache(inputIds.Length);
        
        for (int i = 0; i < maxNewTokens; i++)
        {
            var currentStep = i + 1;
            var totalTokens = inputIds.Length + i;
            
            var stepStopwatch = System.Diagnostics.Stopwatch.StartNew();
            
            // Build inputs for this step
            var inputs = BuildInputs(tokens.ToArray(), totalTokens, pastTensors);
            
            // Run inference
            using var results = _session.Run(inputs);
            stepStopwatch.Stop();
            
            if (i % 5 == 0) // Log every 5th step
            {
                _logger.LogDebug("Step {Step} took {Duration}ms", currentStep, stepStopwatch.ElapsedMilliseconds);
            }
            var logits = results.FirstOrDefault(r => r.Name == _logitsName)?.AsEnumerable<float>().ToArray();
            
            if (logits == null)
            {
                _logger.LogError("No logits found in model output");
                break;
            }
            
            // Get logits for the last token
            var vocabSize = logits.Length / tokens.Count;
            var start = (tokens.Count - 1) * vocabSize;
            
            // Apply penalties
            ApplyPenalties(logits, start, vocabSize, generatedTokens, tokenFrequencies, tokenPresence, 
                          repetitionPenalty, frequencyPenalty, presencePenalty);
            
            // Select next token
            int nextId;
            float confidence;
            
            if (temperature <= 0.0f)
            {
                // Greedy decoding
                nextId = ArgMax(logits, start, vocabSize);
                confidence = GetConfidenceScore(logits, start, vocabSize, nextId);
            }
            else
            {
                // Apply sampling
                nextId = SampleTokenWithConfidence(logits, start, vocabSize, temperature, topK, topP, out confidence);
            }
            
            confidenceScores.Add(confidence);
            
            // Check for EOS
            if (nextId == eos)
            {
                stopReason = "eos";
                break;
            }
            
            // Add token to generation
            tokens.Add(nextId);
            generatedTokens.Add(nextId);
            
            // Update frequency and presence tracking
            tokenFrequencies[nextId] = tokenFrequencies.GetValueOrDefault(nextId, 0) + 1;
            tokenPresence.Add(nextId);
            
            // Check stop strings less frequently to improve performance
            if (stopStrings != null && stopStrings.Length > 0 && i % 3 == 0)
            {
                var currentText = _tokenizer?.Decode(tokens) ?? "";
                if (stopStrings.Any(stop => currentText.Contains(stop)))
                {
                    stopReason = "stop_string";
                    break;
                }
            }
            
            // Smart stopping conditions - check much less frequently and only after substantial content
            if (smartStop && i % 5 == 0 && i >= 15 && ShouldStopAtNaturalBoundary(tokens, currentStep))
            {
                stopReason = "natural_boundary";
                break;
            }
            
            // Topic drift detection - check much less frequently
            if (detectTopicDrift && i % 5 == 0 && DetectTopicDrift(tokens, currentStep))
            {
                topicDriftDetected = true;
                stopReason = "topic_drift";
                break;
            }
            
            // Confidence threshold check
            if (minConfidence.HasValue && confidence < minConfidence.Value)
            {
                stopReason = "low_confidence";
                break;
            }
            
            // Capture present -> next past
            pastTensors = ClonePresent(results);
        }
        
        stopwatch.Stop();
        
        // Calculate metrics
        metrics.Duration = stopwatch.ElapsedMilliseconds;
        metrics.TokensGenerated = generatedTokens.Count;
        metrics.AverageConfidence = confidenceScores.Count > 0 ? confidenceScores.Average() : 0.0f;
        metrics.StopReason = stopReason;
        metrics.TopicDriftDetected = topicDriftDetected;
        metrics.QualityValidated = !validateResponse || ValidateResponseQuality(tokens, confidenceScores);
        
        return (tokens.ToArray(), metrics);
    }

    // Supporting methods for enhanced generation
    private void ApplyPenalties(float[] logits, int start, int vocabSize, List<int> generatedTokens, 
                               Dictionary<int, int> tokenFrequencies, HashSet<int> tokenPresence,
                               float? repetitionPenalty, float? frequencyPenalty, float? presencePenalty)
    {
        for (int i = 0; i < vocabSize; i++)
        {
            var tokenId = i;
            var logit = logits[start + i];
            
            // Repetition penalty
            if (repetitionPenalty.HasValue && repetitionPenalty.Value != 1.0f)
            {
                if (generatedTokens.Contains(tokenId))
                {
                    if (logit > 0)
                        logit = logit / repetitionPenalty.Value;
                    else
                        logit = logit * repetitionPenalty.Value;
                }
            }
            
            // Frequency penalty
            if (frequencyPenalty.HasValue && frequencyPenalty.Value != 0.0f)
            {
                var frequency = tokenFrequencies.GetValueOrDefault(tokenId, 0);
                logit -= frequency * frequencyPenalty.Value;
            }
            
            // Presence penalty
            if (presencePenalty.HasValue && presencePenalty.Value != 0.0f)
            {
                if (tokenPresence.Contains(tokenId))
                {
                    logit -= presencePenalty.Value;
                }
            }
            
            logits[start + i] = logit;
        }
    }

    private float GetConfidenceScore(float[] logits, int start, int vocabSize, int selectedToken)
    {
        var maxLogit = logits.Skip(start).Take(vocabSize).Max();
        var selectedLogit = logits[start + selectedToken];
        
        // Convert to probability and return as confidence
        var expSum = logits.Skip(start).Take(vocabSize).Sum(x => MathF.Exp(x - maxLogit));
        var probability = MathF.Exp(selectedLogit - maxLogit) / expSum;
        
        return probability;
    }

    private int SampleTokenWithConfidence(float[] logits, int start, int vocabSize, float temperature, 
                                        int? topK, float? topP, out float confidence)
    {
        // Apply temperature scaling
        var scaledLogits = new float[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            scaledLogits[i] = logits[start + i] / temperature;
        }

        // Apply top-K filtering
        if (topK.HasValue && topK.Value > 0 && topK.Value < vocabSize)
        {
            var topKIndices = Enumerable.Range(0, vocabSize)
                .OrderByDescending(i => scaledLogits[i])
                .Take(topK.Value)
                .ToHashSet();
            
            for (int i = 0; i < vocabSize; i++)
            {
                if (!topKIndices.Contains(i))
                {
                    scaledLogits[i] = float.NegativeInfinity;
                }
            }
        }

        // Apply top-P (nucleus) filtering
        if (topP.HasValue && topP.Value > 0.0f && topP.Value < 1.0f)
        {
            ApplyTopP(scaledLogits, topP.Value);
        }

        // Convert to probabilities using softmax
        var probabilities = Softmax(scaledLogits);

        // Sample from the distribution
        var selectedIndex = SampleFromDistribution(probabilities);
        confidence = probabilities[selectedIndex];
        
        return selectedIndex;
    }

    private bool DetectTopicDrift(List<int> tokens, int currentStep)
    {
        // More conservative topic drift detection
        if (currentStep < 25) return false; // Need much more context
        
        var recentTokens = tokens.TakeLast(30).ToList();
        
        // Check 1: Excessive repetition patterns - more lenient
        var repetitionCount = recentTokens.GroupBy(t => t)
                                        .Where(g => g.Count() > 5) // Increased threshold
                                        .Sum(g => g.Count() - 5);
        
        if ((float)repetitionCount / recentTokens.Count > 0.6f) // More lenient threshold
        {
            _logger.LogDebug("Topic drift detected: excessive repetition");
            return true;
        }
        
        // Check 2: Sudden vocabulary shift - more lenient
        var uniqueTokens = recentTokens.Distinct().Count();
        if (uniqueTokens < recentTokens.Count * 0.2f) // Less than 20% unique tokens (more lenient)
        {
            _logger.LogDebug("Topic drift detected: low vocabulary diversity");
            return true;
        }
        
        // Check 3: Pattern of very short or very long token sequences - more lenient
        var tokenLengths = recentTokens.Select(t => _tokenizer?.Decode(new[] { t })?.Length ?? 1).ToList();
        var avgLength = tokenLengths.Average();
        if (avgLength < 0.5f || avgLength > 15.0f) // More lenient thresholds
        {
            _logger.LogDebug("Topic drift detected: unusual token length patterns");
            return true;
        }
        
        return false;
    }

    private bool ValidateResponseQuality(List<int> tokens, List<float> confidenceScores)
    {
        // More lenient response quality validation
        if (confidenceScores.Count == 0) return false;
        
        // Check average confidence - more lenient threshold
        var avgConfidence = confidenceScores.Average();
        if (avgConfidence < 0.1f) // More lenient threshold
        {
            _logger.LogDebug("Quality validation failed: low confidence {Confidence}", avgConfidence);
            return false;
        }
        
        // Check for excessive repetition - more lenient
        var uniqueTokens = tokens.Distinct().Count();
        var totalTokens = tokens.Count;
        var diversityRatio = (float)uniqueTokens / totalTokens;
        
        if (diversityRatio < 0.2f) // More lenient threshold
        {
            _logger.LogDebug("Quality validation failed: low diversity {Diversity}", diversityRatio);
            return false;
        }
        
        // Check for reasonable token distribution - more lenient
        var tokenFrequencies = tokens.GroupBy(t => t).ToDictionary(g => g.Key, g => g.Count());
        var maxFrequency = tokenFrequencies.Values.Max();
        var maxFrequencyRatio = (float)maxFrequency / totalTokens;
        
        if (maxFrequencyRatio > 0.8f) // Any single token appears more than 80% of the time (more lenient)
        {
            _logger.LogDebug("Quality validation failed: excessive token repetition {MaxFreq}", maxFrequencyRatio);
            return false;
        }
        
        // Check for minimum response length (avoid very short responses) - more lenient
        if (totalTokens < 2) // More lenient minimum
        {
            _logger.LogDebug("Quality validation failed: response too short {Tokens}", totalTokens);
            return false;
        }
        
        return true;
    }

    public void Dispose() => _session.Dispose();
}

/// <summary>
/// Metrics and metadata for text generation.
/// </summary>
public class GenerationMetrics
{
    public long Duration { get; set; }
    public int TokensGenerated { get; set; }
    public float AverageConfidence { get; set; }
    public string StopReason { get; set; } = "unknown";
    public bool TopicDriftDetected { get; set; }
    public bool QualityValidated { get; set; }
}
