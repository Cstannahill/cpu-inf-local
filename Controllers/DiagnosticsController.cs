using Microsoft.AspNetCore.Mvc;
using Microsoft.ML.OnnxRuntime;
using CPUInferenceServer.Services;

namespace CPUInferenceServer.Controllers;

[ApiController]
[Route("api/[controller]")]
public class DiagnosticsController : ControllerBase
{
    private readonly InferenceSession _session;

    public DiagnosticsController(OnnxService svc)
    {
        // Access underlying session via reflection-safe property if needed; for now, recreate view from metadata
        var field = typeof(OnnxService).GetField("_session", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        _session = (InferenceSession)(field?.GetValue(svc) ?? throw new InvalidOperationException("Session not available"));
    }

    /// <summary>
    /// Returns model input/output names and tries to map KV cache present->past tensors.
    /// </summary>
    [HttpGet("io-summary")]
    public IActionResult IoSummary()
    {
        var inputs = _session.InputMetadata.ToDictionary(kv => kv.Key, kv => new { Type = kv.Value.ElementType.Name, Shape = kv.Value.Dimensions });
        var outputs = _session.OutputMetadata.ToDictionary(kv => kv.Key, kv => new { Type = kv.Value.ElementType.Name, Shape = kv.Value.Dimensions });

        // Simple mapping attempt similar to service logic
        var mappings = new List<object>();
        var inNames = _session.InputMetadata.Keys.ToHashSet(StringComparer.OrdinalIgnoreCase);
        foreach (var outName in _session.OutputMetadata.Keys)
        {
            var lower = outName.ToLowerInvariant();
            if (!(lower.Contains("present") || lower.Contains("kv") || lower.Contains("cache")))
                continue;
            var candidates = new[]
            {
                outName.Replace("present_key_values", "past_key_values", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "past_key_values", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "past", StringComparison.OrdinalIgnoreCase),
                outName.Replace("cache_out", "cache", StringComparison.OrdinalIgnoreCase),
                outName.Replace("present", "kv_cache", StringComparison.OrdinalIgnoreCase),
            };
            var match = candidates.FirstOrDefault(c => inNames.Contains(c)) ?? (inNames.Contains(outName) ? outName : null);
            if (match is not null)
            {
                var et = _session.OutputMetadata[outName].ElementType.Name;
                mappings.Add(new { Present = outName, Past = match, Type = et });
            }
        }
        return Ok(new { inputs, outputs, kv = mappings });
    }
}
