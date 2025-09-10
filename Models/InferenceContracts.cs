using System.ComponentModel.DataAnnotations;

namespace CPUInferenceServer.Models;

/// <summary>
/// Request to run raw token-level inference and return logits.
/// </summary>
public class TokenInferenceRequest
{
    /// <summary>
    /// Token ids for a single sequence (batch=1). BOS should be included if required by the model.
    /// </summary>
    [Required]
    public int[] InputIds { get; set; } = Array.Empty<int>();
}

/// <summary>
/// Request to generate text from a prompt using greedy decoding.
/// </summary>
public class TextInferenceRequest
{
    /// <summary>
    /// Input prompt to tokenize and feed the model.
    /// </summary>
    [Required]
    public string Prompt { get; set; } = string.Empty;

    /// <summary>
    /// Maximum number of new tokens to generate.
    /// </summary>
    [Range(1, 2048)]
    public int MaxTokens { get; set; } = 64;

    // Future decoding options (stubs)
    /// <summary>Sampling temperature (optional).</summary>
    public float? Temperature { get; set; }
    /// <summary>Top-K sampling (optional).</summary>
    public int? TopK { get; set; }
    /// <summary>Top-P (nucleus) sampling (optional).</summary>
    public float? TopP { get; set; }
    /// <summary>Stop strings (optional).</summary>
    public string[]? Stop { get; set; }
    /// <summary>Enable server-sent events streaming (optional).</summary>
    public bool? Stream { get; set; }
}

/// <summary>
/// Raw logits response for token-level inference.
/// </summary>
public class InferenceResponse
{
    /// <summary>
    /// Flattened logits for shape [batch=1, seq_len, vocab].
    /// </summary>
    public required float[] Output { get; init; }
}
