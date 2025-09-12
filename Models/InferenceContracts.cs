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
/// Request to generate text from a prompt using advanced generation controls.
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

    // Sampling parameters
    /// <summary>Sampling temperature (0.0 = greedy, 0.1-2.0 = creative).</summary>
    public float? Temperature { get; set; }
    /// <summary>Top-K sampling - limit to top K most likely tokens.</summary>
    public int? TopK { get; set; }
    /// <summary>Top-P (nucleus) sampling - cumulative probability threshold.</summary>
    public float? TopP { get; set; }
    
    // Advanced generation controls
    /// <summary>Repetition penalty (1.0 = no penalty, >1.0 = reduce repetition).</summary>
    public float? RepetitionPenalty { get; set; }
    /// <summary>Frequency penalty (0.0 = no penalty, >0.0 = reduce frequency).</summary>
    public float? FrequencyPenalty { get; set; }
    /// <summary>Presence penalty (0.0 = no penalty, >0.0 = reduce presence).</summary>
    public float? PresencePenalty { get; set; }
    
    // Stop conditions
    /// <summary>Stop strings - generation stops when any of these are encountered.</summary>
    public string[]? Stop { get; set; }
    /// <summary>Enable smart stopping at natural boundaries.</summary>
    public bool? SmartStop { get; set; } = true;
    /// <summary>Enable topic drift detection.</summary>
    public bool? DetectTopicDrift { get; set; } = true;
    
    // Response quality
    /// <summary>Minimum confidence threshold for response quality (0.0-1.0).</summary>
    public float? MinConfidence { get; set; }
    /// <summary>Enable response validation and filtering.</summary>
    public bool? ValidateResponse { get; set; } = true;
    
    // Prompt engineering
    /// <summary>System prompt to provide context and instructions.</summary>
    public string? SystemPrompt { get; set; }
    /// <summary>Enable few-shot examples for better context.</summary>
    public bool? UseFewShot { get; set; } = false;
    
    // Streaming
    /// <summary>Enable server-sent events streaming.</summary>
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

/// <summary>
/// Enhanced text generation response with quality metrics and metadata.
/// </summary>
public class TextInferenceResponse
{
    /// <summary>
    /// The generated text completion.
    /// </summary>
    public required string Completion { get; init; }
    
    /// <summary>
    /// Duration of the inference request in milliseconds.
    /// </summary>
    public required string Duration { get; init; }
    
    /// <summary>
    /// Number of tokens generated.
    /// </summary>
    public required int TokensGenerated { get; init; }
    
    /// <summary>
    /// Average confidence score of the generated tokens (0.0-1.0).
    /// </summary>
    public float? AverageConfidence { get; init; }
    
    /// <summary>
    /// Whether the response passed quality validation.
    /// </summary>
    public bool? QualityValidated { get; init; }
    
    /// <summary>
    /// Reason for stopping generation (eos, max_tokens, stop_string, etc.).
    /// </summary>
    public string? StopReason { get; init; }
    
    /// <summary>
    /// Whether topic drift was detected during generation.
    /// </summary>
    public bool? TopicDriftDetected { get; init; }
    
    /// <summary>
    /// Generation parameters used for this request.
    /// </summary>
    public GenerationParameters? Parameters { get; init; }
}

/// <summary>
/// Generation parameters used for the request.
/// </summary>
public class GenerationParameters
{
    public float? Temperature { get; init; }
    public int? TopK { get; init; }
    public float? TopP { get; init; }
    public float? RepetitionPenalty { get; init; }
    public float? FrequencyPenalty { get; init; }
    public float? PresencePenalty { get; init; }
    public bool? SmartStop { get; init; }
    public bool? DetectTopicDrift { get; init; }
    public bool? ValidateResponse { get; init; }
    public string? SystemPrompt { get; init; }
    public bool? UseFewShot { get; init; }
}
