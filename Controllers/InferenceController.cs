using CPUInferenceServer.Models;
using CPUInferenceServer.Services;
using Microsoft.AspNetCore.Mvc;
using Swashbuckle.AspNetCore.Filters;
using System.Text.RegularExpressions;

namespace CPUInferenceServer.Controllers;

[ApiController]
[Route("api/[controller]")]
public class InferenceController : ControllerBase
{
    private readonly OnnxService _onnx;
    private readonly HfTokenizer _tok;
    private readonly ILogger<InferenceController> _logger;

    public InferenceController(OnnxService onnx, HfTokenizer tok, ILogger<InferenceController> logger)
    {
        _onnx = onnx; 
        _tok = tok;
        _logger = logger;
    }

    /// <summary>
    /// Runs raw token-level inference and returns flattened logits.
    /// </summary>
    /// <remarks>
    /// The response is a flattened array for shape [batch=1, seq_len, vocab].
    /// </remarks>
    /// <param name="req">Token ids for a single sequence (batch=1).</param>
    /// <returns>Flattened logits for [batch=1, seq_len, vocab].</returns>
    [HttpPost("infer-tokens")]
    [SwaggerRequestExample(typeof(TokenInferenceRequest), typeof(CPUInferenceServer.InferTokensExample))]
    [ProducesResponseType(typeof(InferenceResponse), StatusCodes.Status200OK)]
    public ActionResult<InferenceResponse> InferTokens([FromBody] TokenInferenceRequest req)
    {
        if (req.InputIds.Length == 0) return BadRequest("InputIds required");
        var logits = _onnx.RunLogits(req.InputIds);
        return Ok(new InferenceResponse { Output = logits });
    }

    /// <summary>
    /// Generates text from a prompt using advanced generation controls and quality features.
    /// </summary>
    /// <remarks>
    /// Supports temperature sampling, top-K/top-P filtering, repetition penalties, smart stopping,
    /// topic drift detection, response validation, and confidence scoring.
    /// </remarks>
    /// <param name="req">Prompt and advanced generation settings.</param>
    /// <returns>Enhanced completion response with quality metrics and metadata.</returns>
    [HttpPost("infer")]
    [SwaggerRequestExample(typeof(TextInferenceRequest), typeof(CPUInferenceServer.InferTextExample))]
    [ProducesResponseType(typeof(TextInferenceResponse), StatusCodes.Status200OK)]
    public ActionResult<TextInferenceResponse> InferText([FromBody] TextInferenceRequest req)
    {
        if (string.IsNullOrWhiteSpace(req.Prompt)) return BadRequest("Prompt required");

        try
        {
            // Apply system prompt and few-shot examples if enabled
            var processedPrompt = ProcessPrompt(req);
            _logger.LogDebug("Processed prompt: '{Prompt}'", processedPrompt);
            var ids = _tok.Encode(processedPrompt, addBos: true);
            _logger.LogDebug("Encoded token count: {Count}", ids.Length);
            
            // Use enhanced generation with all advanced features
            var (outIds, metrics) = _onnx.GenerateEnhanced(
                ids, 
                req.MaxTokens, 
                _tok.EosId,
                req.Temperature ?? 1.0f,
                req.TopK,
                req.TopP,
                req.RepetitionPenalty,
                req.FrequencyPenalty,
                req.PresencePenalty,
                req.Stop,
                req.SmartStop ?? true,
                req.DetectTopicDrift ?? true,
                req.MinConfidence,
                req.ValidateResponse ?? true
            );
            
            var text = _tok.Decode(outIds);
            _logger.LogDebug("Decoded text before post-processing: '{Text}'", text);
            
            // Post-process response for better quality
            var processedText = PostProcessResponse(text, req);
            _logger.LogDebug("Final processed text: '{Text}'", processedText);
            
            return Ok(new TextInferenceResponse
            {
                Completion = processedText,
                Duration = $"{metrics.Duration}ms",
                TokensGenerated = metrics.TokensGenerated,
                AverageConfidence = metrics.AverageConfidence,
                QualityValidated = metrics.QualityValidated,
                StopReason = metrics.StopReason,
                TopicDriftDetected = metrics.TopicDriftDetected,
                Parameters = new GenerationParameters
                {
                    Temperature = req.Temperature,
                    TopK = req.TopK,
                    TopP = req.TopP,
                    RepetitionPenalty = req.RepetitionPenalty,
                    FrequencyPenalty = req.FrequencyPenalty,
                    PresencePenalty = req.PresencePenalty,
                    SmartStop = req.SmartStop,
                    DetectTopicDrift = req.DetectTopicDrift,
                    ValidateResponse = req.ValidateResponse,
                    SystemPrompt = req.SystemPrompt,
                    UseFewShot = req.UseFewShot
                }
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Inference failed");
            return StatusCode(500, new TextInferenceResponse
            {
                Completion = "",
                Duration = "0ms",
                TokensGenerated = 0,
                QualityValidated = false,
                StopReason = "error"
            });
        }
    }

    private string ProcessPrompt(TextInferenceRequest req)
    {
        var prompt = req.Prompt;
        
        // Apply system prompt if provided - use a simpler format
        if (!string.IsNullOrEmpty(req.SystemPrompt))
        {
            // Use a simple conversational format instead of structured tokens
            prompt = $"{req.SystemPrompt}\n\nUser: {prompt}\nAssistant:";
        }
        
        // Apply few-shot examples if enabled
        if (req.UseFewShot == true)
        {
            prompt = ApplyFewShotExamples(prompt, req.Prompt);
        }
        
        return prompt;
    }

    private string ApplyFewShotExamples(string fullPrompt, string originalPrompt)
    {
        // More relevant few-shot examples based on the actual prompt content
        var examples = new Dictionary<string, string>();
        
        // Analyze the original prompt to determine the best example
        var lowerPrompt = originalPrompt.ToLower();
        
        if (lowerPrompt.Contains("capital") || lowerPrompt.Contains("country") || lowerPrompt.Contains("city"))
        {
            examples["geography"] = "Q: What is the capital of France?\nA: The capital of France is Paris.\n\n";
        }
        else if (lowerPrompt.Contains("explain") && lowerPrompt.Contains("algorithm"))
        {
            examples["algorithm"] = "Q: Explain how to implement a binary search algorithm.\nA: Binary search is a divide-and-conquer algorithm that finds an element in a sorted array by repeatedly dividing the search space in half.\n\n";
        }
        else if (lowerPrompt.Contains("write") && (lowerPrompt.Contains("story") || lowerPrompt.Contains("creative")))
        {
            examples["creative"] = "Q: Write a short story about a robot.\nA: The robot named ARIA discovered emotions through helping humans, learning that true intelligence comes from understanding and compassion.\n\n";
        }
        else if (lowerPrompt.Contains("explain") && lowerPrompt.Contains("programming"))
        {
            examples["programming"] = "Q: Explain how to implement a binary search algorithm.\nA: Binary search works by comparing the target value to the middle element and eliminating half of the search space each iteration.\n\n";
        }
        
        // Find the best matching example
        var bestExample = examples.FirstOrDefault(kvp => 
            lowerPrompt.Contains(kvp.Key.ToLower()));
        
        if (bestExample.Value != null)
        {
            return bestExample.Value + fullPrompt;
        }
        
        return fullPrompt; // Return original if no good example found
    }

    private string PostProcessResponse(string text, TextInferenceRequest req)
    {
        _logger.LogDebug("Original response text: '{Text}'", text);
        
        // Store original text for comparison
        var originalText = text;
        
        // Remove system prompt content that might have leaked into the response
        if (!string.IsNullOrEmpty(req.SystemPrompt))
        {
            // Remove any system prompt text that appears in the response
            text = text.Replace(req.SystemPrompt, "").Trim();
            
            // Remove conversational format markers
            text = Regex.Replace(text, @"User:.*?Assistant:", "", RegexOptions.Singleline);
            text = text.Replace("User:", "").Replace("Assistant:", "").Trim();
        }
        
        // Remove only specific few-shot examples that are clearly not part of the response
        // Only remove Q&A patterns that are at the very beginning and clearly examples
        if (text.StartsWith("Q:") && text.Contains("A:") && text.Split('\n').Length <= 3)
        {
            text = Regex.Replace(text, @"^Q:.*?A:\s*", "", RegexOptions.Singleline);
        }
        
        // Clean up malformed tokens that might appear
        text = Regex.Replace(text, @"<\|[^|]*\|>", ""); // Remove any malformed structured tokens
        text = Regex.Replace(text, @"<[^>]*>", ""); // Remove any remaining HTML-like tags
        text = Regex.Replace(text, @"[A-Z]\|[a-z]\|[a-z]", ""); // Remove patterns like "ExpL|a|n"
        
        // Remove any remaining special tokens that might have leaked through
        text = text.Replace("<eos>", "").Replace("<bos>", "").Replace("<pad>", "").Trim();
        
        // Clean up excessive whitespace but preserve structure
        text = Regex.Replace(text, @"[ \t]+", " "); // Replace multiple spaces/tabs with single space
        text = Regex.Replace(text, @"\n\s*\n", "\n\n"); // Replace multiple newlines with double newline
        text = text.Trim();
        
        // Remove any leading/trailing quotes or formatting artifacts
        text = text.Trim('"', '\'', '`', ' ', '\t', '\n', '\r');
        
        // Only remove prompt artifacts if they're clearly at the beginning and not part of the response
        if (text.StartsWith("Explain how to implement") || text.StartsWith("Write a short story"))
        {
            // Don't remove these - they might be part of the actual response
        }
        
        _logger.LogDebug("Processed response text: '{Text}'", text);
        
        // If the response is empty or very short, return original text instead of fallback
        if (string.IsNullOrWhiteSpace(text) || text.Length < 3)
        {
            _logger.LogWarning("Post-processing removed too much content. Original: '{Original}', Processed: '{Processed}'", originalText, text);
            // Return a cleaned version of the original text instead of fallback
            var cleanedOriginal = originalText.Trim();
            cleanedOriginal = Regex.Replace(cleanedOriginal, @"<\|[^|]*\|>", ""); // Remove malformed tokens
            cleanedOriginal = Regex.Replace(cleanedOriginal, @"[A-Z]\|[a-z]\|[a-z]", ""); // Remove malformed patterns
            cleanedOriginal = Regex.Replace(cleanedOriginal, @"\s+", " ").Trim(); // Clean whitespace
            return cleanedOriginal.Length > 0 ? cleanedOriginal : "Response generated but could not be properly formatted.";
        }
        
        return text;
    }
}
