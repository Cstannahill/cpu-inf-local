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
            var ids = _tok.Encode(processedPrompt, addBos: true);
            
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
            
            // Post-process response for better quality
            var processedText = PostProcessResponse(text, req);
            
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
        
        // Apply system prompt if provided
        if (!string.IsNullOrEmpty(req.SystemPrompt))
        {
            prompt = $"{req.SystemPrompt}\n\nUser: {prompt}\nAssistant:";
        }
        
        // Apply few-shot examples if enabled
        if (req.UseFewShot == true)
        {
            prompt = ApplyFewShotExamples(prompt);
        }
        
        return prompt;
    }

    private string ApplyFewShotExamples(string prompt)
    {
        // Simple few-shot examples for common question types
        var examples = new Dictionary<string, string>
        {
            ["capital"] = "Q: What is the capital of France?\nA: The capital of France is Paris.\n\n",
            ["weather"] = "Q: What's the weather like?\nA: I don't have access to real-time weather data.\n\n",
            ["explain"] = "Q: Explain quantum computing.\nA: Quantum computing is a type of computation that uses quantum mechanical phenomena.\n\n"
        };
        
        // Find the best matching example based on prompt content
        var bestExample = examples.FirstOrDefault(kvp => 
            prompt.ToLower().Contains(kvp.Key.ToLower()));
        
        return bestExample.Value + prompt;
    }

    private string PostProcessResponse(string text, TextInferenceRequest req)
    {
        // Remove any incomplete sentences at the end
        var sentences = text.Split(new[] { '.', '!', '?' }, StringSplitOptions.RemoveEmptyEntries);
        if (sentences.Length > 1)
        {
            var lastSentence = sentences.Last().Trim();
            if (lastSentence.Length < 10) // Likely incomplete
            {
                text = string.Join(".", sentences.Take(sentences.Length - 1)) + ".";
            }
        }
        
        // Clean up excessive whitespace
        text = Regex.Replace(text, @"\s+", " ").Trim();
        
        // Remove any remaining special tokens that might have leaked through
        text = text.Replace("<eos>", "").Replace("<bos>", "").Replace("<pad>", "").Trim();
        
        return text;
    }
}
