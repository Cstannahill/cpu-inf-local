using CPUInferenceServer.Models;
using CPUInferenceServer.Services;
using Microsoft.AspNetCore.Mvc;
using Swashbuckle.AspNetCore.Filters;

namespace CPUInferenceServer.Controllers;

[ApiController]
[Route("api/[controller]")]
public class InferenceController : ControllerBase
{
    private readonly OnnxService _onnx;
    private readonly HfTokenizer _tok;

    public InferenceController(OnnxService onnx, HfTokenizer tok)
    {
        _onnx = onnx; _tok = tok;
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
    /// Generates text from a prompt using greedy decoding with optional KV caching.
    /// </summary>
    /// <remarks>
    /// BOS/EOS ids are taken from the model config. If KV cache I/O is detected, the server runs fast single-token decoding after the first pass.
    /// </remarks>
    /// <param name="req">Prompt and generation settings.</param>
    /// <returns>Completion text.</returns>
    [HttpPost("infer")]
    [SwaggerRequestExample(typeof(TextInferenceRequest), typeof(CPUInferenceServer.InferTextExample))]
    [ProducesResponseType(typeof(object), StatusCodes.Status200OK)]
    public ActionResult<object> InferText([FromBody] TextInferenceRequest req)
    {
        if (string.IsNullOrWhiteSpace(req.Prompt)) return BadRequest("Prompt required");

        var ids = _tok.Encode(req.Prompt, addBos: true);
        var outIds = _onnx.GenerateGreedy(ids, req.MaxTokens, _tok.EosId);
        var text = _tok.Decode(outIds);
        return Ok(new { completion = text });
    }
}
