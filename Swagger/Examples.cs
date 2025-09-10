using Swashbuckle.AspNetCore.Filters;
using Microsoft.OpenApi.Models;
using CPUInferenceServer.Models;

namespace CPUInferenceServer;

public class InferTokensExample : IExamplesProvider<TokenInferenceRequest>
{
    public TokenInferenceRequest GetExamples() => new()
    {
        InputIds = new[] { 2, 1234, 5678 }
    };
}

public class InferTextExample : IExamplesProvider<TextInferenceRequest>
{
    public TextInferenceRequest GetExamples() => new()
    {
        Prompt = "The capital of France is",
        MaxTokens = 32
    };
}
