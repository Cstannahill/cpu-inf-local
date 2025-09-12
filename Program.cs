using CPUInferenceServer.Services;
using Microsoft.Extensions.Options;
using Microsoft.OpenApi.Models;
using Swashbuckle.AspNetCore.Filters;
using System.Text.Json;

var builder = WebApplication.CreateBuilder(args);

// Bind config
builder.Services.Configure<ModelOptions>(builder.Configuration.GetSection("ModelOptions"));
builder.Services.Configure<OnnxRuntimeOptions>(builder.Configuration.GetSection("OnnxRuntime"));

// Add controllers + Swagger
builder.Services.AddControllers();
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(c =>
{
    c.SwaggerDoc("v1", new OpenApiInfo
    {
        Title = "CPU Inference Server",
        Version = "v1",
        Description = "Minimal Gemma-3-270M-IT ONNX Runtime inference server (greedy decode + KV cache)."
    });
    var xml = Path.Combine(AppContext.BaseDirectory, "CPUInferenceServer.xml");
    if (File.Exists(xml)) c.IncludeXmlComments(xml);
    c.ExampleFilters();
});

builder.Services.AddSwaggerExamplesFromAssemblyOf<Program>();

// Register tokenizer and onnx service
builder.Services.AddSingleton(sp =>
{
    var mo = sp.GetRequiredService<IOptions<ModelOptions>>().Value;
    var tokenizerPath = Path.GetFullPath(mo.TokenizerPath);
    var dir = Path.GetDirectoryName(tokenizerPath)!;

    // Prefer config.json, but also support generation_config/tokenizer_config
    string? config = null;
    var candidates = new[]
    {
        Path.Combine(dir, "config.json"),
        Path.Combine(dir, "generation_config.json"),
        Path.Combine(dir, "tokenizer_config.json"),
    };
    config = candidates.FirstOrDefault(File.Exists);

    return HfTokenizer.Load(tokenizerPath, config);
});

builder.Services.AddSingleton<OnnxService>(sp =>
{
    var modelOpts = sp.GetRequiredService<IOptions<ModelOptions>>();
    var ortOpts = sp.GetRequiredService<IOptions<OnnxRuntimeOptions>>();
    var logger = sp.GetRequiredService<ILogger<OnnxService>>();
    var tokenizer = sp.GetRequiredService<HfTokenizer>();
    
    return new OnnxService(modelOpts, ortOpts, logger, tokenizer);
});

var app = builder.Build();

// Force-resolve and log at startup so Console.WriteLine always runs
try
{
    using var scope = app.Services.CreateScope();
    var mo = scope.ServiceProvider.GetRequiredService<IOptions<ModelOptions>>().Value;
    var tokenizerPath = Path.GetFullPath(mo.TokenizerPath);
    var dir = Path.GetDirectoryName(tokenizerPath)!;
    var config = new[]
    {
        Path.Combine(dir, "config.json"),
        Path.Combine(dir, "generation_config.json"),
        Path.Combine(dir, "tokenizer_config.json"),
    }.FirstOrDefault(File.Exists) ?? (string.IsNullOrWhiteSpace(mo.ConfigPath) ? null : Path.GetFullPath(mo.ConfigPath));

    Console.WriteLine($"TokenizerPath: {tokenizerPath}");
    Console.WriteLine($"Config used: {config ?? "none"}");

    // Triggers AddSingleton factory execution and surfaces errors immediately
    var tok = scope.ServiceProvider.GetRequiredService<HfTokenizer>();
    Console.WriteLine($"Tokenizer resolved. EOS={tok.EosId}");
}
catch (Exception ex)
{
    Console.WriteLine($"Failed to initialize tokenizer: {ex}");
    throw;
}

// Swagger UI
app.UseSwagger();
app.UseSwaggerUI(c =>
{
    c.SwaggerEndpoint("/swagger/v1/swagger.json", "CPU Inference Server v1");
});

app.UseHttpsRedirection();
app.UseAuthorization();
app.MapControllers();

app.Run();