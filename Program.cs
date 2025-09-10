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
    var configJsonPath = Path.Combine(Path.GetDirectoryName(tokenizerPath)!, "config.json");
    return HfTokenizer.Load(tokenizerPath, configJsonPath);
});

builder.Services.AddSingleton<OnnxService>();

var app = builder.Build();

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
