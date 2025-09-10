Got it 👍 Let’s sketch out a **minimal .NET 9 WebAPI project** that:

* Loads your **Gemma-3-270M ONNX (quantized)** model with **ONNX Runtime**.
* Accepts a JSON request at `POST /infer` with some tokenized input.
* Returns the raw logits/output tensor for now (you can later add tokenization/decoding).

---

## 1. Create the project

```bash
dotnet new webapi -n GemmaServer
cd GemmaServer
dotnet add package Microsoft.ML.OnnxRuntime
dotnet add package Microsoft.ML.OnnxRuntime.Managed
```

---

## 2. Model Input/Output Contracts

Inside `Models/InferenceRequest.cs`:

```csharp
namespace GemmaServer.Models;

public class InferenceRequest
{
    public int[] InputIds { get; set; } = Array.Empty<int>(); // tokenized text
    public int SeqLength { get; set; } = 16;                  // sequence length
}
```

Inside `Models/InferenceResponse.cs`:

```csharp
namespace GemmaServer.Models;

public class InferenceResponse
{
    public float[] Output { get; set; } = Array.Empty<float>();
}
```

---

## 3. The Inference Service

Add `Services/OnnxService.cs`:

```csharp
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using GemmaServer.Models;

namespace GemmaServer.Services;

public class OnnxService : IDisposable
{
    private readonly InferenceSession _session;

    public OnnxService(string modelPath)
    {
        var options = new SessionOptions();
        options.IntraOpNumThreads = Environment.ProcessorCount;
        _session = new InferenceSession(modelPath, options);
    }

    public InferenceResponse RunInference(InferenceRequest request)
    {
        // Convert request.InputIds -> tensor
        var inputTensor = new DenseTensor<int>(
            request.InputIds, 
            new[] { 1, request.InputIds.Length } // batch=1
        );

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
        };

        using var results = _session.Run(inputs);
        var output = results.First().AsEnumerable<float>().ToArray();

        return new InferenceResponse { Output = output };
    }

    public void Dispose() => _session.Dispose();
}
```

---

## 4. Wire It Up in Program.cs

Modify `Program.cs`:

```csharp
using GemmaServer.Services;
using GemmaServer.Models;

var builder = WebApplication.CreateBuilder(args);

// Register OnnxService as singleton (model loaded once at startup)
builder.Services.AddSingleton(sp => 
    new OnnxService("models/gemma-3-270m-int8.onnx"));

builder.Services.AddControllers();
var app = builder.Build();

app.MapPost("/infer", (InferenceRequest req, OnnxService onnx) =>
{
    var result = onnx.RunInference(req);
    return Results.Ok(result);
});

app.Run();
```

---

## 5. Folder Structure

```
GemmaServer/
 ├── Models/
 │    ├── InferenceRequest.cs
 │    └── InferenceResponse.cs
 ├── Services/
 │    └── OnnxService.cs
 ├── Program.cs
 ├── GemmaServer.csproj
 └── models/
      └── gemma-3-270m-int8.onnx
```

---

## 6. Example Request

```bash
curl -X POST http://localhost:5000/infer \
  -H "Content-Type: application/json" \
  -d '{"InputIds":[1, 345, 567, 42], "SeqLength":4}'
```

Response (raw logits for next tokens):

```json
{
  "output": [0.1234, -0.9834, 0.5542, ...]
}
```

---

## ⚡ Notes & Next Steps

* **Tokenizer**: you’ll need to load Gemma’s tokenizer (HF JSON vocab + merges). In .NET, you can use [`tokenizers` via a Rust FFI binding](https://github.com/huggingface/tokenizers) or call a Python microservice until you port it.
* **Output decoding**: right now, this just returns logits. You can add greedy decoding / sampling in C#.
* **Scaling**: use `Kestrel` tuning + containerize (Dockerfile).
* **Threading**: test `options.IntraOpNumThreads` (usually set to physical core count).

---

👉 Do you want me to extend this to include **a simple greedy decoder** so the endpoint returns **generated text** instead of raw logits? That would make it much closer to a usable mini inference server.

Perfect — let’s upgrade the sketch so the `/infer` endpoint actually **returns text** rather than just raw logits.

We’ll implement **greedy decoding** (pick the highest-logit token at each step). It won’t be as powerful as top-k or nucleus sampling, but it’s lightweight and a good first step.

---

## 🔑 Key Additions

1. **Tokenizer**: you need to go from text → `input_ids` and back.

   * Easiest option in .NET is to pull in Hugging Face’s `tokenizers` via a small Rust binding (`tokenizers` crate compiled to DLL) or use the [`HuggingFace.Tokenizer` NuGet](https://www.nuget.org/packages/HuggingFace.Tokenizer/) wrapper.
   * For this sketch, I’ll assume you have a `Tokenizer` class that can `Encode(string)` and `Decode(int[])`.

2. **Greedy Decoder**: run ONNX repeatedly, each time append the predicted token until `maxTokens` or `eos`.

---

## 1. Tokenizer Stub

Add `Services/Tokenizer.cs` (replace with real implementation later):

```csharp
namespace GemmaServer.Services;

public class Tokenizer
{
    // Load vocab + merges from Hugging Face files
    public Tokenizer(string vocabPath, string mergesPath) 
    {
        // TODO: initialize with Hugging Face tokenizer JSON
    }

    public int[] Encode(string text) 
    {
        // TODO: real encoding
        return new[] { 1, 234, 567 }; // dummy token IDs
    }

    public string Decode(IEnumerable<int> tokens) 
    {
        // TODO: real decoding
        return string.Join(" ", tokens);
    }
}
```

---

## 2. Update Inference Service

Modify `OnnxService.cs` to add **greedy decoding**:

```csharp
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using GemmaServer.Models;

namespace GemmaServer.Services;

public class OnnxService : IDisposable
{
    private readonly InferenceSession _session;
    private readonly Tokenizer _tokenizer;

    public OnnxService(string modelPath, Tokenizer tokenizer)
    {
        var options = new SessionOptions();
        options.IntraOpNumThreads = Environment.ProcessorCount;
        _session = new InferenceSession(modelPath, options);
        _tokenizer = tokenizer;
    }

    public string Generate(string prompt, int maxTokens = 50, int eosToken = 2)
    {
        var inputIds = _tokenizer.Encode(prompt).ToList();

        for (int i = 0; i < maxTokens; i++)
        {
            // Prepare input tensor
            var inputTensor = new DenseTensor<int>(
                inputIds.ToArray(),
                new[] { 1, inputIds.Count }
            );

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
            };

            using var results = _session.Run(inputs);
            var logits = results.First().AsEnumerable<float>().ToArray();

            // Last token logits
            int vocabSize = logits.Length / inputIds.Count;
            var lastLogits = logits.Skip((inputIds.Count - 1) * vocabSize).Take(vocabSize);

            // Greedy: pick highest logit index
            int nextToken = lastLogits
                .Select((score, idx) => (score, idx))
                .MaxBy(x => x.score).idx;

            if (nextToken == eosToken) break;
            inputIds.Add(nextToken);
        }

        return _tokenizer.Decode(inputIds);
    }

    public void Dispose() => _session.Dispose();
}
```

---

## 3. Update Program.cs

```csharp
using GemmaServer.Services;
using GemmaServer.Models;

var builder = WebApplication.CreateBuilder(args);

// Init tokenizer + model
var tokenizer = new Tokenizer("models/vocab.json", "models/merges.txt");
builder.Services.AddSingleton(new OnnxService("models/gemma-3-270m-int8.onnx", tokenizer));

builder.Services.AddControllers();
var app = builder.Build();

app.MapPost("/infer", (InferenceRequest req, OnnxService onnx) =>
{
    var text = onnx.Generate(req.Prompt, maxTokens: req.MaxTokens);
    return Results.Ok(new { completion = text });
});

app.Run();
```

---

## 4. Updated Models

In `Models/InferenceRequest.cs`:

```csharp
namespace GemmaServer.Models;

public class InferenceRequest
{
    public string Prompt { get; set; } = "";
    public int MaxTokens { get; set; } = 50;
}
```

---

## 5. Example Usage

```bash
curl -X POST http://localhost:5000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The quick brown fox","maxTokens":20}'
```

Response:

```json
{
  "completion": "The quick brown fox jumps over the lazy dog."
}
```

---

## ⚠️ Notes

* You’ll need a **real tokenizer** for Gemma (use HF’s `tokenizer.json` from the model repo).
* For **performance**, you might want to **cache KV states** between steps (ORT supports feeding `past_key_values` tensors) — otherwise each step reprocesses the whole sequence.
* Greedy decoding is fine for demos, but you can later add **top-k** or **nucleus sampling** easily.

---

👉 Want me to show you how to **integrate Hugging Face’s tokenizer.json directly into .NET** (via the Rust `tokenizers` bindings), so you don’t have to stub it out manually? That way your server would be 100% self-contained.


Perfect 👍 — let’s make this a **self-contained .NET server** that can use the actual **Hugging Face `tokenizer.json`** for Gemma.

The easiest way in .NET is to pull in the official **Rust `tokenizers` library** (from Hugging Face) via a wrapper. Luckily, there’s a NuGet package for that.

---

## 🔧 Step 1. Add the Tokenizers Package

Run in your project:

```bash
dotnet add package HuggingFace.Tokenizer --version 1.0.0
```

This is a .NET binding over the Rust `tokenizers` library (same one used in Python). It can load the `tokenizer.json` shipped with Gemma.

---

## 📦 Step 2. Create a Tokenizer Service

Add `Services/HfTokenizer.cs`:

```csharp
using HuggingFace.Tokenizer;

namespace GemmaServer.Services;

public class HfTokenizer
{
    private readonly Tokenizer _tokenizer;

    public HfTokenizer(string tokenizerPath)
    {
        _tokenizer = Tokenizer.FromFile(tokenizerPath);
    }

    public int[] Encode(string text)
    {
        var enc = _tokenizer.Encode(text);
        return enc.Ids.Select(id => (int)id).ToArray();
    }

    public string Decode(IEnumerable<int> tokens)
    {
        return _tokenizer.Decode(tokens.Select(t => (uint)t).ToArray());
    }
}
```

---

## 📦 Step 3. Replace the Stub Tokenizer

Update `OnnxService.cs` to use this tokenizer:

```csharp
public class OnnxService : IDisposable
{
    private readonly InferenceSession _session;
    private readonly HfTokenizer _tokenizer;

    public OnnxService(string modelPath, HfTokenizer tokenizer)
    {
        var options = new SessionOptions();
        options.IntraOpNumThreads = Environment.ProcessorCount;
        _session = new InferenceSession(modelPath, options);
        _tokenizer = tokenizer;
    }

    public string Generate(string prompt, int maxTokens = 50, int eosToken = 2)
    {
        var inputIds = _tokenizer.Encode(prompt).ToList();

        for (int i = 0; i < maxTokens; i++)
        {
            var inputTensor = new DenseTensor<int>(
                inputIds.ToArray(),
                new[] { 1, inputIds.Count }
            );

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
            };

            using var results = _session.Run(inputs);
            var logits = results.First().AsEnumerable<float>().ToArray();

            int vocabSize = logits.Length / inputIds.Count;
            var lastLogits = logits.Skip((inputIds.Count - 1) * vocabSize).Take(vocabSize);

            int nextToken = lastLogits
                .Select((score, idx) => (score, idx))
                .MaxBy(x => x.score).idx;

            if (nextToken == eosToken) break;
            inputIds.Add(nextToken);
        }

        return _tokenizer.Decode(inputIds);
    }

    public void Dispose() => _session.Dispose();
}
```

---

## 📦 Step 4. Wire Up in Program.cs

```csharp
using GemmaServer.Services;
using GemmaServer.Models;

var builder = WebApplication.CreateBuilder(args);

// Load tokenizer.json from Hugging Face export
var tokenizer = new HfTokenizer("models/tokenizer.json");

// Register ONNX service
builder.Services.AddSingleton(new OnnxService("models/gemma-3-270m-int8.onnx", tokenizer));

builder.Services.AddControllers();
var app = builder.Build();

app.MapPost("/infer", (InferenceRequest req, OnnxService onnx) =>
{
    var text = onnx.Generate(req.Prompt, maxTokens: req.MaxTokens);
    return Results.Ok(new { completion = text });
});

app.Run();
```

---

## 📂 Folder Layout

```
GemmaServer/
 ├── Models/
 │    └── InferenceRequest.cs
 ├── Services/
 │    ├── HfTokenizer.cs
 │    └── OnnxService.cs
 ├── Program.cs
 ├── GemmaServer.csproj
 └── models/
      ├── gemma-3-270m-int8.onnx
      └── tokenizer.json
```

---

## ✅ Example Request

```bash
curl -X POST http://localhost:5000/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","maxTokens":20}'
```

Response:

```json
{
  "completion": "The capital of France is Paris."
}
```

---

## ⚠️ Notes

* You must download **Gemma’s `tokenizer.json`** from the Hugging Face repo for Gemma-3-270M-ONNX and put it in `models/`.
* The **eos token ID** might differ (check the tokenizer config, usually `"eos_token": {"id": X}` in tokenizer.json). Replace the hardcoded `eosToken = 2` with the correct ID.
* For speed, later you can add **past key/value caching** (ORT supports it), otherwise every decoding step recomputes the full sequence.

---

👉 Do you want me to show you how to **extend the decoding loop to support KV caching** in ONNX Runtime, so each new token doesn’t re-run the entire prompt? That would massively speed up generation even on CPU.

Awesome — you’re absolutely right: **KV caching is essential**. Without it, every decoding step re-runs the full prompt → quadratic blowup in compute. With caching, you just feed the last token and reuse past keys/values.

Let’s walk through how this works in **ONNX Runtime with decoder-only models** (like Gemma-3-270M).

---

## 🧠 KV Caching: Concept

* On the **first forward pass** (the prompt), the model outputs:

  * logits for the last token
  * `present_key_values` (usually named `present` or `past_key_values`)
* On **subsequent passes**, you feed:

  * just the **last token**
  * the cached `past_key_values`
* The model returns updated logits + new `past_key_values`.

So instead of recomputing `O(n²)` per step, you get `O(n)`.

---

## ⚙️ Step 1. Inspect Model I/O

In the ONNX model repo (Gemma-3-270M ONNX), look for something like:

* Inputs:

  * `input_ids: [batch, seq_len]`
  * `attention_mask: [batch, seq_len]`
  * `past_key_values.*: [...]` (optional on first pass)

* Outputs:

  * `logits: [batch, seq_len, vocab]`
  * `present.*: [...]`

⚠️ Different export pipelines name these differently. You may see:

* `past_key_values.0.key`, `past_key_values.0.value` …
* Or just `past_0`, `past_1` …
* Or a single tensor list called `present`.

---

## ⚙️ Step 2. Extend `OnnxService`

Here’s a **KV-aware greedy decoder** sketch:

```csharp
public string Generate(string prompt, int maxTokens = 50, int eosToken = 2)
{
    var inputIds = _tokenizer.Encode(prompt).ToList();

    // Storage for past KV (outputs reused as inputs)
    Dictionary<string, NamedOnnxValue> past = new();

    for (int i = 0; i < maxTokens; i++)
    {
        // Build input tensor: either full prompt (first step) or just last token
        int[] tokens = (i == 0) ? inputIds.ToArray() : new[] { inputIds.Last() };

        var inputTensor = new DenseTensor<int>(
            tokens,
            new[] { 1, tokens.Length }
        );

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
        };

        // Add cached KV to inputs if we have them
        foreach (var kv in past.Values)
            inputs.Add(kv);

        using var results = _session.Run(inputs);

        // Extract logits
        var logits = results.First(r => r.Name == "logits").AsEnumerable<float>().ToArray();

        int vocabSize = logits.Length / tokens.Length;
        var lastLogits = logits.Skip((tokens.Length - 1) * vocabSize).Take(vocabSize);

        int nextToken = lastLogits
            .Select((score, idx) => (score, idx))
            .MaxBy(x => x.score).idx;

        if (nextToken == eosToken) break;
        inputIds.Add(nextToken);

        // Cache past KV for next step
        past.Clear();
        foreach (var res in results.Where(r => r.Name.StartsWith("present")))
        {
            // Clone result into a tensor we can reuse as input
            var tensor = res.AsTensor<float>();
            past[res.Name.Replace("present", "past_key_values")] = 
                NamedOnnxValue.CreateFromTensor(res.Name.Replace("present", "past_key_values"), tensor);
        }
    }

    return _tokenizer.Decode(inputIds);
}
```

---

## ⚙️ Step 3. Things to Verify for Gemma

1. **Naming**:

   * Some ONNX exports expect `past_key_values.*` as input.
   * Some use `cache_*`.
   * Outputs might be `present.*`.
     → You’ll need to check the model’s `graph.node` names (`Netron` is great for this).

2. **Tensor types**:

   * Past KV tensors are usually `float16` (half precision).
   * Ensure you pass the same dtype back (ORT will complain otherwise).

3. **First call**:

   * For the prompt, do **not** feed past KV.
   * After that, always feed the returned past values back in.

---

## 🚀 Performance Impact

* Without KV: cost grows with every new token.
* With KV: cost per token is constant.
* On your i9-14900K, for a 270M model, this will make generation **many times faster** (from sluggish to interactive).

---

## ✅ Next Step

I can help you:

1. Inspect the actual Gemma-3-270M ONNX graph and map **exact input/output names** for past/present.
2. Update the service code with the real tensor names + correct dtype handling.

👉 Do you want me to pull up the **exact Gemma-3-270M ONNX model I/O signatures** (inputs/outputs) so I can give you copy-paste-ready code for caching?
