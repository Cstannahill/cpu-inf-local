# CPUInferenceServer API

This server exposes minimal endpoints to run Gemma-3-270M-IT via ONNX Runtime on CPU. It supports greedy decoding with optional KV caching when present in the model graph.

## Base URL
- Development: https://localhost:7067 (Kestrel default) or http://localhost:5067
- Swagger UI: /swagger

## Endpoints

### 1) Token logits
- Method: POST
- URL: /api/Inference/infer-tokens
- Body:
```
{
  "inputIds": [2, 1234, 5678]
}
```
- Response:
```
{
  "output": [/* flattened logits for [batch=1, seq_len, vocab] */]
}
```

Example curl:
```
curl -k -X POST https://localhost:7067/api/Inference/infer-tokens \
  -H "Content-Type: application/json" \
  -d '{"inputIds":[2,1234,5678]}'
```

### 2) Text generation (greedy)
- Method: POST
- URL: /api/Inference/infer
- Body:
```
{
  "prompt": "The capital of France is",
  "maxTokens": 32
}
```
- Response:
```
{
  "completion": "The capital of France is Paris."
}
```

Example curl:
```
curl -k -X POST https://localhost:7067/api/Inference/infer \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","maxTokens":32}'
```

## Configuration
appsettings.json
```
{
  "ModelOptions": {
    "ModelPath": "AIModels/gemma-3-270m-it-ONNX/onnx/model_fp16.onnx",
    "TokenizerPath": "AIModels/gemma-3-270m-it-ONNX/tokenizer.json"
  },
  "OnnxRuntime": {
    "IntraOpNumThreads": 0,
    "InterOpNumThreads": 0,
    "EnableCpuMemArena": true
  }
}
```

- Tokenizer BOS/EOS are read from AIModels/gemma-3-270m-it-ONNX/config.json.
- SessionOptions are CPU-friendly; tune threads in OnnxRuntime section.

## Notes
- KV cache names are detected at startup and logged. If none found, the server falls back to full-prefix decoding.
- For production, consider setting concrete thread counts and adding request timeouts.
