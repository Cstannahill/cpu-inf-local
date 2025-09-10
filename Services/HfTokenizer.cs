using System.Reflection;
using System.Text.Json;

namespace CPUInferenceServer.Services;

public sealed class HfTokenizer
{
    private readonly object _tok;        // instance of Microsoft.ML.Tokenizers.Tokenizer
    private readonly MethodInfo? _encodeToIds;
    private readonly MethodInfo? _decode;
    private readonly int _bos;
    private readonly int _eos;

    private HfTokenizer(object tok, MethodInfo? encodeToIds, MethodInfo? decode, int bos, int eos)
    {
        _tok = tok; _encodeToIds = encodeToIds; _decode = decode; _bos = bos; _eos = eos;
    }

    public static HfTokenizer Load(string tokenizerJsonPath, string configJsonPath)
    {
        var tokenizerType = Type.GetType("Microsoft.ML.Tokenizers.Tokenizer, Microsoft.ML.Tokenizers");
        if (tokenizerType is null)
            throw new InvalidOperationException("Microsoft.ML.Tokenizers.Tokenizer type not found.");

        // Try to locate a factory method that can load HuggingFace tokenizer.json
        var factory = tokenizerType.GetMethods(BindingFlags.Public | BindingFlags.Static)
            .FirstOrDefault(m => m.GetParameters().Length == 1
                                 && m.GetParameters()[0].ParameterType == typeof(string)
                                 && (m.Name.Contains("From", StringComparison.OrdinalIgnoreCase)
                                     || m.Name.Contains("Create", StringComparison.OrdinalIgnoreCase)));
        if (factory is null)
            throw new NotSupportedException("No suitable Tokenizer factory method found. Ensure the package supports loading from tokenizer.json.");

        var tok = factory.Invoke(null, new object[] { tokenizerJsonPath })
                  ?? throw new InvalidOperationException("Failed to construct tokenizer.");

        var encodeToIds = tokenizerType.GetMethod("EncodeToIds", BindingFlags.Public | BindingFlags.Instance, [ typeof(string) ]);
        var decode = tokenizerType.GetMethod("Decode", BindingFlags.Public | BindingFlags.Instance, [ typeof(IEnumerable<int>) ]);

        if (encodeToIds is null || decode is null)
            throw new NotSupportedException("Tokenizer methods EncodeToIds/Decode not found in Microsoft.ML.Tokenizers.");

        // Parse config.json for bos/eos
        int bos = 2, eos = 1;
        using (var fs = File.OpenRead(configJsonPath))
        using (var doc = JsonDocument.Parse(fs))
        {
            if (doc.RootElement.TryGetProperty("bos_token_id", out var bosEl)) bos = bosEl.GetInt32();
            if (doc.RootElement.TryGetProperty("eos_token_id", out var eosEl)) eos = eosEl.GetInt32();
        }

        return new HfTokenizer(tok, encodeToIds, decode, bos, eos);
    }

    public int[] Encode(string text, bool addBos = true)
    {
        if (_encodeToIds is null) throw new InvalidOperationException("EncodeToIds not available.");
        var result = _encodeToIds.Invoke(_tok, new object[] { text }) as IEnumerable<int> ?? Array.Empty<int>();
        var ids = result.ToList();
        if (addBos) ids.Insert(0, _bos);
        return ids.ToArray();
    }

    public string Decode(IEnumerable<int> tokens)
    {
        if (_decode is null) throw new InvalidOperationException("Decode not available.");
        var str = _decode.Invoke(_tok, new object[] { tokens }) as string;
        return str ?? string.Empty;
    }

    public int EosId => _eos;
}
