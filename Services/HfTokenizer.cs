using System.Text.Json;
using System.Text.RegularExpressions;

namespace CPUInferenceServer.Services;

public class AddedToken
{
    public int Id { get; set; }
    public string Content { get; set; } = string.Empty;
    public bool Special { get; set; }
}

public class HfTokenizer
{
    private Dictionary<string, int> _vocab = new();
    private Dictionary<int, string> _reverseVocab = new();
    private List<string> _merges = new();
    private List<AddedToken> _addedTokens = new();
    
    // Token IDs will be determined from the tokenizer config
    public int EosId { get; private set; } = 2;
    public int BosId { get; private set; } = 1;
    public int UnkId { get; private set; } = 0;
    public int PadId { get; private set; } = 0;

    public HfTokenizer(string tokenizerPath)
    {
        try
        {
            // Check if file exists
            if (!File.Exists(tokenizerPath))
            {
                throw new FileNotFoundException($"Tokenizer file not found: {tokenizerPath}");
            }
            
            var fileInfo = new FileInfo(tokenizerPath);
            
            // Load tokenizer - simple implementation
            if (fileInfo.Extension.ToLower() == ".json")
            {
                // For tokenizer.json, extract vocab and merges
                LoadFromTokenizerJson(tokenizerPath);
            }
            else
            {
                throw new NotSupportedException($"Only tokenizer.json is supported in this simple implementation. Got: {fileInfo.Extension}");
            }
            
            Console.WriteLine($"✅ Tokenizer loaded with {_vocab.Count} vocabulary entries");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ ERROR: Failed to load tokenizer: {ex.Message}");
            throw;
        }
    }

    private void LoadFromTokenizerJson(string tokenizerPath)
    {
        // Read the tokenizer.json file
        var jsonContent = File.ReadAllText(tokenizerPath);
        var tokenizerConfig = JsonSerializer.Deserialize<JsonElement>(jsonContent);
        
        // Extract added tokens first
        _addedTokens = new List<AddedToken>();
        if (tokenizerConfig.TryGetProperty("added_tokens", out var addedTokensElement))
        {
            foreach (var token in addedTokensElement.EnumerateArray())
            {
                var addedToken = new AddedToken
                {
                    Id = token.GetProperty("id").GetInt32(),
                    Content = token.GetProperty("content").GetString() ?? "",
                    Special = token.TryGetProperty("special", out var special) && special.GetBoolean()
                };
                _addedTokens.Add(addedToken);
            }
        }
        
        // Set special token IDs
        foreach (var token in _addedTokens)
        {
            switch (token.Content)
            {
                case "<eos>":
                    EosId = token.Id;
                    break;
                case "<bos>":
                    BosId = token.Id;
                    break;
                case "<unk>":
                    UnkId = token.Id;
                    break;
                case "<pad>":
                    PadId = token.Id;
                    break;
            }
        }
        
        // Extract vocab
        var model = tokenizerConfig.GetProperty("model");
        var vocab = model.GetProperty("vocab");
        
        _vocab = new Dictionary<string, int>();
        _reverseVocab = new Dictionary<int, string>();
        
        foreach (var item in vocab.EnumerateObject())
        {
            var token = item.Name;
            var id = item.Value.GetInt32();
            _vocab[token] = id;
            _reverseVocab[id] = token;
        }
        
        // Extract merges (optional for basic tokenization)
        _merges = new List<string>();
        if (model.TryGetProperty("merges", out var mergesElement))
        {
            foreach (var merge in mergesElement.EnumerateArray())
            {
                try
                {
                    if (merge.ValueKind == JsonValueKind.String)
                    {
                        var mergeStr = merge.GetString();
                        if (!string.IsNullOrEmpty(mergeStr))
                        {
                            _merges.Add(mergeStr);
                        }
                    }
                    else if (merge.ValueKind == JsonValueKind.Array)
                    {
                        // Some tokenizers store merges as arrays [token1, token2]
                        var mergeArray = merge.EnumerateArray().Select(x => x.GetString()).ToArray();
                        if (mergeArray.Length == 2 && mergeArray[0] != null && mergeArray[1] != null)
                        {
                            _merges.Add($"{mergeArray[0]} {mergeArray[1]}");
                        }
                    }
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Warning: Could not parse merge item: {ex.Message}");
                }
            }
        }
    }

    public int[] Encode(string text, bool addBos = false)
    {
        try
        {
            var tokenIds = new List<int>();
            
            if (addBos)
            {
                tokenIds.Add(BosId);
            }
            
            // Use a more sophisticated tokenization approach
            var tokens = TokenizeText(text);
            
            foreach (var token in tokens)
            {
                if (_vocab.TryGetValue(token, out var id))
                {
                    tokenIds.Add(id);
                }
                else
                {
                    // Try to find the token in added tokens
                    var addedToken = _addedTokens.FirstOrDefault(t => t.Content == token);
                    if (addedToken != null)
                    {
                        tokenIds.Add(addedToken.Id);
                    }
                    else
                    {
                        // Unknown token - try character-level fallback
                        var charTokens = TokenizeByCharacters(token);
                        foreach (var charToken in charTokens)
                        {
                            if (_vocab.TryGetValue(charToken, out var charId))
                            {
                                tokenIds.Add(charId);
                            }
                            else
                            {
                                tokenIds.Add(UnkId);
                            }
                        }
                    }
                }
            }
            
            return tokenIds.ToArray();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ ERROR: Failed to encode text: {ex.Message}");
            throw;
        }
    }

    private List<string> TokenizeText(string text)
    {
        // More sophisticated tokenization that tries to match common patterns
        var tokens = new List<string>();
        var currentToken = "";
        
        foreach (var ch in text)
        {
            if (char.IsWhiteSpace(ch))
            {
                if (!string.IsNullOrEmpty(currentToken))
                {
                    tokens.Add(currentToken);
                    currentToken = "";
                }
                // Add space token for SentencePiece tokenizers
                tokens.Add("▁");
            }
            else if (char.IsPunctuation(ch))
            {
                if (!string.IsNullOrEmpty(currentToken))
                {
                    tokens.Add(currentToken);
                    currentToken = "";
                }
                tokens.Add(ch.ToString());
            }
            else
            {
                currentToken += ch;
            }
        }
        
        if (!string.IsNullOrEmpty(currentToken))
        {
            tokens.Add(currentToken);
        }
        
        return tokens;
    }
    
    private List<string> TokenizeByCharacters(string text)
    {
        // Character-level tokenization as fallback
        var tokens = new List<string>();
        foreach (var ch in text)
        {
            tokens.Add(ch.ToString());
        }
        return tokens;
    }

    public string Decode(IEnumerable<int> tokens)
    {
        try
        {
            var tokenArray = tokens.ToArray();
            var decodedTokens = new List<string>();
            
            foreach (var tokenId in tokenArray)
            {
                // Check if it's a special token first
                var specialToken = _addedTokens.FirstOrDefault(t => t.Id == tokenId);
                if (specialToken != null)
                {
                    // Skip special tokens in output (except for meaningful ones)
                    if (specialToken.Content == "<eos>" || specialToken.Content == "<bos>")
                    {
                        continue; // Skip these in output
                    }
                    decodedTokens.Add(specialToken.Content);
                }
                else if (_reverseVocab.TryGetValue(tokenId, out var token))
                {
                    // Handle SentencePiece tokens - replace ▁ with space
                    if (token.StartsWith("▁"))
                    {
                        // Add space before the token (except for the first token)
                        if (decodedTokens.Count > 0)
                        {
                            decodedTokens.Add(" ");
                        }
                        decodedTokens.Add(token.Substring(1)); // Remove the ▁ prefix
                    }
                    else
                    {
                        decodedTokens.Add(token);
                    }
                }
                else
                {
                    // Instead of showing UNK tokens, try to handle them more gracefully
                    Console.WriteLine($"Warning: Unknown token ID {tokenId}");
                    decodedTokens.Add(""); // Add empty string instead of UNK marker
                }
            }
            
            // Join tokens for better text reconstruction
            var result = string.Join("", decodedTokens);
            
            // Clean up any malformed tokens that might have appeared
            result = System.Text.RegularExpressions.Regex.Replace(result, @"<\|[^|]*\|>", "");
            result = System.Text.RegularExpressions.Regex.Replace(result, @"<[^>]*>", "");
            
            return result;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ ERROR: Failed to decode tokens: {ex.Message}");
            throw;
        }
    }

    public static HfTokenizer Load(string tokenizerPath, string? configPath = null)
    {
        return new HfTokenizer(tokenizerPath);
    }
}