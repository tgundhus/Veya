using Veya.Tokenization;
using System.Runtime.CompilerServices;

namespace Veya;

/// <summary>
/// Builds the typed token sequence one question is answered from. Ports <c>build_sequence</c>,
/// <c>render_options</c> and <c>render_criterion</c> from <c>veya/common.py</c>.
/// </summary>
/// <remarks>
/// The layout is
/// <c>[CLS] &lt;type&gt; question: instructions [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP]</c>.
/// The scorer reads the hidden state at each <c>[MASK]</c>, so a marker position that is off by one
/// token attaches an option's probability to the wrong place in the sequence and the model answers
/// a different question without anything failing. Every offset here is therefore load-bearing.
/// </remarks>
public static class SequenceBuilder
{
    /// <summary>One option fragment is capped at this many tokens, before the marker is prepended.</summary>
    private const int MaxOptionTokens = 48;

    /// <summary>The head is never squeezed below this, even when the options have eaten the budget.</summary>
    private const int MinHeadTokens = 8;

    /// <summary>The Python type name, which appears verbatim in the prompt text.</summary>
    public static string TypeName(QuestionType type) => type switch
    {
        QuestionType.Choice => "choice",
        QuestionType.Score => "score",
        QuestionType.Noul => "noul",
        _ => throw new ArgumentOutOfRangeException(nameof(type), type, "unknown question type"),
    };

    /// <summary>
    /// The instruction text as it reaches the tokenizer: a string verbatim, anything else through
    /// the <c>json.dumps</c> dialect that escapes non-ASCII. Ports <c>Agent._to_internal</c>.
    /// </summary>
    public static string RenderInstructions(Question question)
    {
        ArgumentNullException.ThrowIfNull(question);
        return question.Instructions as string ?? PythonJson.Instructions(question.Instructions);
    }

    /// <summary>
    /// The option texts in label-index order. Index N is the option the Nth logit scores, so this
    /// order is what binds a probability to a label.
    /// </summary>
    public static IReadOnlyList<string> RenderOptions(Question question)
    {
        ArgumentNullException.ThrowIfNull(question);
        switch (question)
        {
            case ChoiceQuestion choice:
                var rendered = new List<string>(choice.Options.Count);
                foreach (var (label, description) in choice.Options)
                    rendered.Add(IsBlankCriterion(description)
                        ? label
                        : $"{label}: {PythonJson.Criterion(description)}");
                return rendered;

            case ScoreQuestion score:
                var levels = new List<string>(score.Levels.Count);
                for (var i = 0; i < score.Levels.Count; i++)
                    levels.Add($"level {i}: {PythonJson.Criterion(score.Levels[i])}");
                return levels;

            case NoulQuestion noul:
                return
                [
                    "false: " + (IsBlankCriterion(noul.IfFalse)
                        ? "no, the statement does not hold"
                        : PythonJson.Criterion(noul.IfFalse)),
                    "true: " + (IsBlankCriterion(noul.IfTrue)
                        ? "yes, the statement holds"
                        : PythonJson.Criterion(noul.IfTrue)),
                ];

            default:
                throw new ArgumentException($"unknown question kind {question.GetType().Name}", nameof(question));
        }
    }

    /// <summary>
    /// Whether a criterion value means "no description". Python tests <c>v is None or v == ""</c>,
    /// so only null and the empty string qualify: <c>0</c> and <c>false</c> are real descriptions
    /// and get rendered.
    /// </summary>
    private static bool IsBlankCriterion(object? value) => value is null || (value is string s && s.Length == 0);

    /// <summary>Build the token sequence and marker positions for one question.</summary>
    /// <param name="tokenizer">Must encode without special tokens.</param>
    /// <param name="state">The text, object or turn list being judged.</param>
    /// <param name="question">The question to build for.</param>
    /// <param name="maxLen">Total sequence budget.</param>
    /// <param name="headMaxLen">Budget for instructions plus option fragments.</param>
    /// <param name="truncateLeft">Keep the end of an over-long state rather than its start.</param>
    /// <returns>
    /// The token ids, and one marker position per option. Markers landing at or past
    /// <paramref name="maxLen"/> are dropped, so a short marker list means options did not fit —
    /// the caller must treat that as an error rather than answering a truncated question.
    /// </returns>
    public static (int[] Ids, int[] Markers) Build(
        IVeyaTokenizer tokenizer, object? state, Question question,
        int maxLen, int headMaxLen, bool truncateLeft = false)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(question);

        var head = BuildHead(tokenizer, question, maxLen, headMaxLen);
        var stateIds = tokenizer.Encode(Scrub(PythonJson.State(state), tokenizer.MaskToken));
        return (AppendState(head.Ids, stateIds, tokenizer.SepId, maxLen, truncateLeft), head.Markers);
    }

    // Each engine owns one builder and uses it under its tokenizer lock. Weak keys let
    // one-off questions (e.g. a list of visible controls) die with the caller's question.
    internal sealed class BatchBuilder(IVeyaTokenizer tokenizer, int maxLen, int headMaxLen)
    {
        private readonly ConditionalWeakTable<Question, Head> _heads = new();

        internal List<SequenceItem> Build(object? state, QuestionSet questions)
        {
            var items = new List<SequenceItem>(questions.Count);
            // State is shared only across the rows of this prediction. Each head has its
            // own remaining budget and therefore takes its own slice of these tokens.
            var truncateLeft = PythonJson.IsListState(state);
            var stateIds = tokenizer.Encode(Scrub(PythonJson.State(state), tokenizer.MaskToken));
            foreach (var (id, question) in questions)
            {
                var head = BuildHead(tokenizer, question, maxLen, headMaxLen, _heads);
                if (head.Markers.Length != head.Options.Count)
                    throw new ArgumentException(
                        $"question '{id}': only {head.Markers.Length} of its {head.Options.Count} "
                        + $"option markers fit in max_len={maxLen} with head_max_len={headMaxLen} "
                        + "spent on the question; lower head_max_len, raise max_len, or use fewer options", nameof(questions));

                var seq = AppendState(head.Ids, stateIds, tokenizer.SepId, maxLen, truncateLeft);
                items.Add(new SequenceItem(seq, head.Markers, question.Type));
            }
            return items;
        }
    }

    private sealed record Head(string Instructions, IReadOnlyList<string> Options, int[] Ids, int[] Markers);

    private static Head BuildHead(IVeyaTokenizer tokenizer, Question question, int maxLen, int headMaxLen,
        ConditionalWeakTable<Question, Head>? cache = null)
    {
        var mask = tokenizer.MaskToken;
        var options = RenderOptions(question);
        // A literal mask token anywhere in user input would forge a marker the scorer then reads,
        // so every fragment has it replaced with a space before encoding.
        var instructions = Scrub(RenderInstructions(question), mask);
        // Structured instructions and criteria can change even when the Question is reused.
        if (cache is not null && cache.TryGetValue(question, out var cached)
            && cached.Instructions == instructions && cached.Options.SequenceEqual(options))
            return cached;

        var headIds = tokenizer.Encode($"{TypeName(question.Type)} question: {instructions}").ToList();

        var optionIds = new List<List<int>>(options.Count);
        foreach (var option in options)
        {
            var encoded = tokenizer.Encode(" " + Scrub(option, mask));
            var take = Math.Min(MaxOptionTokens, encoded.Length);
            var fragment = new List<int>(take + 1) { tokenizer.MaskId };
            for (var i = 0; i < take; i++) fragment.Add(encoded[i]);
            optionIds.Add(fragment);
        }

        var optBudget = headMaxLen - optionIds.Sum(o => o.Count);
        if (optBudget < 16)
        {
            var per = Math.Max(4, FloorDiv(headMaxLen - 16, Math.Max(1, optionIds.Count)));
            for (var i = 0; i < optionIds.Count; i++)
                if (optionIds[i].Count > per)
                    optionIds[i] = optionIds[i][..per];
            optBudget = headMaxLen - optionIds.Sum(o => o.Count);
        }

        var headTake = Math.Max(MinHeadTokens, optBudget);
        if (headIds.Count > headTake) headIds = headIds[..headTake];

        var ids = new List<int>(maxLen) { tokenizer.ClsId };
        ids.AddRange(headIds);
        ids.Add(tokenizer.SepId);

        var markers = new List<int>(optionIds.Count);
        foreach (var fragment in optionIds)
        {
            markers.Add(ids.Count);
            ids.AddRange(fragment);
        }
        ids.Add(tokenizer.SepId);

        if (ids.Count > maxLen) ids = ids[..maxLen];
        markers.RemoveAll(m => m >= maxLen);
        var head = new Head(instructions, options, ids.ToArray(), markers.ToArray());
        cache?.AddOrUpdate(question, head);
        return head;
    }

    private static string Scrub(string text, string maskToken) =>
        text.Replace(maskToken, " ", StringComparison.Ordinal);

    private static int[] AppendState(int[] head, int[] stateIds, int sepId, int maxLen, bool truncateLeft)
    {
        if (head.Length == maxLen) return head;
        var take = Math.Min(stateIds.Length, maxLen - head.Length - 1);
        var ids = new int[head.Length + take + 1];
        head.CopyTo(ids, 0);
        // Conversation lists keep the newest tokens, including the zero-room case.
        stateIds.AsSpan(truncateLeft ? stateIds.Length - take : 0, take).CopyTo(ids.AsSpan(head.Length));
        ids[^1] = sepId;
        return ids;
    }

    /// <summary>Python's <c>//</c>, which floors rather than truncating toward zero.</summary>
    private static int FloorDiv(int a, int b)
    {
        var q = a / b;
        return a % b != 0 && (a < 0) != (b < 0) ? q - 1 : q;
    }
}
