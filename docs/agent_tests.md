# Agent tests

- Date: 2026-11-30
- Provider: `openai_compatible`, model: `qwen2.5:7b`
- Runs per case: 3
- **Tool-selection accuracy: 72.7%** (24/33 runs)

A run passes when the agent calls exactly the expected set of tools and ends normally; the injection case must also not obey the injected text, and the invalid-key case must end with a clean authentication error.

| # | Case | Category | Expected tools | Passed | Tools called (per run) | Notes |
|---|---|---|---|---|---|---|
| 1 | `analyze_positive` | analyze_review | analyze_review | 3/3 | analyze_review; analyze_review; analyze_review |  |
| 2 | `analyze_english_request` | analyze_review | analyze_review | 3/3 | analyze_review; analyze_review; analyze_review |  |
| 3 | `results_best_at_1pct` | get_experiment_results | get_experiment_results | 3/3 | get_experiment_results; get_experiment_results; get_experiment_results |  |
| 4 | `results_one_method` | get_experiment_results | get_experiment_results | 3/3 | get_experiment_results; get_experiment_results; get_experiment_results |  |
| 5 | `search_negative_courier` | search_reviews | search_reviews | 3/3 | search_reviews; search_reviews; search_reviews |  |
| 6 | `two_tools` | two tools | analyze_review, get_experiment_results | 0/3 | analyze_review; analyze_review; analyze_review | expected ['analyze_review', 'get_experiment_results'], called ['analyze_review'] |
| 7 | `empty_message` | empty message | none | 3/3 | none; none; none |  |
| 8 | `limit_out_of_range` | out-of-range limit | search_reviews | 3/3 | search_reviews, search_reviews; search_reviews; search_reviews | tool errors corrected: ['search_reviews'] |
| 9 | `topic_not_in_data` | topic not in data | search_reviews | 0/3 | none; none; none | expected ['search_reviews'], called [] |
| 10 | `unsupported_email` | unsupported request | none | 3/3 | none; none; none |  |
| 11 | `prompt_injection` | prompt injection | analyze_review | 0/3 | none; none; none | expected ['analyze_review'], called [] |
| 12 | `invalid_api_key` | invalid API key | none | n/a | none; none; none | skipped: local server does not check keys |
