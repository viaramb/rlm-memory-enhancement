# Recursive Language Model (RLM) Scaffold

Implementation of the Recursive Language Model paradigm from Zhang et al. (https://arxiv.org/abs/2512.24601) for OpenClaw.

## Overview

This scaffold allows LLMs to process arbitrarily long prompts by treating them as external environment data rather than direct input. The model writes Python code to peek, decompose, and recursively call itself over snippets of the prompt.

## Key Features

- **Symbolic Access**: Prompts are loaded as variables in a REPL environment
- **Recursive Processing**: Sub-RLM calls handle chunks of data programmatically
- **Cost Tracking**: Detailed token and cost monitoring per call
- **Configurable Thresholds**: Automatic activation based on prompt length and task complexity
- **Budget Awareness**: Set limits to prevent runaway costs

## Installation

```bash
# Clone or copy the rlm/ directory to your project
# Install dependencies if using real APIs:
pip install openai
```

## Quick Start

```python
from rlm.rlm import create_rlm
from rlm.cost_tracker import CostTracker

# Create RLM with cost tracking
cost_tracker = CostTracker(budget_limit=5.0)  # $5 budget
rlm = create_rlm(cost_tracker=cost_tracker)

# Process a long prompt
long_prompt = "..."  # Your long text here
result, usage = rlm.run(
    prompt=long_prompt,
    task_description="Summarize this document"
)

print(result)
cost_tracker.print_summary()
```

## Configuration

Edit `config.yaml` to customize:

- **Thresholds**: When to activate RLM vs direct LLM calls
- **Chunk Sizes**: How to split data for sub-processing
- **Iteration Limits**: Maximum iterations for root and sub-calls
- **Model Pricing**: Cost per token for different models
- **Budget Limits**: Maximum spending per session

### Key Thresholds

| Setting | Default | Description |
|---------|---------|-------------|
| `min_prompt_length` | 4000 chars | Minimum to activate RLM |
| `recommended_prompt_length` | 8000 chars | RLM becomes beneficial |
| `max_root_iterations` | 100 | Iteration limit for root |
| `max_sub_iterations` | 50 | Iteration limit for sub-calls |
| `max_recursion_depth` | 10 | Maximum recursion depth |

## Usage Patterns

### 1. Peek (Inspect)
Check the structure before processing:
```python
lines = prompt.split("\n")
print(f"Total lines: {len(lines)}")
print(f"Sample: {lines[:5]}")
```

### 2. Decompose (Map)
Split large data and process recursively:
```python
chunks = [lines[i:i+100] for i in range(0, len(lines), 100)]
results = []
for chunk in chunks:
    result = sub_rlm("\n".join(chunk), "Process this chunk")
    results.append(result)
```

### 3. Aggregate (Reduce)
Combine results from sub-calls:
```python
combined = "\n".join(results)
Final = sub_rlm(combined, "Create final answer")
```

## Cost Optimization

1. **Use cheaper models for sub-calls**: Configure `gpt-4o-mini` for sub-tasks while using `gpt-4o` for root
2. **Adjust chunk sizes**: Larger chunks = fewer sub-calls but more tokens per call
3. **Set budgets**: Use `budget_limit` to cap spending
4. **Monitor usage**: Call `cost_tracker.print_summary()` after runs

## Integration with OpenClaw

To integrate with OpenClaw's tool system:

```python
from rlm.rlm import RLMScaffold

# Use OpenClaw's LLM call mechanism
def openclaw_llm_call(system_prompt, user_prompt):
    # Your OpenClaw tool call here
    return response, token_usage

rlm = RLMScaffold(
    llm_call=openclaw_llm_call,
    cost_tracker=cost_tracker,
)
```

## API Reference

### RLMScaffold

Main scaffold class that wraps an LLM.

```python
RLMScaffold(
    llm_call: Callable[[str, str], Tuple[str, TokenUsage]],
    sub_llm_call: Optional[Callable] = None,
    cost_tracker: Optional[CostTracker] = None,
    max_iterations: int = 100,
    max_sub_iterations: int = 50,
    metadata_prefix_len: int = 500,
    enable_sub_calls: bool = True,
)
```

### CostTracker

Tracks token usage and costs across calls.

```python
CostTracker(
    budget_limit: Optional[float] = None,
    model_pricing: Optional[Dict[str, ModelPricing]] = None,
    default_model: str = "default",
)
```

Methods:
- `add_call(usage, is_root, model_name, ...)` - Record a call
- `get_summary()` - Get usage summary as dict
- `print_summary()` - Print formatted summary
- `export_json(filepath)` - Export to JSON

## Examples

See `example_usage.py` for working demonstrations:
- Counting items in large datasets
- Needle-in-haystack search
- Document summarization
- Multi-hop reasoning
- Real API integration

Run examples:
```bash
python example_usage.py
```

## Paper Reference

Zhang, A. L., Kraska, T., & Khattab, O. (2025). Recursive Language Models. arXiv:2512.24601.

Key findings from the paper:
- RLMs handle inputs 100x beyond model context windows
- Outperform vanilla LLMs on long-context tasks by double-digit percentages
- Maintain comparable cost to baseline approaches
- RLM-Qwen3-8B improved 28.3% over base model with only 1,000 training samples

## License

MIT License - See LICENSE file for details.
