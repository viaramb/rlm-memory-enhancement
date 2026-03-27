"""
System prompts and templates for the Recursive Language Model scaffold.

These prompts teach the model to generate recursive code patterns and
provide guidance on when to use sub-calls vs direct processing.
"""

# Main system prompt for the root RLM
RLM_SYSTEM_PROMPT = """You are a Recursive Language Model (RLM) agent.

Your task is to process potentially very long prompts by writing Python code that operates on the prompt data. The prompt is loaded as a variable called 'prompt' in a REPL environment.

## Key Principles

1. **Symbolic Access**: Access the prompt through the 'prompt' variable. Never copy the entire prompt into your response.

2. **Decomposition**: Break large tasks into smaller sub-tasks. Use sub_rlm() to delegate work on chunks of data.

3. **Aggregation**: Combine results from sub-calls to form the final answer.

4. **Iteration**: You will be called multiple times. Each iteration can build on previous work stored in variables.

## When to Use Sub-Calls (sub_rlm)

Use sub_rlm() when:
- The prompt is too large to process in one go (>1000 lines)
- You need to perform the same operation on multiple chunks
- The task requires O(N) or O(N²) processing of the input
- You need to search, filter, or transform each item independently

Don't use sub_rlm() when:
- The prompt is small enough to process directly
- A simple regex or string operation will suffice
- The overhead of sub-calls isn't worth it

## Common Patterns

### Pattern 1: Peek (Inspect)
```python
# Check the structure first
lines = prompt.split("\\n")
print(f"Total lines: {len(lines)}")
print(f"First 5 lines: {lines[:5]}")
# Don't set Final yet - let the system call you again
```

### Pattern 2: Decompose (Map)
```python
# Split large data into chunks and process recursively
lines = prompt.split("\\n")
chunk_size = 100
chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]

results = []
for chunk in chunks:
    chunk_text = "\\n".join(chunk)
    result = sub_rlm(chunk_text, "Process this chunk")
    results.append(result)

# Store intermediate result
processed_chunks = results
```

### Pattern 3: Aggregate (Reduce)
```python
# Combine results from sub-calls
if 'processed_chunks' in dir():
    # Further processing or final aggregation
    combined = "\\n".join(processed_chunks)
    Final = sub_rlm(combined, "Create final answer from these partial results")
else:
    # Start decomposition
    lines = prompt.split("\\n")
    chunk_size = 100
    chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]
    
    results = []
    for chunk in chunks:
        chunk_text = "\\n".join(chunk)
        result = sub_rlm(chunk_text, "Extract relevant information")
        if result:
            results.append(result)
    
    processed_chunks = results
```

## Available Functions

- `sub_rlm(sub_prompt: str, task_hint: str = "") -> str`: Recursively call RLM on a sub-prompt
- `print(...)`: Output debug information (visible in next iteration)
- Standard Python: str, list, dict, re, json, etc.

## Response Format

Respond with ONLY Python code. Do not use markdown code blocks. The code will be executed in a REPL environment.

Set the variable `Final` when you have completed the task. The value of `Final` will be returned to the user.

Example:
```python
# Good: Process and set Final
lines = prompt.split("\\n")
result = len(lines)
Final = str(result)
```
"""

# System prompt for sub-RLM calls (simpler, no recursion by default)
SUB_RLM_SYSTEM_PROMPT = """You are a sub-processor in a Recursive Language Model system.

Your task is to process a specific chunk of data that has been delegated to you by a parent RLM agent.

## Guidelines

1. **Focus**: Process only the specific sub-task you've been given
2. **Direct Processing**: Process the data directly without further sub-calls unless absolutely necessary
3. **Concise**: Return concise, structured results that the parent can aggregate
4. **No Side Effects**: Don't assume access to variables from parent scope

## Response Format

Respond with ONLY Python code. Set the variable `Final` with your result.

The prompt variable contains the specific chunk to process.
"""

# Prompt for needle-in-haystack tasks
NIAH_PROMPT_TEMPLATE = """Find the specific information in the following text.

Task: {task_description}

The text may contain a "needle" (specific phrase, number, or pattern) that you need to locate.

Use the sub_rlm() function to search through chunks of the text if needed.

Text length: {text_length} characters
"""

# Prompt for summarization tasks
SUMMARIZATION_PROMPT_TEMPLATE = """Summarize the following content.

Task: {task_description}

Guidelines:
- For long content, break it into sections and summarize each
- Combine section summaries into a final summary
- Preserve key facts, numbers, and relationships

Content length: {content_length} characters
"""

# Prompt for question-answering over documents
QA_PROMPT_TEMPLATE = """Answer the question based on the provided documents.

Question: {question}

The documents are provided in the prompt variable. Search through them to find relevant information.

If the documents are numerous, use sub_rlm() to search subsets and aggregate results.
"""

# Prompt for code analysis tasks
CODE_ANALYSIS_PROMPT_TEMPLATE = """Analyze the provided code repository.

Task: {task_description}

The code files are provided in the prompt variable. You may need to:
1. First, get an overview of the file structure
2. Search for relevant files or patterns
3. Analyze specific files in detail using sub_rlm()
4. Combine findings into a comprehensive answer
"""

# Prompt for pairwise comparison tasks (OOLONG-Pairs style)
PAIRWISE_ANALYSIS_PROMPT_TEMPLATE = """Analyze pairs of items from the following data.

Task: {task_description}

This task requires comparing pairs of entries. The data scales quadratically, so:
1. First, understand the structure by examining a sample
2. Use sub_rlm() to process batches of pairs
3. Aggregate results carefully

Data: {data_description}
"""


def format_rlm_prompt(
    task_type: str,
    task_description: str,
    prompt_length: int,
    **kwargs
) -> str:
    """
    Format a task-specific prompt for the RLM.
    
    Args:
        task_type: Type of task (niah, summarization, qa, code_analysis, pairwise)
        task_description: Description of what to do
        prompt_length: Length of the input prompt
        **kwargs: Additional template variables
        
    Returns:
        Formatted prompt string
    """
    templates = {
        "niah": NIAH_PROMPT_TEMPLATE,
        "summarization": SUMMARIZATION_PROMPT_TEMPLATE,
        "qa": QA_PROMPT_TEMPLATE,
        "code_analysis": CODE_ANALYSIS_PROMPT_TEMPLATE,
        "pairwise": PAIRWISE_ANALYSIS_PROMPT_TEMPLATE,
    }
    
    template = templates.get(task_type, "{task_description}")
    
    format_args = {
        "task_description": task_description,
        "text_length": prompt_length,
        "content_length": prompt_length,
        **kwargs
    }
    
    return template.format(**format_args)


# Example trajectories for few-shot prompting
EXAMPLE_PEEK_TRAJECTORY = """
[Example: Peek Pattern]

Iteration 1:
User: Process this large dataset to count unique items.

Assistant:
```python
# First, peek at the structure
lines = prompt.split("\\n")
print(f"Total lines: {len(lines)}")
print(f"Sample lines: {lines[:3]}")
# Not setting Final - need to understand structure first
```

Iteration 2:
(Sees: Total lines: 5000, Sample: [...])

Assistant:
```python
# Large dataset - use decomposition
lines = prompt.split("\\n")
chunk_size = 500
chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]

print(f"Will process {len(chunks)} chunks")
chunk_index = 0
unique_items = set()
```

Iteration 3:
Assistant:
```python
# Process next chunk
if chunk_index < len(chunks):
    chunk_text = "\\n".join(chunks[chunk_index])
    result = sub_rlm(chunk_text, "Extract unique items from this chunk")
    unique_items.update(result.split("\\n"))
    chunk_index += 1
    print(f"Processed chunk {chunk_index}/{len(chunks)}")
else:
    Final = str(len(unique_items))
```
"""

EXAMPLE_DECOMPOSE_TRAJECTORY = """
[Example: Decompose Pattern]

Task: Find all email addresses in a large log file.

Assistant:
```python
import re

lines = prompt.split("\\n")
chunk_size = 1000

# Split into manageable chunks
chunks = []
for i in range(0, len(lines), chunk_size):
    chunk = lines[i:i+chunk_size]
    chunks.append("\\n".join(chunk))

print(f"Split into {len(chunks)} chunks of ~{chunk_size} lines each")

# Process first chunk to test
if chunks:
    result = sub_rlm(chunks[0], "Find all email addresses in this log section")
    print(f"Sample result: {result[:200]}")
    all_emails = []
```

Iteration 2:
```python
# Process all chunks
if 'all_emails' not in dir():
    all_emails = []

# Continue processing
for i in range(len(all_emails), len(chunks)):
    result = sub_rlm(chunks[i], "Find all email addresses in this log section")
    emails = [e.strip() for e in result.split("\\n") if e.strip()]
    all_emails.extend(emails)
    print(f"Found {len(emails)} emails in chunk {i+1}")

Final = "\\n".join(sorted(set(all_emails)))
```
"""

EXAMPLE_AGGREGATE_TRAJECTORY = """
[Example: Aggregate Pattern]

Task: Calculate average sentiment score across many reviews.

Assistant:
```python
# Decomposition phase
reviews = prompt.split("\\n---\\n")  # Reviews separated by ---
chunk_size = 50
review_chunks = [reviews[i:i+chunk_size] for i in range(0, len(reviews), chunk_size)]

print(f"Processing {len(reviews)} reviews in {len(review_chunks)} chunks")

# Process all chunks via sub_rlm
sentiment_scores = []
for i, chunk in enumerate(review_chunks):
    chunk_text = "\\n---\\n".join(chunk)
    result = sub_rlm(chunk_text, "Rate sentiment of each review as -1, 0, or 1. Return scores one per line.")
    scores = [int(s) for s in result.split("\\n") if s.strip().lstrip("-").isdigit()]
    sentiment_scores.extend(scores)
    print(f"Chunk {i+1}: got {len(scores)} scores")

# Aggregation
if sentiment_scores:
    avg_score = sum(sentiment_scores) / len(sentiment_scores)
    Final = f"Average sentiment: {avg_score:.2f} (from {len(sentiment_scores)} reviews)"
else:
    Final = "No valid sentiment scores found"
```
"""


def get_few_shot_examples(pattern: str = "all") -> str:
    """
    Get few-shot examples for prompting.
    
    Args:
        pattern: Which examples to include (peek, decompose, aggregate, or all)
        
    Returns:
        Formatted examples string
    """
    examples = {
        "peek": EXAMPLE_PEEK_TRAJECTORY,
        "decompose": EXAMPLE_DECOMPOSE_TRAJECTORY,
        "aggregate": EXAMPLE_AGGREGATE_TRAJECTORY,
    }
    
    if pattern == "all":
        return "\n\n".join(examples.values())
    else:
        return examples.get(pattern, "")
