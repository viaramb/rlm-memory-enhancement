"""
Recursive Language Model (RLM) Scaffold

Based on the paper "Recursive Language Models" by Zhang et al. (https://arxiv.org/abs/2512.24601)

This module implements the core RLM scaffold that:
1. Wraps the base LLM treating long prompts as external environment data
2. Loads prompts into a REPL environment as a variable
3. Provides a sub_rlm() function for recursive calls
4. Only passes constant-size metadata to the root model
5. Tracks token usage and costs per sub-call
"""

import os
import re
import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from contextlib import redirect_stdout, redirect_stderr
import io
import traceback

from .cost_tracker import CostTracker, TokenUsage
from .prompts import RLM_SYSTEM_PROMPT, SUB_RLM_SYSTEM_PROMPT


@dataclass
class RLMState:
    """State of the RLM REPL environment."""
    variables: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    iteration: int = 0
    max_iterations: int = 100
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a variable from the REPL state."""
        return self.variables.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set a variable in the REPL state."""
        self.variables[key] = value
    
    def is_final_set(self) -> bool:
        """Check if the Final variable is set."""
        return "Final" in self.variables


@dataclass
class RLMMetadata:
    """Constant-size metadata about prompt/environment state."""
    prompt_length: int
    prompt_prefix: str  # First N characters
    prompt_suffix: str  # Last N characters
    available_variables: List[str]
    iteration: int
    stdout_preview: str = ""
    
    def to_prompt_string(self) -> str:
        """Convert metadata to a string for the LLM prompt."""
        return f"""[RLM Environment Metadata]
Iteration: {self.iteration}
Prompt length: {self.prompt_length} characters
Prompt prefix: "{self.prompt_prefix}"
Prompt suffix: "{self.prompt_suffix}"
Available variables: {self.available_variables}
Last stdout preview: "{self.stdout_preview[:200]}"

Write Python code to process the prompt. You can:
1. Access the prompt via the 'prompt' variable
2. Use sub_rlm() for recursive calls on subsets of data
3. Set 'Final' variable when done
"""


class RLMScaffold:
    """
    Recursive Language Model scaffold.
    
    Wraps a base LLM to handle arbitrarily long prompts by treating them
    as external environment data and enabling recursive processing.
    """
    
    def __init__(
        self,
        llm_call: Callable[[str, str], Tuple[str, TokenUsage]],
        sub_llm_call: Optional[Callable[[str, str], Tuple[str, TokenUsage]]] = None,
        cost_tracker: Optional[CostTracker] = None,
        max_iterations: int = 100,
        max_sub_iterations: int = 50,
        metadata_prefix_len: int = 500,
        enable_sub_calls: bool = True,
    ):
        """
        Initialize the RLM scaffold.
        
        Args:
            llm_call: Function that calls the root LLM (system_prompt, user_prompt) -> (response, usage)
            sub_llm_call: Function for recursive sub-calls (defaults to llm_call if not provided)
            cost_tracker: Optional cost tracker for monitoring token usage
            max_iterations: Maximum iterations for root RLM loop
            max_sub_iterations: Maximum iterations for sub-RLM calls
            metadata_prefix_len: Length of prompt prefix/suffix in metadata
            enable_sub_calls: Whether to enable recursive sub-RLM calls
        """
        self.llm_call = llm_call
        self.sub_llm_call = sub_llm_call or llm_call
        self.cost_tracker = cost_tracker or CostTracker()
        self.max_iterations = max_iterations
        self.max_sub_iterations = max_sub_iterations
        self.metadata_prefix_len = metadata_prefix_len
        self.enable_sub_calls = enable_sub_calls
        
        # Track recursion depth
        self._recursion_depth = 0
        self._max_recursion_depth = 10
    
    def run(self, prompt: str, task_description: str = "") -> Tuple[str, TokenUsage]:
        """
        Run the RLM on a prompt.
        
        Args:
            prompt: The input prompt (can be arbitrarily long)
            task_description: Optional description of the task
            
        Returns:
            Tuple of (final_response, total_token_usage)
        """
        # Initialize REPL state
        state = RLMState(max_iterations=self.max_iterations)
        state.set("prompt", prompt)
        state.set("task", task_description)
        
        # Build initial history with metadata
        metadata = self._extract_metadata(state)
        history = [metadata.to_prompt_string()]
        
        total_usage = TokenUsage()
        
        # RLM iteration loop
        while state.iteration < state.max_iterations:
            # Prepare system prompt
            system_prompt = RLM_SYSTEM_PROMPT
            if not self.enable_sub_calls:
                system_prompt = system_prompt.replace(
                    "You have access to sub_rlm() for recursive calls.",
                    "Note: sub_rlm() is currently disabled. Process data directly."
                )
            
            # Build user prompt from history
            user_prompt = self._build_user_prompt(history, state)
            
            # Call the LLM
            code, usage = self.llm_call(system_prompt, user_prompt)
            total_usage += usage
            
            # Execute the generated code
            stdout, state = self._execute_code(code, state)
            
            # Update history with constant-size metadata
            metadata = self._extract_metadata(state, stdout)
            history.append(f"[Generated Code]\n{code}\n")
            history.append(metadata.to_prompt_string())
            
            state.iteration += 1
            
            # Check if we're done
            if state.is_final_set():
                final_answer = state.get("Final")
                self.cost_tracker.add_call(total_usage, is_root=True)
                return str(final_answer), total_usage
        
        # Max iterations reached
        raise RuntimeError(f"RLM exceeded maximum iterations ({self.max_iterations})")
    
    def _extract_metadata(self, state: RLMState, stdout: str = "") -> RLMMetadata:
        """Extract constant-size metadata from the REPL state."""
        prompt = state.get("prompt", "")
        prefix_len = self.metadata_prefix_len
        
        return RLMMetadata(
            prompt_length=len(prompt),
            prompt_prefix=prompt[:prefix_len],
            prompt_suffix=prompt[-prefix_len:] if len(prompt) > prefix_len else "",
            available_variables=list(state.variables.keys()),
            iteration=state.iteration,
            stdout_preview=stdout[:500],
        )
    
    def _build_user_prompt(self, history: List[str], state: RLMState) -> str:
        """Build the user prompt from history."""
        # Join history but keep it within reasonable bounds
        # Only keep last N iterations to manage context window
        max_history_items = 20
        recent_history = history[-max_history_items:] if len(history) > max_history_items else history
        
        prompt_parts = [
            "# RLM Execution History",
            *recent_history,
            "\n# Your Task",
            "Generate Python code to process the prompt.",
            "The code will be executed in a REPL environment.",
            "\n# Available Functions",
            "- sub_rlm(sub_prompt: str) -> str: Recursively call RLM on a sub-prompt",
            "- print(...): Output debug information",
            "\n# Response Format",
            "Respond with ONLY Python code. Do not use markdown code blocks.",
            "The code should set 'Final' when complete.",
        ]
        
        return "\n".join(prompt_parts)
    
    def _execute_code(self, code: str, state: RLMState) -> Tuple[str, RLMState]:
        """
        Execute generated code in the REPL environment.
        
        Args:
            code: Python code generated by the LLM
            state: Current REPL state
            
        Returns:
            Tuple of (stdout, updated_state)
        """
        # Clean up code (remove markdown if present)
        code = self._clean_code(code)
        
        # Capture stdout
        stdout_buffer = io.StringIO()
        
        # Create execution namespace with state variables
        namespace = dict(state.variables)
        
        # Add sub_rlm function if enabled
        if self.enable_sub_calls:
            namespace["sub_rlm"] = self._create_sub_rlm_wrapper()
        
        try:
            with redirect_stdout(stdout_buffer), redirect_stderr(stdout_buffer):
                exec(code, namespace)
            
            # Update state with new variables (excluding builtins)
            new_variables = {k: v for k, v in namespace.items() 
                           if not k.startswith("__") and k != "sub_rlm"}
            state.variables.update(new_variables)
            
        except Exception as e:
            error_msg = f"Error executing code: {str(e)}\n{traceback.format_exc()}"
            stdout_buffer.write(error_msg)
        
        return stdout_buffer.getvalue(), state
    
    def _clean_code(self, code: str) -> str:
        """Clean up code by removing markdown formatting."""
        # Remove markdown code blocks
        code = re.sub(r'^```python\s*', '', code, flags=re.MULTILINE)
        code = re.sub(r'^```\s*', '', code, flags=re.MULTILINE)
        code = re.sub(r'```$', '', code, flags=re.MULTILINE)
        return code.strip()
    
    def _create_sub_rlm_wrapper(self) -> Callable[[str], str]:
        """Create a wrapper for sub-RLM calls."""
        def sub_rlm(sub_prompt: str, task_hint: str = "") -> str:
            """
            Recursively call RLM on a sub-prompt.
            
            Args:
                sub_prompt: The sub-prompt to process
                task_hint: Optional hint about what to do with this sub-prompt
                
            Returns:
                The result from the sub-RLM
            """
            if self._recursion_depth >= self._max_recursion_depth:
                return "Error: Maximum recursion depth exceeded"
            
            self._recursion_depth += 1
            try:
                # Create a mini RLM for the sub-call
                sub_rlm_scaffold = RLMScaffold(
                    llm_call=self.sub_llm_call,
                    sub_llm_call=self.sub_llm_call,
                    cost_tracker=self.cost_tracker,
                    max_iterations=self.max_sub_iterations,
                    enable_sub_calls=self.enable_sub_calls,
                )
                
                # Run the sub-RLM
                result, usage = sub_rlm_scaffold.run(
                    prompt=sub_prompt,
                    task_description=task_hint
                )
                
                # Track the sub-call cost
                self.cost_tracker.add_call(usage, is_root=False)
                
                return result
                
            finally:
                self._recursion_depth -= 1
        
        return sub_rlm


class SimpleLLMClient:
    """
    Simple wrapper for LLM API calls.
    Supports both local and API-based LLMs.
    """
    
    def __init__(
        self,
        model_name: str = "default",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        local_model_path: Optional[str] = None,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.local_model_path = local_model_path
        
        # Try to import openai for API calls
        self._openai_client = None
        if api_key:
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(api_key=api_key, base_url=base_url)
            except ImportError:
                pass
    
    def call(self, system_prompt: str, user_prompt: str) -> Tuple[str, TokenUsage]:
        """
        Call the LLM with system and user prompts.
        
        Returns:
            Tuple of (response_text, token_usage)
        """
        if self._openai_client:
            return self._call_api(system_prompt, user_prompt)
        else:
            return self._call_mock(system_prompt, user_prompt)
    
    def _call_api(self, system_prompt: str, user_prompt: str) -> Tuple[str, TokenUsage]:
        """Call LLM via API."""
        response = self._openai_client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
            max_tokens=4096,
        )
        
        content = response.choices[0].message.content or ""
        usage = TokenUsage(
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
        )
        
        return content, usage
    
    def _call_mock(self, system_prompt: str, user_prompt: str) -> Tuple[str, TokenUsage]:
        """
        Mock LLM call for testing/demo purposes.
        Generates code based on simple pattern matching.
        """
        # Extract prompt from user_prompt
        prompt_match = re.search(r'prompt_prefix:\s*"([^"]*)"', user_prompt)
        prompt_preview = prompt_match.group(1) if prompt_match else ""
        
        # Check if this is a simple counting/summarization task
        if "count" in user_prompt.lower() or "how many" in user_prompt.lower():
            code = self._generate_counting_code(prompt_preview)
        elif "find" in user_prompt.lower() or "search" in user_prompt.lower():
            code = self._generate_search_code(prompt_preview)
        elif "summarize" in user_prompt.lower():
            code = self._generate_summarize_code()
        else:
            code = self._generate_default_code()
        
        # Estimate tokens
        prompt_tokens = len(system_prompt.split()) + len(user_prompt.split())
        completion_tokens = len(code.split())
        
        return code, TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    
    def _generate_counting_code(self, preview: str) -> str:
        """Generate code for counting tasks."""
        return '''
# Count lines in the prompt
lines = prompt.split("\\n")
count = len(lines)

# For large prompts, use sub-RLM to count in chunks
if count > 100:
    chunk_size = 100
    chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]
    
    total_count = 0
    for i, chunk in enumerate(chunks):
        chunk_text = "\\n".join(chunk)
        result = sub_rlm(chunk_text, "Count items in this chunk")
        try:
            total_count += int(result)
        except:
            pass
    
    Final = str(total_count)
else:
    Final = str(count)
'''
    
    def _generate_search_code(self, preview: str) -> str:
        """Generate code for search tasks."""
        return '''
# Search for a pattern in the prompt
lines = prompt.split("\\n")
results = []

# Process in chunks if prompt is large
chunk_size = 50
if len(lines) > chunk_size:
    chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]
    
    for chunk in chunks:
        chunk_text = "\\n".join(chunk)
        result = sub_rlm(chunk_text, "Search for relevant information in this chunk")
        if result and result != "None":
            results.append(result)
    
    Final = "\\n".join(results) if results else "No results found"
else:
    # Direct search for small prompts
    for line in lines:
        if "needle" in line.lower() or "target" in line.lower():
            results.append(line)
    Final = "\\n".join(results) if results else "No results found"
'''
    
    def _generate_summarize_code(self) -> str:
        """Generate code for summarization tasks."""
        return '''
# Summarize the prompt content
lines = prompt.split("\\n")

# For long content, summarize in chunks
if len(lines) > 100:
    chunk_size = 100
    chunks = [lines[i:i+chunk_size] for i in range(0, len(lines), chunk_size)]
    
    summaries = []
    for chunk in chunks:
        chunk_text = "\\n".join(chunk)
        summary = sub_rlm(chunk_text, "Summarize this section briefly")
        summaries.append(summary)
    
    # Combine summaries
    combined = "\\n".join(summaries)
    Final = sub_rlm(combined, "Create final summary from section summaries")
else:
    # Direct summarization for short content
    Final = "Summary: " + " ".join(lines[:10]) + "..."
'''
    
    def _generate_default_code(self) -> str:
        """Generate default processing code."""
        return '''
# Process the prompt
lines = prompt.split("\\n")

# Example: extract and process information
results = []
for line in lines[:100]:  # Process first 100 lines
    line = line.strip()
    if line:
        results.append(line)

# Set final result
Final = "\\n".join(results[:20])  # Return first 20 non-empty lines
'''


def create_rlm(
    model_name: str = "default",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs
) -> RLMScaffold:
    """
    Factory function to create an RLM scaffold with a simple LLM client.
    
    Args:
        model_name: Name of the model to use
        api_key: API key for the LLM service
        base_url: Base URL for the LLM API
        **kwargs: Additional arguments for RLMScaffold
        
    Returns:
        Configured RLMScaffold instance
    """
    client = SimpleLLMClient(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    
    return RLMScaffold(
        llm_call=client.call,
        **kwargs
    )


class AdaptiveRLM:
    """
    Adaptive RLM wrapper that automatically chooses between direct LLM calls
    and RLM scaffold based on prompt size and task complexity.
    
    Implements Option A: Threshold-based activation.
    """
    
    def __init__(
        self,
        llm_call: Callable[[str, str], Tuple[str, TokenUsage]],
        sub_llm_call: Optional[Callable[[str, str], Tuple[str, TokenUsage]]] = None,
        cost_tracker: Optional[CostTracker] = None,
        min_prompt_length: int = 4000,
        recommended_prompt_length: int = 8000,
        complex_tasks: Optional[List[str]] = None,
        rlm_kwargs: Optional[Dict] = None,
    ):
        """
        Initialize the adaptive RLM.
        
        Args:
            llm_call: Function for direct LLM calls (system_prompt, user_prompt) -> (response, usage)
            sub_llm_call: Optional function for RLM sub-calls
            cost_tracker: Optional cost tracker
            min_prompt_length: Minimum prompt length (chars) to consider RLM
            recommended_prompt_length: Length at which RLM is recommended
            complex_tasks: List of task keywords that trigger RLM even for short prompts
            rlm_kwargs: Additional kwargs for RLMScaffold initialization
        """
        self.llm_call = llm_call
        self.sub_llm_call = sub_llm_call or llm_call
        self.cost_tracker = cost_tracker or CostTracker()
        self.min_prompt_length = min_prompt_length
        self.recommended_prompt_length = recommended_prompt_length
        self.complex_tasks = complex_tasks or [
            "summarize", "aggregate", "analyze", "compare", 
            "search", "find all", "count all", "pairwise"
        ]
        self.rlm_kwargs = rlm_kwargs or {}
        
        # Initialize RLM scaffold (lazily used)
        self._rlm: Optional[RLMScaffold] = None
    
    @property
    def rlm(self) -> RLMScaffold:
        """Lazy initialization of RLM scaffold."""
        if self._rlm is None:
            self._rlm = RLMScaffold(
                llm_call=self.llm_call,
                sub_llm_call=self.sub_llm_call,
                cost_tracker=self.cost_tracker,
                **self.rlm_kwargs
            )
        return self._rlm
    
    def should_use_rlm(self, prompt: str, task_description: str = "") -> bool:
        """
        Determine whether to use RLM scaffold or direct LLM call.
        
        Args:
            prompt: The input prompt
            task_description: Description of the task
            
        Returns:
            True if RLM should be used, False for direct call
        """
        prompt_len = len(prompt)
        task_lower = task_description.lower()
        
        # Check for complex task keywords (force RLM even for smaller prompts)
        is_complex_task = any(keyword in task_lower for keyword in self.complex_tasks)
        
        # Decision logic
        if prompt_len < self.min_prompt_length and not is_complex_task:
            # Small prompt, simple task -> direct call
            return False
        
        if prompt_len >= self.recommended_prompt_length:
            # Large prompt -> definitely use RLM
            return True
        
        if is_complex_task:
            # Complex task (any size that isn't tiny) -> use RLM
            # Note: tiny prompts (< min_prompt_length) already handled above
            return True
        
        # Medium prompt with simple task -> use RLM for better handling
        if prompt_len >= self.min_prompt_length:
            return True
        
        # Default: direct call for small/simple tasks
        return False
    
    def run(
        self,
        prompt: str,
        task_description: str = "",
        system_prompt: str = "You are a helpful assistant.",
    ) -> Tuple[str, TokenUsage]:
        """
        Process a prompt using either direct LLM call or RLM scaffold.
        
        Args:
            prompt: The input prompt
            task_description: Description of what to do
            system_prompt: System prompt for direct LLM calls
            
        Returns:
            Tuple of (response, token_usage)
        """
        use_rlm = self.should_use_rlm(prompt, task_description)
        
        if use_rlm:
            # Use RLM scaffold
            return self.rlm.run(prompt, task_description)
        else:
            # Direct LLM call
            user_prompt = f"Task: {task_description}\n\n{prompt}" if task_description else prompt
            response, usage = self.llm_call(system_prompt, user_prompt)
            self.cost_tracker.add_call(usage, is_root=True)
            return response, usage
    
    def get_decision_log(self) -> Dict:
        """Get information about the last routing decision."""
        return {
            "min_prompt_length": self.min_prompt_length,
            "recommended_prompt_length": self.recommended_prompt_length,
            "complex_tasks": self.complex_tasks,
        }


def create_adaptive_rlm(
    model_name: str = "default",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    min_prompt_length: int = 4000,
    recommended_prompt_length: int = 8000,
    **kwargs
) -> AdaptiveRLM:
    """
    Factory function to create an AdaptiveRLM with simple LLM client.
    
    Args:
        model_name: Name of the model to use
        api_key: API key for the LLM service
        base_url: Base URL for the LLM API
        min_prompt_length: Minimum prompt length to consider RLM
        recommended_prompt_length: Length at which RLM is recommended
        **kwargs: Additional arguments for AdaptiveRLM
        
    Returns:
        Configured AdaptiveRLM instance
    """
    client = SimpleLLMClient(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )
    
    return AdaptiveRLM(
        llm_call=client.call,
        sub_llm_call=client.call,
        min_prompt_length=min_prompt_length,
        recommended_prompt_length=recommended_prompt_length,
        **kwargs
    )
