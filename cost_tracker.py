"""
Token usage and cost tracking for Recursive Language Models.

Tracks token consumption and API costs per call, with support for
budget limits and model-specific pricing.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
import json


@dataclass
class TokenUsage:
    """Tracks token usage for a single LLM call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    
    @property
    def total_tokens(self) -> int:
        """Total tokens used."""
        return self.prompt_tokens + self.completion_tokens
    
    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add two TokenUsage objects."""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )
    
    def __iadd__(self, other: "TokenUsage") -> "TokenUsage":
        """In-place addition."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        return self


@dataclass
class ModelPricing:
    """Pricing information for a specific model."""
    name: str
    prompt_price_per_1k: float  # USD per 1K prompt tokens
    completion_price_per_1k: float  # USD per 1K completion tokens
    
    def calculate_cost(self, usage: TokenUsage) -> float:
        """Calculate the cost for given token usage."""
        prompt_cost = (usage.prompt_tokens / 1000) * self.prompt_price_per_1k
        completion_cost = (usage.completion_tokens / 1000) * self.completion_price_per_1k
        return prompt_cost + completion_cost


# Default pricing for common models (USD per 1K tokens)
# These should be updated based on current API pricing
DEFAULT_PRICING = {
    # OpenAI models
    "gpt-4o": ModelPricing("gpt-4o", 0.0025, 0.01),
    "gpt-4o-mini": ModelPricing("gpt-4o-mini", 0.00015, 0.0006),
    "gpt-4": ModelPricing("gpt-4", 0.03, 0.06),
    "gpt-4-turbo": ModelPricing("gpt-4-turbo", 0.01, 0.03),
    "gpt-3.5-turbo": ModelPricing("gpt-3.5-turbo", 0.0005, 0.0015),
    
    # Anthropic models
    "claude-3-opus": ModelPricing("claude-3-opus", 0.015, 0.075),
    "claude-3-sonnet": ModelPricing("claude-3-sonnet", 0.003, 0.015),
    "claude-3-haiku": ModelPricing("claude-3-haiku", 0.00025, 0.00125),
    
    # Qwen models (example pricing)
    "qwen3-8b": ModelPricing("qwen3-8b", 0.0001, 0.0002),
    "qwen3-coder-480b": ModelPricing("qwen3-coder-480b", 0.002, 0.006),
    
    # Default for unknown models
    "default": ModelPricing("default", 0.001, 0.002),
}


@dataclass
class CallRecord:
    """Record of a single RLM call."""
    timestamp: datetime
    is_root: bool
    model_name: str
    usage: TokenUsage
    cost: float
    duration_ms: int
    task_description: str = ""


class CostTracker:
    """
    Tracks token usage and costs across RLM calls.
    
    Supports budget limits and provides detailed reporting.
    """
    
    def __init__(
        self,
        budget_limit: Optional[float] = None,
        model_pricing: Optional[Dict[str, ModelPricing]] = None,
        default_model: str = "default",
    ):
        """
        Initialize the cost tracker.
        
        Args:
            budget_limit: Optional budget limit in USD
            model_pricing: Dictionary of model pricing info
            default_model: Default model name for cost calculation
        """
        self.budget_limit = budget_limit
        self.model_pricing = model_pricing or DEFAULT_PRICING
        self.default_model = default_model
        
        self.calls: List[CallRecord] = []
        self._total_usage = TokenUsage()
        self._total_cost = 0.0
        self._root_calls = 0
        self._sub_calls = 0
    
    def add_call(
        self,
        usage: TokenUsage,
        is_root: bool = False,
        model_name: Optional[str] = None,
        duration_ms: int = 0,
        task_description: str = "",
    ) -> float:
        """
        Record a new LLM call.
        
        Args:
            usage: Token usage for this call
            is_root: Whether this is a root RLM call or sub-call
            model_name: Name of the model used
            duration_ms: Duration of the call in milliseconds
            task_description: Description of the task
            
        Returns:
            Cost of the call in USD
            
        Raises:
            BudgetExceededError: If budget limit is exceeded
        """
        model = model_name or self.default_model
        pricing = self.model_pricing.get(model, self.model_pricing["default"])
        
        cost = pricing.calculate_cost(usage)
        
        # Check budget
        if self.budget_limit is not None:
            if self._total_cost + cost > self.budget_limit:
                raise BudgetExceededError(
                    f"Budget exceeded: ${self._total_cost + cost:.4f} > ${self.budget_limit:.4f}"
                )
        
        # Record the call
        record = CallRecord(
            timestamp=datetime.now(),
            is_root=is_root,
            model_name=model,
            usage=usage,
            cost=cost,
            duration_ms=duration_ms,
            task_description=task_description,
        )
        self.calls.append(record)
        
        # Update totals
        self._total_usage += usage
        self._total_cost += cost
        
        if is_root:
            self._root_calls += 1
        else:
            self._sub_calls += 1
        
        return cost
    
    @property
    def total_usage(self) -> TokenUsage:
        """Get total token usage across all calls."""
        return self._total_usage
    
    @property
    def total_cost(self) -> float:
        """Get total cost across all calls."""
        return self._total_cost
    
    @property
    def root_calls(self) -> int:
        """Number of root RLM calls."""
        return self._root_calls
    
    @property
    def sub_calls(self) -> int:
        """Number of sub-RLM calls."""
        return self._sub_calls
    
    @property
    def total_calls(self) -> int:
        """Total number of calls."""
        return len(self.calls)
    
    def get_summary(self) -> Dict:
        """Get a summary of costs and usage."""
        return {
            "total_calls": self.total_calls,
            "root_calls": self.root_calls,
            "sub_calls": self.sub_calls,
            "prompt_tokens": self._total_usage.prompt_tokens,
            "completion_tokens": self._total_usage.completion_tokens,
            "total_tokens": self._total_usage.total_tokens,
            "total_cost_usd": round(self._total_cost, 4),
            "budget_limit": self.budget_limit,
            "budget_remaining": round(self.budget_limit - self._total_cost, 4) if self.budget_limit else None,
        }
    
    def print_summary(self) -> None:
        """Print a formatted summary of costs and usage."""
        summary = self.get_summary()
        
        print("=" * 50)
        print("RLM Cost Summary")
        print("=" * 50)
        print(f"Total Calls:     {summary['total_calls']}")
        print(f"  Root Calls:    {summary['root_calls']}")
        print(f"  Sub Calls:     {summary['sub_calls']}")
        print("-" * 50)
        print(f"Prompt Tokens:   {summary['prompt_tokens']:,}")
        print(f"Completion Tokens: {summary['completion_tokens']:,}")
        print(f"Total Tokens:    {summary['total_tokens']:,}")
        print("-" * 50)
        print(f"Total Cost:      ${summary['total_cost_usd']}")
        
        if summary['budget_limit']:
            print(f"Budget Limit:    ${summary['budget_limit']}")
            print(f"Budget Remaining: ${summary['budget_remaining']}")
        print("=" * 50)
    
    def get_call_breakdown(self) -> List[Dict]:
        """Get detailed breakdown of all calls."""
        return [
            {
                "timestamp": record.timestamp.isoformat(),
                "is_root": record.is_root,
                "model": record.model_name,
                "prompt_tokens": record.usage.prompt_tokens,
                "completion_tokens": record.usage.completion_tokens,
                "cost_usd": round(record.cost, 6),
                "duration_ms": record.duration_ms,
                "task": record.task_description[:100],
            }
            for record in self.calls
        ]
    
    def export_json(self, filepath: str) -> None:
        """Export cost data to JSON file."""
        data = {
            "summary": self.get_summary(),
            "calls": self.get_call_breakdown(),
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def reset(self) -> None:
        """Reset all tracking data."""
        self.calls = []
        self._total_usage = TokenUsage()
        self._total_cost = 0.0
        self._root_calls = 0
        self._sub_calls = 0


class BudgetExceededError(Exception):
    """Raised when the budget limit is exceeded."""
    pass


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model: str = "default",
    pricing: Optional[Dict[str, ModelPricing]] = None,
) -> float:
    """
    Estimate the cost of an LLM call.
    
    Args:
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens
        model: Model name
        pricing: Optional pricing dictionary
        
    Returns:
        Estimated cost in USD
    """
    pricing = pricing or DEFAULT_PRICING
    model_pricing = pricing.get(model, pricing["default"])
    
    usage = TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    
    return model_pricing.calculate_cost(usage)


def format_token_count(tokens: int) -> str:
    """Format token count in a human-readable way."""
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    elif tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K"
    else:
        return str(tokens)


def format_cost(cost: float) -> str:
    """Format cost in a human-readable way."""
    if cost < 0.01:
        return f"${cost * 100:.2f}¢"
    else:
        return f"${cost:.4f}"
