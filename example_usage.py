#!/usr/bin/env python3
"""
Example usage of the Recursive Language Model (RLM) scaffold.

Demonstrates how to use RLM for various long-context tasks.
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlm import RLMScaffold, SimpleLLMClient, create_rlm, create_adaptive_rlm, CostTracker, TokenUsage


def demo_counting_task():
    """Demo: Count items in a large dataset."""
    print("=" * 60)
    print("Demo 1: Counting Task (Linear Complexity)")
    print("=" * 60)
    
    # Create a large dataset
    lines = [f"Item {i}: Value {i * 10}" for i in range(500)]
    prompt = "\n".join(lines)
    
    print(f"Dataset size: {len(lines)} lines")
    print(f"Prompt length: {len(prompt)} characters")
    
    # Create RLM with cost tracking
    cost_tracker = CostTracker()
    rlm = create_rlm(cost_tracker=cost_tracker)
    
    # Run the task
    result, usage = rlm.run(
        prompt=prompt,
        task_description="Count the total number of items in this dataset"
    )
    
    print(f"\nResult: {result}")
    print(f"\nToken Usage:")
    print(f"  Prompt tokens: {usage.prompt_tokens}")
    print(f"  Completion tokens: {usage.completion_tokens}")
    print(f"  Total tokens: {usage.total_tokens}")
    
    cost_tracker.print_summary()


def demo_search_task():
    """Demo: Search for specific items (needle in haystack)."""
    print("\n" + "=" * 60)
    print("Demo 2: Search Task (Needle in Haystack)")
    print("=" * 60)
    
    # Create dataset with a "needle"
    lines = [f"Line {i}: Some random content here" for i in range(1000)]
    lines[750] = "Line 750: TARGET FOUND - This is the needle we're looking for!"
    prompt = "\n".join(lines)
    
    print(f"Dataset size: {len(lines)} lines")
    print(f"Needle location: Line 750")
    
    cost_tracker = CostTracker()
    rlm = create_rlm(cost_tracker=cost_tracker)
    
    result, usage = rlm.run(
        prompt=prompt,
        task_description="Find the line containing 'TARGET FOUND'"
    )
    
    print(f"\nResult: {result}")
    cost_tracker.print_summary()


def demo_summarization_task():
    """Demo: Summarize a long document."""
    print("\n" + "=" * 60)
    print("Demo 3: Summarization Task")
    print("=" * 60)
    
    # Create a long document with sections
    sections = []
    for i in range(10):
        section_lines = [
            f"Section {i}: Topic {i}",
            f"This section discusses important aspects of topic {i}.",
            f"Key points include: point A{i}, point B{i}, point C{i}.",
            f"Conclusion: Topic {i} is significant for reasons X, Y, and Z.",
            ""
        ]
        sections.extend(section_lines)
    
    prompt = "\n".join(sections)
    
    print(f"Document sections: 10")
    print(f"Total lines: {len(sections)}")
    
    cost_tracker = CostTracker()
    rlm = create_rlm(cost_tracker=cost_tracker)
    
    result, usage = rlm.run(
        prompt=prompt,
        task_description="Summarize the key points from all sections"
    )
    
    print(f"\nResult: {result}")
    cost_tracker.print_summary()


def demo_with_real_api():
    """Demo using real OpenAI API (requires API key)."""
    print("\n" + "=" * 60)
    print("Demo 4: Using Real API (requires OPENAI_API_KEY)")
    print("=" * 60)
    
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Skipping: OPENAI_API_KEY not set")
        print("Set your API key to run this demo:")
        print("  export OPENAI_API_KEY='your-key-here'")
        return
    
    # Create dataset
    lines = [f"Record {i}: Status={'active' if i % 3 == 0 else 'inactive'}" for i in range(200)]
    prompt = "\n".join(lines)
    
    print(f"Dataset size: {len(lines)} lines")
    
    # Create client with real API
    client = SimpleLLMClient(
        model_name="gpt-4o-mini",
        api_key=api_key,
    )
    
    cost_tracker = CostTracker(budget_limit=1.0)  # $1 budget
    
    rlm = RLMScaffold(
        llm_call=client.call,
        sub_llm_call=client.call,
        cost_tracker=cost_tracker,
        max_iterations=50,
    )
    
    try:
        result, usage = rlm.run(
            prompt=prompt,
            task_description="Count how many records have status='active'"
        )
        print(f"\nResult: {result}")
    except Exception as e:
        print(f"Error: {e}")
    
    cost_tracker.print_summary()


def demo_complex_analysis():
    """Demo: Complex analysis requiring multiple passes."""
    print("\n" + "=" * 60)
    print("Demo 5: Complex Analysis (Multi-hop)")
    print("=" * 60)
    
    # Create dataset with relationships
    data = []
    for i in range(100):
        data.append(f"User {i}: Department={'A' if i < 50 else 'B'}, Score={i % 20}")
    
    prompt = "\n".join(data)
    
    print(f"Dataset size: {len(data)} entries")
    print(f"Task: Find average score per department")
    
    cost_tracker = CostTracker()
    rlm = create_rlm(cost_tracker=cost_tracker)
    
    result, usage = rlm.run(
        prompt=prompt,
        task_description="Calculate the average score for each department (A and B)"
    )
    
    print(f"\nResult: {result}")
    cost_tracker.print_summary()


def demo_adaptive_rlm():
    """Demo: Adaptive RLM with automatic threshold-based routing."""
    print("\n" + "=" * 60)
    print("Demo 6: Adaptive RLM (Automatic Routing)")
    print("=" * 60)
    
    # Create adaptive RLM
    cost_tracker = CostTracker()
    adaptive = create_adaptive_rlm(
        cost_tracker=cost_tracker,
        min_prompt_length=2000,      # Lower threshold for demo
        recommended_prompt_length=5000,
    )
    
    # Test 1: Small prompt -> direct call
    small_prompt = "What is 2 + 2?"
    print(f"\nTest 1: Small prompt ({len(small_prompt)} chars)")
    print(f"Should use direct call: {not adaptive.should_use_rlm(small_prompt)}")
    result, usage = adaptive.run(small_prompt, "Answer the math question")
    print(f"Result: {result.strip()[:100]}")
    
    # Test 2: Large prompt -> RLM scaffold
    large_lines = [f"Line {i}: Some content here" for i in range(500)]
    large_prompt = "\n".join(large_lines)
    print(f"\nTest 2: Large prompt ({len(large_prompt)} chars)")
    print(f"Should use RLM: {adaptive.should_use_rlm(large_prompt, 'Count lines')}")
    result, usage = adaptive.run(large_prompt, "Count the total lines")
    print(f"Result: {result.strip()[:100]}")
    
    # Test 3: Complex task -> RLM even for medium prompt
    medium_lines = [f"Item {i}" for i in range(100)]
    medium_prompt = "\n".join(medium_lines)
    print(f"\nTest 3: Medium prompt ({len(medium_prompt)} chars) with complex task")
    print(f"Task: 'Summarize and analyze patterns'")
    print(f"Should use RLM: {adaptive.should_use_rlm(medium_prompt, 'Summarize and analyze patterns')}")
    
    cost_tracker.print_summary()


def main():
    """Run all demos."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 15 + "RLM Scaffold Demo" + " " * 26 + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    # Run demos
    demo_counting_task()
    demo_search_task()
    demo_summarization_task()
    demo_complex_analysis()
    demo_adaptive_rlm()
    demo_with_real_api()
    
    print("\n" + "=" * 60)
    print("All demos completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
