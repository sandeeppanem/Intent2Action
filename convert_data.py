#!/usr/bin/env python3
"""Convert raw JSON data to FunctionGemma ChatML format for training."""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Any

FUNCTION_MAP = {
    "fibonacci.json": "fibonacci",
    "gcd.json": "gcd",
    "is_prime.json": "is_prime",
    "is_factorial.json": "is_factorial",
    "lcm.json": "lcm"
}

def convert_schema_to_tools_format(schemas: List[Dict]) -> List[Dict]:
    """Convert function schemas to FunctionGemma tools format."""
    tools = []
    for schema in schemas:
        tools.append({
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
                "return": {"type": "string"}
            }
        })
    return tools

def load_raw_data(data_dir: str, function_schemas: List[Dict]) -> List[Dict[str, Any]]:
    """Load JSON files and convert to FunctionGemma ChatML format.
    
    Format: messages (developer/user/assistant) + tools array
    """
    data_dir_path = Path(data_dir)
    all_examples = []
    
    # Convert schemas to tools format
    tools = convert_schema_to_tools_format(function_schemas)
    
    # Create developer message content
    developer_content = "You are a model that can do function calling with the following functions"
    
    for filename, function_name in FUNCTION_MAP.items():
        file_path = data_dir_path / filename
        
        if not file_path.exists():
            print(f"Warning: {file_path} not found, skipping...")
            continue
        
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # Convert each entry to FunctionGemma messages format (official format)
        for entry in raw_data:
            example = {
                "messages": [
                    {
                        "role": "developer",
                        "content": developer_content,
                        "tool_calls": None
                    },
                    {
                        "role": "user",
                        "content": entry["content"],
                        "tool_calls": None
                    },
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": function_name,
                                    "arguments": {k: v for k, v in entry["arguments"].items() if v is not None}  # Remove None values
                                }
                            }
                        ]
                    }
                ],
                "tools": tools  # Tools array at dataset level
            }
            all_examples.append(example)
        
        print(f"Loaded {len(raw_data)} examples from {filename}")
    
    return all_examples

def split_data(examples: List[Dict[str, Any]], train_ratio: float = 0.9, seed: int = 42) -> tuple:
    """Split data into train/test sets."""
    random.seed(seed)
    random.shuffle(examples)
    split_idx = int(len(examples) * train_ratio)
    return examples[:split_idx], examples[split_idx:]

def save_jsonl(data: List[Dict[str, Any]], output_path: str):
    """Save data as JSONL (one JSON object per line)."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in data:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

# Define function schemas (must match notebook)
FUNCTION_SCHEMAS = [
    {
        "name": "is_prime",
        "description": "Check if a number is prime",
        "parameters": {
            "type": "object",
            "properties": {
                "n": {
                    "type": "integer",
                    "description": "The number to check for primality"
                }
            },
            "required": ["n"]
        }
    },
    {
        "name": "is_factorial",
        "description": "Compute the factorial of a number (n!)",
        "parameters": {
            "type": "object",
            "properties": {
                "n": {
                    "type": "integer",
                    "description": "The number to compute factorial for"
                }
            },
            "required": ["n"]
        }
    },
    {
        "name": "fibonacci",
        "description": "Compute the nth Fibonacci number",
        "parameters": {
            "type": "object",
            "properties": {
                "n": {
                    "type": "integer",
                    "description": "The position in the Fibonacci sequence (0-indexed)"
                }
            },
            "required": ["n"]
        }
    },
    {
        "name": "gcd",
        "description": "Compute the greatest common divisor of two numbers",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "integer",
                    "description": "First number"
                },
                "b": {
                    "type": "integer",
                    "description": "Second number"
                }
            },
            "required": ["a", "b"]
        }
    },
    {
        "name": "lcm",
        "description": "Compute the least common multiple of two numbers",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "integer",
                    "description": "First number"
                },
                "b": {
                    "type": "integer",
                    "description": "Second number"
                }
            },
            "required": ["a", "b"]
        }
    }
]

def main():
    """Convert raw data to FunctionGemma ChatML format."""
    data_dir = "data"
    all_examples = load_raw_data(data_dir, FUNCTION_SCHEMAS)
    print(f"Total examples: {len(all_examples)}")
    
    train_data, test_data = split_data(all_examples, train_ratio=0.9)
    print(f"Train: {len(train_data)}, Test: {len(test_data)}")
    
    # Create datasets directory if it doesn't exist
    os.makedirs("datasets", exist_ok=True)
    
    save_jsonl(train_data, "datasets/train.jsonl")
    save_jsonl(test_data, "datasets/test.jsonl")
    print("✓ Conversion complete! Files saved to datasets/")

if __name__ == "__main__":
    main()

