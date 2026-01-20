#!/usr/bin/env python3
"""Fast inference using merged model (no adapter needed)."""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MERGED_MODEL_DIR = "model/functiongemma-270m-merged"

# Function schemas (same as in training)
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

def convert_schemas_to_tools(schemas):
    """Convert FUNCTION_SCHEMAS to tools format for apply_chat_template."""
    tools = []
    for schema in schemas:
        tool = {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["parameters"],
                "return": {"type": "string"}
            }
        }
        tools.append(tool)
    return tools

def load_merged_model():
    """Load the merged model from local directory."""
    print("=" * 80)
    print("Loading Merged Model")
    print("=" * 80)
    
    print(f"\nLoading merged model from: {MERGED_MODEL_DIR}")
    model = AutoModelForCausalLM.from_pretrained(
        MERGED_MODEL_DIR,
        dtype="auto",
        device_map="auto",
        attn_implementation="eager"
    )
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(MERGED_MODEL_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print("✅ Merged model loaded!")
    return model, tokenizer

def test_model(model, tokenizer, query):
    """Test the model on a single query."""
    tools = convert_schemas_to_tools(FUNCTION_SCHEMAS)
    
    messages = [
        {
            "role": "developer",
            "content": "You are a model that can do function calling with the following functions",
            "tool_calls": None
        },
        {
            "role": "user",
            "content": query,
            "tool_calls": None
        }
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        out = model.generate(
            **inputs,
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0
        )
    
    output = tokenizer.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=False)
    return output

def main():
    """Main function."""
    print("=" * 80)
    print("FunctionGemma Merged Model - Fast Inference")
    print("=" * 80)
    
    # Load merged model
    model, tokenizer = load_merged_model()
    
    # Test queries
    print("\n" + "=" * 80)
    print("Testing Model on Sample Queries")
    print("=" * 80)
    
    test_queries = [
        "What is the GCD of 48 and 18?",
        "Find the 10th Fibonacci number",
        "Is 17 a prime number?",
        "Calculate the factorial of 5",
        "What is the LCM of 12 and 18?",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{i}. Query: {query}")
        output = test_model(model, tokenizer, query)
        print(f"   Output: {output[:200]}..." if len(output) > 200 else f"   Output: {output}")
    
    print("\n" + "=" * 80)
    print("✅ Testing completed!")
    print("=" * 80)

if __name__ == "__main__":
    main()

