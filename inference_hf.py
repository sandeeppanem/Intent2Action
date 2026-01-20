#!/usr/bin/env python3
"""Load model from Hugging Face, merge adapter, and perform inference."""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
from huggingface_hub import login

BASE_MODEL = "google/functiongemma-270m-it"
ADAPTER_REPO_ID = "sandeeppanem/functiongemma-270m-lora"
MERGE_AND_SAVE = True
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

def load_and_merge_model(adapter_repo_id):
    """Load base model and LoRA adapter from Hugging Face, then merge them."""
    print("=" * 80)
    print("Loading and Merging Model")
    print("=" * 80)
    
    # Authenticate with Hugging Face
    print("\n1. Authenticating with Hugging Face...")
    try:
        login()
        print("✅ Authentication successful!")
    except Exception as e:
        print(f"⚠️  Authentication: {e}")
        print("Note: You may need to authenticate to access gated models")
    
    # Load base model
    print(f"\n2. Loading base model: {BASE_MODEL}")
    print("   (This will download from Hugging Face if not cached)")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype="auto",
        device_map="auto",
        attn_implementation="eager",
        token=True
    )
    print("✅ Base model loaded!")
    
    # Load LoRA adapter
    print(f"\n3. Loading LoRA adapter: {adapter_repo_id}")
    print("   (This will download from Hugging Face if not cached)")
    model = PeftModel.from_pretrained(base_model, adapter_repo_id)
    print("✅ LoRA adapter loaded!")
    
    # Merge adapter with base model
    print("\n4. Merging LoRA adapter with base model...")
    print("   (This creates a single merged model for faster inference)")
    merged_model = model.merge_and_unload()
    print("✅ Models merged!")
    
    # Save merged model if requested
    if MERGE_AND_SAVE:
        print(f"\n5. Saving merged model to: {MERGED_MODEL_DIR}")
        merged_model.save_pretrained(MERGED_MODEL_DIR)
        
        # Also save tokenizer
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=True)
        tokenizer.save_pretrained(MERGED_MODEL_DIR)
        print("✅ Merged model saved!")
        print(f"\n💡 You can now load the merged model directly:")
        print(f"   model = AutoModelForCausalLM.from_pretrained('{MERGED_MODEL_DIR}')")
    else:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, token=True)
    
    merged_model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return merged_model, tokenizer

def test_model(model, tokenizer, query):
    """Test the model on a single query."""
    # Convert schemas to tools format
    tools = convert_schemas_to_tools(FUNCTION_SCHEMAS)
    
    # Create messages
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
    
    # Apply chat template
    inputs = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    
    # Move to device
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        out = model.generate(
            **inputs,
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0
        )
    
    # Decode output
    output = tokenizer.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=False)
    
    return output

def main():
    """Main function."""
    print("=" * 80)
    print("FunctionGemma Fine-tuned Model - Hugging Face Inference")
    print("=" * 80)
    
    # Get adapter repo ID
    if not ADAPTER_REPO_ID:
        adapter_repo_id = input("\nEnter your Hugging Face adapter repo ID (e.g., 'username/functiongemma-270m-lora'): ").strip()
        if not adapter_repo_id:
            print("❌ Adapter repo ID is required!")
            return
    else:
        adapter_repo_id = ADAPTER_REPO_ID
    
    # Load and merge model
    model, tokenizer = load_and_merge_model(adapter_repo_id)
    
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
    
    if MERGE_AND_SAVE:
        print(f"\n💡 Merged model saved to: {MERGED_MODEL_DIR}")
        print("   You can use it for faster inference without loading the adapter separately.")

if __name__ == "__main__":
    main()

