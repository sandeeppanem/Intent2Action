# FunctionGemma Python Function Calling

Fine-tuned FunctionGemma 270M model for Python function calling tasks. This repository contains the complete pipeline for training, evaluating, and deploying a specialized function-calling model.

### Architecture Comparison

![Routing Architecture](routing.png)

The diagram above illustrates the difference between traditional LLM-based tool routing and FunctionGemma's direct approach. Traditional methods require cloud-based LLM calls for each routing decision, while FunctionGemma provides deterministic, local function calling.

## 🎯 Overview

This project fine-tunes [FunctionGemma 270M](https://huggingface.co/google/functiongemma-270m-it) to translate natural language queries into structured Python function calls. The model achieves **100% accuracy** on test data, improving from 81.0% baseline (+19.0% improvement).

**Note**: This project uses a small synthetic dataset (204 examples) generated for demonstration and learning purposes. It serves as a proof-of-concept for fine-tuning FunctionGemma for function calling tasks.

## 📦 Resources

- **Model**: [sandeeppanem/functiongemma-270m-lora](https://huggingface.co/sandeeppanem/functiongemma-270m-lora)
- **Dataset**: [sandeeppanem/functiongemma-python-functions](https://huggingface.co/datasets/sandeeppanem/functiongemma-python-functions)
- **Base Model**: [google/functiongemma-270m-it](https://huggingface.co/google/functiongemma-270m-it)

## 🚀 Quick Start

### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Load and Use the Model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import login

# Authenticate
login()

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "google/functiongemma-270m-it",
    dtype="auto",
    device_map="auto",
    attn_implementation="eager",
    token=True
)

# Load fine-tuned adapter
model = PeftModel.from_pretrained(
    base_model, 
    "sandeeppanem/functiongemma-270m-lora"
)
model.eval()

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("sandeeppanem/functiongemma-270m-lora")
```

### Inference Example

```python
# Define function schemas
FUNCTION_SCHEMAS = [
    {
        "name": "gcd",
        "description": "Compute the greatest common divisor of two numbers",
        "parameters": {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "First number"},
                "b": {"type": "integer", "description": "Second number"}
            },
            "required": ["a", "b"]
        }
    },
    # ... other function schemas
]

# Convert to tools format
tools = [{
    "type": "function",
    "function": {
        "name": schema["name"],
        "description": schema["description"],
        "parameters": schema["parameters"],
        "return": {"type": "string"}
    }
} for schema in FUNCTION_SCHEMAS]

# Create messages
messages = [
    {
        "role": "developer",
        "content": "You are a model that can do function calling with the following functions",
        "tool_calls": None
    },
    {
        "role": "user",
        "content": "What is the GCD of 48 and 18?",
        "tool_calls": None
    }
]

# Apply chat template and generate
inputs = tokenizer.apply_chat_template(
    messages, tools=tools, add_generation_prompt=True,
    return_dict=True, return_tensors="pt"
)
outputs = model.generate(**inputs.to(model.device), max_new_tokens=128)
response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=False)
print(response)
```

## 📊 Evaluation Results

| Metric | Baseline | Fine-tuned | Improvement |
|--------|----------|------------|-------------|
| **Test Accuracy** | 81.0% | **100.0%** | +19.0% |
| **Training Examples** | - | 183 | - |
| **Test Examples** | - | 21 | - |

### Supported Functions

The model is fine-tuned to call these 5 Python functions:

1. **is_prime(n)** - Check if a number is prime
2. **is_factorial(n)** - Compute factorial (n!)
3. **fibonacci(n)** - Compute nth Fibonacci number
4. **gcd(a, b)** - Greatest common divisor
5. **lcm(a, b)** - Least common multiple

## 🏗️ Repository Structure

```
.
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── setup_venv.sh            # Virtual environment setup script
├── convert_data.py           # Convert raw data to ChatML format
├── fine_tune_functiongemma.ipynb  # Training notebook (Google Colab)
├── inference_hf.py           # Inference with Hugging Face model
├── inference_merged.py       # Inference with merged model
├── data/                     # Raw training data
│   ├── fibonacci.json
│   ├── gcd.json
│   ├── is_prime.json
│   ├── is_factorial.json
│   └── lcm.json
├── datasets/                 # Processed training data (ChatML format)
│   ├── train.jsonl          # Training data
│   └── test.jsonl           # Test data
└── model/                   # Local model files
    └── functiongemma-270m-it-simple-tool-calling/
```

## 🔧 Training Details

### Configuration

- **Base Model**: `google/functiongemma-270m-it` (270M parameters)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Training Framework**: Hugging Face Transformers + TRL
- **Training Environment**: Google Colab

### Hyperparameters

- **Epochs**: 6
- **Learning Rate**: 2e-5
- **Batch Size**: 4 (per device)
- **Gradient Accumulation Steps**: 1
- **LoRA Config**:
  - Rank (r): 8
  - Alpha: 16
  - Target modules: `q_proj`, `v_proj`, `k_proj`, `o_proj`
  - Dropout: 0.05
  - Bias: none

### Dataset

- **Format**: ChatML (messages with developer/user/assistant roles)
- **Type**: Small synthetic dataset for demonstration and learning purposes
- **Training Split**: 183 examples (90%)
- **Test Split**: 21 examples (10%)
- **Total**: 204 examples
- **Function Distribution**:
  - Fibonacci: 44 examples
  - GCD: 40 examples
  - LCM: 40 examples
  - is_prime: 40 examples
  - is_factorial: 40 examples

## 📝 Usage

### 1. Data Preparation

Convert raw JSON data to ChatML format:

```bash
python convert_data.py
```

This generates `datasets/train.jsonl` and `datasets/test.jsonl` in FunctionGemma's required format.

### 2. Training

Open `fine_tune_functiongemma.ipynb` in Google Colab and follow the steps:
- Install dependencies
- Authenticate with Hugging Face
- **Upload datasets**: Upload `datasets/train.jsonl` and `datasets/test.jsonl` to `/home/` in Colab (or update the file paths in Step 5 of the notebook)
- Load dataset
- Configure LoRA
- Train model
- Evaluate results

### 3. Inference

**Option A: Load from Hugging Face (with adapter)**
```bash
python inference_hf.py
```

**Option B: Use merged model (faster)**
```bash
python inference_merged.py
```

## 📈 Results

The fine-tuned model achieves:

- ✅ **100% accuracy** on test set
- ✅ Correct function selection for all test cases
- ✅ Correct argument extraction for all test cases
- ✅ **+19.0% improvement** over baseline

### Example Outputs

**Input**: "What is the greatest divisor shared by 35 and 49?"
**Output**: `{"name": "gcd", "arguments": {"a": 35, "b": 49}}`

**Input**: "Calculate 20! for n = 20."
**Output**: `{"name": "is_factorial", "arguments": {"n": 20}}`

## 🔗 Links

- **Model Repository**: https://huggingface.co/sandeeppanem/functiongemma-270m-lora
- **Dataset Repository**: https://huggingface.co/datasets/sandeeppanem/functiongemma-python-functions
- **Base Model**: https://huggingface.co/google/functiongemma-270m-it
- **FunctionGemma Documentation**: https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma
- **Google Blog: Fine-tuning FunctionGemma**: https://developers.googleblog.com/a-guide-to-fine-tuning-functiongemma/

## 📚 References

### Papers

- Gemma: Open Models Based on Gemini Research and Technology. Google DeepMind, 2024.
- FunctionGemma: Specialized Function Calling Models. Google, 2025.

### Documentation

- [FunctionGemma Fine-tuning Guide](https://ai.google.dev/gemma/docs/functiongemma/finetuning-with-functiongemma)
- [A Guide to Fine-Tuning FunctionGemma - Google Developers Blog](https://developers.googleblog.com/a-guide-to-fine-tuning-functiongemma/)
- [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)
- [TRL Library Documentation](https://huggingface.co/docs/trl)

### Citations

If you use this model or dataset, please cite:

```bibtex
@misc{functiongemma-270m-lora,
  title={FunctionGemma 270M - Fine-tuned for Python Function Calling},
  author={sandeeppanem},
  year={2026},
  url={https://huggingface.co/sandeeppanem/functiongemma-270m-lora}
}

@misc{functiongemma-python-functions-dataset,
  title={FunctionGemma Python Function Calling Dataset},
  author={sandeeppanem},
  year={2026},
  url={https://huggingface.co/datasets/sandeeppanem/functiongemma-python-functions}
}
```

## 📄 License

This project is licensed under the Apache 2.0 License - see the [LICENSE](LICENSE) file for details.

### Base Model License

The base model `google/functiongemma-270m-it` is released under the **Gemma Terms of Use**, a specialized open-weights license from Google.

**Key Aspects:**
- ✅ **Permissive Commercial Use**: Allows for free commercial deployment, modification, and fine-tuning
- ✅ **Open Weights**: Model weights are openly accessible for developers
- ⚠️ **Usage Restrictions**: Prohibits use for illegal, harmful, or malicious activities
- 📋 **Attribution Required**: Redistribution must include proper attribution and a copy of the Gemma Terms of Use
- 🤝 **Agreement Required**: Access via platforms like Hugging Face requires agreeing to these terms

**Note**: This is not strictly "Open Source" by the OSI definition, but is designed for on-device and edge deployment for task-specific function calling.

For full license details, see: [Gemma Terms of Use](https://ai.google.dev/gemma/terms)

## 🙏 Acknowledgments

- Google DeepMind for the Gemma and FunctionGemma models
- Hugging Face for the Transformers, PEFT, and TRL libraries
- The open-source community for tools and resources

---

**Note**: This model requires access to the gated `google/functiongemma-270m-it` base model. Make sure you have access on Hugging Face before using.

