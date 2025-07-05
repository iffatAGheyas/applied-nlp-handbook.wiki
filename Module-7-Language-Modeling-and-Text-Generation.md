# Module 7: Language Modeling & Text Generation

This module demonstrates how to leverage pretrained causal language models for generation, explore sampling strategies, fine-tune on a small corpus, and evaluate via perplexity.

---

## 7.1 Loading & Sampling from a Pretrained LM
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Load DistilGPT-2 (small, CPU-friendly)
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model     = AutoModelForCausalLM.from_pretrained("distilgpt2")

# 2. Generation helper
def generate_text(prompt, max_new_tokens=50, **gen_kwargs):
    inputs  = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# 3. Demo
prompt = "In a world where machines dream,"
print(generate_text(prompt))
```
### Output:
```text
In a world where machines dream, we need to be able to do things that are not possible.

```