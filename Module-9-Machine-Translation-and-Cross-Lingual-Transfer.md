# Module 9: Machine Translation & Cross-Lingual Transfer

This module demonstrates how to translate text between languages using pretrained models, perform zero-shot translation, and evaluate translation quality.

---

## 9.1 Pretrained Translation with Hugging Face Pipeline

Use a small MarianMT model for English→French translation:
```python
# 1. Install the SentencePiece dependency (required by the OPUS-MT tokenizer)
%pip install --quiet sentencepiece transformers

# 2. Imports
from transformers import pipeline

# 3. Load the translation pipeline (now that sentencepiece is available)
translator = pipeline(
    "translation_en_to_fr",
    model="Helsinki-NLP/opus-mt-en-fr",
    tokenizer="Helsinki-NLP/opus-mt-en-fr",
    device=-1  # CPU only
)

# 4. Translate a sentence
src_text = "Natural language processing enables machines to understand text."
result   = translator(src_text, max_length=60)

print("French:", result[0]['translation_text'])
```
### Output:
```text
French: Le traitement du langage naturel permet aux machines de comprendre le texte.
```