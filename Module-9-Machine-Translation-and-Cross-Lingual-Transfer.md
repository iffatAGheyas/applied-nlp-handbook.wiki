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

## 9.2 Zero-Shot Translation with M2M100
The M2M100 model can translate between many language pairs without fine-tuning:
```python
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

# 1. Load model and tokenizer
model     = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_418M")
tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")
model.to("cpu")

# 2. Prepare input
text = "Machine translation is a core NLP task."
tokenizer.src_lang = "en"
encoded = tokenizer(text, return_tensors="pt")

# 3. Generate German translation
generated_tokens = model.generate(
    **encoded,
    forced_bos_token_id=tokenizer.get_lang_id("de"),
    max_length=50
)
print("German:", tokenizer.decode(generated_tokens[0], skip_special_tokens=True))
```
### Output:
```text
German: Mechanische Übersetzung ist eine Kern-NLP-Task.
```
## 9.3 (Optional) Fine-Tuning on a Toy Parallel Corpus
Fine-tune a T5-small model on a handful of English–French sentence pairs:
```python
from datasets import Dataset
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments

# 1. Prepare tiny parallel dataset
data = {
    "en": ["Hello world.", "How are you?"],
    "fr": ["Bonjour le monde.", "Comment ça va ?"]
}
ds = Dataset.from_dict(data)

# 2. Tokenize
tokenizer = T5Tokenizer.from_pretrained("t5-small")
def preprocess(batch):
    inputs  = tokenizer(batch["en"],  truncation=True, padding="max_length", max_length=32)
    targets = tokenizer(batch["fr"], truncation=True, padding="max_length", max_length=32)
    inputs["labels"] = targets["input_ids"]
    return inputs

tok_ds = ds.map(preprocess, batched=True)
tok_ds.set_format(type="torch", columns=["input_ids","attention_mask","labels"])

# 3. Training setup (CPU, 1 epoch)
model = T5ForConditionalGeneration.from_pretrained("t5-small")
args  = TrainingArguments(
    output_dir="./t5-finetune",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_steps=5,
    no_cuda=True
)
trainer = Trainer(model=model, args=args, train_dataset=tok_ds)

# 4. Fine-tune
trainer.train()

```
### Output:
```text
TrainOutput(global_step=1, training_loss=11.65872859954834, metrics={'train_runtime': 1.9263, 'train_samples_per_second': 1.038, 'train_steps_per_second': 0.519, 'total_flos': 16917725184.0, 'train_loss': 11.65872859954834, 'epoch': 1.0})
```
## 9.4 Evaluation with BLEU
Compute BLEU score on a small test set using SacreBLEU:
```python
# 1. Install sacrebleu into this notebook’s environment (run once per kernel)
%pip install --quiet sacrebleu

# 2. Imports
from sacrebleu import corpus_bleu

# 3. Example hypotheses and references
hypotheses = [
    "Bonjour le monde.",
    "Comment ça va ?"
]
# sacreBLEU expects a list of reference lists (one sub-list per reference set)
references = [
    ["Bonjour le monde.", "Comment allez-vous ?"]  # same order as hypotheses
]

# 4. Compute corpus-level BLEU
bleu = corpus_bleu(hypotheses, references)
print(f"BLEU score = {bleu.score:.2f}")
```
### Output:
```text
BLEU score = 55.33
```
