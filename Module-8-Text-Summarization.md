# Module 8: Text Summarization (Extractive & Abstractive)

This module covers two main approaches to summarization:

1. **Extractive Summarization**: select and concatenate key sentences (e.g. TextRank)  
2. **Abstractive Summarization**: generate new summaries with sequence-to-sequence models (e.g. BART/T5)  
3. **Evaluation**: measure quality with ROUGE

---

## 8.1 Extractive Summarization with TextRank
```python
# 1. Install sumy into this notebook’s environment (run once per kernel)
%pip install --quiet sumy

# 2. Imports
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

# 3. Sample document
doc = """
Natural Language Processing (NLP) is a field at the intersection of linguistics, computer science, 
and artificial intelligence. It enables machines to understand human language. 
Applications include machine translation, sentiment analysis, summarization, and more.
Recent advances in deep learning have dramatically improved performance across many tasks.
Yet challenges remain in low-resource languages, commonsense reasoning, and bias mitigation.
"""

# 4. Parse and summarize
parser     = PlaintextParser.from_string(doc, Tokenizer("english"))
summarizer = TextRankSummarizer()
summary    = summarizer(parser.document, sentences_count=2)

# 5. Print summary
print("Summary:")
for sentence in summary:
    print(f" - {sentence}")

```
### Output:
```text
Summary:
 - Natural Language Processing (NLP) is a field at the intersection of linguistics, computer science, and artificial intelligence.
 - Yet challenges remain in low-resource languages, commonsense reasoning, and bias mitigation.
```

## 8.2 Abstractive Summarization with Transformers
```python
# summarization_pipeline_demo.ipynb

# 1. Install transformers if needed (run once per kernel)
# %pip install --quiet transformers

from transformers import pipeline

# 2. Define your document to summarise
doc = """
Natural Language Processing (NLP) is a field at the intersection of linguistics, computer science, 
and artificial intelligence. It enables machines to understand human language. 
Applications include machine translation, sentiment analysis, summarization, and more.
Recent advances in deep learning have dramatically improved performance across many tasks.
Yet challenges remain in low-resource languages, commonsense reasoning, and bias mitigation.
"""

# 3. Load a small BART model for CPU
summarizer = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    tokenizer="sshleifer/distilbart-cnn-12-6",
    device=-1  # CPU
)

# 4. Prepare a longer document (e.g., by repeating)
long_doc = doc * 3  # just to exceed the model's typical input length

# 5. Run summarization
result = summarizer(
    long_doc,
    max_length=50,
    min_length=20,
    do_sample=False
)

# 6. Print the summary
print("Summary:")
print(result[0]['summary_text'])
```
### Output:
```text
Summary:
 Recent advances in deep learning have dramatically improved performance across many tasks . Yet challenges remain in low-resource languages, commonsense reasoning, and bias mitigation .

```
