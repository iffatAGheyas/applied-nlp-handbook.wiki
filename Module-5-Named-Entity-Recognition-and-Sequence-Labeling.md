# Module 5: Named Entity Recognition & Sequence Labeling

This module covers methods for identifying and labeling named entities (e.g. persons, locations, organizations) in text and more general sequence‐labeling tasks.

---

## 5.1 spaCy Pretrained NER

Use spaCy’s small English model to extract entities out of the box:
```python
import spacy

# 1. Load the spaCy model (install with: pip install spacy && python -m spacy download en_core_web_sm)
nlp = spacy.load('en_core_web_sm')

# 2. Process text
text = "Apple is looking at buying U.K. startup for $1 billion"
doc  = nlp(text)

# 3. Print detected entities
for ent in doc.ents:
    print(ent.text, ent.label_)
```
### Output:
```text
Apple ORG
U.K. GPE
$1 billion MONEY
```