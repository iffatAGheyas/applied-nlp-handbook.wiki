# Module 1: Linguistic & Computational Foundations

This module introduces the basic linguistic units and the simplest computational models for processing text.

---

## 1.1 Morphology: Stems & Affixes

Morphology studies how words are built from **stems** (core lexical units) and **affixes** (prefixes, suffixes). Normalizing words to stems or lemmas simplifies many NLP tasks.

### Rule‐Based Stemmer
```python
def simple_stemmer(word):
    """Strip common suffixes if word length remains ≥ 3."""
    for suffix in ('ing','ly','ed','ness','s'):
        if word.endswith(suffix) and len(word)-len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

words = ['running','happily','tested','kindness','cats','play']
for w in words:
    print(f"{w:10} → {simple_stemmer(w)}")
```
### Output:
![image](https://github.com/user-attachments/assets/08aa5a36-4cec-4a80-959b-d9120f68df40)

## NLTK Stemmer & Lemmatizer
```python
import nltk
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk import pos_tag, word_tokenize

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

words = ['running','happily','tested','kindness','cats','play']
porter = PorterStemmer()
snow  = SnowballStemmer('english')
lemmatizer = WordNetLemmatizer()

print("Word      Porter   Snowball  Lemma")
for w in words:
    lemma = lemmatizer.lemmatize(w, pos='v')
    print(f"{w:10}{porter.stem(w):10}{snow.stem(w):10}{lemma:10}")
```
### Output:
![image](https://github.com/user-attachments/assets/17c097e4-c79e-4476-b178-a230d5de24ec)

## 1.2 Tokenization: Regex & Rule-based Methods
Tokenization splits raw text into units (“tokens”) such as words, punctuation, URLs.

### Simple Regex Tokenizer
```python
import re

def simple_tokenize(text):
    return re.findall(r"\w+|[^\w\s]", text)

text = "Hello, NLP world! Let's tokenize: words, punctuation..."
print(simple_tokenize(text))

```
### Output:
```text
['Hello', ',', 'NLP', 'world', '!', 'Let', "'", 's', 'tokenize', ':', 'words', ',', 'punctuation', '.', '.', '.']

```

## Enhanced Regex for URLs & Contractions
```python
pattern = r"""
  https?://\S+            # URLs
  |@\w+                   # mentions
  |#\w+                   # hashtags
  |[A-Za-z]+(?:'[A-Za-z]+)?  # words with apostrophes
  |\d+(?:\.\d+)?          # numbers
  |[^\s\w]                # other characters
"""
tokenizer = re.compile(pattern, re.VERBOSE)
text = "Visit https://ex.com, it's #NLP @user!"
print(tokenizer.findall(text))
```