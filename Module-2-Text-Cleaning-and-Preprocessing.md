# Module 2: Text Cleaning & Preprocessing

This module prepares raw text for modeling by cleaning noise, normalizing characters, and splitting into tokens.

---

## 2.1 Unicode Normalization & Lowercasing

Normalize text to a canonical Unicode form and convert to lowercase:
```python
import unicodedata

def normalize_unicode(text: str) -> str:
    # NFC: canonical decomposition + composition
    return unicodedata.normalize('NFC', text)

def lowercase(text: str) -> str:
    return text.lower()

# Demo
raw = "Café — HELLO World! 𝒜𝓁𝓅𝒽𝒶"
step1 = normalize_unicode(raw)
step2 = lowercase(step1)
print(step2)
# → "café — hello world! 𝒜𝓁𝓅𝒽𝒶"
```
### Output:
```text
café — hello world! 𝒜𝓁𝓅𝒽𝒶
```
## 2.2 Removing HTML, URLs & Emails
Strip HTML tags, hyperlinks, and email addresses:
```python
import re

def remove_html(text: str) -> str:
    return re.sub(r'<[^>]+>', ' ', text)

def remove_urls_and_emails(text: str) -> str:
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)      # URLs
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)              # Emails
    return text

# Demo
raw = "<p>Contact: user@example.com or visit https://example.com!</p>"
clean = remove_urls_and_emails(remove_html(raw))
print(clean)
# → " Contact:  or visit  ! "
```
### Output
```text
Contact:   or visit
```

2.3 Stripping Punctuation, Digits & Special Characters
Remove non-alphanumeric characters and optionally digits:
```python
def strip_punct_digits(text: str, remove_digits: bool = True) -> str:
    if remove_digits:
        pattern = r'[^A-Za-z\s]'
    else:
        pattern = r'[^\w\s]'
    return re.sub(pattern, ' ', text)

# Demo
raw = "Call me at (555) 123-4567!"
print(strip_punct_digits(raw))
# → "Call me at     "
```
### Output:
```text
Call me at 
```
## 2.4 Collapsing Whitespace
Merge multiple spaces/tabs/newlines into single spaces, then trim:
```python
def collapse_whitespace(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()

# Demo
raw = "This   is \n\t an   example."
print(collapse_whitespace(raw))
# → "This is an example."

```
### Output:
```text
This is an example.
```

## 2.5 Tokenization
Split cleaned text into tokens using regex or off-the-shelf tokenizers.

### 2.5.1 Regex-Based Tokenizer
```python
import re

def regex_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)

# Demo
text = "Hello, NLP world! Let's tokenize."
print(regex_tokenize(text))
# → ['Hello', ',', 'NLP', 'world', '!', 'Let', 's', 'tokenize', '.']
```
### Output:
```text
['Hello', ',', 'NLP', 'world', '!', 'Let', "'", 's', 'tokenize', '.']
```
### 2.5.2 NLTK Tokenizer
```python
import nltk
from nltk.tokenize import word_tokenize

nltk.download('punkt')
print(word_tokenize("Dr. Smith isn't here."))
# → ['Dr.', 'Smith', 'is', "n't", 'here', '.']
```
### Output:
```text
['Dr.', 'Smith', 'is', "n't", 'here', '.']
```
## 2.6 Stop-Word Removal & Filtering
Remove high-frequency “stop” words and short tokens:
```python
from nltk.corpus import stopwords

nltk.download('stopwords')
STOP = set(stopwords.words('english'))

def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOP and len(t) > 1]

# Demo
tokens = regex_tokenize("this is an example showing the removal of stop words")
print(remove_stopwords(tokens))
# → ['example', 'showing', 'removal', 'stop', 'words']
```
### Output:
```text
['example', 'showing', 'removal', 'stop', 'words']
```
## 2.7 Full Preprocessing Pipeline
Combine all steps into one reusable function:
```python
# text_preprocessing_full_demo.ipynb

import re
import string
import unicodedata
import nltk

# 1. Download NLTK stopwords (run once per environment)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# 2. Global stopword set
STOPWORDS = set(stopwords.words('english'))

# 3. Preprocessing helper functions

def normalize_unicode(text: str) -> str:
    """Normalize unicode characters to their canonical form."""
    return unicodedata.normalize('NFKC', text)

def lowercase(text: str) -> str:
    """Lowercase all characters."""
    return text.lower()

def remove_html(text: str) -> str:
    """Strip HTML tags."""
    return re.sub(r'<[^>]+>', ' ', text)

def remove_urls_and_emails(text: str) -> str:
    """Remove URLs and email addresses."""
    text = re.sub(r'https?://\S+', ' ', text)     # URLs
    text = re.sub(r'\S+@\S+', ' ', text)          # emails
    return text

def strip_punct_digits(text: str) -> str:
    """Remove all punctuation and digits."""
    translator = str.maketrans('', '', string.punctuation + string.digits)
    return text.translate(translator)

def collapse_whitespace(text: str) -> str:
    """Collapse multiple whitespace into a single space, and trim."""
    return re.sub(r'\s+', ' ', text).strip()

def regex_tokenize(text: str) -> list[str]:
    """Simple regex tokenizer: extract alphanumeric word tokens."""
    return re.findall(r'\w+', text)

def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop tokens found in the English stopword list."""
    return [t for t in tokens if t not in STOPWORDS]

def preprocess(text: str) -> list[str]:
    """
    Full pipeline:
      1. Unicode normalisation
      2. Lowercasing
      3. HTML stripping
      4. URL & email removal
      5. Punctuation & digit removal
      6. Whitespace collapsing
      7. Regex tokenization
      8. Stopword removal
    """
    text = normalize_unicode(text)
    text = lowercase(text)
    text = remove_html(text)
    text = remove_urls_and_emails(text)
    text = strip_punct_digits(text)
    text = collapse_whitespace(text)
    tokens = regex_tokenize(text)
    tokens = remove_stopwords(tokens)
    return tokens

# --- Demo ---
if __name__ == "__main__":
    raw = "<div>Hello World! Visit https://ex.com.</div>"
    print("Raw input:")
    print(raw)
    print("\nAfter preprocessing:")
    print(preprocess(raw))
    # Expected output → ['hello', 'world', 'visit']

```
### Output:
```text
Raw input:
<div>Hello World! Visit [https://ex.com.</div](https://ex.com.%3C/div)>

After preprocessing:
['hello', 'world', 'visit']
```