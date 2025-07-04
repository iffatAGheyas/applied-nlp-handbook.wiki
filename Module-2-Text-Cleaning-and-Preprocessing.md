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