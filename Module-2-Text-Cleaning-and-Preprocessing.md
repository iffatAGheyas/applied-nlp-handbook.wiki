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