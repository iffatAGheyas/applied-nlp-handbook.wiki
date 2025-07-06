# Module 11: Question Answering & Reading Comprehension

This module covers extractive QA—finding exact spans in a context—and end-to-end reading comprehension pipelines.

---

## 11.1 Extractive QA with a Pretrained Pipeline

Leverage a distilled BERT model fine-tuned on SQuAD v1 for quick QA:
```python
from transformers import pipeline

# 1. Load a CPU‐friendly QA pipeline
qa = pipeline(
    "question-answering",
    model="distilbert-base-uncased-distilled-squad",
    tokenizer="distilbert-base-uncased-distilled-squad",
    device=-1
)

# 2. Define context and question
context = (
    "Natural Language Processing (NLP) is a field that combines linguistics, "
    "computer science, and machine learning to understand and generate human language."
)
question = "What three fields does NLP combine?"

# 3. Run QA
result = qa(question=question, context=context)
print(result)
```
### Output:
```text
{'score': 0.9760432839393616, 'start': 59, 'end': 110, 'answer': 'linguistics, computer science, and machine learning'}

```
## answer  
This is the text span extracted by the model as the best answer:

> “linguistics, computer science, and machine learning”

**score**  
A confidence score (between 0 and 1) indicating how sure the model is that this span answers the question.  
- Here it’s **0.976** (97.6% confident).

**start / end**  
Character‐index offsets into the input passage indicating exactly where the answer was found.  
- **start = 59** means the answer begins at the 59th character.  
- **end = 110** means it ends just before the 110th character.

---

### Putting it together  
When you run the question-answering pipeline on a passage like:

> “Natural Language Processing (NLP) is a field at the intersection of linguistics, computer science, and artificial intelligence…”

and ask, for example, “Which disciplines intersect in NLP?”, the model returns that dictionary—showing it believes with very high confidence (score = 0.976) that the answer is “linguistics, computer science, and machine learning” (spanning characters 59–110 of the context).  
