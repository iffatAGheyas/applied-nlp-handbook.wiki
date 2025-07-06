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

## 11.2 Retrieval + QA Pipeline
Combine a retriever (BM25) with the QA model for large-document QA:
```python
# bm25_qa_pipeline_demo.ipynb

# 1. (Re-)install transformers if needed (once per kernel)
# %pip install --quiet transformers

from transformers import pipeline
import math
from collections import Counter

# 2. Sample documents
docs = [
    "NLP uses statistical and neural methods to process language.",
    "Transformers are state-of-the-art for many NLP tasks.",
    "QA models predict answer spans in a given context."
]

# 3. Pure-Python BM25 setup
tokenized_docs = [doc.lower().split() for doc in docs]
N = len(tokenized_docs)
df = Counter(term for doc in tokenized_docs for term in set(doc))
idf = {term: math.log((N - df_t + 0.5) / (df_t + 0.5) + 1)
       for term, df_t in df.items()}
avgdl = sum(len(doc) for doc in tokenized_docs) / N

def bm25_score(query_tokens, k1=1.5, b=0.75):
    scores = []
    for doc in tokenized_docs:
        doc_len = len(doc)
        score = 0.0
        freqs = Counter(doc)
        for term in query_tokens:
            if term not in freqs:
                continue
            freq = freqs[term]
            num = freq * (k1 + 1)
            den = freq + k1 * (1 - b + b * doc_len / avgdl)
            score += idf.get(term, 0.0) * num / den
        scores.append(score)
    return scores

def retrieve_bm25(query, top_k=2):
    q_tokens = query.lower().split()
    scores = bm25_score(q_tokens)
    best = sorted(range(N), key=lambda i: scores[i], reverse=True)[:top_k]
    return best, scores

# 4. QA pipeline
qa = pipeline(
    "question-answering",
    model="distilbert-base-uncased-distilled-squad",
    tokenizer="distilbert-base-uncased-distilled-squad",
    device=-1
)

# 5. Combined retrieval + QA
def retrieve_and_answer(question, top_k=2):
    best_idxs, scores = retrieve_bm25(question, top_k=top_k)
    answers = []
    for idx in best_idxs:
        ans = qa(question=question, context=docs[idx])
        answers.append({
            "doc_index": idx,
            "context": docs[idx],
            "bm25_score": scores[idx],
            "answer": ans["answer"],
            "qa_score": ans["score"]
        })
    return answers

# 6. Demo
question = "What do QA models predict?"
results = retrieve_and_answer(question, top_k=2)
for res in results:
    print(f"Document #{res['doc_index']} (BM25={res['bm25_score']:.2f}):")
    print(f"  Context: {res['context']}")
    print(f"  → Answer: {res['answer']} (QA score={res['qa_score']:.3f})\n")

```
### Output:
```text
Document #2 (BM25=1.89):
  Context: QA models predict answer spans in a given context.
  → Answer: answer spans (QA score=0.956)

Document #0 (BM25=0.00):
  Context: NLP uses statistical and neural methods to process language.
  → Answer: language (QA score=0.540)

```
## 11.3 Fine-tuning on a Toy QA Dataset
Fine-tune a small BERT-base model on two example QA pairs:
```python
# qa_finetune_fixed.ipynb

from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForQuestionAnswering,
    Trainer, TrainingArguments
)

# 1. Tiny SQuAD-style dataset
data = {
    "id":      ["1","2"],
    "context": [
        "SpaCy is an open-source library for advanced NLP.",
        "Gensim implements topic modeling and word vectors."
    ],
    "question": [
        "What is spaCy?",
        "What does Gensim implement?"
    ],
    "answers": [
        {"text": ["an open-source library for advanced NLP"], "answer_start": [10]},
        {"text": ["topic modeling and word vectors"],    "answer_start": [22]}
    ]
}
ds = Dataset.from_dict(data)

# 2. Tokenizer & feature prep
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def preprocess(batch):
    enc = tokenizer(
        batch["question"],
        batch["context"],
        truncation="only_second",
        padding="max_length",
        max_length=128
    )
    starts, ends = [], []
    for i, ans in enumerate(batch["answers"]):
        # char_to_token may return None if answer is truncated; handle that
        start = enc.char_to_token(i, ans["answer_start"][0])
        end   = enc.char_to_token(
            i,
            ans["answer_start"][0] + len(ans["text"][0]) - 1
        )
        # fallback to CLS token if something went wrong
        if start is None: start = tokenizer.cls_token_id
        if end   is None: end   = tokenizer.cls_token_id
        starts.append(start)
        ends.append(end)
    enc["start_positions"] = starts
    enc["end_positions"]   = ends
    return enc

# 3. Apply preprocessing
tok_ds = ds.map(
    preprocess,
    batched=True,
    remove_columns=["id", "question", "context", "answers"]
)

# 4. **Ensure both labels are included here**
tok_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "start_positions", "end_positions"]
)

# 5. Load model
model = AutoModelForQuestionAnswering.from_pretrained("bert-base-uncased")

# 6. Training arguments (use_cpu replaces deprecated no_cuda)
args = TrainingArguments(
    output_dir="./qa-finetune",
    num_train_epochs=1,
    per_device_train_batch_size=2,
    logging_steps=2,
    use_cpu=True
)

# 7. Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tok_ds
)

# 8. Train
trainer.train()

```
### Output:
```text
TrainOutput(global_step=1, training_loss=4.834149360656738, metrics={'train_runtime': 3.4114, 'train_samples_per_second': 0.586, 'train_steps_per_second': 0.293, 'total_flos': 130648378368.0, 'train_loss': 4.834149360656738, 'epoch': 1.0})

```

## 11.4 Evaluation Metrics: Exact Match & F1
Use the SQuAD metric to compute EM and F1 on the toy set:
```python
from evaluate import load

squad = load("squad")

# 1. Generate predictions
preds = []
for example in ds:
    qa_input = {
        "question": example["question"],
        "context":  example["context"]
    }
    out = qa(question=example["question"], context=example["context"])
    preds.append({
        "id": example["id"],
        "prediction_text": out["answer"]
    })

# 2. Prepare references
refs = [{"id": ex["id"], "answers": ex["answers"]} for ex in ds]

# 3. Compute metrics
results = squad.compute(predictions=preds, references=refs)
print(f"Exact Match = {results['exact_match']:.2f}, F1 = {results['f1']:.2f}")

```
### Output:
```text
Exact Match = 100.00, F1 = 100.00

```