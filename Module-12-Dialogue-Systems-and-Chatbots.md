# Module 12: Dialogue Systems & Chatbots

This module demonstrates how to build simple conversational agents using rule‐based, retrieval‐based, and generative approaches.

---

## 12.1 Rule-Based Chatbot with Pattern Matching

A simple “Eliza-style” bot that responds to keywords using regex templates:
```python
import re
from random import choice

patterns = [
    (r'hi|hello', ["Hello!", "Hi there!", "Greetings!"]),
    (r'how are you', ["I'm a bot, but I'm doing fine!", "All good here!"]),
    (r'(.*) your name', ["I am ChatBot.", "They call me ChatBot."]),
    (r'bye|exit', ["Goodbye!", "See you later!"]),
]

def rule_based_chat():
    # Note: straight quotes around 'exit'
    print("ChatBot: Hello! Type 'exit' to quit.")
    while True:
        user = input("You: ").lower()
        if re.search(r'bye|exit', user):
            print("ChatBot:", choice(["Goodbye!", "Talk to you later!"]))
            break
        for pattern, responses in patterns:
            if re.search(pattern, user):
                print("ChatBot:", choice(responses))
                break
        else:
            print("ChatBot: Sorry, I don't understand.")

```
### Call the chat function in a new cell:
```python
rule_based_chat()
```

After running that cell, you’ll see:

```text
ChatBot: Hello! Type 'exit' to quit.
You: 

```
At the You: prompt click into the input box, type your message (e.g. hello), and press Enter. The bot will respond, and you keep typing until you enter exit.



### Output:
```text
ChatBot: Hello! Type 'exit' to quit.
You:  Hi
ChatBot: Hello!
You:  Would you like me to give you a name?
ChatBot: Sorry, I don't understand.
You:  exit
ChatBot: Talk to you later!
```

## 12.2 Retrieval-Based Chatbot with TF–IDF
Retrieve the most similar canned response from a small corpus:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Predefined Q&A pairs
qa_pairs = [
    ("hello", "Hello! How can I help you today?"),
    ("what is your name", "I am ChatBot."),
    ("how do you work", "I use NLP techniques to respond."),
    ("bye", "Goodbye! Have a great day."),
]

questions, answers = zip(*qa_pairs)
vectorizer = TfidfVectorizer().fit(questions)
q_vecs = vectorizer.transform(questions)

def retrieve_chatbot(query):
    q = vectorizer.transform([query])
    sims = cosine_similarity(q, q_vecs)[0]
    idx  = sims.argmax()
    return answers[idx]

# Demo
for prompt in ["hello", "tell me your name", "how are you", "Would you like me to give you a new name", "bye"]:
    print("You:", prompt)
    print("Bot:", retrieve_chatbot(prompt), "\n")

```
### Output:
```text
You: hello
Bot: Hello! How can I help you today? 

You: tell me your name
Bot: I am ChatBot. 

You: how are you
Bot: I use NLP techniques to respond. 

You: Would you like me to give you a new name
Bot: I use NLP techniques to respond. 

You: bye
Bot: Goodbye! Have a great day. 

```
## 12.3 Generative Chatbot with DialoGPT
Leverage a pretrained transformer for free-form conversation:
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model     = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

def generative_chatbot():
    print("DialoGPT: Hello! Type 'exit' to quit.")
    chat_history_ids = None
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit","bye"]:
            print("DialoGPT: Goodbye!")
            break
        new_input_ids = tokenizer.encode(user_input + tokenizer.eos_token, return_tensors='pt')
        bot_input_ids = new_input_ids if chat_history_ids is None else \
            torch.cat([chat_history_ids, new_input_ids], dim=-1)
        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id
        )
        response = tokenizer.decode(
            chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        print("DialoGPT:", response)

# Uncomment to try it:
# generative_chatbot()

```
![image](https://github.com/user-attachments/assets/dc886150-7cf1-43af-a496-62754f1a2aba)

## 12.4 Evaluation of Chatbots

Basic metrics for conversational agents:

- **BLEU** between bot responses and reference replies (for retrieval/generative systems).  
- **Perplexity** of the dialogue model on held-out prompts.  
- **Human evaluation**: fluency, relevance, coherence.  
```python
# 1. Install sacrebleu (once per kernel)
%pip install --quiet sacrebleu

# 2. Compute sentence‐level BLEU
from sacrebleu import sentence_bleu

reference  = "Hello! How can I help you today?"
hypothesis = "Hi! What can I do for you?"

bleu = sentence_bleu(hypothesis, [reference])
print(f"BLEU = {bleu.score:.2f}")

```
### Output:
```text
BLEU = 11.99
```
