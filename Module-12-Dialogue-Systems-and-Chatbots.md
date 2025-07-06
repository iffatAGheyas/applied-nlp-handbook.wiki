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