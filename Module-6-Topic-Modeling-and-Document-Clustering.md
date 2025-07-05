# Module 6: Topic Modeling & Document Clustering

This module shows how to discover latent topics in a collection of documents and how to cluster documents based on their content.

---

## 6.1 Topic Modeling with LDA (gensim)

Latent Dirichlet Allocation (LDA) is a generative probabilistic model that represents each document as a mixture of topics, and each topic as a distribution over words.
```python
import gensim
from gensim import corpora
from pprint import pprint

# 1. Toy corpus
docs = [
    "Human machine interface for lab abc computer applications",
    "A survey of user opinion of computer system response time",
    "EPS user interface management system",
    "System and human system engineering testing of EPS",
    "Relation of user-perceived response time to error measurement",
    "The generation of random binary unordered trees",
    "The intersection graph of paths in trees",
    "Graph minors IV Width of trees and well quasi ordering",
    "Graph minors A survey",
]

# 2. Preprocess: simple tokenization & lowercasing
texts = [[w.lower() for w in doc.split()] for doc in docs]

# 3. Build dictionary & corpus
dictionary = corpora.Dictionary(texts)
corpus_bow = [dictionary.doc2bow(text) for text in texts]

# 4. Train LDA model: 2 topics
lda = gensim.models.LdaModel(
    corpus=corpus_bow,
    id2word=dictionary,
    num_topics=2,
    random_state=42,
    passes=10
)

# 5. Print topics
pprint(lda.print_topics(num_words=5))
```
### Output:
```text
[(0,
  '0.070*"graph" + 0.051*"trees" + 0.049*"minors" + 0.049*"of" + '
  '0.031*"interface"'),
 (1,
  '0.094*"of" + 0.076*"system" + 0.042*"response" + 0.042*"time" + '
  '0.042*"user"')]
```
The `lda.print_topics()` output shows two topics, each represented by its top words and their weights (i.e., the probability of that word in the topic):

- **Topic 0**  
  - **Top terms**: `graph` (0.070), `trees` (0.051), `minors` (0.049), `of` (0.049), `interface` (0.031)  
  - **Interpretation**: This topic clusters documents about graph-theoretic concepts and tree structures (e.g., “Graph minors”, “trees”), with “interface” pulled in from phrases like “interface of EPS”.

- **Topic 1**  
  - **Top terms**: `of` (0.094), `system` (0.076), `response` (0.042), `time` (0.042), `user` (0.042)  
  - **Interpretation**: This topic centers on system performance and user-centric discussions (e.g., “system response time”, “user opinion”).

> **Note:** The high weight on the stop-word “of” indicates that stop-word removal can help produce cleaner, more coherent topics.  


## 6.2 Interactive Topic Visualization (pyLDAvis)
Visualize topic–word distributions and inter-topic distances.

![image](https://github.com/user-attachments/assets/4364a09b-ae37-41c4-97f9-b29fc73fe007)

## Interpreting the pyLDAvis Visualization

When we run the LDA visualization code, we’ll see three coordinated views:

### 1. Intertopic Distance Map
<p align="center"> <img src="images/module6_2_pyldavis_intertopic.png" alt="Intertopic Distance Map" width="400"/> </p>  
Each circle represents a topic; the number inside is the topic ID.

- Distance between circles (via multidimensional scaling) approximates how dissimilar the topics are. Topics that overlap or lie close together share many words; distant circles are more distinct.  
- Circle size reflects the overall prevalence of that topic in the corpus (larger → more frequent).

### 2. Top-Terms Bar Chart
<p align="center"> <img src="images/module6_2_pyldavis_terms.png" alt="Top Terms for Topic 2" width="400"/> </p>  
This panel shows the Top-30 most “relevant” terms for the selected topic (here, Topic 2).

- **Blue bars** = overall term frequency in the entire corpus.  
- **Red bars** = estimated term frequency within the selected topic.  

We can adjust the λ slider (relevance metric) between pure frequency (λ=0) and topic-specific lift (λ=1):

> At λ=0.33 (the default), relevance = 0.33·P(w | t) + 0.67·[P(w | t)/P(w)].

Terms at the top combine both high corpus frequency and strong topical association.

### 3. Marginal Topic Distribution
<p align="center"> <img src="images/module6_2_pyldavis_marginal.png" alt="Marginal Topic Distribution" width="200"/> </p>  
In the lower-left, we’ll see a small bubble legend showing what circle-sizes (2%, 5%, 10%) correspond to in terms of overall token share.

---

**Putting it all together:**

- Use the Intertopic Map to judge which topics are close or far apart.  
- Use the Bar Chart to examine which words define each topic (and play with λ to balance frequency vs uniqueness).  
- The Marginal Distribution reminds us how common each topic is across the entire corpus.

This interactive view helps us explore our LDA model, spot overlapping topics, and identify their most characteristic words.  
