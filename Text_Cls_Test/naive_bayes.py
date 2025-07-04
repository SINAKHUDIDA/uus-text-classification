import math
from collections import defaultdict, Counter

def TRAIN_NAIVE_BAYES(D, C, alpha):
    """
    Trains a Naive Bayes classifier using add-alpha smoothing.
    
    Parameters:
    D: List of (document, class) tuples
    C: List of classes
    alpha: Smoothing parameter alpha
    
    Returns:
    logprior: Dictionary of log prior probabilities for each class
    loglikelihood: Dictionary of log likelihoods for each word in each class
    V: Set of all unique words (vocabulary)
    """
    N_doc = len(D)
    logprior = {}
    loglikelihood = {}
    bigdoc = defaultdict(list)
    word_count = defaultdict(Counter)
    V = set()
    
    # Count documents per class
    doc_count = Counter([cls for doc, cls in D])
    
    for c in C:
        logprior[c] = math.log(doc_count[c] / N_doc)
    
    # Build big document and vocabulary for each class
    for doc, cls in D:
        words = doc.split()
        bigdoc[cls].extend(words)
        V.update(words)
    
    V_size = len(V)
    
    # Count occurrences of each word in each class
    for c in C:
        word_count[c] = Counter(bigdoc[c])
        total_words_in_class = sum(word_count[c].values())
        
        loglikelihood[c] = {}
        for word in V:
            loglikelihood[c][word] = math.log((word_count[c][word] + alpha) / (total_words_in_class + alpha * V_size))
    
    return logprior, loglikelihood, V
# Testing function 
def TEST_NAIVE_BAYES(testdoc, logprior, loglikelihood, C, V):
    """
    Tests a Naive Bayes classifier on a new document.
    
    Parameters:
    testdoc: The document to classify
    logprior: Dictionary of log prior probabilities for each class
    loglikelihood: Dictionary of log likelihoods for each word in each class
    C: List of classes
    V: Set of all unique words (vocabulary)
    
    Returns:
    best_class: The class with the highest probability
    """
    words = testdoc.split()
    sum_prob = {}
    
    for c in C:
        sum_prob[c] = logprior[c]
        for word in words:
            if word in V:
                sum_prob[c] += loglikelihood[c].get(word, math.log(1 / (len(V) + 1)))  # Handle unseen words
    
    best_class = max(sum_prob, key=sum_prob.get)
    return best_class
# Example usage
D = [
    ("I love this movie", "positive"),
    ("This film is great", "positive"),
    ("I hate this movie", "negative"),
    ("This film is boring", "negative")
]
C = ["positive", "negative"]
alpha = 1.0  # You can adjust the smoothing parameter as needed

logprior, loglikelihood, V = TRAIN_NAIVE_BAYES(D, C, alpha)
testdoc = "This movie is "
predicted_class = TEST_NAIVE_BAYES(testdoc, logprior, loglikelihood, C, V)
print(f"The predicted class for the document '{testdoc}' is '{predicted_class}'")
