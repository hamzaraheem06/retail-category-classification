import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin

class CustomCountVectorizer(BaseEstimator, TransformerMixin):
    """
    Custom implementation of CountVectorizer compatible with sklearn Pipelines.
    Outputs a sparse CSR matrix to prevent memory overflow.
    """
    def __init__(self):
        self.vocab = {}

    def fit(self, X, y=None):
        self.vocab = {}
        word_index_counter = 0
        
        for text in X:
            tokens = str(text).split()
            for token in tokens:
                if token not in self.vocab:
                    self.vocab[token] = word_index_counter
                    word_index_counter += 1
        return self

    def transform(self, X):
        indptr = [0]
        indices = []
        data = []
        
        for text in X:
            tokens = str(text).split()
            for token in tokens:
                if token in self.vocab:
                    indices.append(self.vocab[token])
                    data.append(1)
            indptr.append(len(indices))
            
        return sp.csr_matrix((data, indices, indptr), dtype=int)