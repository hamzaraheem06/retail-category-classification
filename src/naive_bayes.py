import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin

class CustomMultinomialNB(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.is_fitted = False

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, n_features))

        for i, c in enumerate(self.classes_):
            mask = (y == c)
            X_c = X[mask]
            n_samples_c = X_c.shape[0]

            if sp.issparse(X_c):
                feature_counts = np.asarray(X_c.sum(axis=0)).flatten()
                class_total_words = X_c.sum()
            else:
                feature_counts = X_c.sum(axis=0)
                class_total_words = X_c.sum()

            self.class_log_prior_[i] = np.log(n_samples_c / X.shape[0])
            self.feature_log_prob_[i] = np.log(
                (feature_counts + self.alpha) / (class_total_words + self.alpha * n_features)
            )

        self.is_fitted = True
        return self

    def predict(self, X):
        scores = self.score(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self.score(X)
        # Numerical stability
        scores = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def score(self, X):
        if sp.issparse(X):
            return X.dot(self.feature_log_prob_.T) + self.class_log_prior_
        return X @ self.feature_log_prob_.T + self.class_log_prior_