import string
import warnings
from bs4 import BeautifulSoup
from bs4 import MarkupResemblesLocatorWarning
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Suppress BeautifulSoup URL warning
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

# Ensure NLTK resources are downloaded
try:
    STOP_WORDS = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))

def remove_html_tags(text):
    if not isinstance(text, str):
        return ""
    soup = BeautifulSoup(text, 'html.parser')
    return soup.get_text()

def remove_punctuation(text):
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)

def remove_stop_words(text):
    words = word_tokenize(text)
    return " ".join([w for w in words if w.lower() not in STOP_WORDS])

def clean_text(text):
    """Master preprocessing function for a single string input."""
    if not isinstance(text, str):
        return ""
    text = remove_html_tags(text)
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_stop_words(text)
    return text.strip()