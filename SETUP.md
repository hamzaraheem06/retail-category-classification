## Setup Instructions

1. **Clone & Navigate**

`cd Product-Category-Classification `

2. **Install Dependencies**

_Ensure you have Python 3.8+ installed.
bash_

`pip install -r requirements.txt`

3. **Add Data**  
   Place your train.csv file inside the data/ directory.

4. **Train Models**  
   Run the training script to preprocess data and save the 5 different pipelines into the models/ directory.

`python src/train.py`  
_Note: This step cleans the text (removing HTML, stopwords, punctuation), trains the models, and saves them as .pkl files._

5. **Run the Web App**  
   Start the Flask development server.
   bash

`python app/app.py`

6. **Access the UI**  
   Open your browser and navigate to http://127.0.0.1:5000. _Select a model pipeline, enter a product title and description, and click predict_!
