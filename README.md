# NLP Spam Message Classifier using PyTorch

## Project Overview
This project uses Natural Language Processing (NLP) and a Deep Learning Neural Network to classify SMS messages as Spam or Ham (Not Spam).

## Technologies Used
- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- TF-IDF Vectorization

## Implementation
1. Loaded and explored the SMS Spam Collection dataset.
2. Converted text labels into numerical values.
3. Split the dataset into training, validation, and testing sets.
4. Applied TF-IDF vectorization.
5. Converted text features into PyTorch tensors.
6. Built a multi-layer neural network using:
   - Linear layers
   - ReLU activation
   - Batch Normalization
   - Dropout
   - Sigmoid output
7. Trained the model using Adam optimizer and Binary Cross Entropy loss.
8. Implemented early stopping.
9. Plotted training and validation loss and accuracy.
10. Evaluated performance on unseen test data.
11. Tested custom SMS messages and generated confidence scores.

## Project Files
- `NLP_Spam_Classifier.ipynb` – Complete implementation.
- `SMSSpamCollection` – Dataset.
- `spam_classifier.pth` – Saved PyTorch model weights.
- `tfidf_vectorizer.joblib` – Saved TF-IDF vectorizer.
- `requirements.txt` – Required Python libraries.

## How to Run
1. Install dependencies using `pip install -r requirements.txt`.
2. Open `NLP_Spam_Classifier.ipynb` in Jupyter Notebook.
3. Run the notebook cells sequentially.

## Output
The model predicts whether an SMS message is Spam or Ham and provides a prediction confidence score.

## Author
Subhrajyoti Layek