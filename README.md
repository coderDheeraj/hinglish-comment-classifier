# Hinglish Comment Classifier

A small project for classifying Hinglish YouTube comments as Negative, Neutral, or Positive. It uses Hindi written in Roman script mixed with English, like "Bhai kya video banaya hai, maza aa gaya".

## Data

The data comes from [Hinglish YouTube Sentiments](https://huggingface.co/datasets/shae2977/hinglish-youtube-sentiments-dataset), which has 3,190 labeled comments from 23 videos. After removing duplicate comments, 3,181 are used.

The splits are by video, so comments from one video cannot appear in both training and test data. The test set has 856 comments from 7 unseen videos. Its class balance is uneven, so macro F1 is reported along with accuracy.

## Baseline result

| Model | Test macro F1 | Accuracy |
|---|---:|---:|
| Word and character TF-IDF with Logistic Regression | 0.629 | 0.678 |

Character n-grams help with spelling variations such as nahi, nhi, and nahin.

![Confusion matrix](reports/confusion_baseline.png)

The baseline's incorrect predictions are in `reports/baseline_errors.csv`. It can miss sarcasm, mixed opinions, and comments where the sentiment is about the movie rather than the creator.

## Run it

Install the requirements and start the demo:

```bash
pip install -r requirements.txt
python app.py
```

The demo uses the saved TF-IDF model. To recreate it and the error report:

```bash
python src/prepare.py
python src/baseline.py
python src/errors.py
```

`prepare.py` downloads the source data if `data/comments.csv` is missing. The optional MuRIL fine-tuning script is in `src/finetune.py`; it downloads the pretrained model and takes considerably more time than the baseline.
