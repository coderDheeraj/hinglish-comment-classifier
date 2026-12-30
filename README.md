# YouTube comments

Try the [live dashboard](https://hinglish-comment-classifier-7fjbgohhca3zhg358ao3hp.streamlit.app/).

Paste a video link and the app checks its public comments with the saved Hinglish model. It shows the sentiment split, repeated positive and negative comments, and common words and phrases.

The model was trained on Hinglish comments, so treat the results as a rough estimate. Replies are included by default. You can change the comment limit in the sidebar.

## Run

Enable YouTube Data API v3 and make an API key, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Paste the link and API key into the app. On Streamlit Community Cloud, add the key as `YOUTUBE_API_KEY` in the app's secrets:

```toml
YOUTUBE_API_KEY = "your-api-key"
```

Don't put the key in this repo.

## Model

The baseline is TF-IDF with Logistic Regression. Its macro F1 on the video-level test split is 0.629. The data and test errors are in `data/` and `reports/`.

To rebuild the baseline:

```bash
python src/prepare.py
python src/baseline.py
python src/errors.py
```

There is also an optional MuRIL fine-tuning script in `src/finetune.py`. It needs the extra packages in `requirements-transformer.txt`.
