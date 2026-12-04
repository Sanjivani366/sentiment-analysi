import os
import pickle
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")

with open(VECTORIZER_PATH, "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Review Sentiment Analyzer</title>
  <style>
    :root {
      --bg-page: #121519;
      --bg-textarea: #e5e7eb;
      --border-textarea: #9ca3af;
      --text-main: #f3f4f6;
      --text-muted: #9ca3af;
      --text-eyebrow: #60a5fa;
      --text-input: #111827;
      --btn-bg: #2589e8;
      --btn-hover: #1d74c9;
      --pos-bg: rgba(16, 185, 129, 0.14);
      --pos-border: rgba(16, 185, 129, 0.45);
      --pos-text: #34d399;
      --neg-bg: rgba(239, 68, 68, 0.14);
      --neg-border: rgba(239, 68, 68, 0.45);
      --neg-text: #f87171;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    }

    body {
      min-height: 100vh;
      background-color: var(--bg-page);
      color: var(--text-main);
      padding: 48px 28px;
    }

    .container {
      width: 100%;
      max-width: 780px;
      margin: 0 auto;
    }

    .eyebrow {
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--text-eyebrow);
      margin-bottom: 14px;
    }

    h1 {
      font-size: 42px;
      font-weight: 700;
      line-height: 1.15;
      color: var(--text-main);
      margin-bottom: 12px;
    }

    .subtitle {
      font-size: 16px;
      color: var(--text-muted);
      line-height: 1.5;
      margin-bottom: 24px;
    }

    .field-label {
      display: block;
      font-size: 14px;
      font-weight: 600;
      color: #6b7280;
      margin-bottom: 10px;
    }

    textarea {
      width: 100%;
      min-height: 155px;
      resize: vertical;
      border-radius: 10px;
      border: 1px solid var(--border-textarea);
      background-color: var(--bg-textarea);
      color: var(--text-input);
      padding: 16px 18px;
      font-size: 16px;
      line-height: 1.5;
      transition: border-color 0.2s, box-shadow 0.2s, background-color 0.2s;
    }

    textarea:focus {
      outline: none;
      background-color: #f3f4f6;
      border-color: var(--btn-bg);
      box-shadow: 0 0 0 3px rgba(37, 137, 232, 0.28);
    }

    .actions {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-top: 20px;
    }

    .submit-btn {
      padding: 13px 24px;
      border: none;
      border-radius: 10px;
      background-color: var(--btn-bg);
      color: #ffffff;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 0.2s, transform 0.12s;
    }

    .submit-btn:hover {
      background-color: var(--btn-hover);
    }

    .submit-btn:active {
      transform: translateY(1px);
    }

    .clear-btn {
      padding: 13px 18px;
      border-radius: 10px;
      border: 1px solid #374151;
      background-color: transparent;
      color: var(--text-muted);
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 0.2s, color 0.2s;
    }

    .clear-btn:hover {
      background-color: rgba(255, 255, 255, 0.06);
      color: var(--text-main);
    }

    .result-card {
      margin-top: 28px;
      padding: 20px 22px;
      border-radius: 12px;
      border: 1px solid #2d333b;
      background-color: #181c22;
    }

    .result-card.positive {
      background-color: var(--pos-bg);
      border-color: var(--pos-border);
    }

    .result-card.negative {
      background-color: var(--neg-bg);
      border-color: var(--neg-border);
    }

    .result-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }

    .sentiment-label {
      font-size: 20px;
      font-weight: 700;
    }

    .positive .sentiment-label {
      color: var(--pos-text);
    }

    .negative .sentiment-label {
      color: var(--neg-text);
    }

    .confidence-pill {
      font-size: 13px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 999px;
      background-color: rgba(18, 21, 25, 0.7);
      color: var(--text-main);
    }

    .review-preview {
      font-size: 14px;
      color: #d1d5db;
      line-height: 1.5;
      word-break: break-word;
    }

    .error-msg {
      margin-top: 18px;
      padding: 12px 16px;
      border-radius: 10px;
      background-color: var(--neg-bg);
      border: 1px solid var(--neg-border);
      color: var(--neg-text);
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="eyebrow">Sentiment Model</div>
    <h1>Review Sentiment Analyzer</h1>
    <p class="subtitle">
      Enter a review below to inspect its predicted sentiment and model score.
    </p>

    <form method="POST" action="/">
      <label for="review" class="field-label">Customer Review</label>
      <textarea
        id="review"
        name="review"
        required
      >{{ review_text or '' }}</textarea>

      <div class="actions">
        <button type="submit" class="submit-btn">Predict Sentiment &amp; Score</button>
        <button type="button" class="clear-btn" onclick="clearForm()">Clear</button>
      </div>
    </form>

    {% if error %}
      <div class="error-msg">{{ error }}</div>
    {% endif %}

    {% if sentiment %}
      <div class="result-card {{ sentiment|lower }}">
        <div class="result-header">
          <span class="sentiment-label">
            {% if sentiment|lower == 'positive' %}
              Positive Review
            {% else %}
              Negative Review
            {% endif %}
          </span>
          {% if confidence is not none %}
            <span class="confidence-pill">Confidence: {{ confidence }}%</span>
          {% endif %}
        </div>
        <p class="review-preview">"{{ review_text }}"</p>
      </div>
    {% endif %}
  </div>

  <script>
    function clearForm() {
      const textarea = document.getElementById("review");
      if (textarea) {
        textarea.value = "";
        textarea.focus();
      }
      const result = document.querySelector(".result-card");
      if (result) {
        result.remove();
      }
      const err = document.querySelector(".error-msg");
      if (err) {
        err.remove();
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    sentiment = None
    confidence = None
    error = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error = "Please enter a review before submitting."
        else:
            features = vectorizer.transform([review_text])
            prediction = model.predict(features)[0]
            sentiment = str(prediction).strip().lower()

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                confidence = round(float(max(probs)) * 100, 2)

    return render_template_string(
        HTML_TEMPLATE,
        review_text=review_text,
        sentiment=sentiment,
        confidence=confidence,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
