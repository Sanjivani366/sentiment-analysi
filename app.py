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
      --bg-card: rgba(17, 17, 20, 0.92);
      --border: rgba(255, 255, 255, 0.1);
      --text-main: #f4f4f5;
      --text-muted: #a1a1aa;
      --pos-bg: rgba(16, 185, 129, 0.15);
      --pos-border: rgba(16, 185, 129, 0.45);
      --pos-text: #34d399;
      --neg-bg: rgba(239, 68, 68, 0.16);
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
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      color: var(--text-main);
      background: linear-gradient(135deg, #09090b 0%, #dc2626 100%);
    }

    .container {
      width: 100%;
      max-width: 640px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
      backdrop-filter: blur(12px);
    }

    .badge-top {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #fca5a5;
      background: rgba(220, 38, 38, 0.18);
      border: 1px solid rgba(248, 113, 113, 0.35);
      padding: 5px 12px;
      border-radius: 999px;
      margin-bottom: 14px;
    }

    h1 {
      font-size: 28px;
      font-weight: 700;
      margin-bottom: 8px;
    }

    .subtitle {
      color: var(--text-muted);
      font-size: 14px;
      line-height: 1.5;
      margin-bottom: 24px;
    }

    textarea {
      width: 100%;
      min-height: 140px;
      resize: vertical;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: #09090b;
      color: var(--text-main);
      padding: 14px 16px;
      font-size: 15px;
      line-height: 1.5;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    textarea:focus {
      outline: none;
      border-color: #ef4444;
      box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.22);
    }

    .actions {
      display: flex;
      gap: 12px;
      margin-top: 16px;
    }

    button {
      flex: 1;
      padding: 13px 20px;
      border: none;
      border-radius: 12px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      color: #ffffff;
      background: linear-gradient(135deg, #b91c1c 0%, #ef4444 100%);
      transition: transform 0.15s ease, opacity 0.2s ease, box-shadow 0.2s ease;
    }

    button:hover {
      transform: translateY(-1px);
      box-shadow: 0 10px 24px rgba(220, 38, 38, 0.35);
    }

    button:active {
      transform: translateY(0);
    }

    .clear-btn {
      flex: 0 0 auto;
      background: rgba(255, 255, 255, 0.08);
      color: var(--text-main);
      border: 1px solid var(--border);
    }

    .clear-btn:hover {
      background: rgba(255, 255, 255, 0.14);
      box-shadow: none;
    }

    .result-card {
      margin-top: 24px;
      padding: 20px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.03);
    }

    .result-card.positive {
      background: var(--pos-bg);
      border-color: var(--pos-border);
    }

    .result-card.negative {
      background: var(--neg-bg);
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
      text-transform: capitalize;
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
      background: rgba(0, 0, 0, 0.35);
      color: var(--text-main);
    }

    .review-preview {
      font-size: 14px;
      color: #e4e4e7;
      line-height: 1.5;
      word-break: break-word;
    }

    .error-msg {
      margin-top: 16px;
      padding: 12px 16px;
      border-radius: 10px;
      background: var(--neg-bg);
      border: 1px solid var(--neg-border);
      color: var(--neg-text);
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <span class="badge-top">TF-IDF + MultinomialNB</span>
    <h1>Review Sentiment Analyzer</h1>
    <p class="subtitle">
      Enter a review below to classify its sentiment and view model confidence.
    </p>

    <form method="POST" action="/">
      <textarea
        id="review"
        name="review"
        placeholder="Type or paste a review here (e.g., 'The cinematography was stunning and the acting felt genuine')..."
        required
      >{{ review_text or '' }}</textarea>

      <div class="actions">
        <button type="submit">Analyze Sentiment</button>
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
