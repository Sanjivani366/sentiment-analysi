import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENTIMENT_MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")


def load_artifact(path):
    with open(path, "rb") as file:
        return pickle.load(file)


model = None
vectorizer = None
load_error = None

try:
    model = load_artifact(SENTIMENT_MODEL_PATH)
    vectorizer = load_artifact(VECTORIZER_PATH)
except Exception as exc:
    load_error = str(exc)


def analyze_review(review_text: str):
    if load_error:
        raise RuntimeError(f"Could not load model artifacts: {load_error}")

    features = vectorizer.transform([review_text])
    prediction = model.predict(features)[0]
    sentiment_label = str(prediction).strip()

    score_percent = None
    raw_score = None
    class_probabilities = []

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = [str(c) for c in getattr(model, "classes_", range(len(probs)))]
        paired = sorted(zip(classes, probs), key=lambda item: item[1], reverse=True)
        class_probabilities = [(cls, round(float(p) * 100, 2)) for cls, p in paired]
        best_prob = float(paired[0][1])
        raw_score = round(best_prob, 4)
        score_percent = round(best_prob * 100, 2)
    elif hasattr(model, "decision_function"):
        margin = float(np.ravel(model.decision_function(features))[0])
        prob = 1.0 / (1.0 + np.exp(-margin))
        raw_score = round(prob, 4)
        score_percent = round(prob * 100, 2)
    else:
        score_percent = 100.0
        raw_score = 1.0

    return {
        "sentiment": sentiment_label,
        "score_percent": score_percent,
        "raw_score": raw_score,
        "probabilities": class_probabilities,
    }


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Review Sentiment & Score Analyzer</title>
  <style>
    :root {
      --bg-dark: #09090b;
      --accent-red: #dc2626;
      --card-bg: rgba(17, 17, 22, 0.88);
      --border-subtle: rgba(255, 255, 255, 0.12);
      --text-main: #f4f4f5;
      --text-muted: #a1a1aa;
      --positive-bg: rgba(34, 197, 94, 0.14);
      --positive-border: rgba(34, 197, 94, 0.45);
      --positive-text: #4ade80;
      --negative-bg: rgba(239, 68, 68, 0.16);
      --negative-border: rgba(248, 113, 113, 0.5);
      --negative-text: #fca5a5;
      --neutral-bg: rgba(250, 204, 21, 0.14);
      --neutral-border: rgba(250, 204, 21, 0.45);
      --neutral-text: #fde047;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      min-height: 100vh;
      font-family: "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: linear-gradient(135deg, #09090b 0%, #dc2626 100%);
      color: var(--text-main);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 28px 16px;
    }

    .container {
      width: 100%;
      max-width: 720px;
      background: var(--card-bg);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border-subtle);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
    }

    .header {
      margin-bottom: 24px;
    }

    .badge {
      display: inline-block;
      font-size: 0.75rem;
      font-weight: 600;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #fca5a5;
      background: rgba(220, 38, 38, 0.18);
      border: 1px solid rgba(248, 113, 113, 0.35);
      padding: 5px 12px;
      border-radius: 999px;
      margin-bottom: 12px;
    }

    h1 {
      font-size: 1.85rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 8px;
    }

    .subtitle {
      color: var(--text-muted);
      font-size: 0.96rem;
      line-height: 1.5;
    }

    form {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }

    label {
      font-size: 0.9rem;
      font-weight: 600;
      color: #e4e4e7;
    }

    textarea {
      width: 100%;
      min-height: 140px;
      resize: vertical;
      border-radius: 14px;
      border: 1px solid var(--border-subtle);
      background: rgba(9, 9, 11, 0.78);
      color: var(--text-main);
      font-family: inherit;
      font-size: 1rem;
      line-height: 1.55;
      padding: 14px 16px;
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    textarea:focus {
      outline: none;
      border-color: #f87171;
      box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.28);
    }

    .actions {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
    }

    .btn-primary {
      background: linear-gradient(135deg, #dc2626 0%, #991b1b 100%);
      color: #ffffff;
      border: 1px solid rgba(255, 255, 255, 0.16);
      border-radius: 12px;
      padding: 12px 24px;
      font-size: 0.98rem;
      font-weight: 600;
      cursor: pointer;
      transition: transform 0.15s ease, box-shadow 0.2s ease, filter 0.2s ease;
      box-shadow: 0 10px 24px rgba(153, 27, 27, 0.45);
    }

    .btn-primary:hover {
      filter: brightness(1.08);
      transform: translateY(-1px);
    }

    .btn-primary:active {
      transform: translateY(0);
    }

    .btn-clear {
      background: transparent;
      color: var(--text-muted);
      border: 1px solid var(--border-subtle);
      border-radius: 12px;
      padding: 11px 16px;
      font-size: 0.9rem;
      cursor: pointer;
      transition: color 0.2s ease, border-color 0.2s ease;
    }

    .btn-clear:hover {
      color: var(--text-main);
      border-color: rgba(255, 255, 255, 0.3);
    }

    .result-card {
      margin-top: 26px;
      padding: 22px;
      border-radius: 16px;
      border: 1px solid var(--border-subtle);
      background: rgba(9, 9, 11, 0.68);
    }

    .result-card.positive {
      background: var(--positive-bg);
      border-color: var(--positive-border);
    }

    .result-card.negative {
      background: var(--negative-bg);
      border-color: var(--negative-border);
    }

    .result-card.neutral {
      background: var(--neutral-bg);
      border-color: var(--neutral-border);
    }

    .result-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 16px;
    }

    .sentiment-title {
      font-size: 1.35rem;
      font-weight: 700;
      text-transform: capitalize;
    }

    .positive .sentiment-title { color: var(--positive-text); }
    .negative .sentiment-title { color: var(--negative-text); }
    .neutral .sentiment-title { color: var(--neutral-text); }

    .score-pill {
      font-size: 0.95rem;
      font-weight: 700;
      padding: 6px 14px;
      border-radius: 999px;
      background: rgba(0, 0, 0, 0.35);
      border: 1px solid rgba(255, 255, 255, 0.14);
    }

    .progress-track {
      width: 100%;
      height: 12px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.1);
      overflow: hidden;
      margin-bottom: 16px;
    }

    .progress-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #f87171, #ef4444);
      transition: width 0.35s ease;
    }

    .positive .progress-fill {
      background: linear-gradient(90deg, #34d399, #22c55e);
    }

    .negative .progress-fill {
      background: linear-gradient(90deg, #f87171, #dc2626);
    }

    .breakdown {
      margin-top: 12px;
      display: grid;
      gap: 8px;
    }

    .breakdown-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.9rem;
      color: #e4e4e7;
      padding: 6px 10px;
      border-radius: 8px;
      background: rgba(0, 0, 0, 0.25);
    }

    .error-box {
      margin-top: 20px;
      padding: 16px;
      border-radius: 12px;
      background: rgba(220, 38, 38, 0.2);
      border: 1px solid rgba(248, 113, 113, 0.45);
      color: #fecaca;
      font-size: 0.92rem;
    }
  </style>
</head>
<body>
  <main class="container">
    <div class="header">
      <span class="badge">NLP Sentiment Engine</span>
      <h1>Review Sentiment Analyzer</h1>
      <p class="subtitle">
        Enter a customer or product review below to predict its sentiment and view the model's confidence score.
      </p>
    </div>

    <form method="POST" action="/">
      <div>
        <label for="review">Your Review</label>
        <textarea
          id="review"
          name="review"
          placeholder="Example: The build quality is great and delivery was super fast, though the packaging could be better..."
          required
        >{{ review_text or "" }}</textarea>
      </div>

      <div class="actions">
        <button type="submit" class="btn-primary">Analyze Sentiment</button>
        <button
          type="button"
          class="btn-clear"
          onclick="document.getElementById('review').value='';"
        >
          Clear Text
        </button>
      </div>
    </form>

    {% if error_message %}
      <div class="error-box">
        <strong>Error:</strong> {{ error_message }}
      </div>
    {% endif %}

    {% if result %}
      {% set s_lower = result.sentiment.lower() %}
      {% set tone_class = 'positive' if 'pos' in s_lower else ('negative' if 'neg' in s_lower else 'neutral') %}
      <section class="result-card {{ tone_class }}">
        <div class="result-top">
          <div>
            <div style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; color: #d4d4d8;">
              Predicted Sentiment
            </div>
            <div class="sentiment-title">{{ result.sentiment }}</div>
          </div>
          <div class="score-pill">
            Score: {{ result.score_percent }}% ({{ result.raw_score }})
          </div>
        </div>

        <div class="progress-track">
          <div class="progress-fill" style="width: {{ result.score_percent }}%;"></div>
        </div>

        {% if result.probabilities %}
          <div class="breakdown">
            {% for label, pct in result.probabilities %}
              <div class="breakdown-row">
                <span style="text-transform: capitalize;">{{ label }}</span>
                <strong>{{ pct }}%</strong>
              </div>
            {% endfor %}
          </div>
        {% endif %}
      </section>
    {% endif %}
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    result = None
    error_message = None

    if request.method == "POST":
        review_text = (request.form.get("review") or "").strip()
        if not review_text:
            error_message = "Please enter a review before clicking Analyze Sentiment."
        else:
            try:
                result = analyze_review(review_text)
            except Exception as exc:
                error_message = str(exc)

    return render_template_string(
        HTML_PAGE,
        review_text=review_text,
        result=result,
        error_message=error_message,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
