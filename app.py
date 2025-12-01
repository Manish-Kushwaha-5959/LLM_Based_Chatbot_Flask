"""
Flask app for adaptive RIASEC quiz + Gemini recommendations (fixed & hardened).

Notes:
- Requires .env with GOOGLE_API_KEY set.
- Uses langchain-google-genai with api_key mode (not Google ADC).
- Robust JSON extraction from LLM output (tries direct parse, then extracts {...} block).
- Normalizes scores per-trait (average of contributions for that trait). If a trait
  has 0 questions asked, a neutral 0.5 value is used.
"""

import os
import json
import random
import re
from dotenv import load_dotenv
from flask import Flask, render_template, request, session, redirect, url_for, flash

# LangChain / Gemini imports
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

app = Flask(__name__)
# Replace with a secure key in production
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev_secret_for_local_testing_12345")

# Config
QUESTIONS_FILE = "questions1.json"
NUM_QUESTIONS = 9
MODEL_NAME = "gemini-2.0-flash"
API_KEY_ENV = "GOOGLE_API_KEY"

# scoring map identical to your previous design (1..5 -> 0..1)
SCORE_MAP = {1: 0.0, 2: 0.25, 3: 0.5, 4: 0.75, 5: 1.0}

# load questions
with open(QUESTIONS_FILE, "r", encoding="utf-8") as fh:
    QUESTIONS = json.load(fh)

# QUESTIONS is expected to be a list of { "id": int, "trait": "R/I/A/S/E/C", "question": "..." }
TRAITS = ["R", "I", "A", "S", "E", "C"]

# validate questions format minimally
if not isinstance(QUESTIONS, list):
    raise ValueError(f"{QUESTIONS_FILE} must contain a JSON array of questions.")

# instantiate LLM client
api_key = os.getenv(API_KEY_ENV)
if not api_key:
    raise EnvironmentError(f"Please set {API_KEY_ENV} in your .env file (e.g. {API_KEY_ENV}=...)")

llm = ChatGoogleGenerativeAI(model=MODEL_NAME, api_key=api_key, temperature=0.2)


# -------------------------
# Helpers
# -------------------------
def reset_session():
    """Initialize session fields for a new quiz."""
    session["asked_ids"] = []
    session["raw_scores"] = {t: 0.0 for t in TRAITS}
    session["counts"] = {t: 0 for t in TRAITS}
    session["history"] = []  # list of {id, trait, question, rating}
    session.modified = True


def pick_next_question():
    """Pick next unused question at random (prefer questions not asked)."""
    asked = set(session.get("asked_ids", []))
    remaining = [q for q in QUESTIONS if q["id"] not in asked]
    if not remaining:
        # If exhausted, return None
        return None
    return random.choice(remaining)


def compute_normalized_scores(raw_scores, counts):
    """
    For each trait:
      normalized = raw_score / count   (if count>0)
      else normalized = 0.5 (neutral baseline)
    Returns dict with values in [0,1], rounded to 4 decimals.
    """
    normalized = {}
    for t in TRAITS:
        c = counts.get(t, 0)
        if c and c > 0:
            normalized[t] = round(raw_scores.get(t, 0.0) / c, 4)
        else:
            normalized[t] = 0.5
    return normalized


def build_llm_prompt(qa_history, normalized_scores):
    """
    Build a strict prompt instructing the LLM to return ONLY JSON in the given schema.
    """
    history_lines = []
    for i, h in enumerate(qa_history, start=1):
        history_lines.append(f"{i}. trait={h['trait']} | qid={h['id']} | q=\"{h['question']}\" | rating={h['rating']}")

    prompt = (
        "You are an expert career counselor. Based on the user's RIASEC profile below, "
        "recommend 2 to 3 career options. RETURN EXACTLY AND ONLY a JSON object matching the schema below. "
        "Do not include any additional text, explanation, or markdown. Only valid JSON.\n\n"
        "SCHEMA (must match exactly):\n"
        "{\n"
        '  "recommendations": [\n'
        '    { "career": "<career name>", "reason": "<1-2 sentence reason, tie it to RIASEC scores>" }\n'
        "  ]\n"
        "}\n\n"
        "USER Q&A (ordered):\n"
        + "\n".join(history_lines)
        + "\n\n"
        "FINAL NORMALIZED RIASEC SCORES (each between 0 and 1):\n"
        + json.dumps(normalized_scores, indent=2)
        + "\n\n"
        "Return 2 or 3 recommendations. Each 'reason' should be concise and explicitly reference "
        "one or two RIASEC traits and the user's strengths. Example output:\n"
        '{ "recommendations": [ { "career": "Data Analyst", "reason": "High Investigative and Conventional scores — suited for data analysis." } ] }\n'
    )

    return prompt


def parse_json_from_text(text):
    """
    Safely extract the first JSON object {...} from LLM output using bracket counting.
    Works even when the model wraps JSON in text.
    """
    if not text:
        raise ValueError("LLM returned empty response text.")

    text = text.strip()

    # First try normal JSON parsing
    try:
        return json.loads(text)
    except:
        pass  # continue to extraction

    # ---- Bracket-based JSON extractor ----
    start = text.find("{")
    if start == -1:
        raise ValueError("No '{' found in LLM output.")

    brace_count = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            brace_count += 1
        elif text[i] == "}":
            brace_count -= 1
            if brace_count == 0:
                candidate = text[start:i + 1]
                break
    else:
        raise ValueError("JSON object braces never closed.")

    # Try parsing extracted object
    try:
        return json.loads(candidate)
    except Exception as e:
        # Last-chance attempt: fix trailing commas
        temp = re.sub(r",\s*}", "}", candidate)
        temp = re.sub(r",\s*\]", "]", temp)
        try:
            return json.loads(temp)
        except Exception:
            raise ValueError(f"Failed to parse JSON block from LLM output. Block:\n{candidate}")

# -------------------------
# Routes
# -------------------------
@app.route("/")
def index():
    # clear and start fresh
    reset_session()
    return render_template("index.html")


@app.route("/start")
def start():
    reset_session()
    return redirect(url_for("quiz"))


@app.route("/quiz", methods=["GET", "POST"])
def quiz():
    # ensure session initialized
    if "asked_ids" not in session:
        reset_session()

    if request.method == "POST":
        qid = int(request.form.get("qid"))
        trait = request.form.get("trait")
        rating = int(request.form.get("rating"))

        # validate
        if trait not in TRAITS:
            flash("Invalid trait. Try again.", "error")
            return redirect(url_for("quiz"))

        if rating < 1 or rating > 5:
            flash("Invalid rating. Must be between 1 and 5.", "error")
            return redirect(url_for("quiz"))

        # update session
        weight = SCORE_MAP.get(rating, 0.5)
        session["raw_scores"][trait] = session["raw_scores"].get(trait, 0.0) + weight
        session["counts"][trait] = session["counts"].get(trait, 0) + 1
        session["asked_ids"].append(qid)

        # store history entry
        question_text = next((q["question"] for q in QUESTIONS if q["id"] == qid), "")
        session["history"].append({"id": qid, "trait": trait, "question": question_text, "rating": rating})

        session.modified = True

        # if reached limit
        if len(session["asked_ids"]) >= NUM_QUESTIONS:
            return redirect(url_for("result"))

    # GET or continue asking
    q = pick_next_question()
    if not q:
        # no more questions in bank
        return redirect(url_for("result"))

    return render_template("quiz.html", question=q)


@app.route("/result")
def result():
    if "asked_ids" not in session or not session["asked_ids"]:
        flash("No quiz data found. Please start the quiz.", "error")
        return redirect(url_for("index"))

    raw_scores = session.get("raw_scores", {t: 0.0 for t in TRAITS})
    counts = session.get("counts", {t: 0 for t in TRAITS})
    history = session.get("history", [])

    normalized = compute_normalized_scores(raw_scores, counts)

    # Build prompt and call LLM
    prompt = build_llm_prompt(history, normalized)

    # Make LLM call using message objects for clearer intent
    system_msg = SystemMessage(content="You are a helpful professional career counselor.")
    human_msg = HumanMessage(content=prompt)

    try:
        llm_response = llm.invoke([system_msg, human_msg])
    except Exception as e:
        # LLM/network error — show friendly message in UI
        error_msg = f"LLM request failed: {e}"
        return render_template("result.html", scores=normalized, recommendations=[{"career": "N/A", "reason": error_msg}])

    # Extract response text safely
    text = getattr(llm_response, "content", None)
    if text is None:
        # fallback attempts
        try:
            text = str(llm_response)
        except Exception:
            text = ""

    # Try to parse JSON from text
    try:
        parsed = parse_json_from_text(text)
    except ValueError as e:
        # If parsing fails, include the raw LLM output in the UI for debugging
        debug_reason = f"Failed to parse LLM output as JSON: {e}"
        # Provide the raw output back to UI so you can see what Gemini returned
        return render_template(
            "result.html",
            scores=normalized,
            recommendations=[{"career": "Parsing Error - see raw output", "reason": f"{debug_reason}\n\nRaw LLM output:\n{text}"}]
        )

    # Validate parsed content contains the expected key
    if not isinstance(parsed, dict) or "recommendations" not in parsed:
        return render_template(
            "result.html",
            scores=normalized,
            recommendations=[{"career": "Unexpected LLM format", "reason": f"LLM returned JSON but missing 'recommendations' key. Raw parsed JSON: {json.dumps(parsed) }"}]
        )

    # success
    recommendations = parsed.get("recommendations", [])
    # ensure recommendations is a list of dicts
    if not isinstance(recommendations, list):
        return render_template(
            "result.html",
            scores=normalized,
            recommendations=[{"career": "Unexpected recommendations format", "reason": f"'recommendations' is not a list. Value: {recommendations}"}]
        )

    return render_template("result.html", scores=normalized, recommendations=recommendations)


# -------------------------
# Run app
# -------------------------
if __name__ == "__main__":
    app.run(debug=True)
