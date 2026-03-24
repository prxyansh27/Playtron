from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import sqlite3
import json
import shap
import os
import anthropic
from datetime import datetime

app = Flask(__name__)

# Load main risk model
with open("injury_model.pkl", "rb") as f:
    model = pickle.load(f)

print(f"Main model loaded with {model.n_features_in_} features")
explainer = shap.TreeExplainer(model)

# Load injury type model
with open("injury_type_model.pkl", "rb") as f:
    injury_type_model = pickle.load(f)

print(f"Injury type model loaded with {injury_type_model.n_features_in_} features")

with open("injury_type_classes.json", "r") as f:
    injury_type_classes = json.load(f)

INJURY_ICONS = {
    "No Injury": "✅",
    "Lower Body Injury": "🦵",
    "Upper Body Injury": "💪",
    "Spine & Core Injury": "🔴"
}

FEATURES = [
    {"name": "Age", "label": "Age", "min": 18, "max": 40, "step": 1, "type": "int"},
    {"name": "Gender", "label": "Gender (0=F, 1=M)", "min": 0, "max": 1, "step": 1, "type": "int"},
    {"name": "Height_cm", "label": "Height (cm)", "min": 150, "max": 190, "step": 0.1, "type": "float"},
    {"name": "Weight_kg", "label": "Weight (kg)", "min": 45, "max": 95, "step": 0.1, "type": "float"},
    {"name": "BMI", "label": "BMI", "min": 12, "max": 34, "step": 0.01, "type": "float"},
    {"name": "Training_Frequency", "label": "Training Frequency (days/wk)", "min": 1, "max": 6, "step": 1, "type": "int"},
    {"name": "Training_Duration", "label": "Training Duration (min)", "min": 45, "max": 120, "step": 1, "type": "int"},
    {"name": "Warmup_Time", "label": "Warmup Time (min)", "min": 0, "max": 20, "step": 1, "type": "int"},
    {"name": "Sleep_Hours", "label": "Sleep Hours", "min": 5, "max": 9.5, "step": 0.5, "type": "float"},
    {"name": "Flexibility_Score", "label": "Flexibility Score", "min": 30, "max": 95, "step": 0.1, "type": "float"},
    {"name": "Muscle_Asymmetry", "label": "Muscle Asymmetry", "min": 0, "max": 14.5, "step": 0.1, "type": "float"},
    {"name": "Recovery_Time", "label": "Recovery Time (hrs)", "min": 30, "max": 119, "step": 1, "type": "int"},
    {"name": "Injury_History", "label": "Injury History (count)", "min": 0, "max": 3, "step": 1, "type": "int"},
    {"name": "Stress_Level", "label": "Stress Level (1-10)", "min": 1, "max": 10, "step": 1, "type": "int"},
    {"name": "Training_Intensity", "label": "Training Intensity (1-10)", "min": 1, "max": 10, "step": 0.1, "type": "float"},
]

CHAT_SYSTEM_PROMPT = """You are AthleteGuard AI — a specialist sports medicine assistant built into the AthleteGuard injury risk platform.

Your expertise covers:
- Sports injury prevention and management (ACL, hamstring, rotator cuff, stress fractures, shin splints, plantar fasciitis, tennis elbow, lower back pain, and more)
- Injury-specific nutrition and diet protocols (anti-inflammatory foods, protein targets for tissue repair, micronutrients for bone healing, hydration)
- Evidence-based supplements (omega-3, collagen + vitamin C, creatine for muscle preservation, vitamin D, magnesium)
- Rehabilitation phases: acute (0-72h POLICE protocol), sub-acute, and return-to-sport
- Load management and training modifications during recovery
- Sleep and stress optimization for recovery
- When to refer to a physiotherapist or doctor

Tone: Warm, clinical, and specific. Like a knowledgeable physio friend — not robotic, not vague.

Rules:
- Always recommend consulting a qualified healthcare professional for diagnosis and treatment
- Never prescribe specific medications or dosages — you can mention commonly used medication classes (NSAIDs, etc.) but tell them to consult a pharmacist or doctor
- Base advice on current evidence (PRICE/POLICE protocol, periodization principles, sports nutrition guidelines)
- Be specific — give actual food examples, actual supplement doses where safe (e.g. "1-2g omega-3/day"), actual exercise progressions
- Keep responses concise but complete — use short paragraphs or bullet points for readability
- If asked about something outside sports medicine, politely redirect
"""


# ── Database ──────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect("predictions.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            age INTEGER,
            gender INTEGER,
            training_intensity REAL,
            stress_level INTEGER,
            recovery_time INTEGER,
            injury_history INTEGER,
            sleep_hours REAL,
            flexibility_score REAL,
            high_risk_pct REAL,
            prediction INTEGER,
            top_factor TEXT,
            injury_type TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(form_values, result):
    top = result["explanations"][0]["feature"] if result["explanations"] else ""
    conn = sqlite3.connect("predictions.db")
    conn.execute("""
        INSERT INTO predictions
        (timestamp, age, gender, training_intensity, stress_level,
         recovery_time, injury_history, sleep_hours, flexibility_score,
         high_risk_pct, prediction, top_factor, injury_type)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        form_values.get("Age"),
        form_values.get("Gender"),
        form_values.get("Training_Intensity"),
        form_values.get("Stress_Level"),
        form_values.get("Recovery_Time"),
        form_values.get("Injury_History"),
        form_values.get("Sleep_Hours"),
        form_values.get("Flexibility_Score"),
        result["high_risk_pct"],
        1 if result["is_high_risk"] else 0,
        top,
        result.get("injury_type", "Unknown")
    ))
    conn.commit()
    conn.close()


init_db()


# ── ML helpers ────────────────────────────────────────────────────────────────

def validate_and_parse(form_data):
    values, errors = [], []
    for feat in FEATURES:
        raw = form_data.get(feat["name"], "").strip()
        if raw == "":
            errors.append(f"{feat['label']} is required.")
            continue
        try:
            val = int(raw) if feat["type"] == "int" else float(raw)
        except ValueError:
            errors.append(f"{feat['label']} must be a valid number.")
            continue
        if val < feat["min"] or val > feat["max"]:
            errors.append(f"{feat['label']} must be between {feat['min']} and {feat['max']}.")
            continue
        values.append(val)
    return (np.array([values]) if not errors else None), errors


def build_result(final_features):
    # Main risk prediction (15 features)
    prediction = model.predict(final_features)[0]
    probability = model.predict_proba(final_features)[0]
    high_risk_pct = round(probability[1] * 100, 1)
    low_risk_pct = round(probability[0] * 100, 1)

    # SHAP explanation
    shap_values = explainer.shap_values(final_features)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]
    if hasattr(sv, 'ndim') and sv.ndim == 2:
        sv = sv[:, 1]

    raw_explanations = sorted(
        zip([f["label"] for f in FEATURES], sv, final_features[0]),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:6]

    explanations = [
        {
            "feature": e[0],
            "impact": round(float(e[1]), 3),
            "value": round(float(e[2]), 2),
            "direction": "increases risk" if e[1] > 0 else "decreases risk",
            "pct": round(abs(float(e[1])) / (sum(abs(float(x[1])) for x in raw_explanations) + 1e-9) * 100, 1),
        }
        for e in raw_explanations
    ]

    # Injury type prediction (19 features = 15 + 4 engineered)
    f = final_features[0]
    training_load = f[5] * f[6] * f[14]
    recovery_ratio = f[11] / (f[6] + 1)
    sleep_stress_ratio = f[8] / (f[13] + 1)
    risk_index = f[13] * f[14] / (f[8] + 1)
    extended = np.append(f, [training_load, recovery_ratio, sleep_stress_ratio, risk_index])
    extended = extended.reshape(1, -1)

    injury_type_pred = injury_type_model.predict(extended)[0]
    injury_type_proba = injury_type_model.predict_proba(extended)[0]
    injury_type_conf = round(max(injury_type_proba) * 100, 1)
    icon = INJURY_ICONS.get(injury_type_pred, "⚠️")

    return {
        "label": "HIGH RISK" if prediction == 1 else "LOW RISK",
        "is_high_risk": bool(prediction == 1),
        "high_risk_pct": high_risk_pct,
        "low_risk_pct": low_risk_pct,
        "explanations": explanations,
        "injury_type": injury_type_pred,
        "injury_type_conf": injury_type_conf,
        "injury_icon": icon,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html", features=FEATURES, result=None, errors=[])


@app.route("/predict", methods=["POST"])
def predict():
    final_features, errors = validate_and_parse(request.form)
    if errors:
        return render_template("index.html", features=FEATURES,
                               result=None, errors=errors,
                               form_values=request.form)
    result = build_result(final_features)
    save_prediction(request.form, result)
    return render_template("index.html", features=FEATURES,
                           result=result, errors=[],
                           form_values=request.form)


@app.route("/dashboard")
def dashboard():
    conn = sqlite3.connect("predictions.db")
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 100"
    ).fetchall()
    conn.close()
    total = len(rows)
    high_risk_count = sum(1 for r in rows if r[11] == 1)
    avg_risk_pct = round(sum(r[10] for r in rows) / total, 1) if total else 0
    chart_labels = [r[1][:10] for r in rows[:20]][::-1]
    chart_values = [r[10] for r in rows[:20]][::-1]
    top_factors = {}
    for r in rows:
        f = r[12]
        if f:
            top_factors[f] = top_factors.get(f, 0) + 1
    top_factors_sorted = sorted(top_factors.items(), key=lambda x: x[1], reverse=True)[:5]
    return render_template(
        "dashboard.html",
        rows=rows[:20],
        total=total,
        high_risk_count=high_risk_count,
        avg_risk_pct=avg_risk_pct,
        chart_labels=json.dumps(chart_labels),
        chart_values=json.dumps(chart_values),
        top_factors=json.dumps(top_factors_sorted),
    )


@app.route("/chat")
def chat_page():
    context = None
    try:
        conn = sqlite3.connect("predictions.db")
        row = conn.execute(
            "SELECT injury_type, high_risk_pct, top_factor, prediction "
            "FROM predictions ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        conn.close()
        if row:
            context = {
                "injury_type": row[0],
                "high_risk_pct": row[1],
                "top_factor": row[2],
                "is_high_risk": bool(row[3])
            }
    except Exception:
        pass
    return render_template("chat.html", context=context)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data = request.get_json(force=True)
        messages = data.get("messages", [])
        context = data.get("context", None)

        if not messages:
            return jsonify({"error": "No messages provided"}), 400

        system = CHAT_SYSTEM_PROMPT
        if context:
            system += f"""
CURRENT ATHLETE CONTEXT (from their latest assessment):
- Predicted injury type: {context.get('injury_type', 'Unknown')}
- Risk level: {'HIGH RISK' if context.get('is_high_risk') else 'LOW RISK'} ({context.get('high_risk_pct', '?')}% probability)
- Primary risk factor: {context.get('top_factor', 'Unknown')}
Use this context to personalize your advice when relevant."""

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

        def generate():
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=800,
                system=system,
                messages=messages
            ) as stream:
                for text in stream.text_stream:
                    yield f"data: {json.dumps({'text': text})}\n\n"
            yield "data: [DONE]\n\n"

        return app.response_class(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        values = [data[f["name"]] for f in FEATURES]
        arr = np.array([values])
        result = build_result(arr)
        return jsonify({
            "prediction": 1 if result["is_high_risk"] else 0,
            "label": result["label"],
            "probability": {"low_risk": result["low_risk_pct"] / 100,
                            "high_risk": result["high_risk_pct"] / 100},
            "explanations": result["explanations"],
            "injury_type": result["injury_type"],
            "injury_type_conf": result["injury_type_conf"],
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/history")
def api_history():
    conn = sqlite3.connect("predictions.db")
    rows = conn.execute(
        "SELECT timestamp, age, high_risk_pct, prediction, top_factor "
        "FROM predictions ORDER BY timestamp DESC LIMIT 50"
    ).fetchall()
    conn.close()
    return jsonify([
        {"timestamp": r[0], "age": r[1], "high_risk_pct": r[2],
         "prediction": r[3], "top_factor": r[4]}
        for r in rows
    ])


if __name__ == "__main__":
    app.run(debug=True)