# ============================================================
# ADD THIS TO YOUR app.py
# ============================================================
# 1. pip install anthropic
# 2. export ANTHROPIC_API_KEY=your_key_here
# 3. Make sure these are already imported in app.py:
#    from flask import Flask, render_template, request, jsonify
#    import sqlite3, json, os
# 4. Paste everything below into app.py (after your existing routes)
# ============================================================

import os
import anthropic

CHAT_SYSTEM_PROMPT = """You are AthleteXpert AI — a specialist sports medicine assistant built into the AthleteXpert injury risk prediction platform.

Your expertise covers:
- Sports injury prevention and management (ACL, hamstring, rotator cuff, stress fractures, shin splints, plantar fasciitis, tennis elbow, lower back pain, and more)
- Injury-specific nutrition and diet protocols (anti-inflammatory foods, protein targets for tissue repair, micronutrients for bone healing, hydration)
- Evidence-based supplements (omega-3, collagen + vitamin C, creatine for muscle preservation, vitamin D, magnesium)
- Rehabilitation phases: acute (0–72h POLICE protocol), sub-acute, and return-to-sport
- Load management and training modifications during recovery
- Sleep and stress optimization for recovery
- When to refer to a physiotherapist or doctor

Tone: Warm, clinical, and specific. Like a knowledgeable physio friend — not robotic, not vague.

Rules:
- Always recommend consulting a qualified healthcare professional for diagnosis and treatment
- Never prescribe specific medications or dosages — you can mention commonly used medication classes (NSAIDs, etc.) but tell them to consult a pharmacist or doctor
- Base advice on current evidence (PRICE/POLICE protocol, periodization principles, sports nutrition guidelines)
- Be specific — give actual food examples, actual supplement doses where safe (e.g. "1–2g omega-3/day"), actual exercise progressions
- If the athlete has shared their risk data (injury type, risk %, top factors), personalise your advice to that context
- Keep responses concise but complete — use short paragraphs or bullet points for readability

If asked about something outside sports medicine, politely redirect:
"I'm specialised in sports injury and recovery — let me know how I can help with that."
"""


@app.route("/chat")
def chat_page():
    """Render the AI chat UI. Pulls last prediction from DB for context."""
    context = None
    try:
        conn = sqlite3.connect("predictions.db")
        row = conn.execute(
            "SELECT high_risk_pct, top_factor, prediction "
            "FROM predictions ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        conn.close()
        if row:
            context = {
                "injury_type": None,       # extend if you add injury_type to DB
                "high_risk_pct": row[0],
                "top_factor":    row[1],
                "is_high_risk":  bool(row[2])
            }
    except Exception:
        pass
    return render_template("chat.html", context=context)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """
    Streaming chat endpoint.
    Expects JSON: { "messages": [...], "context": {...} }
    Returns Server-Sent Events stream.
    """
    try:
        data     = request.get_json(force=True)
        messages = data.get("messages", [])
        context  = data.get("context", None)

        if not messages:
            return jsonify({"error": "No messages provided"}), 400

        # Inject athlete context into system prompt if available
        system = CHAT_SYSTEM_PROMPT
        if context:
            system += f"""

CURRENT ATHLETE CONTEXT (from their latest AthleteXpert assessment):
- Risk level: {'HIGH RISK' if context.get('is_high_risk') else 'LOW RISK'} ({context.get('high_risk_pct', '?')}% probability)
- Primary risk factor: {context.get('top_factor', 'Unknown')}
{f"- Predicted injury type: {context['injury_type']}" if context.get('injury_type') else ''}

Use this context to personalise your advice. Reference these specific numbers when relevant."""

        client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

        def generate():
            with client.messages.stream(
                model="claude-sonnet-4-6",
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
                "Cache-Control":    "no-cache",
                "X-Accel-Buffering": "no"   # disables nginx buffering for SSE
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500
