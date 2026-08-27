"""
Turns SHAP reason-lists into a natural-language explanation.
"""
import os
import json
import urllib.request
import urllib.error

FEATURE_PHRASES = {
    "checking_account_ord": "checking account balance level",
    "saving_accounts_ord": "savings account balance level",
    "credit_amount": "requested loan amount",
    "duration_months": "requested loan duration",
    "monthly_burden": "monthly repayment burden (loan amount / duration)",
    "amount_per_age": "loan amount relative to the applicant's age",
    "age": "applicant's age",
    "is_long_duration": "loan being a long-duration loan (>24 months)",
    "log_credit_amount": "requested loan amount (log-scaled)",
}


def _phrase_feature(feat: str) -> str:
    return FEATURE_PHRASES.get(feat, feat.replace("_", " "))


def build_prompt(customer: dict, prediction_result: dict) -> str:
    reasons_text = "\n".join(
        f"- {_phrase_feature(r['feature'])} = {r['value']} ({r['direction']}, impact {r['impact']:+.3f})"
        for r in prediction_result["top_reasons"]
    )
    return f"""You are a bank loan officer's assistant. Explain a credit risk model's
decision to a customer in plain, empathetic, professional language (3-5 sentences).
Do not mention "SHAP" or "model" or technical ML terms. Be direct but kind.
If the decision is Reject, end with ONE concrete, actionable suggestion.

Customer profile:
- Age: {customer['age']}, Job category: {customer['job']}
- Requested loan: {customer['credit_amount']} for {customer['duration_months']} months
- Purpose: {customer['purpose']}

Decision: {prediction_result['decision']}
Risk probability: {prediction_result['risk_probability']:.1%}

Top factors:
{reasons_text}

Write the explanation now."""


def generate_explanation_llm(prompt: str, api_key: str | None = None) -> str | None:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    body = json.dumps({
        "model": "claude-sonnet-4-6", "max_tokens": 300,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages", data=body,
        headers={"Content-Type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
            return "".join(b["text"] for b in data["content"] if b["type"] == "text").strip()
    except Exception:
        return None


def _fmt_value(val) -> str:
    return f"{val:.1f}" if isinstance(val, float) else str(val)


def _join_with_and(items):
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def generate_explanation_rule_based(customer: dict, prediction_result: dict) -> str:
    decision = prediction_result["decision"]
    reasons = prediction_result["top_reasons"]
    proba = prediction_result["risk_probability"]
    increasing = [r for r in reasons if r["direction"] == "increases risk"]
    decreasing = [r for r in reasons if r["direction"] == "decreases risk"]

    if decision == "Reject":
        lead = (f"After reviewing your application for a loan of {_fmt_value(customer['credit_amount'])} "
                f"over {customer['duration_months']} months, we're unable to approve it at this time "
                f"(estimated risk level: {proba:.0%}).")
        reason_sentence = ""
        if increasing:
            top = increasing[0]
            reason_sentence = f"The main factor is your {_phrase_feature(top['feature'])}, currently at {_fmt_value(top['value'])}."
        extra = ""
        if len(increasing) > 1:
            others = _join_with_and([_phrase_feature(r["feature"]) for r in increasing[1:3]])
            extra = f" Other contributing factors include your {others}."
        suggestion = (" To improve your eligibility, consider requesting a smaller loan amount "
                      "or a shorter repayment duration, which would reduce your monthly repayment burden.")
        return lead + " " + reason_sentence + extra + suggestion
    else:
        lead = (f"Good news — your application for a loan of {_fmt_value(customer['credit_amount'])} "
                f"over {customer['duration_months']} months has been approved "
                f"(estimated risk level: only {proba:.0%}).")
        reason_sentence = ""
        if decreasing:
            top = decreasing[0]
            reason_sentence = (f"This is largely due to your {_phrase_feature(top['feature'])} "
                                f"(currently {_fmt_value(top['value'])}), which reflects positively on your application.")
        return lead + " " + reason_sentence


def explain(customer: dict, prediction_result: dict, api_key: str | None = None) -> dict:
    prompt = build_prompt(customer, prediction_result)
    llm_text = generate_explanation_llm(prompt, api_key=api_key)
    if llm_text:
        return {"explanation": llm_text, "source": "llm"}
    return {"explanation": generate_explanation_rule_based(customer, prediction_result), "source": "rule_based_fallback"}
