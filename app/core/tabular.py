"""Pure prediction helpers for Pools A and B (no Streamlit).

Every function rebuilds the model input exactly as the corresponding notebook did, then calls the saved
scikit-learn pipeline from `models/<ID>_bundle.joblib`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- generic helpers
def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _final_estimator(model):
    return model.steps[-1][1] if hasattr(model, "steps") else model


def class_probabilities(model, X: pd.DataFrame) -> tuple[np.ndarray | None, str]:
    """Return (probabilities for row 0, how they were obtained) — None if the model only predicts labels."""
    try:
        return np.asarray(model.predict_proba(X))[0], "predict_proba"
    except (AttributeError, NotImplementedError, ValueError):
        pass
    try:
        d = np.asarray(model.decision_function(X))
        if d.ndim == 1:                                   # binary decision function
            d = np.stack([-d, d], axis=-1)
        return _softmax(d)[0], "softmax of decision_function (relative confidence, not calibrated)"
    except (AttributeError, NotImplementedError, ValueError):
        return None, "unavailable"


def _num(v, default=np.nan) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ----------------------------------------------------------------------------- A1 · breast cancer
def build_a1_row(bundle: dict, values: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: _num(values.get(f)) for f in bundle["features"]}], columns=bundle["features"])


def predict_a1(bundle: dict, values: dict, threshold: float | None = None) -> dict:
    thr = bundle["threshold"] if threshold is None else float(threshold)
    X = build_a1_row(bundle, values)
    prob = float(bundle["model"].predict_proba(X)[0, 1])          # P(malignant)
    return {"prob": prob, "threshold": thr, "label": "malignant" if prob >= thr else "benign"}


# ----------------------------------------------------------------------------- A2 · concrete
def build_a2_frame(bundle: dict, rows: list[dict]) -> pd.DataFrame:
    base = bundle["base_features"]
    d = pd.DataFrame([{f: _num(r.get(f)) for f in base} for r in rows], columns=base)
    if bundle.get("engineered"):
        d["wc_ratio"] = d.water / d.cement.replace(0, np.nan)
        d["log_age"] = np.log(d.age.clip(lower=1e-6))
    return d[bundle["features"]]


def predict_a2(bundle: dict, values: dict) -> float:
    return float(bundle["model"].predict(build_a2_frame(bundle, [values]))[0])


def strength_curve(bundle: dict, values: dict, ages=(1, 3, 7, 14, 28, 56, 90, 180, 365)) -> pd.DataFrame:
    rows = [{**values, "age": a} for a in ages]
    pred = bundle["model"].predict(build_a2_frame(bundle, rows))
    return pd.DataFrame({"age (days)": list(ages), "predicted strength (MPa)": pred})


# ----------------------------------------------------------------------------- A3 · dry bean
def predict_a3(bundle: dict, values: dict) -> dict:
    X = pd.DataFrame([{f: _num(values.get(f)) for f in bundle["features"]}], columns=bundle["features"])
    model, classes = bundle["model"], list(bundle["classes"])
    idx = int(np.asarray(model.predict(X))[0])
    probs, how = class_probabilities(model, X)
    prob_s = None if probs is None else pd.Series(probs, index=classes).sort_values(ascending=False)
    return {"label": classes[idx], "probs": prob_s, "prob_source": how}


# ----------------------------------------------------------------------------- B1 · fake job postings
# Copied verbatim from B1_notebook.ipynb so that the app builds exactly the same features.
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function"]
FLAG_COLS = ["telecommuting", "has_company_logo", "has_questions"]
B1_RAW = TEXT_COLS + CAT_COLS + FLAG_COLS + ["salary_range", "department", "location"]


def clean(t):
    t = t.lower()
    t = re.sub(r"#(url|email|phone)_[^#]+#", r" \1token ", t)   # dataset placeholders
    t = re.sub(r"<[^>]+>|https?://\S+", " ", t)
    t = re.sub(r"[^a-z0-9$€£ ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def build_features(d):
    out = pd.DataFrame(index=d.index)
    out["text"] = d[TEXT_COLS].fillna("").agg(" ".join, axis=1).map(clean)
    for c in FLAG_COLS:
        out[c] = d[c].astype(float)
    for c in TEXT_COLS + CAT_COLS + ["salary_range", "department", "location"]:
        out[f"missing_{c}"] = d[c].isna().astype(float)
    for c in TEXT_COLS:
        out[f"words_{c}"] = d[c].fillna("").str.split().str.len().astype(float)
    out["log_total_words"] = np.log1p(out[[f"words_{c}" for c in TEXT_COLS]].sum(axis=1))
    out["country"] = d.location.fillna("").str.split(",").str[0].str.strip().replace("", np.nan)
    for c in CAT_COLS:
        out[c] = d[c]
    return out


def build_b1_row(raw: dict) -> pd.DataFrame:
    """raw: field -> value. Empty strings / None become NaN so the missing-value flags behave as in training."""
    rec = {}
    for c in B1_RAW:
        v = raw.get(c)
        if c in FLAG_COLS:
            rec[c] = float(bool(v))
        elif v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and np.isnan(v)):
            rec[c] = np.nan
        else:
            rec[c] = str(v)
    d = pd.DataFrame([rec], columns=B1_RAW)
    for c in B1_RAW:
        if c not in FLAG_COLS:
            d[c] = d[c].astype(object)
    return build_features(d)


def b1_scores(model, X):
    """Same rule as the notebook's scores(): probability if the classifier has it, else the SVM margin."""
    clf = model.named_steps["clf"]
    return model.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else model.decision_function(X)


def predict_b1(bundle: dict, raw: dict, threshold: float | None = None) -> dict:
    thr = bundle["threshold"] if threshold is None else float(threshold)
    model = bundle["model"]
    score = float(b1_scores(model, build_b1_row(raw))[0])
    is_prob = hasattr(model.named_steps["clf"], "predict_proba")
    return {"score": score, "threshold": thr, "is_probability": is_prob,
            "label": "fraudulent" if score >= thr else "real"}


# ----------------------------------------------------------------------------- B2 · wine reviews
B2_CATS = ["country", "province", "variety", "winery", "taster_name"]


def _cat(v):
    return np.nan if v is None or (isinstance(v, str) and v.strip() in ("", "Unknown")) else str(v)


def build_b2_row(description, price=None, country=None, province=None, variety=None, winery=None,
                 taster_name=None) -> pd.DataFrame:
    p = _num(price)
    return pd.DataFrame([{"description": str(description or ""),
                          "log_price": np.log(p) if p == p and p > 0 else np.nan,
                          "country": _cat(country), "province": _cat(province), "variety": _cat(variety),
                          "winery": _cat(winery), "taster_name": _cat(taster_name)}],
                        columns=["description", "log_price"] + B2_CATS).astype({c: object for c in B2_CATS})


def points_band(points: float) -> str:
    if points < 80:
        return "below 80 · outside the 80–100 scale (extrapolation)"
    if points > 100:
        return "above 100 · outside the 80–100 scale (extrapolation)"
    if points < 85:
        return "80–84 · acceptable"
    if points < 90:
        return "85–89 · very good"
    if points < 95:
        return "90–94 · outstanding"
    return "95–100 · classic"


def predict_b2(bundle: dict, **fields) -> dict:
    pts = float(bundle["model"].predict(build_b2_row(**fields))[0])
    return {"points": pts, "band": points_band(pts)}


# ----------------------------------------------------------------------------- B3 · clothing reviews
B3_NUM = ["Age", "log_feedback", "review_words"]
B3_CAT = ["Division Name", "Department Name", "Class Name"]


def build_b3_row(title, review, age=None, feedback_count=0, division=None, department=None,
                 class_name=None) -> pd.DataFrame:
    text = ((title or "") + ". " + (review or "")).strip(". ")
    return pd.DataFrame([{"text": text, "Age": _num(age), "log_feedback": np.log1p(max(_num(feedback_count, 0.0), 0.0)),
                          "review_words": float(len(text.split())),
                          "Division Name": _cat(division), "Department Name": _cat(department),
                          "Class Name": _cat(class_name)}],
                        columns=["text"] + B3_NUM + B3_CAT).astype({c: object for c in B3_CAT})


def predict_b3(bundle: dict, **fields) -> dict:
    X = build_b3_row(**fields)
    model = bundle["model"]
    stars = int(np.asarray(model.predict(X))[0])
    probs, how = class_probabilities(model, X)
    classes = list(_final_estimator(model).classes_)
    prob_s = None if probs is None else pd.Series(probs, index=[f"{int(c)}★" for c in classes])
    out = {"stars": stars, "probs": prob_s, "prob_source": how, "sentiment": None, "sentiment_probs": None}
    m3 = bundle.get("model3")
    if m3 is not None:
        out["sentiment"] = str(np.asarray(m3.predict(X))[0])
        p3, _ = class_probabilities(m3, X)
        if p3 is not None:
            out["sentiment_probs"] = pd.Series(p3, index=[str(c) for c in _final_estimator(m3).classes_])
    return out
