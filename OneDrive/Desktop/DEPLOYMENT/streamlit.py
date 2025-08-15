# streamlit_app.py
# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import altair as alt

# -----------------------------
# Config
# -----------------------------
st.set_page_config(page_title="Smart Shopper – Discount Checker", layout="wide")
MODEL_PATH = Path("discount_classifier.pkl")
LOG_PATH = Path("predictions_log.csv")

# -----------------------------
# Utilities
# -----------------------------
@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        st.error(f"Model file not found at: {path.resolve()}")
        st.stop()
    return joblib.load(path)

def predict_one(model, row: dict):
    # Build a one-row DataFrame with the exact feature names the pipeline expects
    df = pd.DataFrame([{
        "Product Name": row.get("Product Name", ""),
        "Current Price": float(row["Current Price"]),
        "Old Price": float(row["Old Price"]),
        "Category": row.get("Category") or "Unknown"
    }])
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0]
    confidence = float(np.max(proba))
    # Also compute discount %
    discount_pct = round((df["Old Price"].iloc[0] - df["Current Price"].iloc[0]) / max(df["Old Price"].iloc[0], 1e-9) * 100, 2)
    return bool(pred), discount_pct, confidence

def append_log(row: dict):
    row = row.copy()
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    cols = [
        "timestamp", "Product Name", "Current Price", "Old Price",
        "Category", "High_Discount", "Discount_Percent", "Confidence"
    ]
    if LOG_PATH.exists():
        log_df = pd.read_csv(LOG_PATH)
    else:
        log_df = pd.DataFrame(columns=cols)

    # Ensure all columns exist
    for c in cols:
        if c not in log_df.columns:
            log_df[c] = np.nan

    # Append
    log_df = pd.concat([log_df, pd.DataFrame([row])[cols]], ignore_index=True)
    log_df.to_csv(LOG_PATH, index=False)

def load_log():
    if LOG_PATH.exists():
        df = pd.read_csv(LOG_PATH)
        # Coerce numeric types if needed
        for c in ["Current Price", "Old Price", "Discount_Percent", "Confidence"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df
    return pd.DataFrame(columns=[
        "timestamp","Product Name","Current Price","Old Price","Category",
        "High_Discount","Discount_Percent","Confidence"
    ])

# -----------------------------
# App
# -----------------------------
st.title("🛒 Smart Shopper – Discount Checker & Explorer")

with st.sidebar:
    st.header("⚙️ Settings")
    threshold_info = st.caption("Model uses the threshold learned during training.")
    show_save = st.toggle("Save predictions to history", value=True)
    st.markdown("---")
    st.write("**Model file:**", MODEL_PATH.name)
    st.write("**Log file:**", LOG_PATH.name)
    st.markdown("---")
    st.caption("Tip: Use the *Batch Scoring* tab to score a CSV of products.")

model = load_model(MODEL_PATH)

tabs = st.tabs(["🔍 Predict", "📚 History", "📊 Charts", "📦 Batch Scoring"])

# -----------------------------
# Predict Tab
# -----------------------------
with tabs[0]:
    st.subheader("Check a Product's Discount")
    c1, c2 = st.columns([2, 1], gap="large")

    with c1:
        product_name = st.text_input("Product Name", value="Avena Vegetable Oil 5L")
        current_price = st.number_input("Current Price (KES)", min_value=0.0, value=1275.0, step=1.0)
        old_price = st.number_input("Old Price (KES)", min_value=0.0, value=1610.0, step=1.0)
        category = st.text_input("Category (e.g., Oil, Rice, Maize Flour, Toilet Paper)", value="Oil")

        go = st.button("Predict", type="primary")

    with c2:
        st.markdown("### Result")
        if go:
            pred, discount_pct, conf = predict_one(model, {
                "Product Name": product_name,
                "Current Price": current_price,
                "Old Price": old_price,
                "Category": category
            })

            if pred:
                st.success("High Discount? ✅ Yes")
            else:
                st.error("High Discount? ❌ No")

            st.metric("Discount %", f"{discount_pct}%")
            st.progress(conf)
            st.write(f"Model Confidence: **{conf*100:.1f}%**")

            if show_save:
                append_log({
                    "Product Name": product_name,
                    "Current Price": current_price,
                    "Old Price": old_price,
                    "Category": category if category else "Unknown",
                    "High_Discount": int(pred),
                    "Discount_Percent": discount_pct,
                    "Confidence": round(conf, 4),
                })
                st.caption("✅ Saved to history.")

# -----------------------------
# History Tab
# -----------------------------
with tabs[1]:
    st.subheader("Prediction History")
    log_df = load_log()

    if log_df.empty:
        st.info("No history yet. Make a prediction to start logging.")
    else:
        # Filters
        f1, f2, f3 = st.columns(3)
        with f1:
            cat_filter = st.selectbox("Filter by Category", ["All"] + sorted([c for c in log_df["Category"].dropna().unique()]))
        with f2:
            hd_filter = st.selectbox("High Discount?", ["All", "Yes", "No"])
        with f3:
            sort_by = st.selectbox("Sort by", ["timestamp", "Discount_Percent", "Confidence"])

        df_view = log_df.copy()
        if cat_filter != "All":
            df_view = df_view[df_view["Category"] == cat_filter]
        if hd_filter != "All":
            df_view = df_view[df_view["High_Discount"] == (1 if hd_filter == "Yes" else 0)]

        df_view = df_view.sort_values(sort_by, ascending=False)
        st.dataframe(df_view, use_container_width=True)

        # Download
        st.download_button(
            "Download History CSV",
            data=df_view.to_csv(index=False).encode("utf-8"),
            file_name="predictions_filtered.csv",
            mime="text/csv",
        )

# -----------------------------
# Charts Tab
# -----------------------------
with tabs[2]:
    st.subheader("Visualize Discounts")
    log_df = load_log()
    if log_df.empty:
        st.info("No data to chart yet. Make a few predictions first.")
    else:
        # Top N deals
        top_n = st.slider("Show Top N Deals", min_value=5, max_value=30, value=10, step=1)
        top_deals = (
            log_df.sort_values("Discount_Percent", ascending=False)
                  .head(top_n)[["Product Name", "Category", "Discount_Percent"]]
        )

        st.markdown("#### 🔝 Top Deals by Discount %")
        chart = (
            alt.Chart(top_deals)
            .mark_bar()
            .encode(
                x=alt.X("Discount_Percent:Q", title="Discount %"),
                y=alt.Y("Product Name:N", sort="-x", title="Product"),
                tooltip=["Product Name", "Category", "Discount_Percent"]
            )
            .properties(height=30 * len(top_deals), width="container")
        )
        st.altair_chart(chart, use_container_width=True)

        st.markdown("#### 🏷️ Average Discount by Category")
        by_cat = (
            log_df.dropna(subset=["Category"])
                  .groupby("Category", as_index=False)["Discount_Percent"].mean()
                  .rename(columns={"Discount_Percent": "Avg_Discount"})
        )
        chart2 = (
            alt.Chart(by_cat)
            .mark_bar()
            .encode(
                x=alt.X("Avg_Discount:Q", title="Average Discount %"),
                y=alt.Y("Category:N", sort="-x"),
                tooltip=["Category", "Avg_Discount"]
            )
            .properties(height=30 * max(len(by_cat), 1), width="container")
        )
        st.altair_chart(chart2, use_container_width=True)

# -----------------------------
# Batch Scoring Tab
# -----------------------------
with tabs[3]:
    st.subheader("Batch Score a CSV")
    st.caption("Upload a CSV with columns: **Product Name, Current Price, Old Price, Category**")
    file = st.file_uploader("Upload CSV", type=["csv"])

    if file is not None:
        df = pd.read_csv(file)
        required_cols = {"Product Name", "Current Price", "Old Price", "Category"}
        missing = required_cols - set(df.columns)
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            # Predict for each row
            preds, dscs, confs = [], [], []
            for _, r in df.iterrows():
                pred, disc, conf = predict_one(model, r.to_dict())
                preds.append(int(pred))
                dscs.append(disc)
                confs.append(conf)

            df["High_Discount"] = preds
            df["Discount_Percent"] = dscs
            df["Confidence"] = np.round(confs, 4)

            st.success("Batch scoring complete.")
            st.dataframe(df, use_container_width=True)

            if show_save and st.toggle("Append all to history", value=False, key="append_batch"):
                for _, r in df.iterrows():
                    append_log({
                        "Product Name": r["Product Name"],
                        "Current Price": r["Current Price"],
                        "Old Price": r["Old Price"],
                        "Category": r["Category"],
                        "High_Discount": r["High_Discount"],
                        "Discount_Percent": r["Discount_Percent"],
                        "Confidence": r["Confidence"],
                    })
                st.caption("✅ Appended to history.")

            st.download_button(
                "Download Scored CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="scored_products.csv",
                mime="text/csv",
            )

