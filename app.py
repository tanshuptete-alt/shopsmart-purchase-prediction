import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------
# Page configuration (must be first Streamlit call)
# --------------------------------
st.set_page_config(
    page_title="ShopSmart Purchase Predictor",
    page_icon="🛒",
    layout="wide"
)

# --------------------------------
# Load saved model, encoder, feature columns
# Paths are relative to THIS file, not the terminal's working directory
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "shopsmart_model.pkl")
    encoder = joblib.load(BASE_DIR / "shopsmart_encoder.pkl")
    feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")
    return model, encoder, feature_columns


required = ["shopsmart_model.pkl", "shopsmart_encoder.pkl", "feature_columns.pkl"]
missing = [f for f in required if not (BASE_DIR / f).exists()]
if missing:
    st.error(f"Missing file(s) in {BASE_DIR}: {', '.join(missing)}")
    st.info(
        "Run the last cell of your notebook (the joblib.dump cell), then copy "
        "the .pkl files into the same folder as app.py."
    )
    st.stop()

model, encoder, feature_columns = load_artifacts()

# --------------------------------
# Header
# --------------------------------
st.title("🛒 ShopSmart")
st.subheader("E-Commerce Purchase Prediction")
st.write(
    "Enter customer browsing details to predict "
    "whether the customer is likely to make a purchase."
)
st.divider()

# --------------------------------
# Inputs
# --------------------------------
st.header("Customer Browsing Information")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Page Information")
    administrative = st.number_input("Administrative Pages", min_value=0, value=0)
    administrative_duration = st.number_input("Administrative Duration", min_value=0.0, value=0.0)
    informational = st.number_input("Informational Pages", min_value=0, value=0)
    informational_duration = st.number_input("Informational Duration", min_value=0.0, value=0.0)
    product_related = st.number_input("Product Related Pages", min_value=0, value=0)
    product_related_duration = st.number_input("Product Related Duration", min_value=0.0, value=0.0)
    page_values = st.number_input("Page Values", min_value=0.0, value=0.0)
    special_day = st.number_input("Special Day", min_value=0.0, max_value=1.0, value=0.0)

with col2:
    st.subheader("Visitor Information")
    bounce_rates = st.number_input("Bounce Rates", min_value=0.0, value=0.0)
    exit_rates = st.number_input("Exit Rates", min_value=0.0, value=0.0)

    # Only months present in the training data (Jan & Apr are not in the dataset)
    month = st.selectbox(
        "Month",
        ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    operating_systems = st.selectbox("Operating System", list(range(1, 9)))
    browser = st.selectbox("Browser", list(range(1, 14)))
    region = st.selectbox("Region", list(range(1, 10)))
    traffic_type = st.selectbox("Traffic Type", list(range(1, 21)))
    visitor_type = st.selectbox("Visitor Type", ["Returning_Visitor", "New_Visitor", "Other"])
    weekend = st.selectbox("Weekend", ["False", "True"])

st.divider()

# --------------------------------
# Prediction
# --------------------------------
if st.button("Predict Purchase", type="primary"):

    # Numeric columns (in the notebook, OperatingSystems/Browser/Region/TrafficType
    # were NOT one-hot encoded, so they stay numeric here)
    numeric_data = {
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_related_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "OperatingSystems": operating_systems,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "Weekend": int(weekend == "True"),
    }

    # The encoder was fitted ONLY on these two columns in the notebook
    categorical_data = {
        "Month": month,
        "VisitorType": visitor_type,
    }

    numeric_df = pd.DataFrame([numeric_data])
    categorical_df = pd.DataFrame([categorical_data])

    try:
        encoded_array = encoder.transform(categorical_df)
        if hasattr(encoded_array, "toarray"):
            encoded_array = encoded_array.toarray()

        encoded_df = pd.DataFrame(
            encoded_array,
            columns=encoder.get_feature_names_out(categorical_df.columns)
        )

        final_input = pd.concat([numeric_df, encoded_df], axis=1)

        # Match exact training column order
        final_input = final_input.reindex(columns=feature_columns, fill_value=0)

        prediction = model.predict(final_input)[0]

        st.divider()
        st.header("Prediction Result")

        if prediction == 1:
            st.success("🟢 Customer is likely to make a purchase!")
        else:
            st.warning("🔴 Customer is unlikely to make a purchase.")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(final_input)[0]
            st.subheader("Prediction Probability")
            st.metric("Purchase Probability", f"{probabilities[1] * 100:.2f}%")
            st.progress(float(probabilities[1]))
            st.caption(
                "This is the model's estimated probability, "
                "not a guarantee of purchase."
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.info(
            "Check that the encoder, feature columns, "
            "and model were saved from the same training workflow."
        )