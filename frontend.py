import streamlit as st
import matplotlib.pyplot as plt
from main import load_all_models, predict_sentiment

#  page heading 
st.set_page_config(
    page_title="Mental Health Sentiment Analyzer",
    # page_icon="",
    layout="centered"
)

# load models 
@st.cache_resource
def get_models():
    return load_all_models()

keras_model, w2v_model, le = get_models()

#  design 
st.title(" Mental Health Sentiment Analyzer")
st.markdown("Enter a statement below to detect the mental health condition.")
st.divider()

# input
user_input = st.text_area(
    label="Enter your statement here",
    placeholder="e.g. I have been feeling very anxious and cannot sleep at night...",
    height=150
)

# predict button
if st.button("Analyze", use_container_width=True):

    if user_input.strip() == "":
        st.warning("Please enter some text first.")

    else:
        with st.spinner("Analyzing..."):
            label, confidence, all_probs = predict_sentiment(
                user_input, keras_model, w2v_model, le
            )

        st.divider()

        # result
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Predicted Condition", value=label)
        with col2:
            st.metric(label="Confidence", value=f"{confidence * 100:.1f}%")

        st.divider()

        # probability bar chart
        st.subheader("Probability Distribution")
        sorted_probs = dict(sorted(all_probs.items(), key=lambda x: x[1], reverse=True))

        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh(
            list(sorted_probs.keys()),
            list(sorted_probs.values()),
            color='steelblue'
        )
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.bar_label(bars, fmt='%.2f', padding=3)
        plt.tight_layout()
        st.pyplot(fig)

        # warning for high risk labels
        if label in ["Suicidal", "Depression"]:
            st.error(
                "⚠️ This statement indicates serious mental health concerns. "
                "Please seek professional help immediately."
            )
        elif label in ["Anxiety", "Bipolar", "Stress"]:
            st.warning(
                "💛 This statement suggests mental health concerns. "
                "Consider speaking with a mental health professional."
            )
        else:
            st.success("✅ No critical mental health concerns detected.")
