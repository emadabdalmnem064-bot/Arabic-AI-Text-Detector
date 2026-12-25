"""Local Streamlit interface; uses the saved pipeline, never trains."""
import streamlit as st
from predict import load_bundle, predict_text, MODEL_PATH
from preprocessing import MIN_ARABIC_WORDS, tokenize_arabic

st.set_page_config(page_title="Arabic AI Text Detector", page_icon="🔎", layout="centered")

@st.cache_resource
def get_model(modified_time):
    return load_bundle()

st.title("Arabic AI Text Detector")
st.caption("تصنيف النصوص العربية إلى بشرية أو مولدة بالذكاء الاصطناعي")
if not MODEL_PATH.exists():
    st.info("شغّل training.ipynb حتى مرحلة Model Saving أولًا، أو ضع ملف الموديل المدرب في مجلد models.")
    st.stop()
try:
    model = get_model(MODEL_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"تعذر تحميل الموديل: {exc}")
    st.stop()

st.caption(f"Model: {model['best_model']}  •  Training scope: {model['scope']}")
st.write("Training samples:", model["train_rows"])
st.write("Test accuracy:", model["test_metrics"]["Accuracy"])
st.write("Model path:", str(MODEL_PATH))

text = st.text_area("النص العربي", height=200, placeholder="اكتب أو الصق نصًا عربيًا هنا...")
st.caption(f"عدد الكلمات العربية: {len(tokenize_arabic(text))} (الحد الأدنى {MIN_ARABIC_WORDS})")
if st.button("تحليل النص", type="primary", use_container_width=True):
    try:
        result = predict_text(model, text)
        if result == "Human":
            st.success("التوقع: Human Written — نص بشري")
        else:
            st.warning("التوقع: AI Generated — نص مولد بالذكاء الاصطناعي")
    except ValueError:
        st.info(f"أدخل نصًا يحتوي على {MIN_ARABIC_WORDS} كلمة عربية على الأقل.")
    except Exception as exc:
        st.error(f"حدث خطأ أثناء التصنيف: {exc}")
st.divider()
