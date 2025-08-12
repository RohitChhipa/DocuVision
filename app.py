import streamlit as st
import tempfile

st.title("Multilingual Document Scanner + Classifier + Summarizer")

uploaded_file = st.file_uploader("Upload your document", type=["png","jpg","jpeg","tif","tiff","pdf","docx"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded_file.name.split('.')[-1]) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    st.info("Running OCR and extracting text...")
    extracted_text = extract_text(tmp_path)

    st.text_area("Extracted Text (Original Language)", extracted_text, height=200)

    st.info("Translating text to English...")
    translated_text = translate_text(extracted_text)
    st.text_area("Translated Text (English)", translated_text, height=200)

    st.info("Running classification...")
    final_cat, keyword_scores, llm_result = final_classification(translated_text)
    st.write(f"**Final Predicted Category:** {final_cat}")
    st.write("Keyword-based scores:", keyword_scores)
    st.write("LLM classification scores:", dict(zip(llm_result['labels'], llm_result['scores'])))

    st.info("Generating summary...")
    summary = summarize_large_text(translated_text)
    st.text_area("Summary", summary, height=200)
