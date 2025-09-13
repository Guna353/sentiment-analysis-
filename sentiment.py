import gradio as gr
from transformers import pipeline

sentiment_pipeline = pipeline("sentiment-analysis")

def analyze_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    result = sentiment_pipeline(text)[0]
    label = result['label']
    score = round(result['score'] * 100, 2)
    return f"📝 Sentiment: **{label}** (Confidence: {score}%)"


interface = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(lines=4, placeholder="Type something to analyze sentiment..."),
    outputs="markdown",
    title="🧠 Sentiment Analysis Tool",
    description="Enter text and get instant sentiment (Positive / Negative / Neutral)."
)

if __name__ == "__main__":
    interface.launch(share=True)
