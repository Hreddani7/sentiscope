"""Plotly chart builders for sentiment analysis dashboards."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

COLORS = {"positive": "#286d65", "neutral": "#6d7f7c", "negative": "#b42323"}


def probability_chart(probabilities: dict[str, float], *, horizontal: bool = True) -> go.Figure:
    """Build an accessible sentiment score chart."""
    labels = list(probabilities)
    values = [probabilities[key] for key in labels]
    fig = go.Figure(go.Bar(x=values if horizontal else labels, y=labels if horizontal else values, orientation="h" if horizontal else "v", marker_color=[COLORS.get(label, "#6d7f7c") for label in labels], text=[f"{value:.0%}" for value in values], textposition="outside"))
    fig.update_layout(template="plotly_white", margin=dict(l=8, r=38, t=14, b=10), height=220, showlegend=False, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"), xaxis=dict(range=[0, 1], tickformat=".0%", title=None), yaxis=dict(title=None, autorange="reversed"))
    return fig


def sentiment_donut(frame: pd.DataFrame) -> go.Figure:
    """Build the sentiment-distribution donut."""
    counts = frame["label"].value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
    fig = px.pie(names=counts.index, values=counts.values, hole=0.68, color=counts.index, color_discrete_map=COLORS)
    fig.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} reviews<extra></extra>")
    fig.update_layout(template="plotly_white", margin=dict(l=8, r=8, t=12, b=8), height=300, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"), legend_title_text="Sentiment")
    return fig


def length_histogram(frame: pd.DataFrame) -> go.Figure:
    """Build review word-count histogram."""
    fig = px.histogram(frame, x="word_count", nbins=18, color_discrete_sequence=["#286d65"])
    fig.update_layout(template="plotly_white", margin=dict(l=8, r=8, t=14, b=8), height=300, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"), xaxis_title="Words in review", yaxis_title="Reviews", bargap=0.12)
    return fig


def term_chart(terms: list[tuple[str, int]], title: str, color: str) -> go.Figure:
    """Build a ranked horizontal term-frequency chart."""
    terms = terms[:10]
    fig = go.Figure(go.Bar(x=[item[1] for item in terms], y=[item[0] for item in terms], orientation="h", marker_color=color, text=[item[1] for item in terms], textposition="outside"))
    fig.update_layout(template="plotly_white", title=title, margin=dict(l=8, r=26, t=38, b=8), height=300, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"), yaxis=dict(autorange="reversed", title=None), xaxis_title="Mentions")
    return fig


def comparison_chart(results: list[dict[str, Any]]) -> go.Figure:
    """Compare class probabilities across models."""
    fig = go.Figure()
    for sentiment in ("positive", "neutral", "negative"):
        fig.add_bar(name=sentiment.title(), x=[item["model_name"] for item in results], y=[item["probabilities"].get(sentiment, 0) for item in results], marker_color=COLORS[sentiment])
    fig.update_layout(template="plotly_white", barmode="group", margin=dict(l=10, r=10, t=20, b=30), height=340, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"), yaxis=dict(title="Normalized class score", tickformat=".0%", range=[0, 1]), legend_title_text="Sentiment")
    return fig


def confusion_matrix(true: list[str], pred: list[str]) -> go.Figure:
    """Build a three-class confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix as make_matrix
    labels = ["positive", "neutral", "negative"]
    matrix = make_matrix(true, pred, labels=labels)
    fig = go.Figure(go.Heatmap(z=matrix, x=["Predicted " + x for x in labels], y=["Actual " + x for x in labels], colorscale=[[0, "rgba(40,109,101,.08)"], [1, "#286d65"]], text=matrix, texttemplate="%{text}", showscale=False))
    fig.update_layout(template="plotly_white", margin=dict(l=8, r=8, t=18, b=8), height=330, font=dict(family="DM Sans, SentiScope Arabic, sans-serif", color="#172c2b"))
    return fig


def render_wordcloud(terms: list[tuple[str, int]]) -> Any:
    """Render an English word cloud or a PIL layout that preserves Arabic direction."""
    frequencies = {word: count for word, count in terms if word and count > 0}
    if not frequencies:
        return None
    has_arabic = any(any(0x0600 <= ord(char) <= 0x06FF for char in word) for word in frequencies)
    if not has_arabic:
        try:
            from wordcloud import WordCloud

            return WordCloud(
                width=1200,
                height=440,
                background_color="#ffffff",
                max_words=24,
                collocations=False,
                random_state=23,
                color_func=lambda *args, **kwargs: COLORS["positive"],
            ).generate_from_frequencies(frequencies).to_image()
        except Exception:
            pass

    from PIL import Image, ImageDraw, ImageFont

    width, height = 1200, 440
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)
    font_path = next(
        (
            str(path)
            for path in (
                Path(__file__).resolve().parents[1] / "static" / "fonts" / "NotoSansArabic-Regular.ttf",
                Path("/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"),
                Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
                Path("/usr/share/fonts/truetype/noto/NotoSansArabic-VF.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf"),
            )
            if path.is_file()
        ),
        None,
    )
    max_count = max(frequencies.values())
    x, y, row_height = 28, 24, 0
    for index, (word, count) in enumerate(sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:24]):
        size = 28 + round(48 * count / max_count)
        try:
            font = ImageFont.truetype(font_path, size=size) if font_path else ImageFont.load_default(size=size)
        except OSError:
            font = ImageFont.load_default(size=size)
        direction = "rtl" if any(0x0600 <= ord(char) <= 0x06FF for char in word) else "ltr"
        try:
            bounds = draw.textbbox((0, 0), word, font=font, direction=direction)
        except (TypeError, ValueError):
            direction = "ltr"
            bounds = draw.textbbox((0, 0), word, font=font)
        word_width = bounds[2] - bounds[0]
        word_height = bounds[3] - bounds[1]
        if x + word_width > width - 28:
            x = 28
            y += row_height + 18
            row_height = 0
        if y + word_height > height - 24:
            break
        color = COLORS["positive"] if index % 3 else "#172c2b"
        try:
            draw.text((x, y), word, font=font, fill=color, direction=direction)
        except (TypeError, ValueError):
            draw.text((x, y), word, font=font, fill=color)
        x += word_width + 26
        row_height = max(row_height, word_height)
    return image
