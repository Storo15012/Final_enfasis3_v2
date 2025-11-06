# app_reviews.py
# Dash app para analizar opiniones: upload CSV, limpieza + lematización (spaCy ES),
# nube de palabras, top-10 palabras, histograma, clasificación de sentimientos (VADER),
# tabla con resultados, pie chart de clases y campo para clasificar un nuevo comentario.

import base64
import io
import re
from collections import Counter

import pandas as pd
import numpy as np

from dash import Dash, html, dcc, dash_table, Input, Output, State, ctx
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go

from wordcloud import WordCloud
from PIL import Image

# Sentiment
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# NLP: spaCy (lemmatización en español)
import spacy
try:
    nlp = spacy.load("es_core_news_sm")
except Exception:
    # Si por alguna razón no encuentra el modelo (ej. entorno local),
    # levantar error claro. En Render lo instalamos vía requirements (wheel URL).
    raise RuntimeError(
        "No se pudo cargar 'es_core_news_sm'. "
        "Asegúrate de que esté declarado en requirements_reviews.txt."
    )

# Stopwords: usaremos las de spaCy (ES) + algunas adicionales
SPACY_STOP_ES = nlp.Defaults.stop_words
EXTRA_STOP = {
    "sony", "auriculares", "audifonos", "audífonos",
    "wh1000xm5", "wh-1000xm5", "xm5", "xm4",
    "cascos", "headphones", "producto", "comprar", "compra",
    "día", "dias", "días", "hoy", "ayer",
    "mes", "meses", "año", "años"
}
STOPWORDS = set(SPACY_STOP_ES) | EXTRA_STOP

# ===== Utilidades de texto =====

URL_RE = re.compile(r"https?://\S+|www\.\S+")
NUM_RE = re.compile(r"\b\d+([.,]\d+)?\b")

def normalize_text(text: str) -> str:
    """Normaliza texto: minúsculas, elimina urls, números y espacios extra."""
    text = text or ""
    text = text.lower().strip()
    text = URL_RE.sub(" ", text)
    text = NUM_RE.sub(" ", text)
    # quitar emojis/control: spaCy los ignora si no son alpha
    text = re.sub(r"\s+", " ", text)
    return text

def lemmatize_es(text: str) -> list:
    """
    Lematiza en español y devuelve lista de tokens lematizados
    filtrando puntuación, espacios, tokens no alfabéticos y stopwords.
    """
    doc = nlp(text)
    lemmas = []
    for t in doc:
        if t.is_space or t.is_punct or not t.is_alpha:
            continue
        lemma = t.lemma_.lower().strip()
        if not lemma or lemma in STOPWORDS:
            continue
        lemmas.append(lemma)
    return lemmas

def preprocess_and_tokenize(text: str) -> list:
    """Pipeline completo: normaliza -> lematiza (ES) -> devuelve lista de lemas."""
    norm = normalize_text(text)
    return lemmatize_es(norm)

# ===== Sentiment =====

analyzer = SentimentIntensityAnalyzer()

def vader_label(text: str) -> dict:
    """
    Aplica VADER: produce compound y clase {positivo, neutral, negativo}
    Thresholds estándar de VADER: >= 0.05 pos, <= -0.05 neg, else neu.
    """
    text = text or ""
    scores = analyzer.polarity_scores(text)
    comp = scores["compound"]
    if comp >= 0.05:
        label = "positivo"
    elif comp <= -0.05:
        label = "negativo"
    else:
        label = "neutral"
    return {"compound": comp, "label": label}

# ===== Dash App =====

external_stylesheets = [dbc.themes.FLATLY]
app = Dash(__name__, external_stylesheets=external_stylesheets)
server = app.server

app.title = "Análisis de Opiniones"

# Almacenamiento de datos en cliente
app.layout = dbc.Container([
    html.H2("Análisis de Opiniones – PLN + Sentimientos", className="mt-3 text-primary"),
    html.P("Sube un CSV con una columna de opiniones (p. ej., 'opinion', 'comentario', 'review').", className="mb-2"),

    dbc.Row([
        dbc.Col([
            dcc.Upload(
                id="upload-data",
                children=html.Div([
                    "Arrastra y suelta o ",
                    html.A("haz clic para seleccionar CSV")
                ]),
                style={
                    "width": "100%", "height": "60px", "lineHeight": "60px",
                    "borderWidth": "1px", "borderStyle": "dashed",
                    "borderRadius": "8px", "textAlign": "center"
                },
                multiple=False,
                accept=".csv"
            ),
            html.Small("Se aceptan columnas: opinion, opinión, comentario(s), review, text, texto.", className="text-muted"),
            dcc.Store(id="store-data"),  # guardamos DF procesado (JSON)
            dcc.Store(id="store-display"),  # control de estado
        ], md=6),
        dbc.Col([
            html.Label("Campo de texto rápido (clasificar sentimiento):"),
            dcc.Textarea(id="new-text", style={"width":"100%","height":"90px"}, placeholder="Escribe un comentario..."),
            dbc.Button("Clasificar", id="btn-classify", color="primary", className="mt-2"),
            html.Div(id="new-text-output", className="mt-2"),
        ], md=6)
    ], className="my-3"),

    dbc.Row([
        dbc.Col([
            html.H5("Nube de palabras (lemmas, sin stopwords)"),
            html.Div(id="wordcloud-div"),
        ], md=6),
        dbc.Col([
            html.H5("Top-10 palabras más frecuentes (lemmatizadas)"),
            dcc.Graph(id="bar-top10")
        ], md=6),
    ]),

    dbc.Row([
        dbc.Col([
            html.H5("Gráfico adicional: longitud de opiniones (caracteres)"),
            dcc.Graph(id="hist-length")
        ], md=6),
        dbc.Col([
            html.H5("Clasificación de sentimientos"),
            dcc.Graph(id="pie-sentiment")
        ], md=6),
    ]),

    dbc.Row([
        dbc.Col([
            html.H5("Tabla de resultados"),
            dash_table.DataTable(
                id="table-results",
                columns=[
                    {"name":"opinion", "id":"opinion"},
                    {"name":"sentimiento", "id":"sentimiento"},
                    {"name":"compound", "id":"compound"},
                    {"name":"tokens (lemmas)", "id":"tokens"}
                ],
                page_size=10,
                style_table={"overflowX":"auto"},
                style_cell={"fontSize":12,"fontFamily":"Arial"},
                sort_action="native",
                filter_action="native"
            )
        ])
    ], className="my-3")
], fluid=True)

# ===== Helpers de DF =====

CANDIDATE_COLS = ["opinion", "opinión", "review", "comentario", "comentarios", "text", "texto"]

def parse_contents(contents: str, filename: str) -> pd.DataFrame:
    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    df = pd.read_csv(io.StringIO(decoded.decode("utf-8", errors="ignore")))
    # Detectar columna de texto
    cols_lower = {c.lower(): c for c in df.columns}
    text_col = None
    for c in CANDIDATE_COLS:
        if c in cols_lower:
            text_col = cols_lower[c]
            break
    if text_col is None:
        # Si no se encontró, usa la primera columna string-like
        for c in df.columns:
            if df[c].dtype == object:
                text_col = c
                break
    if text_col is None:
        raise ValueError("No se encontró columna de texto en el CSV.")
    # Renombrar a 'opinion'
    df = df.rename(columns={text_col: "opinion"})
    df["opinion"] = df["opinion"].astype(str)
    return df[["opinion"]].copy()

def build_processed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Devuelve DF con: opinion, tokens (lemmatizados), compound, sentimiento, length.
    """
    tokens_list = []
    compounds = []
    labels = []
    lengths = []
    for txt in df["opinion"].tolist():
        toks = preprocess_and_tokenize(txt)
        tokens_list.append(" ".join(toks))
        res = vader_label(txt)  # Ojo: sentimiento sobre el texto original (no tokens)
        compounds.append(res["compound"])
        labels.append(res["label"])
        lengths.append(len(txt))
    out = df.copy()
    out["tokens"] = tokens_list
    out["compound"] = np.round(compounds, 4)
    out["sentimiento"] = labels
    out["length_chars"] = lengths
    return out

def make_wordcloud(toks_series: pd.Series) -> Image.Image:
    """
    Genera WordCloud desde cadena concatenada de lemas.
    """
    text_all = " ".join([t for t in toks_series if isinstance(t, str)])
    if not text_all.strip():
        text_all = "sin_datos"
    wc = WordCloud(
        width=900, height=500,
        background_color="white",
        max_words=150,
        collocations=False
    ).generate(text_all)
    return wc.to_image()

# ===== Callbacks =====

@app.callback(
    Output("store-data", "data"),
    Output("store-display", "data"),
    Input("upload-data", "contents"),
    State("upload-data", "filename"),
    prevent_initial_call=True
)
def handle_upload(contents, filename):
    if contents is None:
        return None, {"has_data": False}
    try:
        df = parse_contents(contents, filename)
        dfo = build_processed(df)
        return dfo.to_json(orient="records"), {"has_data": True}
    except Exception as e:
        return None, {"has_data": False}

@app.callback(
    Output("wordcloud-div", "children"),
    Output("bar-top10", "figure"),
    Output("hist-length", "figure"),
    Output("pie-sentiment", "figure"),
    Output("table-results", "data"),
    Input("store-data", "data"),
    prevent_initial_call=True
)
def update_visuals(data_json):
    if not data_json:
        return html.Div("Sube un CSV para visualizar."), go.Figure(), go.Figure(), go.Figure(), []

    df = pd.DataFrame.from_records(pd.read_json(io.StringIO(data_json)))
    # WordCloud
    img = make_wordcloud(df["tokens"])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    wc_component = html.Img(src=f"data:image/png;base64,{encoded}", style={"maxWidth":"100%"})

    # Top-10 palabras (desde tokens/lemmas)
    all_tokens = []
    for row in df["tokens"].tolist():
        if isinstance(row, str):
            all_tokens.extend(row.split())
    cnt = Counter(all_tokens)
    top10 = cnt.most_common(10)
    if not top10:
        top10 = [("sin_datos", 1)]
    top_df = pd.DataFrame(top10, columns=["palabra", "frecuencia"])
    fig_bar = px.bar(top_df, x="palabra", y="frecuencia", title="Top-10 palabras (lemmatizadas)")
    fig_bar.update_layout(margin=dict(l=10, r=10, t=50, b=10))

    # Histograma de longitudes
    fig_hist = px.histogram(df, x="length_chars", nbins=20, title="Longitud de opiniones (caracteres)")
    fig_hist.update_layout(margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Caracteres")

    # Pie de sentimientos
    pie_df = df["sentimiento"].value_counts().reset_index()
    pie_df.columns = ["clase", "cuenta"]
    fig_pie = px.pie(pie_df, values="cuenta", names="clase", title="Distribución de sentimientos")

    # Tabla
    show_cols = df[["opinion", "sentimiento", "compound", "tokens"]].to_dict("records")
    return wc_component, fig_bar, fig_hist, fig_pie, show_cols

@app.callback(
    Output("new-text-output", "children"),
    Input("btn-classify", "n_clicks"),
    State("new-text", "value"),
    prevent_initial_call=True
)
def classify_new(n, text):
    res = vader_label(text or "")
    badge_color = {"positivo":"success","neutral":"secondary","negativo":"danger"}[res["label"]]
    return html.Div([
        html.Span(f"Sentimiento: {res['label'].upper()}  (compound={res['compound']:.3f})",
                  className=f"badge bg-{badge_color}")
    ])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050)
