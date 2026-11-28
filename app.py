import ast
import re
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dash import Dash, dcc, html, Input, Output, State, ctx, no_update


# ============================================================
# THE COZY KITCHEN | RECIPE ATLAS V6
# ============================================================
#
# FEATURES
# 1. What's in Your Kitchen? - Ingredient Recipe Finder
# 2. Find Your Cooking Mood - Interactive Recipe Quiz
# 3. The Recipe Lab:
#    - Cooking Time vs. Ratings
#    - Interactive Recipe Complexity Plates (NEW)
#    - Interactive Cooking-Time Explorer (NEW)
#    - Ingredient Matrix Heatmap
#
# REQUIRED FOR DEPLOYMENT
# cozy_food_cache_v5.pkl
# Original RAW_recipes.csv and RAW_interactions.csv only needed to rebuild cache
#
# ============================================================


# ============================================================
# 1. PATHS AND DESIGN
# ============================================================

ROOT = Path(__file__).resolve().parent

RECIPES_FILE = ROOT / "RAW_recipes.csv"
REVIEWS_FILE = ROOT / "RAW_interactions.csv"

CACHE_FILE = ROOT / "cozy_food_cache_v5.pkl"

CREAM = "#FFF8ED"
PAPER = "#FFFEFA"
WHITE = "#FFFFFF"
INK = "#41372F"
RUST = "#C86645"
OLIVE = "#667A45"
HONEY = "#E8B85B"
MUTED = "#8C7D6B"
LINE = "#EDE0CD"
SAGE = "#A2B48C"
ROSE = "#D9988C"
BLUE = "#8E9EAC"

PALETTE = [
    RUST, OLIVE, HONEY, BLUE, ROSE,
    SAGE, "#A58365", "#78A6A0", "#AA8FBC"
]

FONT = "Trebuchet MS, Arial, sans-serif"


# ============================================================
# 2. FOOD THEMES
# ============================================================

THEMES = {
    "🍗 Chicken": [
        "chicken", "chicken-breasts",
        "chicken-thighs-legs"
    ],
    "🍝 Pasta": [
        "pasta", "pasta-rice-and-grains"
    ],
    "🍪 Desserts": [
        "desserts"
    ],
    "🍳 Breakfast": [
        "breakfast", "brunch"
    ],
    "🥦 Vegetarian": [
        "vegetarian"
    ],
    "🐟 Seafood": [
        "seafood", "fish", "shrimp"
    ],
    "🍲 Soup & Stew": [
        "soups-stews", "stews"
    ],
    "🍞 Baking": [
        "breads", "cookies-and-brownies", "cakes"
    ]
}


# ============================================================
# 3. DATA HELPERS
# ============================================================

def as_list(value):

    if isinstance(value, list):
        return value

    try:
        parsed = ast.literal_eval(str(value))

        if isinstance(parsed, list):
            return parsed

    except (ValueError, SyntaxError, TypeError):
        pass

    return []


def make_slug(name):

    name = unicodedata.normalize(
        "NFKD", str(name)
    )

    name = (
        name.encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )

    return (
        re.sub(r"[^a-z0-9]+", "-", name)
        .strip("-") or "recipe"
    )


def recipe_url(name, recipe_id):

    return (
        "https://www.food.com/recipe/"
        f"{make_slug(name)}-{int(recipe_id)}"
    )


def get_theme(value):

    tags = {
        str(tag).lower()
        for tag in as_list(value)
    }

    for theme, keywords in THEMES.items():

        if any(tag in tags for tag in keywords):
            return theme

    return "🍽️ Other"


def get_calories(value):

    values = as_list(value)

    try:
        return float(values[0]) if values else np.nan

    except (ValueError, TypeError):
        return np.nan


# ============================================================
# 4. LOAD FOOD.COM DATA
# ============================================================

def prepare_data():

    if CACHE_FILE.exists():

        print("Loading Food.com cache...")

        cached = pd.read_pickle(CACHE_FILE)

        cached["ingredients_list"] = (
            cached["ingredients_list"].apply(as_list)
        )

        return cached

    if not RECIPES_FILE.exists():

        raise FileNotFoundError(
            "RAW_recipes.csv is missing."
        )

    if not REVIEWS_FILE.exists():

        raise FileNotFoundError(
            "RAW_interactions.csv is missing."
        )

    print("Loading Food.com recipes...")

    recipes = pd.read_csv(
        RECIPES_FILE,
        usecols=[
            "id", "name", "minutes", "submitted",
            "tags", "ingredients",
            "n_ingredients", "n_steps", "nutrition"
        ]
    )

    for column in [
        "id", "minutes", "n_ingredients", "n_steps"
    ]:

        recipes[column] = pd.to_numeric(
            recipes[column],
            errors="coerce"
        )

    recipes = recipes.dropna(
        subset=["id", "name"]
    )

    recipes = recipes[
        recipes["minutes"].between(5, 240)
        & recipes["n_ingredients"].between(2, 25)
    ].copy()

    recipes["id"] = recipes["id"].astype(int)

    recipes["theme"] = (
        recipes["tags"].apply(get_theme)
    )

    recipes["ingredients_list"] = (
        recipes["ingredients"].apply(
            lambda value: sorted({
                str(item).strip().lower()
                for item in as_list(value)
                if str(item).strip()
            })
        )
    )

    recipes["calories"] = (
        recipes["nutrition"].apply(get_calories)
    )

    recipes["year"] = pd.to_datetime(
        recipes["submitted"],
        errors="coerce"
    ).dt.year

    print("Aggregating real Food.com ratings...")

    rating_parts = []

    for chunk in pd.read_csv(
        REVIEWS_FILE,
        usecols=["recipe_id", "rating"],
        chunksize=250000
    ):

        chunk["rating"] = pd.to_numeric(
            chunk["rating"],
            errors="coerce"
        )

        chunk = chunk[
            chunk["rating"].between(1, 5)
        ]

        if not chunk.empty:

            rating_parts.append(
                chunk.groupby("recipe_id")["rating"]
                .agg(["sum", "count"])
            )

    if not rating_parts:
        raise ValueError("No valid ratings found.")

    totals = (
        pd.concat(rating_parts)
        .groupby(level=0)
        .sum()
    )

    totals["avg_rating"] = (
        totals["sum"] / totals["count"]
    )

    totals = totals.rename(
        columns={"count": "review_count"}
    )

    recipes = recipes.merge(
        totals[["avg_rating", "review_count"]],
        left_on="id",
        right_index=True,
        how="left"
    )

    recipes = recipes[
        recipes["review_count"] >= 3
    ].copy()

    recipes["review_count"] = (
        recipes["review_count"].astype(int)
    )

    groups = []

    for theme, group in recipes.groupby("theme"):

        groups.append(
            group.sample(
                n=min(1800, len(group)),
                random_state=42
            )
        )

    if not groups:
        raise ValueError("No eligible recipes found.")

    recipes = pd.concat(
        groups, ignore_index=True
    )

    recipes["url"] = [
        recipe_url(name, recipe_id)
        for name, recipe_id in zip(
            recipes["name"], recipes["id"]
        )
    ]

    recipes = recipes[
        [
            "id", "name", "minutes", "year",
            "theme", "ingredients_list",
            "n_ingredients", "n_steps",
            "calories", "avg_rating",
            "review_count", "url"
        ]
    ].reset_index(drop=True)

    recipes.to_pickle(CACHE_FILE)

    print(f"Prepared {len(recipes):,} recipes.")

    return recipes


df = prepare_data()


# ============================================================
# 5. OPTIONS
# ============================================================

ingredient_counts = Counter(
    ingredient
    for items in df["ingredients_list"]
    for ingredient in items
)

INGREDIENT_OPTIONS = [
    {
        "label": f"{name.title()} ({count:,})",
        "value": name
    }
    for name, count
    in ingredient_counts.most_common()
]

THEME_OPTIONS = [
    {
        "label": "🍽️ All dishes",
        "value": "All"
    }
] + [
    {
        "label": theme,
        "value": theme
    }
    for theme in sorted(df["theme"].unique())
]


# ============================================================
# 6. VISUAL COMPONENT HELPERS
# ============================================================

def panel(children, extra_style=None):

    style = {
        "backgroundColor": PAPER,
        "border": f"1px solid {LINE}",
        "borderRadius": "22px",
        "padding": "25px",
        "boxShadow": "0 6px 24px rgba(86,58,32,0.045)"
    }

    style.update(extra_style or {})

    return html.Div(children, style=style)


def metric_card(label, value):

    return panel([

        html.Div(
            label,
            style={
                "color": MUTED,
                "fontSize": "14px"
            }
        ),

        html.Div(
            value,
            style={
                "fontSize": "32px",
                "fontWeight": "800",
                "color": INK,
                "marginTop": "12px"
            }
        )

    ])


def section_heading(title, subtitle):

    return html.Div([

        html.H3(
            title,
            style={
                "fontSize": "26px",
                "color": INK,
                "margin": "0 0 10px"
            }
        ),

        html.P(
            subtitle,
            style={
                "fontSize": "15px",
                "color": MUTED,
                "lineHeight": "1.6",
                "margin": "0 0 18px"
            }
        )

    ])


def chart_card(title, subtitle, chart_id, height=700):

    return panel([

        section_heading(title, subtitle),

        dcc.Graph(
            id=chart_id,

            config={
                "displayModeBar": True,
                "displaylogo": False,
                "scrollZoom": True,
                "responsive": True
            },

            style={
                "width": "100%",
                "height": f"{height}px"
            }
        )

    ])


def style_chart(fig, height=700, legend=False):

    fig.update_layout(
        height=height,
        autosize=True,

        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,

        font=dict(
            family=FONT,
            color=INK,
            size=16
        ),

        margin=dict(
            l=75, r=40, t=60, b=90
        ),

        hoverlabel=dict(
            bgcolor=WHITE,
            font_size=15
        ),

        showlegend=legend,
        hovermode="closest",

        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(size=14)
        )
    )

    fig.update_xaxes(
        gridcolor=LINE,
        zeroline=False,
        title_font=dict(size=18),
        tickfont=dict(size=15),
        automargin=True
    )

    fig.update_yaxes(
        gridcolor=LINE,
        zeroline=False,
        title_font=dict(size=18),
        tickfont=dict(size=15),
        automargin=True
    )

    return fig


def empty_chart(message="No matching recipes"):

    fig = go.Figure()

    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=19,
            color=MUTED
        )
    )

    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)

    return style_chart(fig)


def filter_data(theme, max_minutes, min_reviews):

    data = df[
        (df["minutes"] <= max_minutes)
        & (df["review_count"] >= min_reviews)
    ].copy()

    if theme != "All":

        data = data[
            data["theme"] == theme
        ]

    return data


# ============================================================
# 7. RECIPE CARD
# ============================================================

def recipe_card(row, compact=False):

    preview = ", ".join(
        item.title()
        for item in row.ingredients_list[:8]
    )

    if len(row.ingredients_list) > 8:
        preview += "..."

    return panel([

        html.Div(
            row.theme,
            style={
                "color": RUST,
                "fontSize": "13px",
                "fontWeight": "800"
            }
        ),

        html.H3(
            str(row.name).title(),
            style={
                "color": INK,
                "fontSize": "21px",
                "lineHeight": "1.35",
                "margin": "10px 0"
            }
        ),

        html.Div(
            f"⭐ {row.avg_rating:.2f}/5 "
            f"· {int(row.review_count)} ratings",
            style={
                "color": OLIVE,
                "fontWeight": "700",
                "fontSize": "14px"
            }
        ),

        html.P(
            f"⏱️ {int(row.minutes)} minutes "
            f"· 🧄 {int(row.n_ingredients)} ingredients",
            style={
                "color": MUTED,
                "fontSize": "14px"
            }
        ),

        html.P(
            preview,
            style={
                "color": MUTED,
                "fontSize": "13px",
                "lineHeight": "1.7",
                "flex": "1"
            }
        ),

        html.A(
            "🍴 View Full Recipe ↗",
            href=recipe_url(row.name, row.id),
            target="_blank",
            rel="noopener noreferrer",

            style={
                "display": "inline-block",
                "backgroundColor": RUST,
                "color": WHITE,
                "fontWeight": "800",
                "padding": "12px 16px",
                "borderRadius": "11px",
                "textDecoration": "none",
                "marginTop": "12px"
            }
        )

    ], extra_style={
        "display": "flex",
        "flexDirection": "column",
        "alignItems": "flex-start",
        "minHeight": "260px" if compact else "310px"
    })


# ============================================================
# 8. NEW COMPLEXITY GROUPS
# ============================================================

COMPLEXITY_GROUPS = [

    {
        "key": "simple",
        "name": "Simple",
        "range": "2–5 ingredients",
        "min": 2,
        "max": 5,
        "emoji": "🥪"
    },

    {
        "key": "everyday",
        "name": "Everyday",
        "range": "6–8 ingredients",
        "min": 6,
        "max": 8,
        "emoji": "🍳"
    },

    {
        "key": "intermediate",
        "name": "Intermediate",
        "range": "9–11 ingredients",
        "min": 9,
        "max": 11,
        "emoji": "🥘"
    },

    {
        "key": "elaborate",
        "name": "Elaborate",
        "range": "12–15 ingredients",
        "min": 12,
        "max": 15,
        "emoji": "👨‍🍳"
    },

    {
        "key": "project",
        "name": "Kitchen Project",
        "range": "16+ ingredients",
        "min": 16,
        "max": 25,
        "emoji": "🔥"
    }
]

GROUP_BY_KEY = {
    group["key"]: group
    for group in COMPLEXITY_GROUPS
}

def complexity_subset(data, group_key):

    group = GROUP_BY_KEY[group_key]

    return data[
        data["n_ingredients"].between(
            group["min"],
            group["max"]
        )
    ].copy()


def complexity_summary(data):

    summaries = []

    for group in COMPLEXITY_GROUPS:

        subset = complexity_subset(
            data,
            group["key"]
        )

        count = len(subset)

        if count:

            # Each recipe receives equal weight.
            average_rating = float(
                subset["avg_rating"].mean()
            )

        else:
            average_rating = None

        summaries.append({
            **group,
            "count": count,
            "rating": average_rating
        })

    return summaries


# ============================================================
# 9. QUIZ CONFIGURATION
# ============================================================

QUIZ_QUESTIONS = [

    {
        "title": "⏱️ How much time do you have?",
        "subtitle": "Choose how long you'd like to spend cooking.",
        "options": [
            ("⚡ Quick & easy (up to 30 minutes)", "quick"),
            ("🍳 A little effort (up to 60 minutes)", "medium"),
            ("👨‍🍳 Plenty of time", "long")
        ]
    },

    {
        "title": "🧩 How involved should the recipe be?",
        "subtitle": (
            "We'll consider ingredients and preparation steps."
        ),
        "options": [
            ("🥪 Keep it simple", "simple"),
            ("🥘 A little creativity", "balanced"),
            ("🔥 Give me a cooking project", "project")
        ]
    },

    {
        "title": "🍽️ What sounds good right now?",
        "subtitle": "Choose the food you're craving.",
        "options": [
            ("🍗 Something savory", "savory"),
            ("🍲 Warm and comforting", "cozy"),
            ("🍪 Something sweet", "sweet"),
            ("🌍 I'm open to anything", "anything")
        ]
    },

    {
        "title": "⭐ What matters most?",
        "subtitle": "How should we rank your recommendations?",
        "options": [
            ("⭐ Highly rated", "rating"),
            ("❤️ Popular with reviewers", "popular"),
            ("🎲 Surprise me", "surprise")
        ]
    }
]


QUIZ_THEME_MAP = {
    "savory": [
        "🍗 Chicken", "🍝 Pasta", "🐟 Seafood",
        "🥦 Vegetarian", "🍽️ Other"
    ],
    "cozy": [
        "🍲 Soup & Stew", "🍝 Pasta",
        "🍳 Breakfast", "🍞 Baking"
    ],
    "sweet": [
        "🍪 Desserts", "🍞 Baking"
    ]
}


def quiz_question(index):

    question = QUIZ_QUESTIONS[index]

    return html.Div([

        section_heading(
            question["title"],
            question["subtitle"]
        ),

        dcc.RadioItems(
            id=f"quiz-answer-{index}",

            options=[
                {"label": label, "value": value}
                for label, value in question["options"]
            ],

            value=None,

            labelStyle={
                "display": "block",
                "padding": "18px",
                "backgroundColor": CREAM,
                "borderRadius": "14px",
                "marginBottom": "12px",
                "fontSize": "17px",
                "cursor": "pointer",
                "border": f"1px solid {LINE}"
            },

            inputStyle={
                "marginRight": "12px",
                "accentColor": RUST
            }
        )

    ], id=f"quiz-question-{index}")


# ============================================================
# 10. INITIALIZE DASH
# ============================================================

app = Dash(__name__)

server = app.server

app.title = "The Cozy Kitchen | Recipe Atlas"


# ============================================================
# 11. WEBSITE LAYOUT
# ============================================================

app.layout = html.Div([

    # Stores the selected complexity group.
    dcc.Store(
        id="selected-complexity",
        data="everyday"
    ),

    # Selected cooking-time range in the interactive chart.
    # None means the most common range for the current complexity group.
    dcc.Store(
        id="selected-time-bin",
        data=None
    ),

    # --------------------------------------------------------
    # NAVIGATION HEADER
    # --------------------------------------------------------

    html.Div([

        html.Strong(
            "🍲 THE COZY KITCHEN",
            style={
                "fontSize": "20px",
                "letterSpacing": "1.5px",
                "color": INK
            }
        ),

        html.Span(
            "RECIPE ATLAS · FOOD.COM",
            style={
                "fontSize": "13px",
                "color": MUTED
            }
        )

    ], style={
        "display": "flex",
        "justifyContent": "space-between",
        "flexWrap": "wrap",
        "gap": "12px",
        "paddingBottom": "22px",
        "borderBottom": f"1px solid {LINE}"
    }),

    # --------------------------------------------------------
    # HERO
    # --------------------------------------------------------

    html.Div([

        html.Div(
            "🍅 MADE FOR CURIOUS HOME COOKS",
            style={
                "color": RUST,
                "fontWeight": "800",
                "fontSize": "13px",
                "letterSpacing": "2px"
            }
        ),

        html.H1(
            "Find something delicious.",
            style={
                "fontSize": "clamp(35px, 5vw, 60px)",
                "margin": "12px 0",
                "lineHeight": "1.15"
            }
        ),

        html.P(
            "Explore cooking inspiration, real recipes, "
            "and the science behind what makes food popular.",
            style={
                "color": MUTED,
                "fontSize": "19px",
                "lineHeight": "1.6"
            }
        )

    ], style={
        "padding": "42px 0 28px"
    }),

    # --------------------------------------------------------
    # SHARED FILTERS
    # --------------------------------------------------------

    panel([

        html.H3(
            "🧂 Set Your Kitchen Preferences",
            style={"marginTop": "0"}
        ),

        html.Div([

            html.Div([
                html.Label("🍽️ Dish Category"),

                dcc.Dropdown(
                    id="theme",
                    options=THEME_OPTIONS,
                    value="All",
                    clearable=False
                )
            ], style={
                "flex": "1",
                "minWidth": "200px"
            }),

            html.Div([
                html.Label("⏱️ Maximum Cooking Time"),

                dcc.Slider(
                    id="time",
                    min=15,
                    max=240,
                    step=15,
                    value=240,

                    marks={
                        15: "15m",
                        60: "1h",
                        120: "2h",
                        180: "3h",
                        240: "4h"
                    },

                    tooltip={
                        "placement": "bottom",
                        "always_visible": True
                    }
                )
            ], style={
                "flex": "1.5",
                "minWidth": "240px"
            }),

            html.Div([
                html.Label("⭐ Minimum Reviews"),

                dcc.Dropdown(
                    id="reviews",

                    options=[
                        {
                            "label": f"{n}+ reviews",
                            "value": n
                        }
                        for n in [3, 5, 10, 25, 50]
                    ],

                    value=3,
                    clearable=False
                )
            ], style={
                "flex": "1",
                "minWidth": "185px"
            })

        ], style={
            "display": "flex",
            "gap": "30px",
            "flexWrap": "wrap",
            "alignItems": "center"
        })

    ]),

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    html.Div(
        id="kpis",
        style={
            "display": "grid",
            "gridTemplateColumns": (
                "repeat(auto-fit, minmax(200px, 1fr))"
            ),
            "gap": "18px",
            "margin": "25px 0 32px"
        }
    ),

    # --------------------------------------------------------
    # MAIN TABS
    # --------------------------------------------------------

    dcc.Tabs(
        id="tabs",
        value="finder",

        children=[
            dcc.Tab(
                label="🥕 What Can I Cook?",
                value="finder"
            ),

            dcc.Tab(
                label="🧑‍🍳 Cooking Mood",
                value="mood"
            ),

            dcc.Tab(
                label="🔬 The Recipe Lab",
                value="lab"
            )
        ],

        colors={
            "border": LINE,
            "primary": RUST,
            "background": CREAM
        }
    ),

    # ========================================================
    # TAB 1: RECIPE FINDER
    # ========================================================

    html.Div(
        id="finder-area",

        children=[

            html.H2(
                "🥕 What's in your kitchen?",
                style={
                    "fontSize": "32px",
                    "marginTop": "38px"
                }
            ),

            html.P(
                "Choose ingredients you have and discover "
                "recipes that use them.",
                style={
                    "color": MUTED,
                    "fontSize": "17px"
                }
            ),

            panel([

                html.Div([

                    html.Div([
                        html.Label(
                            "🧄 Ingredients in Your Pantry"
                        ),

                        dcc.Dropdown(
                            id="pantry",
                            options=INGREDIENT_OPTIONS,
                            multi=True,
                            searchable=True,
                            placeholder="Try garlic, chicken, rice..."
                        )

                    ], style={
                        "flex": "2",
                        "minWidth": "260px"
                    }),

                    html.Div([
                        html.Label("🔎 Match Type"),

                        dcc.RadioItems(
                            id="match",

                            options=[
                                {
                                    "label": " All selected",
                                    "value": "all"
                                },
                                {
                                    "label": " Any selected",
                                    "value": "any"
                                }
                            ],

                            value="all",
                            inline=True,

                            inputStyle={
                                "marginLeft": "10px"
                            }
                        )

                    ], style={
                        "flex": "1",
                        "minWidth": "190px"
                    }),

                    html.Div([
                        html.Label("↕️ Sort Recipes"),

                        dcc.Dropdown(
                            id="sort",

                            options=[
                                {
                                    "label": "Most Reviewed",
                                    "value": "reviews"
                                },
                                {
                                    "label": "Highest Rated (10+)",
                                    "value": "rating"
                                },
                                {
                                    "label": "Quickest",
                                    "value": "quick"
                                },
                                {
                                    "label": "Fewest Ingredients",
                                    "value": "simple"
                                }
                            ],

                            value="reviews",
                            clearable=False
                        )

                    ], style={
                        "flex": "1",
                        "minWidth": "200px"
                    })

                ], style={
                    "display": "flex",
                    "gap": "25px",
                    "flexWrap": "wrap",
                    "alignItems": "center"
                })

            ]),

            html.Div(
                id="finder-results",
                style={"marginTop": "28px"}
            )
        ]
    ),

    # ========================================================
    # TAB 2: COOKING MOOD QUIZ
    # ========================================================

    html.Div(
        id="mood-area",

        children=[

            html.H2(
                "🧑‍🍳 Find Your Cooking Mood",
                style={
                    "fontSize": "32px",
                    "marginTop": "38px"
                }
            ),

            html.P(
                "Not sure what to cook? Answer four "
                "questions and discover recipes "
                "that match your mood.",
                style={
                    "color": MUTED,
                    "fontSize": "17px"
                }
            ),

            panel([

                dcc.Store(
                    id="quiz-step",
                    data=0
                ),

                html.Div(
                    id="quiz-progress-label",
                    style={
                        "fontWeight": "800",
                        "color": OLIVE,
                        "fontSize": "14px",
                        "marginBottom": "10px"
                    }
                ),

                # Progress bar
                html.Div(
                    html.Div(
                        id="quiz-progress-fill",
                        style={
                            "height": "100%",
                            "width": "0%",
                            "backgroundColor": RUST,
                            "borderRadius": "999px"
                        }
                    ),
                    style={
                        "height": "8px",
                        "backgroundColor": LINE,
                        "borderRadius": "999px",
                        "marginBottom": "28px",
                        "overflow": "hidden"
                    }
                ),

                quiz_question(0),
                quiz_question(1),
                quiz_question(2),
                quiz_question(3),

                html.Div(
                    id="quiz-navigation",

                    children=[

                        html.Button(
                            "← Back",
                            id="quiz-back",
                            n_clicks=0,

                            style={
                                "padding": "13px 23px",
                                "backgroundColor": CREAM,
                                "border": f"1px solid {LINE}",
                                "borderRadius": "10px",
                                "cursor": "pointer",
                                "fontWeight": "700"
                            }
                        ),

                        html.Button(
                            "Next →",
                            id="quiz-next",
                            n_clicks=0,
                            disabled=True,

                            style={
                                "padding": "13px 23px",
                                "backgroundColor": RUST,
                                "border": "none",
                                "color": WHITE,
                                "borderRadius": "10px",
                                "cursor": "pointer",
                                "fontWeight": "800"
                            }
                        )

                    ],

                    style={
                        "display": "flex",
                        "justifyContent": "space-between",
                        "marginTop": "25px"
                    }
                ),

                html.Div(id="quiz-results"),

                html.Div(
                    id="quiz-restart-wrap",

                    children=[
                        html.Button(
                            "↻ Retake the Quiz",
                            id="quiz-restart",
                            n_clicks=0,

                            style={
                                "backgroundColor": OLIVE,
                                "border": "none",
                                "color": WHITE,
                                "padding": "13px 20px",
                                "borderRadius": "10px",
                                "fontWeight": "800",
                                "cursor": "pointer"
                            }
                        )
                    ],

                    style={
                        "display": "none",
                        "marginTop": "18px"
                    }
                )

            ], extra_style={"marginTop": "24px"}),

            html.P(
                "Recommendations use real recipe "
                "attributes, food tags, and user ratings.",
                style={
                    "color": MUTED,
                    "fontSize": "13px",
                    "marginTop": "17px"
                }
            )
        ]
    ),

    # ========================================================
    # TAB 3: RECIPE LAB
    # ========================================================

    html.Div(
        id="lab-area",

        children=[

            html.H2(
                "🔬 The Recipe Lab",
                style={
                    "fontSize": "32px",
                    "marginTop": "38px"
                }
            ),

            html.P(
                "Explore the relationships between "
                "cooking time, recipe complexity, "
                "ingredients, and ratings.",
                style={
                    "color": MUTED,
                    "fontSize": "17px"
                }
            ),

            # ------------------------------------------------
            # COOKING TIME CHART
            # ------------------------------------------------

            panel([

                section_heading(
                    "⏱️ Does More Time Mean Better Ratings?",
                    "Explore the cooking-time trend "
                    "or examine individual recipes."
                ),

                html.Div([

                    html.Div([
                        html.Label("📊 CHART VIEW"),

                        dcc.RadioItems(
                            id="time-chart-mode",

                            options=[
                                {
                                    "label": " Cooking Time Trend",
                                    "value": "trend"
                                },
                                {
                                    "label": " Individual Recipes",
                                    "value": "scatter"
                                }
                            ],

                            value="trend",
                            inline=True
                        )
                    ], style={
                        "flex": "1",
                        "minWidth": "280px"
                    }),

                    html.Div([
                        html.Label("📏 TIME GROUPING"),

                        dcc.Dropdown(
                            id="time-bin",
                            options=[
                                {
                                    "label": "Every 10 minutes",
                                    "value": 10
                                },
                                {
                                    "label": "Every 15 minutes",
                                    "value": 15
                                },
                                {
                                    "label": "Every 30 minutes",
                                    "value": 30
                                }
                            ],
                            value=15,
                            clearable=False
                        )
                    ], style={
                        "flex": "1",
                        "minWidth": "200px"
                    })

                ], style={
                    "display": "flex",
                    "gap": "25px",
                    "flexWrap": "wrap",
                    "marginBottom": "30px"
                }),

                html.Label(
                    "🔍 FOCUS ON A COOKING TIME RANGE",
                    style={
                        "fontWeight": "800",
                        "fontSize": "14px"
                    }
                ),

                dcc.RangeSlider(
                    id="time-range",
                    min=5,
                    max=240,
                    step=5,
                    value=[5, 120],
                    allowCross=False,

                    marks={
                        5: "5m",
                        30: "30m",
                        60: "1h",
                        90: "1.5h",
                        120: "2h",
                        180: "3h",
                        240: "4h"
                    },

                    tooltip={
                        "placement": "bottom",
                        "always_visible": True
                    }
                ),

                html.Div(
                    id="time-range-description",
                    style={
                        "color": OLIVE,
                        "fontWeight": "700",
                        "margin": "25px 0 10px"
                    }
                ),

                dcc.Graph(
                    id="time-rating",

                    config={
                        "displayModeBar": True,
                        "displaylogo": False,
                        "scrollZoom": True
                    },

                    style={
                        "width": "100%",
                        "height": "760px"
                    }
                ),

                html.Div(
                    id="time-chart-insight",
                    style={
                        "backgroundColor": CREAM,
                        "padding": "18px",
                        "borderRadius": "14px",
                        "marginTop": "18px",
                        "lineHeight": "1.7"
                    }
                )

            ], extra_style={"marginTop": "25px"}),

            # =================================================
            # NEW: INTERACTIVE RECIPE PLATES
            # =================================================

            html.Div(
                panel([

                    section_heading(
                        "🧩 Does Complexity Matter?",
                        "Do recipes with more ingredients "
                        "receive higher ratings? "
                        "Select a plate to explore."
                    ),

                    html.P(
                        "🍽️ Click a plate to explore its cooking times, "
                        "then click a bar to discover matching recipes.",
                        style={
                            "color": OLIVE,
                            "fontWeight": "700",
                            "fontSize": "15px"
                        }
                    ),

                    # CHART 1: ACTUAL CLICKABLE PLOTLY CHART
                    dcc.Graph(
                        id="complexity-plates",
                        config={
                            "displayModeBar": False,
                            "responsive": True
                        },
                        style={
                            "width": "100%",
                            "height": "360px"
                        }
                    ),

                    # Selected complexity details
                    html.Div(
                        id="complexity-details",
                        style={"marginTop": "12px"}
                    ),

                    html.H3(
                        "⏱️ Can Complex Recipes Still Be Quick?",
                        style={
                            "fontSize": "24px",
                            "color": INK,
                            "marginTop": "30px",
                            "marginBottom": "8px"
                        }
                    ),

                    html.P(
                        "See how long recipes take in your selected complexity "
                        "group. Click a bar to discover real Food.com recipes "
                        "in that time range.",
                        style={
                            "color": MUTED,
                            "fontSize": "15px"
                        }
                    ),

                    # CHART 2: CLICKABLE COOKING-TIME DISTRIBUTION
                    dcc.Graph(
                        id="complexity-distribution",
                        config={
                            "displayModeBar": True,
                            "displaylogo": False
                        },
                        style={
                            "width": "100%",
                            "height": "430px"
                        }
                    ),

                    html.Div(
                        id="complexity-insight",
                        style={
                            "backgroundColor": CREAM,
                            "borderRadius": "14px",
                            "padding": "20px",
                            "lineHeight": "1.7",
                            "fontSize": "15px",
                            "marginTop": "16px"
                        }
                    ),

                    html.P(
                        "Complexity here means ingredient "
                        "count only, not cooking skill "
                        "or actual difficulty.",
                        style={
                            "color": MUTED,
                            "fontSize": "13px",
                            "marginTop": "18px"
                        }
                    )

                ]),
                style={"marginTop": "25px"}
            ),

            # ------------------------------------------------
            # INGREDIENT HEATMAP
            # ------------------------------------------------

            html.Div(
                chart_card(
                    "🌶️ Inside the Ingredient Matrix",
                    "Compare ingredient frequencies "
                    "across different food themes.",
                    "matrix",
                    height=700
                ),

                style={"marginTop": "25px"}
            )
        ]
    ),

    # --------------------------------------------------------
    # FOOTER
    # --------------------------------------------------------

    html.P(
        "🍴 The Cozy Kitchen | Food.com Recipe Atlas "
        "· Sample-based analysis",
        style={
            "color": MUTED,
            "fontSize": "13px",
            "textAlign": "center",
            "marginTop": "50px"
        }
    )

], style={
    "backgroundColor": CREAM,
    "color": INK,
    "fontFamily": FONT,
    "minHeight": "100vh",
    "padding": "30px max(20px, 4vw)"
})


# ============================================================
# 12. TAB VISIBILITY
# ============================================================

@app.callback(
    Output("finder-area", "style"),
    Output("mood-area", "style"),
    Output("lab-area", "style"),

    Input("tabs", "value")
)
def switch_tabs(tab):

    return (
        {"display": "block" if tab == "finder" else "none"},
        {"display": "block" if tab == "mood" else "none"},
        {"display": "block" if tab == "lab" else "none"}
    )


# ============================================================
# 13. KPI AND INGREDIENT MATRIX
# ============================================================

@app.callback(
    Output("kpis", "children"),
    Output("matrix", "figure"),

    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value")
)
def update_dashboard(theme, minutes, min_reviews):

    data = filter_data(
        theme, minutes, min_reviews
    )

    n = len(data)

    if n:

        rating = np.average(
            data["avg_rating"],
            weights=data["review_count"]
        )

        median_time = (
            f"{data['minutes'].median():.0f} min"
        )

        avg_ingredients = (
            f"{data['n_ingredients'].mean():.1f}"
        )

    else:
        rating = np.nan
        median_time = "—"
        avg_ingredients = "—"

    cards = [
        metric_card("📖 Recipes", f"{n:,}"),

        metric_card(
            "⭐ Community Rating",
            f"{rating:.2f}/5" if n else "—"
        ),

        metric_card(
            "⏱️ Median Cook Time",
            median_time
        ),

        metric_card(
            "🧄 Average Ingredients",
            avg_ingredients
        )
    ]

    if data.empty:
        return cards, empty_chart()

    counts = Counter(
        ingredient
        for items in data["ingredients_list"]
        for ingredient in set(items)
    )

    common = [
        name for name, count
        in counts.most_common(12)
    ]

    theme_names = (
        data["theme"]
        .value_counts()
        .head(9)
        .index.tolist()
    )

    matrix_values = []

    for theme_name in theme_names:

        subset = data[
            data["theme"] == theme_name
        ]

        row = []

        for ingredient in common:

            percentage = (
                subset["ingredients_list"]
                .apply(
                    lambda items: ingredient in items
                )
                .mean() * 100
            )

            row.append(round(percentage, 1))

        matrix_values.append(row)

    fig_matrix = go.Figure(
        go.Heatmap(
            x=[
                name.title()
                for name in common
            ],

            y=theme_names,
            z=matrix_values,
            zmin=0,
            zmax=100,

            colorscale=[
                [0, "#FFF4DF"],
                [0.5, HONEY],
                [1, RUST]
            ],

            colorbar=dict(
                title="Frequency %"
            ),

            hovertemplate=(
                "<b>%{y}</b><br>"
                "%{x}: %{z:.1f}% of recipes"
                "<extra></extra>"
            )
        )
    )

    style_chart(fig_matrix, height=700)

    fig_matrix.update_xaxes(
        tickangle=-35
    )

    return cards, fig_matrix


# ============================================================
# 14. COOKING TIME CHART
# ============================================================

@app.callback(
    Output("time-rating", "figure"),
    Output("time-range-description", "children"),
    Output("time-chart-insight", "children"),

    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value"),
    Input("time-range", "value"),
    Input("time-chart-mode", "value"),
    Input("time-bin", "value")
)
def update_time_chart(
    theme, max_minutes, min_reviews,
    time_range, mode, bin_size
):

    data = filter_data(
        theme, max_minutes, min_reviews
    )

    start, end = time_range

    data = data[
        data["minutes"].between(start, end)
    ].copy()

    range_label = (
        f"🔍 Showing recipes between "
        f"{start} and {end} minutes"
    )

    if data.empty:

        return (
            empty_chart(),
            range_label,
            "No matching recipes."
        )

    if mode == "trend":

        data["time_bucket"] = (
            np.floor(
                data["minutes"] / bin_size
            ) * bin_size
        ).astype(int)

        data["weighted_rating_sum"] = (
            data["avg_rating"]
            * data["review_count"]
        )

        grouped = (
            data.groupby("time_bucket")
            .agg(
                rating_sum=("weighted_rating_sum", "sum"),
                reviews=("review_count", "sum"),
                recipes=("id", "count")
            )
            .reset_index()
        )

        grouped = grouped[
            grouped["recipes"] >= 3
        ].copy()

        if grouped.empty:

            return (
                empty_chart(
                    "Try a wider cooking-time range."
                ),
                range_label,
                "Too few recipes per interval."
            )

        grouped["rating"] = (
            grouped["rating_sum"]
            / grouped["reviews"]
        )

        grouped["middle"] = (
            grouped["time_bucket"]
            + bin_size / 2
        )

        grouped["label"] = (
            grouped["time_bucket"].astype(str)
            + "–"
            + (
                grouped["time_bucket"] + bin_size
            ).astype(str)
            + " min"
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=grouped["middle"],
                y=grouped["rating"],

                mode="lines+markers",

                line=dict(
                    color=RUST,
                    width=5
                ),

                marker=dict(
                    size=19,
                    color=RUST,
                    line=dict(
                        color=WHITE,
                        width=3
                    )
                ),

                customdata=grouped[
                    ["label", "recipes", "reviews"]
                ].to_numpy(),

                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Rating: %{y:.3f}/5<br>"
                    "Recipes: %{customdata[1]}<br>"
                    "Ratings: %{customdata[2]}"
                    "<extra></extra>"
                )
            )
        )

        style_chart(fig, height=760)

        fig.update_xaxes(
            title="Cooking Time (minutes)",
            range=[start, end]
        )

        minimum = grouped["rating"].min()
        maximum = grouped["rating"].max()

        middle = (minimum + maximum) / 2

        half_range = max(
            0.15,
            (maximum - minimum) / 2 + 0.08
        )

        fig.update_yaxes(
            title="Review-Weighted Rating",
            range=[
                max(0, middle - half_range),
                min(5.05, middle + half_range)
            ],
            tickformat=".2f"
        )

        insight = (
            f"🍳 Recipes are grouped into "
            f"{bin_size}-minute intervals. "
            f"The chart shows review-weighted "
            f"average ratings. The vertical scale "
            f"is zoomed to reveal small differences."
        )

        return fig, range_label, insight

    # Individual recipe bubbles
    sample = data.sample(
        n=min(450, len(data)),
        random_state=42
    ).copy()

    sample["bubble_size"] = np.clip(
        15 + 4 * np.log1p(
            sample["review_count"]
        ),
        17,
        40
    )

    fig = go.Figure()

    for index, theme_name in enumerate(
        sample["theme"].unique()
    ):

        subset = sample[
            sample["theme"] == theme_name
        ]

        fig.add_trace(
            go.Scatter(
                x=subset["minutes"],
                y=subset["avg_rating"],
                mode="markers",
                name=theme_name,

                marker=dict(
                    size=subset["bubble_size"],
                    color=PALETTE[index % len(PALETTE)],
                    opacity=0.6,
                    line=dict(
                        color=WHITE,
                        width=1.5
                    )
                ),

                text=subset["name"],

                customdata=subset[
                    ["review_count", "n_ingredients"]
                ].to_numpy(),

                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Cooking time: %{x} min<br>"
                    "Rating: %{y:.2f}/5<br>"
                    "Reviews: %{customdata[0]}<br>"
                    "Ingredients: %{customdata[1]}"
                    "<extra></extra>"
                )
            )
        )

    style_chart(fig, height=760, legend=True)

    fig.update_layout(dragmode="zoom")

    fig.update_xaxes(
        title="Cooking Time (minutes)",
        range=[start, end]
    )

    fig.update_yaxes(
        title="Average Recipe Rating",
        range=[0, 5.2]
    )

    insight = (
        f"🔎 Showing {len(sample):,} individual "
        f"recipes from {len(data):,} matching recipes. "
        f"Larger bubbles indicate more ratings."
    )

    return fig, range_label, insight


# ============================================================
# 15. CLICKABLE RECIPE PLATES
# ============================================================

@app.callback(
    Output("selected-complexity", "data"),

    Input("complexity-plates", "clickData"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value")
)
def select_complexity_group(
    click_data, theme, minutes, min_reviews
):

    data = filter_data(
        theme, minutes, min_reviews
    )

    summaries = complexity_summary(data)

    available = [
        group["key"]
        for group in summaries
        if group["count"] > 0
    ]

    if not available:
        return None

    # Only use clickData when the chart
    # itself caused the callback.
    if ctx.triggered_id == "complexity-plates":

        try:
            group_key = (
                click_data["points"][0]["customdata"]
            )

            if isinstance(group_key, (list, tuple)):
                group_key = group_key[0]

            if group_key in available:
                return group_key

        except (KeyError, IndexError, TypeError):
            pass

    # Reset to Everyday after shared filter changes,
    # or the first group that contains recipes.
    if "everyday" in available:
        return "everyday"

    return available[0]


@app.callback(
    Output("complexity-plates", "figure"),

    Input("selected-complexity", "data"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value")
)
def draw_complexity_plates(
    selected, theme, minutes, min_reviews
):

    data = filter_data(
        theme, minutes, min_reviews
    )

    summaries = complexity_summary(data)

    if data.empty:
        return empty_chart(
            "No recipes match the current filters."
        )

    x_positions = list(range(5))

    # Actual recipe-level mean ratings.
    ratings = [
        group["rating"]
        for group in summaries
    ]

    labels = [
        group["name"]
        for group in summaries
    ]

    emojis = [
        group["emoji"]
        for group in summaries
    ]

    # The selected plate receives an olive fill.
    colors = [
        "#DDE8CA" if group["key"] == selected
        else "#FFF1DB"
        for group in summaries
    ]

    outline_colors = [
        OLIVE if group["key"] == selected
        else "#DECFB9"
        for group in summaries
    ]

    outline_widths = [
        5 if group["key"] == selected else 2
        for group in summaries
    ]

    fig = go.Figure()

    # Plotly scatter markers act as clickable plates.
    fig.add_trace(
        go.Scatter(
            x=x_positions,
            y=[0] * 5,

            mode="markers+text",

            text=emojis,

            textposition="middle center",

            textfont=dict(size=43),

            customdata=[
                group["key"]
                for group in summaries
            ],

            marker=dict(
                size=122,
                color=colors,
                line=dict(
                    color=outline_colors,
                    width=outline_widths
                )
            ),

            hovertemplate=(
                "<b>%{customdata}</b>"
                "<extra>Click to explore</extra>"
            ),

            showlegend=False
        )
    )

    # Labels below each plate.
    for index, group in enumerate(summaries):

        rating_label = (
            f"⭐ {group['rating']:.2f} / 5"
            if group["rating"] is not None
            else "No ratings"
        )

        fig.add_annotation(
            x=index,
            y=-0.61,
            text=f"<b>{group['name']}</b>",
            showarrow=False,
            font=dict(
                size=17,
                color=INK
            )
        )

        fig.add_annotation(
            x=index,
            y=-0.86,
            text=group["range"],
            showarrow=False,
            font=dict(
                size=13,
                color=MUTED
            )
        )

        fig.add_annotation(
            x=index,
            y=-1.13,
            text=f"<b>{rating_label}</b>",
            showarrow=False,
            font=dict(
                size=16,
                color=RUST
            )
        )

        fig.add_annotation(
            x=index,
            y=-1.38,
            text=f"{group['count']:,} recipes",
            showarrow=False,
            font=dict(
                size=13,
                color=INK
            )
        )

        if group["key"] == selected:

            fig.add_annotation(
                x=index,
                y=0.63,
                text="✓ SELECTED",
                showarrow=False,
                font=dict(
                    size=12,
                    color=OLIVE
                )
            )

    fig.update_layout(
        height=360,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,

        font=dict(
            family=FONT,
            color=INK
        ),

        margin=dict(
            l=18,
            r=18,
            t=20,
            b=15
        ),

        hovermode="closest",
        clickmode="event",
        dragmode=False,
        showlegend=False
    )

    fig.update_xaxes(
        visible=False,
        range=[-0.58, 4.58],
        fixedrange=True
    )

    fig.update_yaxes(
        visible=False,
        range=[-1.75, 0.85],
        fixedrange=True
    )

    return fig

# ============================================================
# 16. INTERACTIVE COMPLEXITY BREAKDOWN
# ============================================================

TIME_LABELS = [
    "Under 30 min",
    "30–59 min",
    "60–89 min",
    "90–119 min",
    "120–240 min",
]
TIME_BINS = [0, 30, 60, 90, 120, 241]


@app.callback(
    Output("selected-time-bin", "data"),
    Input("complexity-distribution", "clickData"),
    Input("selected-complexity", "data"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value"),
)
def select_cooking_time_bin(click_data, selected, theme, minutes, min_reviews):
    # A change of complexity group or shared filter resets the time-range
    # selection. Never reuse a stale click from the previous chart.
    if ctx.triggered_id != "complexity-distribution":
        return None

    try:
        label = click_data["points"][0]["x"]
        if label in TIME_LABELS:
            return TIME_LABELS.index(label)
    except (KeyError, IndexError, TypeError):
        pass
    return None


@app.callback(
    Output("complexity-details", "children"),
    Output("complexity-distribution", "figure"),
    Output("complexity-insight", "children"),
    Input("selected-complexity", "data"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value"),
    Input("selected-time-bin", "data")
)
def update_complexity_details(
    selected, theme, minutes, min_reviews, selected_time_bin
):
    data = filter_data(theme, minutes, min_reviews)

    if data.empty or selected not in GROUP_BY_KEY:
        return (
            html.Div(),
            empty_chart(),
            "No recipes match the current filters."
        )

    summaries = complexity_summary(data)
    chosen = GROUP_BY_KEY[selected]
    subset = complexity_subset(data, selected)

    if subset.empty:
        return (
            html.Div(),
            empty_chart("No recipes in this group."),
            "Choose another group."
        )

    average = float(subset["avg_rating"].mean())
    count = len(subset)

    # --------------------------------------------------------
    # COMPARISON CARD HELPER
    # --------------------------------------------------------

    def metric_comparison(
        label, value, baseline, color,
        ratio, explanation, emphasize=False
    ):
        return html.Div([
            html.Div(
                label,
                style={
                    "fontSize": "12px",
                    "color": MUTED,
                    "fontWeight": "800",
                    "letterSpacing": "0.4px"
                }
            ),

            html.Div(
                value,
                style={
                    "fontSize": "29px",
                    "fontWeight": "800",
                    "color": RUST if emphasize else INK,
                    "margin": "8px 0 12px"
                }
            ),

            html.Div(
                html.Div(
                    style={
                        "width": (
                            f"{min(max(float(ratio) * 100, 0), 100):.1f}%"
                        ),
                        "height": "100%",
                        "borderRadius": "999px",
                        "backgroundColor": color
                    }
                ),
                style={
                    "backgroundColor": LINE,
                    "height": "8px",
                    "borderRadius": "999px",
                    "overflow": "hidden"
                }
            ),

            html.P(
                baseline,
                style={
                    "color": MUTED,
                    "fontSize": "12px",
                    "margin": "11px 0 5px"
                }
            ),

            html.P(
                explanation,
                style={
                    "color": INK,
                    "fontSize": "13px",
                    "lineHeight": "1.45",
                    "margin": 0
                }
            )

        ], style={
            "backgroundColor": PAPER,
            "padding": "19px",
            "border": f"1px solid {LINE}",
            "borderRadius": "15px",
            "minWidth": 0
        })

    # --------------------------------------------------------
    # CALCULATE SELECTED GROUP VS. OVERALL DATASET
    # --------------------------------------------------------

    selected_median_time = float(
        subset["minutes"].median()
    )

    overall_median_time = float(
        data["minutes"].median()
    )

    selected_avg_steps = float(
        subset["n_steps"].mean()
    )

    overall_avg_steps = float(
        data["n_steps"].mean()
    )

    overall_avg_rating = float(
        data["avg_rating"].mean()
    )

    rating_delta = average - overall_avg_rating

    selected_high_share = float(
        (subset["avg_rating"] >= 4.5).mean() * 100
    )

    overall_high_share = float(
        (data["avg_rating"] >= 4.5).mean() * 100
    )

    high_delta = selected_high_share - overall_high_share

    def compare_text(delta, unit, decimals=1):
        return (
            f"{delta:+.{decimals}f} {unit} "
            f"vs. all matching recipes"
        )

    time_scale = max(
        1.0,
        float(data["minutes"].quantile(0.95))
    )

    steps_scale = max(
        1.0,
        float(data["n_steps"].quantile(0.95))
    )

    # --------------------------------------------------------
    # NEW: WHAT DOES COMPLEXITY ACTUALLY CHANGE?
    # --------------------------------------------------------

    details = html.Div([

        html.Div([

            html.H3(
                "🔎 What Does Complexity Actually Change?",
                style={
                    "fontSize": "23px",
                    "color": INK,
                    "margin": "0 0 8px"
                }
            ),

            html.P(
                f"Exploring {chosen['emoji']} "
                f"{chosen['name']} "
                f"({chosen['range']}) "
                f"· {count:,} matching recipes",
                style={
                    "color": MUTED,
                    "fontSize": "14px",
                    "margin": 0
                }
            )

        ], style={
            "marginBottom": "19px"
        }),

        html.Div([

            # CARD 1: COOKING TIME

            metric_comparison(
                "⏱️ MEDIAN COOKING TIME",
                f"{selected_median_time:.0f} min",
                (
                    f"Overall median: "
                    f"{overall_median_time:.0f} min"
                ),
                RUST,
                selected_median_time / time_scale,
                compare_text(
                    selected_median_time - overall_median_time,
                    "minutes",
                    0
                )
            ),

            # CARD 2: PREPARATION STEPS

            metric_comparison(
                "📋 AVERAGE PREPARATION STEPS",
                f"{selected_avg_steps:.1f}",
                (
                    f"Overall average: "
                    f"{overall_avg_steps:.1f} steps"
                ),
                OLIVE,
                selected_avg_steps / steps_scale,
                compare_text(
                    selected_avg_steps - overall_avg_steps,
                    "steps"
                )
            ),

            # CARD 3: RATING DIFFERENCE

            metric_comparison(
                "⭐ RATING VS. OVERALL",
                f"{rating_delta:+.2f} points",
                (
                    f"Selected: {average:.2f}/5 "
                    f"· Overall: {overall_avg_rating:.2f}/5"
                ),
                HONEY,
                average / 5,
                "Difference in recipe-level mean ratings",
                emphasize=True
            ),

            # CARD 4: HIGHLY RATED RECIPES

            metric_comparison(
                "🌟 RECIPES RATED 4.5+",
                f"{selected_high_share:.1f}%",
                (
                    f"Overall share: "
                    f"{overall_high_share:.1f}%"
                ),
                SAGE,
                selected_high_share / 100,
                compare_text(
                    high_delta,
                    "percentage points"
                )
            )

        ], style={
            "display": "grid",
            "gridTemplateColumns": (
                "repeat(auto-fit, minmax(205px, 1fr))"
            ),
            "gap": "15px"
        })

    ], style={
        "backgroundColor": CREAM,
        "padding": "22px",
        "borderRadius": "18px"
    })

    # --------------------------------------------------------
    # COOKING-TIME DISTRIBUTION: INTERACTIVE BAR CHART
    # --------------------------------------------------------

    time_counts, _ = np.histogram(subset["minutes"], bins=TIME_BINS)
    time_percentages = time_counts / count * 100

    # Select the most common time category by default, or the user's
    # clicked category if it is still valid for this group.
    default_bin = int(np.argmax(time_counts))
    if isinstance(selected_time_bin, int) and 0 <= selected_time_bin < len(TIME_LABELS):
        active_bin = selected_time_bin
    else:
        active_bin = default_bin

    bar_colors = [
        RUST if index == active_bin else SAGE
        for index in range(len(TIME_LABELS))
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=TIME_LABELS,
            y=time_percentages,
            marker=dict(
                color=bar_colors,
                line=dict(color=WHITE, width=2)
            ),
            text=[f"{value:.1f}%" for value in time_percentages],
            textposition="outside",
            cliponaxis=False,
            customdata=time_counts,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "%{y:.1f}% of recipes<br>"
                "%{customdata:,} recipes"
                "<extra>Click to explore</extra>"
            ),
        )
    )
    style_chart(fig, height=430)
    fig.update_layout(
        bargap=0.27,
        showlegend=False,
        clickmode="event",
        dragmode=False,
        margin=dict(l=75, r=45, t=35, b=100),
    )
    fig.update_xaxes(title="Cooking Time", fixedrange=True)
    fig.update_yaxes(
        title="Share of Recipes",
        ticksuffix="%",
        range=[0, max(15, float(max(time_percentages)) * 1.25)],
        fixedrange=True,
    )

    # --------------------------------------------------------
    # REAL RECIPES MATCHING THE SELECTED COMPLEXITY + TIME
    # --------------------------------------------------------

    lower = TIME_BINS[active_bin]
    upper = TIME_BINS[active_bin + 1]
    matching = subset[
        (subset["minutes"] >= lower) & (subset["minutes"] < upper)
    ].copy()
    matching_count = len(matching)
    matching = matching.sort_values(
        ["review_count", "avg_rating"], ascending=[False, False]
    )
    featured = matching.head(3)

    if featured.empty:
        recipe_display = html.P(
            "No recipes in this time range. Try another bar.",
            style={"color": MUTED, "padding": "12px 0"},
        )
    else:
        recipe_display = html.Div(
            [recipe_card(row, compact=True) for row in featured.itertuples()],
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(auto-fit, minmax(250px, 1fr))",
                "gap": "18px",
                "marginTop": "20px",
            },
        )

    insight = html.Div([
        html.Div(
            "🍽️ YOUR RECIPE EXPLORATION",
            style={
                "color": RUST,
                "fontSize": "12px",
                "fontWeight": "800",
                "letterSpacing": "1px",
                "marginBottom": "10px",
            },
        ),
        html.H3(
            f"{chosen['emoji']} {chosen['name']} · {TIME_LABELS[active_bin]}",
            style={"fontSize": "24px", "color": INK, "margin": "0 0 12px"},
        ),
        html.P(
            [
                html.Strong(f"{time_percentages[active_bin]:.1f}%"),
                (
                    f" of recipes in this complexity group fall within "
                    f"this cooking-time range ({matching_count:,} recipes)."
                ),
            ],
            style={"color": INK, "fontSize": "16px", "lineHeight": "1.7"},
        ),
        html.P(
            "Here are three real Food.com recipes in this category, "
            "prioritized by their number of reviews and average rating.",
            style={"color": MUTED, "fontSize": "14px"},
        ),
        recipe_display,
        html.P(
            "Click a different time bar or a different complexity plate "
            "to discover more recipes.",
            style={
                "color": OLIVE,
                "fontWeight": "700",
                "fontSize": "13px",
                "marginTop": "20px",
            },
        ),
    ])

    return details, fig, insight


# ============================================================
# 17. RECIPE FINDER
# ============================================================

@app.callback(
    Output("finder-results", "children"),

    Input("pantry", "value"),
    Input("match", "value"),
    Input("sort", "value"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value")
)
def find_recipes(
    pantry, match, sorting,
    theme, minutes, min_reviews
):

    data = filter_data(
        theme, minutes, min_reviews
    )

    selected = set(pantry or [])

    if selected:

        if match == "all":

            data = data[
                data["ingredients_list"].apply(
                    lambda items:
                    selected.issubset(set(items))
                )
            ]

        else:

            data = data[
                data["ingredients_list"].apply(
                    lambda items:
                    bool(
                        selected.intersection(
                            set(items)
                        )
                    )
                )
            ]

    if sorting == "rating":

        data = data[
            data["review_count"] >= 10
        ]

        data = data.sort_values(
            ["avg_rating", "review_count"],
            ascending=[False, False]
        )

    elif sorting == "quick":

        data = data.sort_values(
            ["minutes", "review_count"],
            ascending=[True, False]
        )

    elif sorting == "simple":

        data = data.sort_values(
            ["n_ingredients", "review_count"],
            ascending=[True, False]
        )

    else:

        data = data.sort_values(
            ["review_count", "avg_rating"],
            ascending=[False, False]
        )

    if data.empty:

        return panel([
            html.H3(
                "🥕 No matching recipes!",
                style={"color": RUST}
            ),

            html.P(
                "Try removing an ingredient, switching "
                "to 'Any selected', or increasing "
                "your maximum cooking time.",
                style={"color": MUTED}
            )
        ])

    cards = [
        recipe_card(row)
        for row in data.head(18).itertuples()
    ]

    return html.Div([

        html.H3(
            f"🍽️ {len(data):,} matching recipes",
            style={
                "fontSize": "25px",
                "color": INK
            }
        ),

        html.Div(
            cards,
            style={
                "display": "grid",
                "gridTemplateColumns": (
                    "repeat(auto-fit, minmax(275px, 1fr))"
                ),
                "gap": "20px"
            }
        ),

        html.P(
            "Showing up to 18 recipes.",
            style={
                "color": MUTED,
                "fontSize": "13px"
            }
        )
    ])


# ============================================================
# 18. QUIZ NAVIGATION
# ============================================================

@app.callback(
    Output("quiz-step", "data"),
    Output("quiz-answer-0", "value"),
    Output("quiz-answer-1", "value"),
    Output("quiz-answer-2", "value"),
    Output("quiz-answer-3", "value"),

    Input("quiz-next", "n_clicks"),
    Input("quiz-back", "n_clicks"),
    Input("quiz-restart", "n_clicks"),

    State("quiz-step", "data"),
    State("quiz-answer-0", "value"),
    State("quiz-answer-1", "value"),
    State("quiz-answer-2", "value"),
    State("quiz-answer-3", "value"),

    prevent_initial_call=True
)
def navigate_quiz(
    next_clicks, back_clicks, restart_clicks,
    step, q_time, q_effort, q_craving, q_priority
):

    step = int(step or 0)

    trigger = ctx.triggered_id

    answers = [
        q_time, q_effort, q_craving, q_priority
    ]

    if trigger == "quiz-restart":

        return 0, None, None, None, None

    if trigger == "quiz-back":

        return (
            max(0, step - 1),
            no_update,
            no_update,
            no_update,
            no_update
        )

    if trigger == "quiz-next":

        if step < 4 and answers[step] is not None:

            return (
                step + 1,
                no_update,
                no_update,
                no_update,
                no_update
            )

    return (
        no_update,
        no_update,
        no_update,
        no_update,
        no_update
    )


# ============================================================
# 19. QUIZ PROGRESS AND VISIBILITY
# ============================================================

@app.callback(
    Output("quiz-question-0", "style"),
    Output("quiz-question-1", "style"),
    Output("quiz-question-2", "style"),
    Output("quiz-question-3", "style"),

    Output("quiz-progress-label", "children"),
    Output("quiz-progress-fill", "style"),
    Output("quiz-next", "children"),
    Output("quiz-next", "disabled"),
    Output("quiz-back", "disabled"),
    Output("quiz-navigation", "style"),
    Output("quiz-restart-wrap", "style"),

    Input("quiz-step", "data"),
    Input("quiz-answer-0", "value"),
    Input("quiz-answer-1", "value"),
    Input("quiz-answer-2", "value"),
    Input("quiz-answer-3", "value")
)
def display_quiz_step(
    step, q_time, q_effort, q_craving, q_priority
):

    step = int(step or 0)

    styles = [
        {
            "display": (
                "block" if index == step
                else "none"
            )
        }
        for index in range(4)
    ]

    answers = [
        q_time, q_effort, q_craving, q_priority
    ]

    progress = (
        100 if step == 4
        else 25 * step
    )

    progress_style = {
        "height": "100%",
        "width": f"{progress}%",
        "backgroundColor": RUST,
        "borderRadius": "999px",
        "transition": "width 0.2s"
    }

    navigation_style = {
        "display": "none" if step == 4 else "flex",
        "justifyContent": "space-between",
        "marginTop": "25px"
    }

    restart_style = {
        "display": "block" if step == 4 else "none",
        "marginTop": "18px"
    }

    return (
        *styles,

        (
            "✨ Your Cooking Mood"
            if step == 4
            else f"QUESTION {step + 1} OF 4"
        ),

        progress_style,

        (
            "See My Recipes 🍴"
            if step == 3
            else "Next →"
        ),

        (
            False if step == 4
            else answers[step] is None
        ),

        step == 0,

        navigation_style,
        restart_style
    )


# ============================================================
# 20. QUIZ RECIPE RECOMMENDATIONS
# ============================================================

def mood_recommendations(
    q_time, q_effort, q_craving,
    q_priority, theme, minutes, reviews
):

    data = filter_data(
        theme, minutes, reviews
    ).copy()

    if data.empty:
        return data

    time_target = {
        "quick": 30,
        "medium": 60,
        "long": 180
    }[q_time]

    ingredient_target = {
        "simple": 5,
        "balanced": 9,
        "project": 15
    }[q_effort]

    step_target = {
        "simple": 5,
        "balanced": 9,
        "project": 14
    }[q_effort]

    time_score = (
        1 - (
            data["minutes"] - time_target
        ).abs() / max(time_target, 30)
    ).clip(0, 1)

    ingredient_score = (
        1 - (
            data["n_ingredients"] - ingredient_target
        ).abs() / 16
    ).clip(0, 1)

    steps_score = (
        1 - (
            data["n_steps"] - step_target
        ).abs() / 22
    ).clip(0, 1)

    effort_score = (
        0.65 * ingredient_score
        + 0.35 * steps_score
    )

    desired = QUIZ_THEME_MAP.get(q_craving)

    if desired is None:

        craving_score = pd.Series(
            1.0,
            index=data.index
        )

    else:

        craving_score = (
            data["theme"]
            .isin(desired)
            .astype(float)
        )

    rating_score = (
        data["avg_rating"].clip(1, 5) / 5
    )

    popularity = np.log1p(
        data["review_count"]
    )

    popularity = (
        popularity /
        max(float(popularity.max()), 1)
    )

    if q_priority == "rating":

        priority_score = rating_score

    elif q_priority == "popular":

        priority_score = popularity

    else:

        priority_score = pd.Series(
            (
                (
                    data["id"].astype(int) * 48271 + 17
                ) % 10007
            ) / 10007,
            index=data.index
        )

    data["match_score"] = (
        35 * time_score
        + 25 * effort_score
        + 25 * craving_score
        + 15 * priority_score
    )

    if desired is not None:

        preferred = data[
            data["theme"].isin(desired)
        ]

        if not preferred.empty:
            data = preferred

    if q_time in ["quick", "medium"]:

        max_time = (
            30 if q_time == "quick"
            else 60
        )

        suitable = data[
            data["minutes"] <= max_time
        ]

        if not suitable.empty:
            data = suitable

    data = data.sort_values(
        ["match_score", "review_count"],
        ascending=[False, False]
    )

    if q_priority == "surprise":

        data = pd.concat([
            data.drop_duplicates("theme").head(3),
            data
        ]).drop_duplicates("id")

    return data.head(3)


def cooking_profile(q_time, q_effort, q_craving):

    if q_craving == "sweet":

        return (
            "🍪",
            "The Sweet Tooth",
            "You're in the mood for something sweet."
        )

    if q_time == "quick":

        return (
            "⚡",
            "The Quick-Fix Cook",
            "You want a satisfying dish without "
            "spending all day cooking."
        )

    if q_effort == "project":

        return (
            "🔥",
            "The Kitchen Adventurer",
            "You're ready to try a recipe with "
            "more ingredients and steps."
        )

    if q_craving == "cozy":

        return (
            "🍲",
            "The Comfort Seeker",
            "Something warm and familiar "
            "sounds appealing right now."
        )

    return (
        "🍳",
        "The Everyday Cook",
        "You enjoy a balance of time, "
        "variety, and effort."
    )


# ============================================================
# 21. QUIZ RESULTS
# ============================================================

@app.callback(
    Output("quiz-results", "children"),

    Input("quiz-step", "data"),
    Input("quiz-answer-0", "value"),
    Input("quiz-answer-1", "value"),
    Input("quiz-answer-2", "value"),
    Input("quiz-answer-3", "value"),
    Input("theme", "value"),
    Input("time", "value"),
    Input("reviews", "value")
)
def show_mood_results(
    step, q_time, q_effort, q_craving, q_priority,
    theme, minutes, reviews
):

    if step != 4 or not all([
        q_time, q_effort, q_craving, q_priority
    ]):

        return html.Div()

    emoji, name, description = cooking_profile(
        q_time, q_effort, q_craving
    )

    profile = html.Div([

        html.Div(
            emoji,
            style={"fontSize": "56px"}
        ),

        html.Div(
            "YOUR COOKING MOOD",
            style={
                "fontSize": "12px",
                "fontWeight": "800",
                "color": MUTED,
                "letterSpacing": "1px"
            }
        ),

        html.H2(
            name,
            style={
                "color": INK,
                "fontSize": "30px",
                "margin": "10px 0"
            }
        ),

        html.P(
            description,
            style={
                "color": MUTED,
                "fontSize": "16px"
            }
        )

    ], style={
        "textAlign": "center",
        "backgroundColor": CREAM,
        "padding": "30px",
        "borderRadius": "18px",
        "marginTop": "20px"
    })

    results = mood_recommendations(
        q_time, q_effort, q_craving, q_priority,
        theme, minutes, reviews
    )

    if results.empty:

        return html.Div([
            profile,

            html.P(
                "No recipes match your current shared "
                "filters. Try adjusting them.",
                style={"color": MUTED}
            )
        ])

    cards = []

    for row in results.itertuples():

        cards.append(
            panel([

                html.Div(
                    row.theme,
                    style={
                        "color": RUST,
                        "fontWeight": "800",
                        "fontSize": "13px"
                    }
                ),

                html.H3(
                    str(row.name).title(),
                    style={
                        "fontSize": "21px",
                        "color": INK,
                        "lineHeight": "1.4"
                    }
                ),

                html.P(
                    f"⭐ {row.avg_rating:.2f}/5 "
                    f"· {int(row.review_count)} ratings",
                    style={
                        "color": OLIVE,
                        "fontWeight": "700"
                    }
                ),

                html.P(
                    f"⏱️ {int(row.minutes)} minutes "
                    f"· 🧄 {int(row.n_ingredients)} ingredients "
                    f"· 📋 {int(row.n_steps)} steps",
                    style={
                        "color": MUTED,
                        "fontSize": "13px"
                    }
                ),

                html.P(
                    "Why it fits: This recipe was ranked "
                    "using your cooking-time, complexity, "
                    "food-category, and rating preferences.",
                    style={
                        "fontSize": "13px",
                        "lineHeight": "1.6",
                        "flex": "1"
                    }
                ),

                html.A(
                    "🍴 View Full Recipe ↗",
                    href=recipe_url(row.name, row.id),
                    target="_blank",
                    rel="noopener noreferrer",

                    style={
                        "backgroundColor": RUST,
                        "color": WHITE,
                        "padding": "12px 16px",
                        "borderRadius": "10px",
                        "textDecoration": "none",
                        "fontWeight": "800"
                    }
                )

            ], extra_style={
                "minHeight": "290px",
                "display": "flex",
                "flexDirection": "column",
                "alignItems": "flex-start"
            })
        )

    return html.Div([

        profile,

        html.H3(
            "🍽️ Recipes Picked for Your Mood",
            style={
                "fontSize": "25px",
                "color": INK,
                "marginTop": "28px"
            }
        ),

        html.Div(
            cards,
            style={
                "display": "grid",
                "gridTemplateColumns": (
                    "repeat(auto-fit, minmax(265px, 1fr))"
                ),
                "gap": "18px",
                "marginTop": "20px"
            }
        )

    ])


# ============================================================
# 22. RUN WEBSITE
# ============================================================

if __name__ == "__main__":
    app.run(debug=False)
