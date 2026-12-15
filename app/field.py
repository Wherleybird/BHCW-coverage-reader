"""Plotly field drawing and the animated play with a live coverage probability bar.

Input coordinates are the cleaned ones (the offense moves toward increasing x).
The drawing is rotated to the coach's / end-zone view: the offense moves UP the
screen, so screen-x = sideline-to-sideline and screen-y = downfield. Facing +x,
+y is the offense's left, so screen-x = FIELD_WIDTH - y.
"""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

FIELD_WIDTH = 160 / 3
HASH_Y = (23.58, FIELD_WIDTH - 23.58)  # NFL hashes: 70'9" from each sideline

COLORS = {
    "bg": "#0e1512",
    "turf": "#13201a",
    "line": "#2f4339",
    "text": "#c9d4ce",
    "muted": "#6f8078",
    "offense": "#6c8ebf",
    "defense": "#e8743b",
    "los": "#4f7cff",
    "first_down": "#e3c34f",
    "accent": "#f4d35e",
    "bar": "#3c4f47",
}

COVERAGE_ORDER = [
    "cover_0_man", "cover_1_man", "cover_2_man",
    "cover_2_zone", "cover_3_zone", "cover_4_zone", "cover_6_zone", "prevent",
]


def coverage_label(col):
    """'p_cover_3_zone' -> 'Cover 3 Zone'."""
    return col.removeprefix("p_").replace("_", " ").title()


def ordered_prob_columns(cols):
    known = [f"p_{c}" for c in COVERAGE_ORDER if f"p_{c}" in cols]
    return known + sorted(c for c in cols if c not in known)


def _screen(df):
    """Field (x, y) -> screen (across, downfield)."""
    return FIELD_WIDTH - df["y"], df["x"]


def _hline(x, color, width):
    """A line across the field at downfield position x."""
    return dict(type="line", x0=0, x1=FIELD_WIDTH, y0=x, y1=x, xref="x", yref="y",
                line=dict(color=color, width=width), layer="below")


def _field_shapes(x0, x1, los_x, first_down_x):
    shapes = [dict(type="rect", x0=0, x1=FIELD_WIDTH, y0=x0, y1=x1, xref="x", yref="y",
                   fillcolor=COLORS["turf"], line_width=0, layer="below")]
    for x in range(10, 111, 5):
        if x0 <= x <= x1:
            shapes.append(_hline(x, COLORS["line"], 1.5 if x % 10 == 0 else 0.8))
    for x in range(int(np.ceil(x0)), int(x1) + 1):
        if 10 < x < 110:
            for hy in HASH_Y:
                shapes.append(dict(type="line", x0=hy - 0.35, x1=hy + 0.35, y0=x, y1=x, xref="x", yref="y",
                                   line=dict(color=COLORS["line"], width=1), layer="below"))
    shapes.append(_hline(los_x, COLORS["los"], 2))
    if first_down_x is not None and x0 <= first_down_x <= x1:
        shapes.append(_hline(first_down_x, COLORS["first_down"], 2))
    return shapes


def _yard_numbers(x0, x1):
    ann = []
    for x in range(20, 101, 10):
        if x0 <= x <= x1:
            num = x - 10 if x <= 60 else 110 - x
            for across, angle in ((4.5, -90), (FIELD_WIDTH - 4.5, 90)):
                ann.append(dict(x=across, y=x, text=str(num), showarrow=False, xref="x", yref="y",
                                textangle=angle, font=dict(color=COLORS["line"], size=16)))
    return ann


def _pred_at(preds, t):
    """Latest prediction slice at or before t (the model only runs at some slices)."""
    p = preds[preds["t"] <= t]
    return (p if len(p) else preds).sort_values("t").iloc[-1]


def _player_traces(frame):
    traces = []
    for side in ("offense", "defense"):
        f = frame[frame["side"] == side]
        is_qb = (f["player_role"] == "Passer").to_numpy()
        sx, sy = _screen(f)
        traces.append(go.Scatter(
            x=sx, y=sy, mode="markers+text",
            text=f["player_position"].astype(str), textposition="middle center",
            textfont=dict(color="#0e1512", size=9, family="Arial Black"),
            marker=dict(size=22, color=COLORS[side],
                        line=dict(color=np.where(is_qb, "#ffffff", COLORS["bg"]), width=np.where(is_qb, 2.5, 1))),
            hovertext=f["player_name"] if "player_name" in f else None,
            hoverinfo="text" if "player_name" in f else "skip",
            name=side.title(), showlegend=False, xaxis="x", yaxis="y",
        ))
    return traces


def _key_ring(frame, key, t):
    """Pulsing ring on the defender who gave it away, from the moment he's identified."""
    f = frame[frame["nfl_id"] == key["nfl_id"]] if key and t >= key["t"] else frame.iloc[0:0]
    sx, sy = _screen(f)
    return go.Scatter(
        x=sx, y=sy, mode="markers", hoverinfo="skip", showlegend=False, xaxis="x", yaxis="y",
        marker=dict(size=36 if t % 4 < 2 else 44, symbol="circle-open", color=COLORS["accent"],
                    line=dict(width=3, color=COLORS["accent"])),
    )


def _bar_trace(row, prob_cols, locked):
    probs = np.array([row[c] for c in prob_cols], dtype=float)
    labels = [coverage_label(c) for c in prob_cols]
    top = probs.argmax()
    colors = [COLORS["bar"]] * len(probs)
    colors[top] = COLORS["accent"] if locked else COLORS["muted"]
    return go.Bar(
        x=probs, y=labels, orientation="h", marker_color=colors,
        text=[f"{p:.0%}" for p in probs], textposition="outside",
        textfont=dict(color=COLORS["text"], size=11), cliponaxis=False,
        hoverinfo="skip", showlegend=False, xaxis="x2", yaxis="y2",
    )


def animate_play(track, preds, los_x, first_down_x=None, lock_t=None, key=None, title=""):
    """Animated field (left) + live coverage probability bars (right).

    track: cleaned tracking rows for one play (t, nfl_id, side, player_role, player_position, x, y)
    preds: prediction rows for the same play (t, p_* columns)
    lock_t: frame at which the model locks in its call (highlighted from then on)
    key: optional dict(nfl_id, t, label) for the defender who gave it away; ringed from frame t
    """
    prob_cols = ordered_prob_columns([c for c in preds.columns if c.startswith("p_")
                                      and c not in ("p_man", "p_zone")])
    ts = sorted(track["t"].unique())
    x0 = min(los_x - 12, track["x"].min() - 3)
    x1 = max(los_x + 28, track["x"].max() + 3)

    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.12)

    def frame_content(t):
        row = _pred_at(preds, t)
        locked = lock_t is not None and t >= lock_t
        top = max(prob_cols, key=lambda c: row[c])
        status = "LOCKED IN" if locked else "reading..."
        heading = (f"<b>{t / 10:.1f}s after snap</b>   ·   {coverage_label(top)} {row[top]:.0%}"
                   f"   ·   man {row['p_man']:.0%}   ·   <span style='color:"
                   f"{COLORS['accent'] if locked else COLORS['muted']}'>{status}</span>")
        if key and t >= key["t"]:
            heading += f"<br><span style='color:{COLORS['accent']};font-size:13px'>◎ {key['label']}</span>"
        frame = track[track["t"] == t]
        traces = _player_traces(frame) + [_bar_trace(row, prob_cols, locked), _key_ring(frame, key, t)]
        return traces, heading

    data, heading0 = frame_content(ts[0])
    for i, tr in enumerate(data):
        fig.add_trace(tr, row=1, col=2 if i == 2 else 1)

    frames = []
    for t in ts:
        d, heading = frame_content(t)
        frames.append(go.Frame(data=d, traces=[0, 1, 2, 3], name=str(t),
                               layout=dict(title=dict(text=heading))))
    fig.frames = frames

    play_btn = dict(type="buttons", direction="left", x=0.0, y=-0.08, xanchor="left", yanchor="top",
                    showactive=False, bgcolor=COLORS["bar"], font=dict(color=COLORS["text"]),
                    buttons=[
                        dict(label="▶ Play", method="animate",
                             args=[None, dict(frame=dict(duration=120, redraw=True),
                                              transition=dict(duration=60), fromcurrent=True)]),
                        dict(label="❚❚ Pause", method="animate",
                             args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                    ])
    slider = dict(active=0, x=0.12, y=-0.04, len=0.6, pad=dict(t=10),
                  currentvalue=dict(visible=False), font=dict(color=COLORS["muted"]),
                  bgcolor=COLORS["bar"], tickcolor=COLORS["muted"],
                  steps=[dict(method="animate", label=f"{t / 10:.1f}",
                              args=[[str(t)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                   transition=dict(duration=0))]) for t in ts])

    fig.update_layout(
        title=dict(text=heading0 if not title else title, font=dict(color=COLORS["text"], size=15), x=0.01),
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"],
        shapes=_field_shapes(x0, x1, los_x, first_down_x),
        annotations=_yard_numbers(x0, x1),
        updatemenus=[play_btn], sliders=[slider],
        height=600, margin=dict(l=10, r=40, t=80, b=80),
        font=dict(color=COLORS["text"]),
    )
    fig.update_xaxes(range=[0, FIELD_WIDTH], visible=False, row=1, col=1)
    fig.update_yaxes(range=[x0, x1], visible=False, scaleanchor="x", scaleratio=1, row=1, col=1)
    fig.update_xaxes(range=[0, 1.15], visible=False, row=1, col=2)
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=COLORS["text"], size=12),
                     showgrid=False, row=1, col=2)
    return fig


def probability_timeline(preds, top_n=4):
    """Line chart of the top coverages' probability over time for one play."""
    prob_cols = ordered_prob_columns([c for c in preds.columns if c.startswith("p_")
                                      and c not in ("p_man", "p_zone")])
    p = preds.sort_values("t")
    keep = p[prob_cols].max().sort_values(ascending=False).index[:top_n]
    fig = go.Figure()
    for c in keep:
        fig.add_trace(go.Scatter(x=p["t"] / 10, y=p[c], mode="lines+markers", name=coverage_label(c)))
    fig.add_hline(y=0.8, line=dict(color=COLORS["muted"], dash="dash", width=1))
    fig.update_layout(
        height=280, margin=dict(l=10, r=10, t=30, b=40),
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"], font=dict(color=COLORS["text"]),
        xaxis=dict(title="Seconds after the snap", gridcolor=COLORS["line"]),
        yaxis=dict(title="Probability", range=[0, 1], gridcolor=COLORS["line"]),
        legend=dict(orientation="h", y=1.15),
        title=dict(text="How the model's read changed", font=dict(size=13)),
    )
    return fig
