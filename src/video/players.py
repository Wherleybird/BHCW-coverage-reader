"""Player details for overlays: jersey numbers, headshots and team colors.

Big Data Bowl nfl_id is the same id as nflverse's gsis_it_id, so the nflverse
roster file gives each tracked player's jersey number and ESPN id. Headshots
come from ESPN's CDN (transparent PNGs), falling back to the NFL headshot URL
in the roster. Everything downloaded is cached under data/raw (git-ignored).
"""
import colorsys
import urllib.request
from functools import lru_cache
from pathlib import Path

import pandas as pd
from PIL import Image

META_DIR = Path("data/raw/meta")
HEADSHOT_DIR = Path("data/raw/headshots")
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/rosters/roster_{season}.csv"
ESPN_URL = "https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"
USER_AGENT = "Mozilla/5.0 (coverage-reader)"

# (primary, secondary) RGB
TEAM_COLORS = {
    "ARI": ((151, 35, 63), (255, 182, 18)), "ATL": ((167, 25, 48), (0, 0, 0)),
    "BAL": ((36, 23, 115), (158, 124, 12)), "BUF": ((0, 51, 141), (198, 12, 48)),
    "CAR": ((0, 133, 202), (16, 24, 32)), "CHI": ((11, 22, 42), (200, 56, 3)),
    "CIN": ((251, 79, 20), (0, 0, 0)), "CLE": ((49, 29, 0), (255, 60, 0)),
    "DAL": ((0, 53, 148), (134, 147, 151)), "DEN": ((251, 79, 20), (0, 34, 68)),
    "DET": ((0, 118, 182), (176, 183, 188)), "GB": ((24, 48, 40), (255, 184, 28)),
    "HOU": ((3, 32, 47), (167, 25, 48)), "IND": ((0, 44, 95), (162, 170, 173)),
    "JAX": ((0, 103, 120), (215, 162, 42)), "KC": ((227, 24, 55), (255, 184, 28)),
    "LA": ((0, 53, 148), (255, 163, 0)), "LAC": ((0, 128, 198), (255, 194, 14)),
    "LV": ((0, 0, 0), (165, 172, 175)), "MIA": ((0, 142, 151), (252, 76, 2)),
    "MIN": ((79, 38, 131), (255, 198, 47)), "NE": ((0, 34, 68), (198, 12, 48)),
    "NO": ((211, 188, 141), (16, 24, 31)), "NYG": ((1, 35, 82), (163, 13, 45)),
    "NYJ": ((18, 87, 64), (255, 255, 255)), "PHI": ((0, 76, 84), (165, 172, 175)),
    "PIT": ((16, 24, 32), (255, 182, 18)), "SEA": ((0, 34, 68), (105, 190, 40)),
    "SF": ((170, 0, 0), (173, 153, 93)), "TB": ((213, 10, 10), (52, 48, 43)),
    "TEN": ((12, 35, 64), (75, 146, 219)), "WAS": ((90, 20, 20), (255, 182, 18)),
}


def team_colors(team):
    return TEAM_COLORS.get(team, ((120, 120, 120), (220, 220, 220)))


def vivid(team):
    """A bright version of the team's color that reads on green turf (navy -> royal blue, black -> secondary)."""
    primary, secondary = team_colors(team)
    h, s, v = colorsys.rgb_to_hsv(*[c / 255 for c in primary])
    if s < 0.25 or v < 0.15:
        h, s, v = colorsys.rgb_to_hsv(*[c / 255 for c in secondary])
    r, g, b = colorsys.hsv_to_rgb(h, min(s, 0.85), max(v, 0.92))
    return int(r * 255), int(g * 255), int(b * 255)


def _download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        path.write_bytes(r.read())


@lru_cache(maxsize=4)
def load_roster(season=2023):
    """nflverse roster for a season, one row per player, indexed by nfl_id (= gsis_it_id)."""
    path = META_DIR / f"roster_{season}.csv"
    if not path.exists():
        _download(ROSTER_URL.format(season=season), path)
    r = pd.read_csv(path, low_memory=False)
    r = r.dropna(subset=["gsis_it_id"]).sort_values("week").drop_duplicates("gsis_it_id", keep="last")
    r["nfl_id"] = r["gsis_it_id"].astype(int)
    return r.set_index("nfl_id")[["full_name", "team", "position", "jersey_number", "espn_id", "headshot_url"]]


def player_details(nfl_id, season=2023):
    """{'number': '31', 'team': 'BUF', ...} or {} if the player isn't in the roster."""
    try:
        r = load_roster(season)
    except Exception:
        return {}
    if nfl_id not in r.index:
        return {}
    row = r.loc[nfl_id]
    num = row["jersey_number"]
    return {"number": "" if pd.isna(num) else str(int(num)), "team": row["team"], "name": row["full_name"],
            "espn_id": None if pd.isna(row["espn_id"]) else str(int(row["espn_id"])),
            "headshot_url": None if pd.isna(row["headshot_url"]) else row["headshot_url"]}


def headshot(nfl_id, season=2023):
    """RGBA headshot image (cached), or None."""
    path = HEADSHOT_DIR / f"{nfl_id}.png"
    if not path.exists():
        d = player_details(nfl_id, season)
        urls = []
        if d.get("espn_id"):
            urls.append(ESPN_URL.format(espn_id=d["espn_id"]))
        if d.get("headshot_url"):
            urls.append(d["headshot_url"].replace("f_auto,q_auto", "f_png,q_auto,w_600"))
        for url in urls:
            try:
                _download(url, path)
                Image.open(path).verify()
                break
            except Exception:
                path.unlink(missing_ok=True)
        if not path.exists():
            return None
    return Image.open(path).convert("RGBA")
