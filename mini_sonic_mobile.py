import base64
import datetime
import html as html_lib
import io
import json
import os
import re
import socket
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SLATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "latest_slate.json")
ADMIN_PIN = os.environ.get("ADMIN_PIN", "9210")

LATEST_CACHE = None
PLAYERS_CACHE = None
WEATHER_CACHE = {"ts": 0, "games": [], "by_team": {}}

NFL_TEAM_MAP = {
    "arizona cardinals": "ARI", "atlanta falcons": "ATL", "baltimore ravens": "BAL",
    "buffalo bills": "BUF", "carolina panthers": "CAR", "chicago bears": "CHI",
    "cincinnati bengals": "CIN", "cleveland browns": "CLE", "dallas cowboys": "DAL",
    "denver broncos": "DEN", "detroit lions": "DET", "green bay packers": "GB",
    "houston texans": "HOU", "indianapolis colts": "IND", "jacksonville jaguars": "JAX",
    "kansas city chiefs": "KC", "las vegas raiders": "LV", "los angeles chargers": "LAC",
    "los angeles rams": "LAR", "miami dolphins": "MIA", "minnesota vikings": "MIN",
    "new england patriots": "NE", "new orleans saints": "NO", "new york giants": "NYG",
    "new york jets": "NYJ", "philadelphia eagles": "PHI", "pittsburgh steelers": "PIT",
    "san francisco 49ers": "SF", "seattle seahawks": "SEA", "tampa bay buccaneers": "TB",
    "tennessee titans": "TEN", "washington commanders": "WAS",
}

DOME_TEAMS = {"ARI", "ATL", "DAL", "DET", "HOU", "IND", "LV", "LAC", "LAR", "MIN", "NO"}


def load_latest_slate():
    global LATEST_CACHE, PLAYERS_CACHE
    if LATEST_CACHE is not None:
        return LATEST_CACHE
    if os.path.exists(SLATE_FILE):
        try:
            with open(SLATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                LATEST_CACHE = data
                if "players_pool" in data:
                    PLAYERS_CACHE = data["players_pool"]
                return LATEST_CACHE
        except Exception:
            pass
    return None


def save_latest_slate(data):
    global LATEST_CACHE
    LATEST_CACHE = data
    try:
        with open(SLATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def fetch_mysportsweather():
    # Live-fetch NFL weather from mysportsweather.com/nfl (cached 10 min)
    now = time.time()
    if WEATHER_CACHE["games"] and (now - WEATHER_CACHE["ts"] < 600):
        return WEATHER_CACHE

    games = []
    by_team = {}
    try:
        req = urllib.request.Request(
            "https://mysportsweather.com/nfl",
            headers={"User-Agent": "Mozilla/5.0 (compatible; MiniSonic921/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")

        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", "\n", cleaned)
        text = html_lib.unescape(text)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        joined = "\n".join(lines)

        pattern = re.compile(r"([A-Z][a-zA-Z0-9 .]+?)\s+at\s+([A-Z][a-zA-Z0-9 .]+?)(?:\s*\u00b7|\n)")
        seen = set()
        for m in pattern.finditer(joined):
            away_full = m.group(1).strip()
            home_full = m.group(2).strip()
            away = NFL_TEAM_MAP.get(away_full.lower())
            home = NFL_TEAM_MAP.get(home_full.lower())
            if not away or not home:
                continue
            key = f"{away}@{home}"
            if key in seen:
                continue
            seen.add(key)

            start = max(0, m.start() - 260)
            end = min(len(joined), m.end() + 700)
            chunk = joined[start:end]

            is_dome = bool(re.search(r"\b(dome|indoor|retractable|closed)\b", chunk, re.I)) or (home in DOME_TEAMS)
            temp_m = re.search(r"(\d{1,3})\u00b0", chunk)
            wind_m = re.search(r"(\d{1,2})\s*mph", chunk, re.I)
            rain_m = re.search(r"(\d{1,3})%\s*(?:Rain|Snow|Precip)", chunk, re.I) or re.search(r"(?:Rain|Snow)\s*(\d{1,3})%", chunk, re.I)
            ou_m = re.search(r"O/U\s*(\d{2}\.?\d?)", chunk, re.I)

            note = ""
            note_m = re.search(r"Kevin's note[^\n]*\n([^\n]{20,450})", chunk)
            if note_m:
                note = note_m.group(1).strip()

            temp_str = f"{temp_m.group(1)}\u00b0F" if temp_m else ("DOME" if is_dome else "")
            wind_str = f"{wind_m.group(1)} mph" if wind_m else ""
            rain_str = f"{rain_m.group(1)}% Rain" if rain_m else ""
            ou_str = f"O/U {ou_m.group(1)}" if ou_m else ""

            parts = [p for p in [temp_str, wind_str, rain_str] if p]
            badge = " \u2022 ".join(parts) if parts else ("DOME" if is_dome else "Check Weather")

            games.append({
                "matchup": f"{away} @ {home}",
                "away": away,
                "home": home,
                "away_full": away_full,
                "home_full": home_full,
                "badge": badge,
                "ou": ou_str,
                "dome": is_dome,
                "note": note,
            })
            by_team[away] = badge
            by_team[home] = badge

        WEATHER_CACHE["ts"] = now
        WEATHER_CACHE["games"] = games
        WEATHER_CACHE["by_team"] = by_team
    except Exception:
        pass

    return WEATHER_CACHE


def normalize_name(name):
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = re.sub(r"\s+(jr\.?|sr\.?|ii|iii|iv|v)$", "", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def solve_lineups_from_pool(players_list, num_lineups=10, salary_cap=60000, locked=None, faded=None):
    locked = set(locked or [])
    faded = set(faded or [])

    df = pd.DataFrame(players_list)
    if df.empty or len(df) < 9:
        raise ValueError("Not enough valid players to build a 9-man FanDuel lineup.")

    n = len(df)
    pos = df["pos"].values
    sal = df["salary"].values.astype(float)
    ev = df["ev"].values.astype(float)
    names = df["name"].values

    base_A = np.vstack([
        sal,
        np.ones(n, dtype=float),
        (pos == "QB").astype(float),
        (pos == "D").astype(float),
        (pos == "RB").astype(float),
        (pos == "WR").astype(float),
        (pos == "TE").astype(float),
        ((pos == "RB") | (pos == "WR") | (pos == "TE")).astype(float),
    ])
    base_lb = np.array([0, 9, 1, 1, 2, 3, 1, 7], dtype=float)
    base_ub = np.array([salary_cap, 9, 1, 1, 3, 4, 2, 7], dtype=float)

    lb_var = np.zeros(n, dtype=float)
    ub_var = np.ones(n, dtype=float)
    for i, nm in enumerate(names):
        if nm in locked:
            lb_var[i] = 1.0
        if nm in faded:
            ub_var[i] = 0.0

    integrality = np.ones(n, dtype=int)
    bounds = Bounds(lb_var, ub_var)

    weather = fetch_mysportsweather()
    by_team = weather.get("by_team", {})

    lineups = []
    prev_vectors = []

    for idx in range(num_lineups):
        if prev_vectors:
            A = np.vstack([base_A] + prev_vectors)
            lb = np.concatenate([base_lb, np.zeros(len(prev_vectors))])
            ub = np.concatenate([base_ub, np.full(len(prev_vectors), 7.0)])
        else:
            A, lb, ub = base_A, base_lb, base_ub

        res = milp(c=-ev, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb, ub))
        if not res.success or res.x is None:
            break

        chosen = np.where(res.x > 0.5)[0]
        vec = np.zeros(n, dtype=float)
        vec[chosen] = 1.0
        prev_vectors.append(vec)

        sub = df.iloc[chosen].copy()
        pos_order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "D": 4}
        sub["ord"] = sub["pos"].map(pos_order).fillna(5)
        sub = sub.sort_values(["ord", "ev"], ascending=[True, False])

        roster = []
        for _, r in sub.iterrows():
            tm = r["team"]
            w_badge = by_team.get(tm) or ("DOME" if tm in DOME_TEAMS else "")
            roster.append({
                "pos": r["pos"],
                "name": r["name"],
                "team": tm,
                "opp": r["opp"],
                "salary": int(r["salary"]),
                "proj": round(float(r["proj"]), 2),
                "ev": round(float(r["ev"]), 2),
                "floor": round(float(r["floor"]), 2),
                "ceiling": round(float(r["ceiling"]), 2),
                "weather": w_badge,
            })

        lineups.append({
            "rank": idx + 1,
            "total_ev": round(float(sub["ev"].sum()), 2),
            "total_proj": round(float(sub["proj"].sum()), 2),
            "total_floor": round(float(sub["floor"].sum()), 2),
            "total_ceiling": round(float(sub["ceiling"].sum()), 2),
            "total_salary": int(sub["salary"].sum()),
            "roster": roster,
        })

    if not lineups:
        raise ValueError("No valid lineup found with those Lock/Fade constraints. Try unlocking or unfading a player.")
    return lineups


def run_mini_sonic_optimizer(files_dict, num_lineups=10, salary_cap=60000):
    global PLAYERS_CACHE
    fd_df = None
    proj_dfs = []

    for fname, raw_bytes in files_dict.items():
        low = fname.lower()
        try:
            text = raw_bytes.decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(text))
        except Exception:
            continue
        cols_low = [c.lower().strip() for c in df.columns]
        if "salary" in cols_low and ("fppg" in cols_low or "nickname" in cols_low or "position" in cols_low):
            fd_df = df
        elif "projection" in low or "fpts" in cols_low:
            proj_dfs.append(df)

    if fd_df is None:
        raise ValueError("No FanDuel players CSV detected. Please upload the FanDuel players list CSV.")

    col_map = {c.lower().strip(): c for c in fd_df.columns}
    name_col = col_map.get("nickname") or col_map.get("player") or col_map.get("name")
    pos_col = col_map.get("position") or col_map.get("pos")
    sal_col = col_map.get("salary")
    team_col = col_map.get("team")
    opp_col = col_map.get("opponent") or col_map.get("opp")
    fppg_col = col_map.get("fppg")
    inj_col = col_map.get("injury indicator") or col_map.get("injury")

    players = pd.DataFrame()
    if name_col:
        players["name"] = fd_df[name_col].astype(str)
    elif "first name" in col_map and "last name" in col_map:
        players["name"] = fd_df[col_map["first name"]].astype(str) + " " + fd_df[col_map["last name"]].astype(str)
    else:
        raise ValueError("Could not find player name column in FanDuel CSV.")

    players["pos"] = fd_df[pos_col].astype(str).str.upper().str.strip().replace({"DST": "D", "DEF": "D"})
    players["salary"] = pd.to_numeric(
        fd_df[sal_col].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce"
    ).fillna(0).astype(int)
    players["team"] = fd_df[team_col].astype(str).str.upper().str.strip() if team_col else ""
    players["opp"] = fd_df[opp_col].astype(str).str.upper().str.strip() if opp_col else ""
    players["fppg"] = pd.to_numeric(fd_df[fppg_col], errors="coerce").fillna(0.0) if fppg_col else 0.0
    players["inj"] = fd_df[inj_col].fillna("").astype(str).str.upper().str.strip() if inj_col else ""
    players["key"] = players["name"].apply(normalize_name)

    players = players[~players["inj"].isin(["O", "IR", "PUP", "SUSP", "OUT"])].copy()
    players = players[players["salary"] > 0].copy()

    proj_map = {}
    for pdf in proj_dfs:
        pcols = {c.lower().strip(): c for c in pdf.columns}
        pname = pcols.get("player") or pcols.get("name")
        pfpts = pcols.get("fpts") or pcols.get("proj") or pcols.get("points")
        if pname and pfpts:
            for _, row in pdf.iterrows():
                k = normalize_name(str(row[pname]))
                val = pd.to_numeric(row[pfpts], errors="coerce")
                if k and pd.notna(val) and val > 0:
                    proj_map[k] = float(val)

    players["proj"] = players["key"].map(proj_map).fillna(players["fppg"])
    players = players[players["proj"] > 0].reset_index(drop=True)

    vol_map = {"QB": 0.22, "RB": 0.28, "WR": 0.34, "TE": 0.35, "D": 0.40}
    players["vol"] = players["pos"].map(vol_map).fillna(0.30)
    players["floor"] = (players["proj"] * (1.0 - players["vol"])).round(2)
    players["ceiling"] = (players["proj"] * (1.0 + players["vol"] * 1.25)).round(2)
    players["ev"] = (players["proj"] * 0.65 + players["ceiling"] * 0.25 + players["floor"] * 0.10).round(2)

    players_pool = players[["name", "pos", "salary", "team", "opp", "proj", "floor", "ceiling", "ev"]].to_dict(orient="records")
    PLAYERS_CACHE = players_pool

    lineups = solve_lineups_from_pool(players_pool, num_lineups=num_lineups, salary_cap=salary_cap)

    result = {
        "lineups": lineups,
        "player_count": len(players_pool),
        "updated_at": datetime.datetime.now().strftime("%b %d, %I:%M %p"),
        "players_pool": players_pool,
    }
    save_latest_slate(result)
    return {k: v for k, v in result.items() if k != "players_pool"}


HTML_PAGE = '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="apple-mobile-web-app-title" content="Mini Sonic 921" />
  <meta name="theme-color" content="#000000" />
  <link rel="manifest" href="/manifest.json" />
  <link rel="apple-touch-icon" href="/icon.svg" />
  <title>Mini Sonic 921 | ESPN DFS Studio</title>
  <style>
    :root {
      --bg: #0B0E14; --card: #151B26; --card2: #1C2433; --border: #283347;
      --red: #E50914; --red-glow: #FF2E38; --text: #F8FAFC; --muted: #94A3B8;
      --green: #22C55E; --blue: #38BDF8; --amber: #F59E0B; --purple: #C084FC;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text);
      padding-bottom: env(safe-area-inset-bottom, 24px);
    }
    #matrixSplash {
      position: fixed; inset: 0; z-index: 9999; background: #000000;
      display: flex; align-items: center; justify-content: center; overflow: hidden;
      transition: opacity 0.75s ease, visibility 0.75s ease; cursor: pointer;
    }
    #matrixSplash.hide { opacity: 0; visibility: hidden; pointer-events: none; }
    #matrixCanvas { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.24; }
    .matrix-text-wrap {
      position: relative; z-index: 2; max-width: 90%; padding: 24px; text-align: center;
      background: radial-gradient(circle, rgba(0,0,0,0.88) 0%, rgba(0,0,0,0.45) 75%, transparent 100%);
    }
    #matrixType {
      font-family: "SF Mono", "Courier New", Courier, monospace;
      font-size: clamp(24px, 5vw, 44px); font-weight: 700; color: #FFFFFF;
      letter-spacing: 1px; line-height: 1.35; text-shadow: 0 0 18px rgba(255,255,255,0.55);
    }
    .cursor {
      display: inline-block; width: 14px; height: 1em; background: #FFFFFF;
      vertical-align: -0.15em; margin-left: 6px; animation: blink 0.75s steps(1) infinite;
    }
    @keyframes blink { 50% { opacity: 0; } }
    .skip-hint {
      margin-top: 20px; font-family: "SF Mono", "Courier New", monospace;
      font-size: 12px; color: rgba(255,255,255,0.45); letter-spacing: 2px; text-transform: uppercase;
    }
    header {
      position: sticky; top: 0; z-index: 20;
      background: linear-gradient(180deg, #121722 0%, #0B0E14 100%);
      border-bottom: 2px solid var(--red);
      padding: calc(env(safe-area-inset-top, 12px) + 10px) 16px 12px;
      display: flex; align-items: center; justify-content: space-between;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .badge { background: var(--red); color: #fff; font-weight: 900; font-size: 11px; letter-spacing: 1px; padding: 4px 8px; border-radius: 6px; }
    .title { font-size: 18px; font-weight: 800; }
    .pill {
      font-size: 11px; font-weight: 700; color: var(--green);
      background: rgba(34,197,94,0.14); border: 1px solid rgba(34,197,94,0.35);
      padding: 4px 10px; border-radius: 999px;
    }
    main { padding: 14px; max-width: 840px; margin: 0 auto; }
    .nav-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 12px; }
    .nav-btn {
      padding: 10px 6px; border-radius: 10px; border: 1px solid var(--border);
      background: var(--card); color: var(--muted); font-size: 13px; font-weight: 800; cursor: pointer;
    }
    .nav-btn.active { background: var(--red); border-color: var(--red-glow); color: #fff; }
    .panel {
      background: linear-gradient(180deg, var(--card2) 0%, var(--card) 100%);
      border: 1px solid var(--border); border-radius: 14px; padding: 14px; margin-bottom: 14px;
    }
    details summary { cursor: pointer; font-weight: 700; font-size: 14px; color: var(--blue); list-style: none; }
    .upload-label {
      display: block; text-align: center; border: 2px dashed #3B4A66; border-radius: 12px;
      padding: 14px 10px; margin-top: 10px; background: rgba(11,14,20,0.55); cursor: pointer;
    }
    input[type="file"] { display: none; }
    .pin-input {
      width: 100%; margin-top: 10px; padding: 11px 12px; border-radius: 10px;
      border: 1px solid var(--border); background: var(--bg); color: var(--text);
      font-size: 15px; font-weight: 700;
    }
    .file-list { margin-top: 8px; font-size: 12px; color: var(--blue); word-break: break-word; }
    .btn {
      width: 100%; margin-top: 10px; padding: 12px; border: none; border-radius: 12px;
      background: linear-gradient(90deg, var(--red) 0%, var(--red-glow) 100%);
      color: #fff; font-size: 15px; font-weight: 800; cursor: pointer;
    }
    .btn-sec { background: var(--card2); border: 1px solid var(--border); color: var(--text); }
    .btn:disabled { opacity: 0.5; }
    .status { margin-top: 8px; font-size: 13px; color: var(--muted); text-align: center; }
    .tabs { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 8px; margin-bottom: 10px; -webkit-overflow-scrolling: touch; }
    .tab {
      flex: 0 0 auto; background: var(--card); border: 1px solid var(--border); color: var(--muted);
      border-radius: 10px; padding: 8px 12px; font-size: 14px; font-weight: 700; cursor: pointer;
    }
    .tab.active { background: var(--red); border-color: var(--red-glow); color: #fff; }
    .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 12px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; }
    .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .kpi-val { font-size: 21px; font-weight: 800; margin-top: 2px; }
    .action-strip { display: flex; gap: 8px; margin-bottom: 12px; }
    .roster-row {
      display: grid; grid-template-columns: 42px 1fr auto; align-items: center; gap: 10px;
      padding: 10px 0; border-bottom: 1px solid rgba(40,51,71,0.7);
    }
    .roster-row:last-child { border-bottom: none; }
    .shared-row {
      background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.5);
      border-radius: 10px; padding: 8px 10px; margin-bottom: 6px;
    }
    .pos-tag { text-align: center; font-size: 12px; font-weight: 900; padding: 5px 0; border-radius: 8px; }
    .pos-QB { background: rgba(229,9,20,0.22); color: #FF6B73; }
    .pos-RB { background: rgba(34,197,94,0.2); color: #4ADE80; }
    .pos-WR { background: rgba(56,189,248,0.2); color: #38BDF8; }
    .pos-TE { background: rgba(245,158,11,0.2); color: #FBBF24; }
    .pos-D  { background: rgba(192,132,252,0.2); color: #C084FC; }
    .pname { font-size: 16px; font-weight: 700; }
    .pmeta { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .wx-tag { color: var(--blue); font-weight: 700; }
    .pnums { text-align: right; }
    .pev { font-size: 15px; font-weight: 800; color: var(--green); }
    .psal { font-size: 12px; color: var(--muted); }
    .lf-btns { display: flex; gap: 5px; justify-content: flex-end; margin-top: 4px; }
    .lf-btn {
      font-size: 10px; font-weight: 800; padding: 3px 7px; border-radius: 6px;
      border: 1px solid var(--border); background: var(--bg); color: var(--muted); cursor: pointer;
    }
    .lf-btn.locked { background: rgba(34,197,94,0.25); border-color: var(--green); color: #4ADE80; }
    .lf-btn.faded { background: rgba(229,9,20,0.25); border-color: var(--red); color: #FF6B73; }
    .chk-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .chk-pill {
      display: inline-flex; align-items: center; gap: 6px; background: var(--card);
      border: 1px solid var(--border); padding: 8px 12px; border-radius: 10px;
      font-size: 14px; font-weight: 700; cursor: pointer;
    }
    .chk-pill input { accent-color: var(--red); width: 16px; height: 16px; }
    .shared-chip {
      display: flex; justify-content: space-between; align-items: center;
      background: rgba(245,158,11,0.14); border: 1px solid rgba(245,158,11,0.55);
      border-radius: 10px; padding: 8px 12px; margin-bottom: 6px; font-size: 14px; font-weight: 700;
    }
    .shared-badge { background: var(--amber); color: #0B0E14; font-size: 11px; font-weight: 900; padding: 3px 8px; border-radius: 6px; }
    .exp-bar-bg { height: 7px; background: var(--bg); border-radius: 999px; overflow: hidden; margin-top: 5px; }
    .exp-bar-fill { height: 100%; background: linear-gradient(90deg, var(--blue), var(--green)); }
    .wx-card { border-left: 3px solid var(--blue); }
  </style>
</head>
<body>
  <div id="matrixSplash" onclick="dismissSplash()">
    <canvas id="matrixCanvas"></canvas>
    <div class="matrix-text-wrap">
      <div id="matrixType"></div>
      <div class="skip-hint">tap anywhere to enter</div>
    </div>
  </div>

  <header>
    <div class="brand">
      <span class="badge">ESPN DFS</span>
      <span class="title">MINI SONIC 921</span>
    </div>
    <span class="pill" id="livePill">READY</span>
  </header>

  <main>
    <div class="nav-row">
      <button class="nav-btn active" id="navStudio" onclick="showView('studio')">Lineups</button>
      <button class="nav-btn" id="navCompare" onclick="showView('compare')">Compare</button>
      <button class="nav-btn" id="navExposure" onclick="showView('exposure')">Exposure</button>
      <button class="nav-btn" id="navWeather" onclick="showView('weather')">Weather</button>
    </div>

    <div id="studioView">
      <div id="lockBanner" class="panel" style="display:none; border-color:#22C55E;">
        <div id="lockSummary" style="font-size:13px; font-weight:700; color:#F8FAFC;"></div>
        <div style="display:flex; gap:8px; margin-top:8px;">
          <button class="btn" style="margin-top:0;" onclick="applyTweaks()">RE-OPTIMIZE MY LINEUPS</button>
          <button class="btn btn-sec" style="margin-top:0; width:auto; padding:12px 16px;" onclick="clearTweaks()">Reset</button>
        </div>
      </div>

      <div id="resultsArea" style="display:none;">
        <div class="status" id="updatedMeta" style="margin-bottom:8px; color:#38BDF8; font-weight:700;"></div>
        <div class="tabs" id="lineupTabs"></div>
        <div class="kpis" id="kpiGrid"></div>
        <div class="action-strip">
          <button class="btn btn-sec" style="margin-top:0;" id="copyBtn" onclick="copyCurrentLineup()">Copy Lineup to Clipboard</button>
        </div>
        <div class="panel" id="rosterCard"></div>
      </div>

      <div class="panel">
        <details id="uploadDrawer" open>
          <summary>Update / Publish Weekly Slate CSVs (Admin PIN)</summary>
          <input id="pinInput" class="pin-input" type="password" inputmode="numeric" placeholder="Enter Admin PIN" />
          <label class="upload-label" for="csvInput">
            <strong>Tap to Select Slate CSVs</strong>
            <span style="display:block;font-size:12px;color:#94A3B8;margin-top:4px;">FanDuel Players CSV + FantasyPros Projections</span>
          </label>
          <input id="csvInput" type="file" accept=".csv,text/csv" multiple />
          <div class="file-list" id="fileList"></div>
          <button class="btn" id="runBtn" disabled>RUN & PUBLISH FOR EVERYONE</button>
          <div class="status" id="statusMsg">Upload CSVs once — anyone opening this link sees the saved Top 10 lineups.</div>
        </details>
      </div>
    </div>

    <div id="compareView" style="display:none;">
      <div class="panel">
        <div style="font-size:15px;font-weight:800;margin-bottom:10px;color:#F59E0B;">Choose 2+ Lineups to Compare</div>
        <div class="chk-wrap" id="compareChecks"></div>
      </div>
      <div id="compareOutput"></div>
    </div>

    <div id="exposureView" style="display:none;">
      <div class="panel" id="exposureOutput"></div>
    </div>

    <div id="weatherView" style="display:none;">
      <div class="panel" style="display:flex;justify-content:space-between;align-items:center;">
        <div>
          <div style="font-size:16px;font-weight:800;">Live NFL Weather</div>
          <div style="font-size:12px;color:#94A3B8;">Source: mysportsweather.com/nfl (Kevin Roth)</div>
        </div>
        <button class="btn btn-sec" style="width:auto;margin-top:0;padding:8px 14px;" onclick="loadWeather(true)">Refresh</button>
      </div>
      <div id="weatherOutput"></div>
    </div>
  </main>

  <script>
    const splash = document.getElementById("matrixSplash");
    const canvas = document.getElementById("matrixCanvas");
    const ctx = canvas.getContext("2d");
    const typeEl = document.getElementById("matrixType");
    const msg = "welcome, underdog. let's get to the analytics...";
    let rainInterval = null;
    let splashDismissed = false;

    function startMatrixRain() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
      const fontSize = 16;
      const cols = Math.floor(canvas.width / fontSize);
      const drops = Array(cols).fill(1);
      const chars = "01921SONIC";
      rainInterval = setInterval(() => {
        ctx.fillStyle = "rgba(0, 0, 0, 0.08)";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#FFFFFF";
        ctx.font = fontSize + "px monospace";
        for (let i = 0; i < drops.length; i++) {
          const text = chars[Math.floor(Math.random() * chars.length)];
          ctx.fillText(text, i * fontSize, drops[i] * fontSize);
          if (drops[i] * fontSize > canvas.height && Math.random() > 0.975) drops[i] = 0;
          drops[i]++;
        }
      }, 45);
    }

    function dismissSplash() {
      if (splashDismissed) return;
      splashDismissed = true;
      splash.classList.add("hide");
      if (rainInterval) clearInterval(rainInterval);
    }

    startMatrixRain();
    let charIdx = 0;
    const typer = setInterval(() => {
      charIdx++;
      typeEl.innerHTML = msg.slice(0, charIdx) + '<span class="cursor"></span>';
      if (charIdx >= msg.length) {
        clearInterval(typer);
        setTimeout(dismissSplash, 1400);
      }
    }, 52);

    const csvInput = document.getElementById("csvInput");
    const pinInput = document.getElementById("pinInput");
    const fileList = document.getElementById("fileList");
    const runBtn = document.getElementById("runBtn");
    const statusMsg = document.getElementById("statusMsg");
    const livePill = document.getElementById("livePill");
    const resultsArea = document.getElementById("resultsArea");
    const updatedMeta = document.getElementById("updatedMeta");
    const uploadDrawer = document.getElementById("uploadDrawer");
    const lineupTabs = document.getElementById("lineupTabs");
    const kpiGrid = document.getElementById("kpiGrid");
    const rosterCard = document.getElementById("rosterCard");
    const compareChecks = document.getElementById("compareChecks");
    const compareOutput = document.getElementById("compareOutput");
    const exposureOutput = document.getElementById("exposureOutput");
    const weatherOutput = document.getElementById("weatherOutput");

    let selectedFiles = [];
    let currentLineups = [];
    let activeLineupIdx = 0;
    let compareSelected = new Set([0, 1]);
    let lockedPlayers = new Set();
    let fadedPlayers = new Set();

    function showView(v) {
      ["studio", "compare", "exposure", "weather"].forEach(name => {
        document.getElementById(name + "View").style.display = v === name ? "block" : "none";
        const btnId = "nav" + name.charAt(0).toUpperCase() + name.slice(1);
        document.getElementById(btnId).classList.toggle("active", v === name);
      });
      if (v === "compare") renderCompare();
      if (v === "exposure") renderExposure();
      if (v === "weather") loadWeather(false);
    }

    async function loadPreloaded() {
      try {
        const res = await fetch("/api/latest");
        if (!res.ok) return;
        const data = await res.json();
        if (data && data.lineups && data.lineups.length) {
          applyData(data);
          uploadDrawer.open = false;
        }
      } catch (e) {}
    }

    function applyData(data) {
      currentLineups = data.lineups || [];
      if (!currentLineups.length) return;
      activeLineupIdx = 0;
      renderTabs();
      renderLineup(0);
      renderCompareChecks();
      resultsArea.style.display = "block";
      livePill.textContent = "LIVE";
      updatedMeta.textContent = "Preloaded Slate \u2022 Updated " + (data.updated_at || "Recently") + " (" + data.player_count + " players)";
    }

    csvInput.addEventListener("change", () => {
      selectedFiles = Array.from(csvInput.files || []);
      if (selectedFiles.length > 0) {
        fileList.textContent = selectedFiles.map(f => f.name).join(" \u2022 ");
        runBtn.disabled = false;
        statusMsg.textContent = selectedFiles.length + " file(s) ready to publish.";
      } else {
        fileList.textContent = "";
        runBtn.disabled = true;
      }
    });

    function readAsBase64(file) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
    }

    runBtn.addEventListener("click", async () => {
      runBtn.disabled = true;
      livePill.textContent = "RUNNING";
      statusMsg.textContent = "Optimizing & publishing Top 10 lineups...";
      try {
        const payload = {};
        for (const f of selectedFiles) {
          payload[f.name] = await readAsBase64(f);
        }
        const res = await fetch("/api/optimize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ files: payload, pin: pinInput.value.trim() })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Optimization failed");
        lockedPlayers.clear();
        fadedPlayers.clear();
        updateLockBanner();
        applyData(data);
        uploadDrawer.open = false;
        statusMsg.textContent = "Published! Anyone opening this link now sees these lineups.";
      } catch (err) {
        livePill.textContent = "ERROR";
        statusMsg.textContent = err.message;
      } finally {
        runBtn.disabled = false;
      }
    });

    function toggleLock(name) {
      if (lockedPlayers.has(name)) lockedPlayers.delete(name);
      else { lockedPlayers.add(name); fadedPlayers.delete(name); }
      updateLockBanner();
      renderLineup(activeLineupIdx);
    }

    function toggleFade(name) {
      if (fadedPlayers.has(name)) fadedPlayers.delete(name);
      else { fadedPlayers.add(name); lockedPlayers.delete(name); }
      updateLockBanner();
      renderLineup(activeLineupIdx);
    }

    function updateLockBanner() {
      const banner = document.getElementById("lockBanner");
      const summary = document.getElementById("lockSummary");
      if (lockedPlayers.size === 0 && fadedPlayers.size === 0) {
        banner.style.display = "none";
        return;
      }
      banner.style.display = "block";
      const parts = [];
      if (lockedPlayers.size) parts.push("LOCKED: " + Array.from(lockedPlayers).join(", "));
      if (fadedPlayers.size) parts.push("FADED: " + Array.from(fadedPlayers).join(", "));
      summary.textContent = parts.join("  |  ");
    }

    async function applyTweaks() {
      livePill.textContent = "TWEAKING";
      try {
        const res = await fetch("/api/tweak", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            locked: Array.from(lockedPlayers),
            faded: Array.from(fadedPlayers)
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Re-optimization failed");
        currentLineups = data.lineups;
        activeLineupIdx = 0;
        renderTabs();
        renderLineup(0);
        renderCompareChecks();
        livePill.textContent = "CUSTOM";
      } catch (e) {
        alert(e.message);
        livePill.textContent = "LIVE";
      }
    }

    function clearTweaks() {
      lockedPlayers.clear();
      fadedPlayers.clear();
      updateLockBanner();
      loadPreloaded();
    }

    function copyCurrentLineup() {
      const lu = currentLineups[activeLineupIdx];
      if (!lu) return;
      const lines = [
        "MINI SONIC 921 - LINEUP #" + lu.rank + " (" + lu.total_ev + " EV | $" + lu.total_salary.toLocaleString() + ")"
      ].concat(lu.roster.map(p => p.pos + " " + p.name + " (" + p.team + ") - $" + p.salary.toLocaleString() + " | " + p.ev + " EV"));
      navigator.clipboard.writeText(lines.join("\\n")).then(() => {
        const btn = document.getElementById("copyBtn");
        btn.textContent = "Copied to Clipboard!";
        setTimeout(() => btn.textContent = "Copy Lineup to Clipboard", 1800);
      });
    }

    function renderTabs() {
      lineupTabs.innerHTML = "";
      currentLineups.forEach((lu, i) => {
        const b = document.createElement("button");
        b.className = "tab" + (i === activeLineupIdx ? " active" : "");
        b.textContent = "#" + lu.rank + " \u2022 " + lu.total_ev + " EV";
        b.onclick = () => {
          activeLineupIdx = i;
          document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
          b.classList.add("active");
          renderLineup(i);
        };
        lineupTabs.appendChild(b);
      });
    }

    function renderLineup(idx) {
      const lu = currentLineups[idx];
      if (!lu) return;
      kpiGrid.innerHTML = `
        <div class="kpi"><div class="kpi-label">Total EV</div><div class="kpi-val" style="color:#22C55E;">${lu.total_ev}</div></div>
        <div class="kpi"><div class="kpi-label">Salary Used</div><div class="kpi-val">$${lu.total_salary.toLocaleString()}</div></div>
        <div class="kpi"><div class="kpi-label">Floor</div><div class="kpi-val" style="color:#38BDF8;">${lu.total_floor}</div></div>
        <div class="kpi"><div class="kpi-label">Ceiling</div><div class="kpi-val" style="color:#F59E0B;">${lu.total_ceiling}</div></div>
      `;
      rosterCard.innerHTML = "";
      lu.roster.forEach(p => {
        const isL = lockedPlayers.has(p.name);
        const isF = fadedPlayers.has(p.name);
        const wx = p.weather ? ` \u2022 <span class="wx-tag">${p.weather}</span>` : "";
        const row = document.createElement("div");
        row.className = "roster-row";
        row.innerHTML = `
          <div class="pos-tag pos-${p.pos}">${p.pos}</div>
          <div>
            <div class="pname">${p.name}</div>
            <div class="pmeta">${p.team} vs ${p.opp} \u2022 Proj ${p.proj}${wx}</div>
          </div>
          <div class="pnums">
            <div class="pev">${p.ev} EV</div>
            <div class="psal">$${p.salary.toLocaleString()}</div>
            <div class="lf-btns">
              <button class="lf-btn ${isL ? 'locked' : ''}" data-act="lock">LOCK</button>
              <button class="lf-btn ${isF ? 'faded' : ''}" data-act="fade">FADE</button>
            </div>
          </div>`;
        row.querySelector('[data-act="lock"]').onclick = () => toggleLock(p.name);
        row.querySelector('[data-act="fade"]').onclick = () => toggleFade(p.name);
        rosterCard.appendChild(row);
      });
    }

    function renderCompareChecks() {
      compareChecks.innerHTML = "";
      currentLineups.forEach((lu, i) => {
        const lbl = document.createElement("label");
        lbl.className = "chk-pill";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = compareSelected.has(i);
        cb.onchange = () => {
          if (cb.checked) compareSelected.add(i);
          else compareSelected.delete(i);
          renderCompare();
        };
        lbl.appendChild(cb);
        lbl.appendChild(document.createTextNode("#" + lu.rank + " (" + lu.total_ev + ")"));
        compareChecks.appendChild(lbl);
      });
    }

    function renderCompare() {
      if (!currentLineups.length) {
        compareOutput.innerHTML = '<div class="panel" style="text-align:center;color:#94A3B8;">No lineups loaded yet.</div>';
        return;
      }
      const chosen = Array.from(compareSelected).sort((a, b) => a - b).map(i => currentLineups[i]).filter(Boolean);
      if (chosen.length < 2) {
        compareOutput.innerHTML = '<div class="panel" style="text-align:center;color:#94A3B8;">Select at least 2 lineups above to compare.</div>';
        return;
      }
      const counts = {};
      const info = {};
      chosen.forEach(lu => lu.roster.forEach(p => {
        counts[p.name] = (counts[p.name] || 0) + 1;
        info[p.name] = p;
      }));
      const shared = Object.entries(counts).filter(([, c]) => c >= 2).sort((a, b) => b[1] - a[1]);

      let html = `<div class="panel" style="border-color:#F59E0B;">
        <div style="font-size:15px;font-weight:800;color:#F59E0B;margin-bottom:10px;">SHARED PLAYERS (${shared.length} overlap)</div>`;
      if (!shared.length) {
        html += `<div style="color:#94A3B8;font-size:14px;">Zero shared players between selected lineups.</div>`;
      } else {
        shared.forEach(([nm, cnt]) => {
          const p = info[nm];
          html += `<div class="shared-chip"><span>${p.pos} \u2022 ${nm} (${p.team})</span><span class="shared-badge">${cnt}/${chosen.length} LINEUPS</span></div>`;
        });
      }
      html += `</div>`;

      chosen.forEach(lu => {
        html += `<div class="panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span class="badge" style="font-size:13px;">LINEUP #${lu.rank}</span>
            <span style="font-weight:800;color:#22C55E;">${lu.total_ev} EV \u2022 $${lu.total_salary.toLocaleString()}</span>
          </div>`;
        lu.roster.forEach(p => {
          const isSh = counts[p.name] >= 2;
          html += `<div class="roster-row ${isSh ? 'shared-row' : ''}">
            <div class="pos-tag pos-${p.pos}">${p.pos}</div>
            <div>
              <div class="pname">${p.name}${isSh ? ' \u2605' : ''}</div>
              <div class="pmeta">${p.team} vs ${p.opp}</div>
            </div>
            <div class="pnums">
              <div class="pev" style="${isSh ? 'color:#F59E0B;' : ''}">${p.ev} EV</div>
              <div class="psal">$${p.salary.toLocaleString()}</div>
            </div>
          </div>`;
        });
        html += `</div>`;
      });
      compareOutput.innerHTML = html;
    }

    function renderExposure() {
      if (!currentLineups.length) {
        exposureOutput.innerHTML = '<div style="text-align:center;color:#94A3B8;">No lineups loaded yet.</div>';
        return;
      }
      const counts = {};
      const info = {};
      const total = currentLineups.length;
      currentLineups.forEach(lu => lu.roster.forEach(p => {
        counts[p.name] = (counts[p.name] || 0) + 1;
        info[p.name] = p;
      }));
      const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1] || info[b[0]].ev - info[a[0]].ev);
      exposureOutput.innerHTML = `<div style="font-size:16px;font-weight:800;margin-bottom:12px;">Player Exposure Across Top ${total} Lineups</div>` +
        sorted.map(([nm, cnt]) => {
          const p = info[nm];
          const pct = Math.round((cnt / total) * 100);
          return `<div style="padding:8px 0; border-bottom:1px solid rgba(40,51,71,0.6);">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <div><span class="pos-tag pos-${p.pos}" style="padding:2px 7px;margin-right:8px;display:inline-block;">${p.pos}</span><strong>${nm}</strong> <span style="color:#94A3B8;font-size:12px;">(${p.team})</span></div>
              <div style="font-weight:800;color:#22C55E;">${cnt}/${total} (${pct}%)</div>
            </div>
            <div class="exp-bar-bg"><div class="exp-bar-fill" style="width:${pct}%;"></div></div>
          </div>`;
        }).join("");
    }

    async function loadWeather(force) {
      weatherOutput.innerHTML = '<div class="panel" style="text-align:center;color:#94A3B8;">Fetching live NFL weather from mysportsweather.com...</div>';
      try {
        const res = await fetch("/api/weather" + (force ? "?refresh=1" : ""));
        const data = await res.json();
        const games = data.games || [];
        if (!games.length) {
          weatherOutput.innerHTML = '<div class="panel" style="text-align:center;color:#94A3B8;">No active NFL games currently listed on mysportsweather.com/nfl.</div>';
          return;
        }
        weatherOutput.innerHTML = games.map(g => `
          <div class="panel wx-card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
              <strong style="font-size:16px;">${g.matchup}</strong>
              <span style="font-size:13px;font-weight:800;color:#38BDF8;">${g.badge}</span>
            </div>
            <div style="font-size:12px;color:#94A3B8;margin-bottom:6px;">${g.away_full} at ${g.home_full} ${g.ou ? ' \u2022 ' + g.ou : ''}</div>
            ${g.note ? `<div style="font-size:13px;line-height:1.45;color:#E2E8F0;background:rgba(11,14,20,0.5);padding:10px;border-radius:8px;"><strong>Kevin Roth's Note:</strong> ${g.note}</div>` : ''}
          </div>
        `).join("");
      } catch (e) {
        weatherOutput.innerHTML = '<div class="panel" style="text-align:center;color:#FF6B73;">Could not fetch weather right now.</div>';
      }
    }

    loadPreloaded();
  </script>
</body>
</html>
'''

MANIFEST_JSON = json.dumps({
    "name": "Mini Sonic 921",
    "short_name": "Mini Sonic",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#000000",
    "theme_color": "#000000",
    "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}]
})

ICON_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <rect width="512" height="512" rx="110" fill="#0B0E14"/>
  <rect x="36" y="36" width="440" height="440" rx="86" fill="#E50914"/>
  <text x="256" y="295" font-family="Arial, sans-serif" font-size="168" font-weight="900" fill="#FFFFFF" text-anchor="middle">921</text>
</svg>'''


class MiniSonicHandler(BaseHTTPRequestHandler):
    def _send(self, status, content_type, body_bytes):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body_bytes)))
        self.end_headers()
        self.wfile.write(body_bytes)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
        elif self.path == "/manifest.json":
            self._send(200, "application/manifest+json", MANIFEST_JSON.encode("utf-8"))
        elif self.path == "/icon.svg":
            self._send(200, "image/svg+xml", ICON_SVG.encode("utf-8"))
        elif self.path == "/api/latest":
            latest = load_latest_slate()
            if latest:
                clean = {k: v for k, v in latest.items() if k != "players_pool"}
                self._send(200, "application/json", json.dumps(clean).encode("utf-8"))
            else:
                self._send(404, "application/json", b'{"error":"No slate published yet"}')
        elif self.path.startswith("/api/weather"):
            if "refresh=1" in self.path:
                WEATHER_CACHE["ts"] = 0
            wx = fetch_mysportsweather()
            self._send(200, "application/json", json.dumps({"games": wx["games"]}).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))

            if self.path == "/api/optimize":
                pin = str(body.get("pin", "")).strip()
                if pin != ADMIN_PIN:
                    self._send(403, "application/json", b'{"error":"Invalid Admin PIN."}')
                    return
                files_b64 = body.get("files", {})
                files_bytes = {k: base64.b64decode(v) for k, v in files_b64.items()}
                result = run_mini_sonic_optimizer(files_bytes)
                self._send(200, "application/json", json.dumps(result).encode("utf-8"))
            elif self.path == "/api/tweak":
                load_latest_slate()
                if not PLAYERS_CACHE:
                    self._send(400, "application/json", b'{"error":"No slate published yet to tweak."}')
                    return
                locked = body.get("locked", [])
                faded = body.get("faded", [])
                lineups = solve_lineups_from_pool(PLAYERS_CACHE, locked=locked, faded=faded)
                self._send(200, "application/json", json.dumps({"lineups": lineups}).encode("utf-8"))
            else:
                self._send(404, "application/json", b'{"error":"Not Found"}')
        except Exception as e:
            self._send(400, "application/json", json.dumps({"error": str(e)}).encode("utf-8"))

    def log_message(self, format, *args):
        pass


def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    ip = get_local_ip()
    print("=" * 56)
    print("  MINI SONIC 921 - Full Mobile & Shared Studio is LIVE!")
    print(f"  Local Wi-Fi: http://{ip}:{port}")
    print("=" * 56)
    server = ThreadingHTTPServer(("0.0.0.0", port), MiniSonicHandler)
    server.serve_forever()
