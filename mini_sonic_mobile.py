import os
import re
import json
import urllib.request
from datetime import datetime
from flask import Flask, request, jsonify, Response
import pandas as pd
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

app = Flask(__name__)

SLATE_FILE = "latest_slate.json"
ADMIN_PIN = os.environ.get("ADMIN_PIN", "9210")

# ============================================================
# OPTIMIZER ENGINE (FanDuel NFL Classic: 9 players, $60,000)
# ============================================================
def _find_col(df, candidates):
    cols = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        for k, orig in cols.items():
            if cand == k or cand in k:
                return orig
    return None


def clean_df(df):
    name_col = _find_col(df, ["nickname", "name", "player"])
    pos_col = _find_col(df, ["position", "pos"])
    sal_col = _find_col(df, ["salary", "sal"])
    proj_col = _find_col(df, ["fppg", "proj", "ev", "points", "pts"])
    team_col = _find_col(df, ["team", "tm"])
    opp_col = _find_col(df, ["opponent", "opp"])
    inj_col = _find_col(df, ["injury", "status"])

    if not all([name_col, pos_col, sal_col]):
        raise ValueError("CSV must contain Player/Nickname, Position, and Salary columns.")

    out = pd.DataFrame()
    out["name"] = df[name_col].astype(str).str.strip()
    out["pos"] = df[pos_col].astype(str).str.strip().str.upper().replace({"DST": "D", "DEF": "D"})
    out["salary"] = pd.to_numeric(df[sal_col].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce").fillna(0).astype(int)
    if proj_col:
        out["proj"] = pd.to_numeric(df[proj_col], errors="coerce").fillna(0.0)
    else:
        out["proj"] = (out["salary"] / 1000.0) * 2.2
    out["team"] = df[team_col].astype(str).str.strip().str.upper() if team_col else ""
    out["opp"] = df[opp_col].astype(str).str.strip().str.upper() if opp_col else ""
    out["injury"] = df[inj_col].astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""}) if inj_col else ""

    out = out[(out["salary"] > 0) & (out["proj"] > 0) & (out["pos"].isin(["QB", "RB", "WR", "TE", "D"]))].copy()
    out = out.drop_duplicates(subset=["name", "pos", "team"]).reset_index(drop=True)
    return out


def load_and_merge_csvs(file_list):
    salary_dfs = []
    proj_only_dfs = []

    for f in file_list:
        raw = pd.read_csv(f)
        has_sal = _find_col(raw, ["salary", "sal"]) is not None
        has_pos = _find_col(raw, ["position", "pos"]) is not None
        if has_sal and has_pos:
            salary_dfs.append(clean_df(raw))
        else:
            name_col = _find_col(raw, ["nickname", "name", "player"])
            proj_col = _find_col(raw, ["proj", "ev", "fppg", "points", "pts"])
            if name_col and proj_col:
                p_df = pd.DataFrame({
                    "name_key": raw[name_col].astype(str).str.strip().str.lower(),
                    "custom_proj": pd.to_numeric(raw[proj_col], errors="coerce"),
                }).dropna()
                proj_only_dfs.append(p_df)

    if not salary_dfs:
        raise ValueError("At least one uploaded CSV must contain Player/Nickname, Position, and Salary columns.")

    merged = pd.concat(salary_dfs, ignore_index=True)
    merged = merged.drop_duplicates(subset=["name", "pos", "team"]).reset_index(drop=True)

    if proj_only_dfs:
        proj_all = pd.concat(proj_only_dfs, ignore_index=True).drop_duplicates(subset=["name_key"], keep="last")
        merged["name_key"] = merged["name"].str.lower().str.strip()
        merged = merged.merge(proj_all, on="name_key", how="left")
        merged["proj"] = merged["custom_proj"].fillna(merged["proj"])
        merged = merged.drop(columns=["name_key", "custom_proj"])

    return merged


def optimize_lineups(df, num_lineups=10, locked=None, faded=None):
    locked = set(locked or [])
    faded = set(faded or [])

    pool = df[~df["name"].isin(faded)].copy().reset_index(drop=True)
    n = len(pool)
    if n < 9:
        raise ValueError("Not enough eligible players to build a lineup.")

    salaries = pool["salary"].values.astype(float)
    projs = pool["proj"].values.astype(float)
    pos = pool["pos"].values
    names = pool["name"].values

    is_qb = (pos == "QB").astype(float)
    is_rb = (pos == "RB").astype(float)
    is_wr = (pos == "WR").astype(float)
    is_te = (pos == "TE").astype(float)
    is_d = (pos == "D").astype(float)
    is_flex = np.isin(pos, ["RB", "WR", "TE"]).astype(float)
    ones = np.ones(n, dtype=float)

    base_A = [
        salaries,
        ones,
        is_qb,
        is_d,
        is_rb,
        is_wr,
        is_te,
        is_flex,
    ]
    base_lb = [0, 9, 1, 1, 2, 3, 1, 7]
    base_ub = [60000, 9, 1, 1, 3, 4, 2, 7]

    for idx, nm in enumerate(names):
        if nm in locked:
            row = np.zeros(n, dtype=float)
            row[idx] = 1.0
            base_A.append(row)
            base_lb.append(1.0)
            base_ub.append(1.0)

    lineups = []
    prev_vectors = []
    integrality = np.ones(n)
    bounds = Bounds(0, 1)

    for k in range(num_lineups):
        A_rows = list(base_A)
        lb_rows = list(base_lb)
        ub_rows = list(base_ub)

        for pv in prev_vectors:
            A_rows.append(pv)
            lb_rows.append(0.0)
            ub_rows.append(7.0)

        A = np.vstack(A_rows)
        constraints = LinearConstraint(A, lb_rows, ub_rows)
        res = milp(c=-projs, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success or res.x is None:
            break

        sel = np.round(res.x).astype(int)
        prev_vectors.append(sel.astype(float))
        chosen = pool[sel == 1].copy()

        slot_order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "D": 5}
        chosen["sort_key"] = chosen["pos"].map(slot_order)
        chosen = chosen.sort_values(["sort_key", "proj"], ascending=[True, False])

        players_list = []
        counts = {"RB": 0, "WR": 0, "TE": 0}
        for _, r in chosen.iterrows():
            p = r["pos"]
            slot = p
            if p == "RB":
                counts["RB"] += 1
                if counts["RB"] > 2:
                    slot = "FLEX"
            elif p == "WR":
                counts["WR"] += 1
                if counts["WR"] > 3:
                    slot = "FLEX"
            elif p == "TE":
                counts["TE"] += 1
                if counts["TE"] > 1:
                    slot = "FLEX"
            players_list.append({
                "slot": slot,
                "pos": p,
                "name": r["name"],
                "team": r["team"],
                "opp": r["opp"],
                "salary": int(r["salary"]),
                "proj": round(float(r["proj"]), 2),
                "injury": r["injury"],
            })

        order_map = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4, "D": 5}
        players_list.sort(key=lambda x: (order_map.get(x["slot"], 9), -x["proj"]))

        total_ev = round(sum(x["proj"] for x in players_list), 2)
        total_sal = int(sum(x["salary"] for x in players_list))
        lineups.append({
            "rank": k + 1,
            "ev": total_ev,
            "floor": round(total_ev * 0.78, 1),
            "ceiling": round(total_ev * 1.24, 1),
            "salary": total_sal,
            "remaining": 60000 - total_sal,
            "players": players_list,
        })

    return lineups


def save_slate(payload):
    with open(SLATE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_slate():
    if os.path.exists(SLATE_FILE):
        try:
            with open(SLATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


# ============================================================
# LIVE NFL WEATHER (MySportsWeather)
# ============================================================
def fetch_nfl_weather():
    url = "https://mysportsweather.com/nfl"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        text = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
        text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", "\n", text)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

        games = []
        i = 0
        while i < len(lines) and len(games) < 16:
            ln = lines[i]
            if ("@" in ln or " vs " in ln.lower()) and len(ln) < 48:
                snippet = " | ".join(lines[i + 1 : i + 6])
                temp_m = re.search(r"(\d{1,3}\s*°?\s*F?)", snippet)
                wind_m = re.search(r"(\d{1,2}\s*mph)", snippet, re.I)
                dome = bool(re.search(r"dome|indoor|retractable|closed", snippet, re.I))
                rain = bool(re.search(r"rain|snow|storm|shower", snippet, re.I))
                games.append({
                    "matchup": ln,
                    "temp": temp_m.group(1) if temp_m else ("Dome" if dome else "—"),
                    "wind": wind_m.group(1) if wind_m else ("0 mph" if dome else "—"),
                    "condition": "Dome / Indoor" if dome else ("Rain / Snow Risk" if rain else "Outdoor"),
                    "details": snippet[:140],
                    "alert": rain or (wind_m and int(re.search(r"\d+", wind_m.group(1)).group()) >= 15),
                })
                i += 4
            else:
                i += 1
        return {
            "source": url,
            "updated": datetime.now().strftime("%b %d, %I:%M %p"),
            "games": games,
        }
    except Exception as e:
        return {
            "source": url,
            "updated": datetime.now().strftime("%b %d, %I:%M %p"),
            "games": [],
            "error": str(e),
        }


# ============================================================
# ROUTES
# ============================================================
@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "Mini Sonic 921 | ESPN DFS Studio",
        "short_name": "Mini Sonic 921",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b0d10",
        "theme_color": "#cc0000",
    })


@app.route("/api/slate", methods=["GET"])
def api_get_slate():
    data = load_slate()
    if not data:
        return jsonify({"ok": False, "message": "No published slate yet."})
    return jsonify({"ok": True, "slate": data})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    pin = request.form.get("pin", "").strip()
    if pin != ADMIN_PIN:
        return jsonify({"ok": False, "error": "Invalid Admin PIN."}), 403

    files = request.files.getlist("files")
    if not files and "file" in request.files:
        files = [request.files["file"]]
    files = [f for f in files if f and f.filename]
    if not files:
        return jsonify({"ok": False, "error": "No CSV files uploaded."}), 400

    try:
        cleaned = load_and_merge_csvs(files)
        lineups = optimize_lineups(cleaned, num_lineups=10)
        default_title = files[0].filename if len(files) == 1 else f"{len(files)} Merged CSVs"
        payload = {
            "title": request.form.get("title", "").strip() or default_title,
            "published_at": datetime.now().strftime("%b %d, %Y %I:%M %p"),
            "pool": cleaned.to_dict(orient="records"),
            "lineups": lineups,
            "locked": [],
            "faded": [],
        }
        save_slate(payload)
        return jsonify({"ok": True, "slate": payload})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/reoptimize", methods=["POST"])
def api_reoptimize():
    data = load_slate()
    if not data or not data.get("pool"):
        return jsonify({"ok": False, "error": "No slate loaded."}), 400

    body = request.get_json(silent=True) or {}
    locked = body.get("locked", [])
    faded = body.get("faded", [])

    try:
        df = pd.DataFrame(data["pool"])
        lineups = optimize_lineups(df, num_lineups=10, locked=locked, faded=faded)
        return jsonify({"ok": True, "lineups": lineups, "locked": locked, "faded": faded})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/weather", methods=["GET"])
def api_weather():
    return jsonify(fetch_nfl_weather())


@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


# ============================================================
# FRONTEND (ADAPTIVE DESKTOP STUDIO + MOBILE IPHONE UI)
# ============================================================
HTML_PAGE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<link rel="manifest" href="/manifest.json" />
<title>Mini Sonic 921 | ESPN DFS Studio</title>
<style>
  :root {
    --bg: #0b0d10;
    --panel: #14181f;
    --panel-2: #1b212b;
    --border: #262e3d;
    --espn-red: #cc0000;
    --espn-red-bright: #ef1a1a;
    --text: #f3f5f8;
    --muted: #9aa4b2;
    --green: #22c55e;
    --amber: #f59e0b;
    --blue: #3b82f6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    min-height: 100vh;
    -webkit-font-smoothing: antialiased;
  }

  /* MATRIX SPLASH */
  #matrixSplash {
    position: fixed; inset: 0; z-index: 9999; background: #000;
    display: flex; align-items: center; justify-content: center; flex-direction: column;
    transition: opacity 0.6s ease;
  }
  #matrixSplash.hidden { opacity: 0; pointer-events: none; }
  #matrixCanvas { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.45; }
  .splash-center { position: relative; z-index: 2; text-align: center; padding: 24px; }
  .splash-text {
    font-family: "Courier New", monospace; font-size: clamp(22px, 4vw, 34px);
    color: #fff; letter-spacing: 2px; text-shadow: 0 0 18px rgba(255,255,255,0.75);
    min-height: 44px;
  }
  .splash-sub {
    margin-top: 14px; font-family: "Courier New", monospace; font-size: 12px;
    color: #9ca3af; letter-spacing: 3px; text-transform: uppercase;
  }
  .splash-choice {
    margin-top: 26px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;
  }
  .splash-btn {
    background: rgba(255,255,255,0.08); color: #fff; border: 1px solid rgba(255,255,255,0.35);
    padding: 10px 18px; border-radius: 8px; font-weight: 700; font-size: 13px;
    cursor: pointer; letter-spacing: 0.5px; transition: all 0.2s;
  }
  .splash-btn:hover { background: #fff; color: #000; }

  /* HEADER */
  .topbar {
    background: linear-gradient(90deg, #12151b 0%, #1a1f29 100%);
    border-bottom: 3px solid var(--espn-red);
    position: sticky; top: 0; z-index: 50;
  }
  .topbar-inner {
    max-width: 1480px; margin: 0 auto; padding: 12px 18px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-pill {
    background: var(--espn-red); color: #fff; font-weight: 900; font-style: italic;
    padding: 4px 10px; border-radius: 4px; font-size: 15px; letter-spacing: 1px;
  }
  .brand-title { font-weight: 800; font-size: 17px; letter-spacing: 0.3px; }
  .brand-meta { font-size: 12px; color: var(--muted); }
  .header-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

  .mode-switch {
    display: inline-flex; background: #0e1117; border: 1px solid var(--border);
    border-radius: 8px; overflow: hidden;
  }
  .mode-switch button {
    background: transparent; color: var(--muted); border: none; padding: 6px 11px;
    font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .mode-switch button.active { background: var(--espn-red); color: #fff; }

  .btn {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 7px; font-size: 12px; font-weight: 700; cursor: pointer;
  }
  .btn:hover { border-color: #4b5563; }
  .btn-red { background: var(--espn-red); border-color: var(--espn-red); color: #fff; }
  .btn-red:hover { background: var(--espn-red-bright); }

  /* NAV TABS */
  .nav-bar {
    background: #101319; border-bottom: 1px solid var(--border);
  }
  .nav-inner {
    max-width: 1480px; margin: 0 auto; padding: 0 18px;
    display: flex; gap: 6px; overflow-x: auto;
  }
  .nav-tab {
    background: transparent; border: none; color: var(--muted);
    padding: 12px 16px; font-size: 13px; font-weight: 800; cursor: pointer;
    border-bottom: 3px solid transparent; white-space: nowrap;
  }
  .nav-tab.active { color: #fff; border-bottom-color: var(--espn-red); }

  /* MAIN SHELLS */
  .app-shell { margin: 0 auto; padding: 16px; }
  body.mode-mobile .app-shell { max-width: 720px; }
  body.mode-desktop .app-shell { max-width: 1480px; padding: 20px 24px; }

  /* DESKTOP SPLIT LAYOUT */
  .studio-grid { display: block; }
  body.mode-desktop .studio-grid {
    display: grid; grid-template-columns: 310px 1fr; gap: 20px; align-items: start;
  }

  /* LINEUP SELECTOR */
  .lineup-sidebar {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 12px;
  }
  body.mode-mobile .lineup-sidebar { padding: 10px; margin-bottom: 14px; }
  .sidebar-title {
    font-size: 11px; font-weight: 800; color: var(--muted); text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 10px; display: flex; justify-content: space-between;
  }
  .lineup-list { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px; }
  body.mode-desktop .lineup-list { flex-direction: column; overflow-x: visible; gap: 8px; }

  .lu-item {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 9px;
    padding: 10px 12px; cursor: pointer; min-width: 122px; flex-shrink: 0;
    transition: border-color 0.15s, background 0.15s;
  }
  body.mode-desktop .lu-item {
    min-width: 0; display: flex; justify-content: space-between; align-items: center;
  }
  .lu-item.active { border-color: var(--espn-red); background: rgba(204, 0, 0, 0.14); }
  .lu-rank { font-weight: 900; font-size: 14px; }
  .lu-ev { color: var(--green); font-weight: 800; font-size: 14px; }
  .lu-sal { color: var(--muted); font-size: 11px; }

  /* KPI ROW */
  .kpi-grid {
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 14px;
  }
  body.mode-desktop .kpi-grid { grid-template-columns: repeat(5, 1fr); gap: 12px; }
  .kpi-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .kpi-val { font-size: 21px; font-weight: 900; margin-top: 4px; }

  /* TOOLBAR */
  .stage-toolbar {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    flex-wrap: wrap; margin-bottom: 12px;
  }
  .pill-badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    font-size: 11px; font-weight: 700; padding: 4px 8px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border);
  }
  .pill.lock { border-color: var(--green); color: var(--green); }
  .pill.fade { border-color: var(--espn-red); color: #f87171; }

  /* ROSTER TABLE */
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); font-size: 13px; }
  th { background: #10141b; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; }
  body.mode-desktop th, body.mode-desktop td { padding: 13px 16px; font-size: 14px; }
  .pos-badge {
    display: inline-block; width: 42px; text-align: center; padding: 3px 0;
    border-radius: 5px; font-size: 11px; font-weight: 900; background: #262e3d; color: #fff;
  }
  .pos-QB { background: #991b1b; }
  .pos-RB { background: #065f46; }
  .pos-WR { background: #1e40af; }
  .pos-TE { background: #92400e; }
  .pos-FLEX { background: #5b21b6; }
  .pos-D { background: #374151; }
  .inj-tag {
    display: inline-block; margin-left: 6px; padding: 1px 5px; border-radius: 4px;
    background: rgba(245,158,11,0.2); color: var(--amber); font-size: 10px; font-weight: 800;
  }
  .lf-btn {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--muted);
    padding: 4px 8px; border-radius: 6px; font-size: 11px; font-weight: 800; cursor: pointer;
    margin-right: 4px;
  }
  .lf-btn.locked { background: rgba(34,197,94,0.2); border-color: var(--green); color: var(--green); }
  .lf-btn.faded { background: rgba(204,0,0,0.25); border-color: var(--espn-red); color: #f87171; }

  /* COMPARE */
  .compare-controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
  select {
    background: var(--panel-2); color: #fff; border: 1px solid var(--border);
    padding: 8px 12px; border-radius: 8px; font-weight: 700; font-size: 13px;
  }
  .compare-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
  body.mode-desktop .compare-grid { grid-template-columns: repeat(2, 1fr); gap: 18px; }
  .shared-row { background: rgba(34, 197, 94, 0.12); }

  /* WEATHER GRID */
  .weather-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
  body.mode-desktop .weather-grid { grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .w-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 14px;
  }
  .w-card.alert { border-color: var(--amber); }
  .w-match { font-weight: 900; font-size: 15px; margin-bottom: 6px; }
  .w-meta { display: flex; gap: 10px; font-size: 12px; color: var(--muted); margin-bottom: 6px; }

  /* EXPOSURE BAR */
  .bar-wrap { background: #0e1117; height: 8px; border-radius: 999px; overflow: hidden; width: 120px; }
  .bar-fill { background: var(--espn-red); height: 100%; }

  /* MODAL */
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,0.75); z-index: 200;
    display: none; align-items: center; justify-content: center; padding: 16px;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    max-width: 440px; width: 100%; padding: 20px;
  }
  .modal h3 { margin-bottom: 12px; }
  .field { margin-bottom: 12px; }
  .field label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; font-weight: 700; }
  .field input {
    width: 100%; padding: 9px 10px; background: #0e1117; border: 1px solid var(--border);
    color: #fff; border-radius: 8px;
  }
  .file-list-note { font-size: 11px; color: var(--green); margin-top: 6px; }

  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .empty-state { text-align: center; padding: 48px 20px; color: var(--muted); }
  .toast {
    position: fixed; bottom: 20px; right: 20px; background: #111827; border: 1px solid var(--green);
    color: #fff; padding: 10px 16px; border-radius: 9px; font-size: 13px; font-weight: 700;
    display: none; z-index: 300;
  }
</style>
</head>
<body>

<!-- MATRIX SPLASH -->
<div id="matrixSplash">
  <canvas id="matrixCanvas"></canvas>
  <div class="splash-center">
    <div id="splashType" class="splash-text"></div>
    <div class="splash-sub">MINI SONIC 921 // ESPN DFS STUDIO</div>
    <div class="splash-choice">
      <button class="splash-btn" onclick="enterApp('desktop')">Launch Desktop Studio</button>
      <button class="splash-btn" onclick="enterApp('mobile')">Launch Mobile View</button>
    </div>
  </div>
</div>

<!-- HEADER -->
<div class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <span class="brand-pill">ESPN</span>
      <div>
        <div class="brand-title">MINI SONIC 921</div>
        <div class="brand-meta" id="slateMeta">Loading published slate...</div>
      </div>
    </div>
    <div class="header-actions">
      <div class="mode-switch" title="Switch Desktop or Mobile layout">
        <button id="btnDesktop" onclick="setMode('desktop')">Desktop</button>
        <button id="btnMobile" onclick="setMode('mobile')">Mobile</button>
      </div>
      <button class="btn btn-red" onclick="openUploadModal()">Admin Publish CSV</button>
    </div>
  </div>
</div>

<!-- TABS -->
<div class="nav-bar">
  <div class="nav-inner">
    <button class="nav-tab active" onclick="switchTab('lineups', this)">Top 10 Lineups</button>
    <button class="nav-tab" onclick="switchTab('compare', this)">Compare Lineups</button>
    <button class="nav-tab" onclick="switchTab('exposure', this)">Player Exposure</button>
    <button class="nav-tab" onclick="switchTab('weather', this)">NFL Weather</button>
  </div>
</div>

<!-- MAIN SHELL -->
<div class="app-shell">

  <!-- TAB 1: LINEUPS -->
  <div id="tab-lineups" class="tab-pane active">
    <div class="studio-grid">
      <div class="lineup-sidebar">
        <div class="sidebar-title">
          <span>Top 10 Optimal</span>
          <span id="sidebarCount">0 Lineups</span>
        </div>
        <div class="lineup-list" id="lineupList"></div>
      </div>

      <div>
        <div class="kpi-grid" id="kpiGrid"></div>
        <div class="stage-toolbar">
          <div class="pill-badges" id="lfSummary"></div>
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button class="btn" onclick="copyCurrentLineup()">Copy Lineup</button>
            <button class="btn btn-red" onclick="reoptimize()">Re-Optimize</button>
            <button class="btn" onclick="clearLocksFades()">Reset Locks/Fades</button>
          </div>
        </div>
        <div class="card">
          <table>
            <thead>
              <tr>
                <th>Slot</th>
                <th>Player</th>
                <th>Team</th>
                <th>Salary</th>
                <th>EV</th>
                <th>Lock / Fade</th>
              </tr>
            </thead>
            <tbody id="rosterBody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: COMPARE -->
  <div id="tab-compare" class="tab-pane">
    <div class="compare-controls">
      <label style="font-size:13px;font-weight:800;">Compare:</label>
      <select id="cmpA" onchange="renderCompare()"></select>
      <span style="color:var(--muted);font-weight:800;">vs</span>
      <select id="cmpB" onchange="renderCompare()"></select>
      <span id="sharedCount" class="pill lock"></span>
    </div>
    <div class="compare-grid" id="compareGrid"></div>
  </div>

  <!-- TAB 3: EXPOSURE -->
  <div id="tab-exposure" class="tab-pane">
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Player</th>
            <th>Pos</th>
            <th>Team</th>
            <th>Lineups</th>
            <th>Exposure</th>
          </tr>
        </thead>
        <tbody id="exposureBody"></tbody>
      </table>
    </div>
  </div>

  <!-- TAB 4: WEATHER -->
  <div id="tab-weather" class="tab-pane">
    <div class="stage-toolbar">
      <div style="font-size:13px;color:var(--muted);" id="weatherMeta">Source: mysportsweather.com/nfl</div>
      <button class="btn btn-red" onclick="loadWeather()">Refresh Weather</button>
    </div>
    <div class="weather-grid" id="weatherGrid">
      <div class="empty-state">Click Refresh Weather to load live NFL forecasts.</div>
    </div>
  </div>

</div>

<!-- ADMIN UPLOAD MODAL -->
<div class="modal-bg" id="uploadModal">
  <div class="modal">
    <h3>Publish New FanDuel Slate</h3>
    <div class="field">
      <label>Admin PIN</label>
      <input type="password" id="adminPin" placeholder="Default: 9210" />
    </div>
    <div class="field">
      <label>Slate Title</label>
      <input type="text" id="slateTitle" placeholder="NFL Sunday Main Slate" />
    </div>
    <div class="field">
      <label>FanDuel CSV File(s) — Select 1 or Multiple</label>
      <input type="file" id="csvFile" accept=".csv" multiple onchange="updateSelectedFiles()" />
      <div class="file-list-note" id="selectedFilesNote"></div>
    </div>
    <div style="display:flex; gap:8px; justify-content:flex-end; margin-top:14px;">
      <button class="btn" onclick="closeUploadModal()">Cancel</button>
      <button class="btn btn-red" onclick="uploadCSV()">Publish Live</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
  let state = {
    slate: null,
    lineups: [],
    selectedIdx: 0,
    locked: new Set(),
    faded: new Set(),
  };

  function showToast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.style.display = "block";
    setTimeout(() => { t.style.display = "none"; }, 2400);
  }

  function setMode(mode) {
    document.body.classList.remove("mode-desktop", "mode-mobile");
    document.body.classList.add(mode === "desktop" ? "mode-desktop" : "mode-mobile");
    document.getElementById("btnDesktop").classList.toggle("active", mode === "desktop");
    document.getElementById("btnMobile").classList.toggle("active", mode === "mobile");
    localStorage.setItem("ms921_mode", mode);
  }

  function detectInitialMode() {
    const saved = localStorage.getItem("ms921_mode");
    if (saved === "desktop" || saved === "mobile") return saved;
    return window.innerWidth >= 900 ? "desktop" : "mobile";
  }

  function enterApp(chosenMode) {
    if (chosenMode) setMode(chosenMode);
    sessionStorage.setItem("ms921_splash_seen", "1");
    document.getElementById("matrixSplash").classList.add("hidden");
  }

  function initMatrixSplash() {
    setMode(detectInitialMode());
    if (sessionStorage.getItem("ms921_splash_seen") === "1") {
      document.getElementById("matrixSplash").style.display = "none";
      return;
    }
    const canvas = document.getElementById("matrixCanvas");
    const ctx = canvas.getContext("2d");
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    const cols = Math.floor(canvas.width / 16);
    const drops = Array(cols).fill(1);
    const chars = "01MINISONIC921DFS";

    const rain = setInterval(() => {
      ctx.fillStyle = "rgba(0,0,0,0.08)";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#ffffff";
      ctx.font = "14px monospace";
      drops.forEach((y, i) => {
        const ch = chars[Math.floor(Math.random() * chars.length)];
        ctx.fillText(ch, i * 16, y * 16);
        if (y * 16 > canvas.height && Math.random() > 0.975) drops[i] = 0;
        drops[i]++;
      });
    }, 45);

    const msg = "welcome, underdog...";
    let idx = 0;
    const typer = setInterval(() => {
      document.getElementById("splashType").textContent = msg.slice(0, ++idx);
      if (idx >= msg.length) clearInterval(typer);
    }, 85);

    setTimeout(() => {
      clearInterval(rain);
      if (!document.getElementById("matrixSplash").classList.contains("hidden")) {
        enterApp(null);
      }
    }, 4200);
  }

  function switchTab(name, btn) {
    document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
    document.querySelectorAll(".nav-tab").forEach(el => el.classList.remove("active"));
    document.getElementById("tab-" + name).classList.add("active");
    btn.classList.add("active");
    if (name === "compare") renderCompare();
    if (name === "exposure") renderExposure();
    if (name === "weather" && document.getElementById("weatherGrid").children.length <= 1) loadWeather();
  }

  async function loadSlate() {
    const res = await fetch("/api/slate");
    const data = await res.json();
    if (!data.ok) {
      document.getElementById("slateMeta").textContent = "No slate published yet — use Admin Publish CSV";
      document.getElementById("rosterBody").innerHTML = `<tr><td colspan="6" class="empty-state">No slate published yet. Click <b>Admin Publish CSV</b> to upload your FanDuel CSV(s).</td></tr>`;
      return;
    }
    state.slate = data.slate;
    state.lineups = data.slate.lineups || [];
    state.selectedIdx = 0;
    document.getElementById("slateMeta").textContent = `${data.slate.title} • Updated ${data.slate.published_at}`;
    renderAll();
  }

  function renderAll() {
    renderSidebar();
    renderSelectedLineup();
    populateCompareSelects();
  }

  function renderSidebar() {
    const list = document.getElementById("lineupList");
    document.getElementById("sidebarCount").textContent = `${state.lineups.length} Lineups`;
    list.innerHTML = state.lineups.map((lu, i) => `
      <div class="lu-item ${i === state.selectedIdx ? "active" : ""}" onclick="selectLineup(${i})">
        <div>
          <div class="lu-rank">Lineup #${lu.rank}</div>
          <div class="lu-sal">$${lu.salary.toLocaleString()}</div>
        </div>
        <div class="lu-ev">${lu.ev.toFixed(1)} EV</div>
      </div>
    `).join("");
  }

  function selectLineup(i) {
    state.selectedIdx = i;
    renderSidebar();
    renderSelectedLineup();
  }

  function renderSelectedLineup() {
    const lu = state.lineups[state.selectedIdx];
    if (!lu) return;

    document.getElementById("kpiGrid").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Projected EV</div><div class="kpi-val" style="color:var(--green)">${lu.ev.toFixed(2)}</div></div>
      <div class="kpi-card"><div class="kpi-label">Floor</div><div class="kpi-val">${lu.floor}</div></div>
      <div class="kpi-card"><div class="kpi-label">Ceiling</div><div class="kpi-val" style="color:var(--blue)">${lu.ceiling}</div></div>
      <div class="kpi-card"><div class="kpi-label">Salary Used</div><div class="kpi-val">$${lu.salary.toLocaleString()}</div></div>
      <div class="kpi-card"><div class="kpi-label">Remaining</div><div class="kpi-val">$${lu.remaining.toLocaleString()}</div></div>
    `;

    const summary = [];
    state.locked.forEach(p => summary.push(`<span class="pill lock">LOCK: ${p}</span>`));
    state.faded.forEach(p => summary.push(`<span class="pill fade">FADE: ${p}</span>`));
    document.getElementById("lfSummary").innerHTML = summary.join("");

    document.getElementById("rosterBody").innerHTML = lu.players.map(p => {
      const isL = state.locked.has(p.name);
      const isF = state.faded.has(p.name);
      const inj = p.injury ? `<span class="inj-tag">${p.injury}</span>` : "";
      return `
        <tr>
          <td><span class="pos-badge pos-${p.slot}">${p.slot}</span></td>
          <td style="font-weight:700">${p.name}${inj}</td>
          <td style="color:var(--muted)">${p.team}${p.opp ? " vs " + p.opp : ""}</td>
          <td>$${p.salary.toLocaleString()}</td>
          <td style="color:var(--green);font-weight:800">${p.proj.toFixed(2)}</td>
          <td>
            <button class="lf-btn ${isL ? "locked" : ""}" onclick="toggleLock('${p.name.replace(/'/g, "\\'")}')">LOCK</button>
            <button class="lf-btn ${isF ? "faded" : ""}" onclick="toggleFade('${p.name.replace(/'/g, "\\'")}')">FADE</button>
          </td>
        </tr>
      `;
    }).join("");
  }

  function toggleLock(name) {
    if (state.locked.has(name)) state.locked.delete(name);
    else { state.locked.add(name); state.faded.delete(name); }
    renderSelectedLineup();
  }

  function toggleFade(name) {
    if (state.faded.has(name)) state.faded.delete(name);
    else { state.faded.add(name); state.locked.delete(name); }
    renderSelectedLineup();
  }

  function clearLocksFades() {
    state.locked.clear();
    state.faded.clear();
    reoptimize();
  }

  async function reoptimize() {
    const res = await fetch("/api/reoptimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ locked: [...state.locked], faded: [...state.faded] }),
    });
    const data = await res.json();
    if (!data.ok) { showToast(data.error || "Re-optimize failed"); return; }
    state.lineups = data.lineups;
    state.selectedIdx = 0;
    renderAll();
    showToast("Re-optimized Top 10 Lineups!");
  }

  function copyCurrentLineup() {
    const lu = state.lineups[state.selectedIdx];
    if (!lu) return;
    const text = `Mini Sonic 921 - Lineup #${lu.rank} (${lu.ev.toFixed(2)} EV | $${lu.salary.toLocaleString()})\n` +
      lu.players.map(p => `${p.slot.padEnd(4)} ${p.name} (${p.team}) $${p.salary} - ${p.proj}`).join("\n");
    navigator.clipboard.writeText(text).then(() => showToast("Lineup copied to clipboard!"));
  }

  function populateCompareSelects() {
    const opts = state.lineups.map((lu, i) => `<option value="${i}">Lineup #${lu.rank} (${lu.ev.toFixed(1)} EV)</option>`).join("");
    document.getElementById("cmpA").innerHTML = opts;
    document.getElementById("cmpB").innerHTML = opts;
    if (state.lineups.length > 1) document.getElementById("cmpB").value = "1";
  }

  function renderCompare() {
    if (state.lineups.length < 2) return;
    const a = state.lineups[+document.getElementById("cmpA").value || 0];
    const b = state.lineups[+document.getElementById("cmpB").value || 1];
    const namesA = new Set(a.players.map(p => p.name));
    const namesB = new Set(b.players.map(p => p.name));
    const shared = [...namesA].filter(x => namesB.has(x));
    document.getElementById("sharedCount").textContent = `${shared.length} Shared Players`;

    const buildCard = (lu, otherSet) => `
      <div class="card">
        <div style="padding:12px 14px;background:#10141b;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;font-weight:800;">
          <span>Lineup #${lu.rank}</span>
          <span style="color:var(--green)">${lu.ev.toFixed(2)} EV • $${lu.salary.toLocaleString()}</span>
        </div>
        <table>
          <tbody>
            ${lu.players.map(p => `
              <tr class="${otherSet.has(p.name) ? "shared-row" : ""}">
                <td><span class="pos-badge pos-${p.slot}">${p.slot}</span></td>
                <td style="font-weight:700">${p.name}</td>
                <td>$${p.salary.toLocaleString()}</td>
                <td style="color:var(--green);font-weight:800">${p.proj.toFixed(1)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
    document.getElementById("compareGrid").innerHTML = buildCard(a, namesB) + buildCard(b, namesA);
  }

  function renderExposure() {
    const counts = {};
    state.lineups.forEach(lu => {
      lu.players.forEach(p => {
        if (!counts[p.name]) counts[p.name] = { ...p, n: 0 };
        counts[p.name].n++;
      });
    });
    const total = Math.max(state.lineups.length, 1);
    const rows = Object.values(counts).sort((a, b) => b.n - a.n);
    document.getElementById("exposureBody").innerHTML = rows.map(r => {
      const pct = Math.round((r.n / total) * 100);
      return `
        <tr>
          <td style="font-weight:700">${r.name}</td>
          <td><span class="pos-badge pos-${r.pos}">${r.pos}</span></td>
          <td style="color:var(--muted)">${r.team}</td>
          <td>${r.n} / ${total}</td>
          <td>
            <div style="display:flex;align-items:center;gap:8px;">
              <div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div>
              <span style="font-weight:800">${pct}%</span>
            </div>
          </td>
        </tr>
      `;
    }).join("");
  }

  async function loadWeather() {
    document.getElementById("weatherGrid").innerHTML = `<div class="empty-state">Fetching live NFL weather from mysportsweather.com...</div>`;
    const res = await fetch("/api/weather");
    const data = await res.json();
    document.getElementById("weatherMeta").textContent = `Source: mysportsweather.com/nfl • Updated ${data.updated}`;
    if (!data.games || !data.games.length) {
      document.getElementById("weatherGrid").innerHTML = `<div class="empty-state">No active NFL weather cards returned right now.</div>`;
      return;
    }
    document.getElementById("weatherGrid").innerHTML = data.games.map(g => `
      <div class="w-card ${g.alert ? "alert" : ""}">
        <div class="w-match">${g.matchup}</div>
        <div class="w-meta"><span>Temp: <b>${g.temp}</b></span><span>Wind: <b>${g.wind}</b></span><span>${g.condition}</span></div>
        <div style="font-size:12px;color:var(--muted)">${g.details}</div>
      </div>
    `).join("");
  }

  function openUploadModal() { document.getElementById("uploadModal").classList.add("open"); }
  function closeUploadModal() { document.getElementById("uploadModal").classList.remove("open"); }

  function updateSelectedFiles() {
    const files = document.getElementById("csvFile").files;
    const note = document.getElementById("selectedFilesNote");
    if (!files.length) { note.textContent = ""; return; }
    note.textContent = `${files.length} file(s) selected: ${Array.from(files).map(f => f.name).join(", ")}`;
  }

  async function uploadCSV() {
    const fileInput = document.getElementById("csvFile");
    if (!fileInput.files.length) { showToast("Choose at least one CSV file first"); return; }
    const fd = new FormData();
    fd.append("pin", document.getElementById("adminPin").value);
    fd.append("title", document.getElementById("slateTitle").value || "");
    for (const f of fileInput.files) {
      fd.append("files", f);
    }

    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!data.ok) { showToast(data.error || "Upload failed"); return; }
    closeUploadModal();
    showToast("Slate published live!");
    loadSlate();
  }

  initMatrixSplash();
  loadSlate();
</script>
</body>
</html>
'''

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
