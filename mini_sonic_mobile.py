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

INACTIVE_STATUSES = {"O", "OUT", "IR", "INACTIVE", "DOUBTFUL", "D", "SUSPENDED", "SUSP", "PUP", "NFI", "COVID", "RESERVE"}

# ============================================================
# MINI SONIC 921 DATA PIPELINE
# - Salaries & eligibility ONLY from FanDuel CSV (NEVER FanDuel FPPG!)
# - Projections ONLY from FantasyPros (FPTS) & DraftSharks (DS Proj / Floor / Ceiling)
# - Legality First: removes confirmed Out / IR / Inactive / Doubtful / Suspended
# ============================================================
def _clean_str(s):
    return s.fillna("").astype(str).str.strip().replace({"nan": "", "NaN": "", "NAN": "", "None": "", "NONE": ""})


def _norm_name(name):
    s = re.sub(r"[^a-z0-9 ]+", "", str(name).lower()).strip()
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s).strip()
    return re.sub(r"\s+", " ", s)


def _norm_team(tm):
    t = str(tm or "").strip().upper()
    aliases = {"JAX": "JAC", "WSH": "WAS", "LVR": "LV", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
    return aliases.get(t, t)


def _classify_csv(df, filename=""):
    cols_lower = {c.lower().strip() for c in df.columns}
    fname = (filename or "").lower()
    if "salary" in cols_lower and ("nickname" in cols_lower or "roster position" in cols_lower or "fanduel" in fname):
        return "fanduel"
    if "ds proj" in cols_lower or "floor proj" in cols_lower or "ceilingproj" in cols_lower or "weekly-rankings" in fname:
        return "draftsharks"
    if "fpts" in cols_lower or "fantasypros" in fname:
        return "fantasypros"
    if "status" in cols_lower and "injury" in cols_lower and ("est. return" in cols_lower or "injury-report" in fname):
        return "injury"
    return "unknown"


def load_and_merge_csvs(file_list):
    fd_dfs = []
    fp_rows = []
    ds_rows = []
    inj_inactive = set()
    inj_questionable = set()

    for f in file_list:
        fname = getattr(f, "filename", "") or ""
        try:
            raw = pd.read_csv(f)
        except Exception:
            continue
        if raw.empty:
            continue

        kind = _classify_csv(raw, fname)
        cols = {c.lower().strip(): c for c in raw.columns}

        if kind == "fanduel":
            name_col = cols.get("nickname") or cols.get("player") or cols.get("name")
            pos_col = cols.get("position") or cols.get("pos")
            sal_col = cols.get("salary")
            team_col = cols.get("team")
            opp_col = cols.get("opponent")
            inj_col = cols.get("injury indicator") or cols.get("injury")
            game_col = cols.get("game")
            if not all([name_col, pos_col, sal_col]):
                continue
            out = pd.DataFrame()
            out["name"] = _clean_str(raw[name_col])
            out["pos"] = _clean_str(raw[pos_col]).str.upper().replace({"DST": "D", "DEF": "D"})
            out["salary"] = pd.to_numeric(_clean_str(raw[sal_col]).str.replace(r"[^0-9.]", "", regex=True), errors="coerce").fillna(0).astype(int)
            out["team"] = _clean_str(raw[team_col]).map(_norm_team) if team_col else ""
            out["opp"] = _clean_str(raw[opp_col]).map(_norm_team) if opp_col else ""
            out["injury"] = _clean_str(raw[inj_col]).str.upper() if inj_col else ""
            out["game"] = _clean_str(raw[game_col]) if game_col else ""
            out = out[(out["name"] != "") & (out["salary"] > 0) & (out["pos"].isin(["QB", "RB", "WR", "TE", "D"]))].copy()
            fd_dfs.append(out)

        elif kind == "fantasypros":
            p_col = cols.get("player") or cols.get("name")
            fpts_col = cols.get("fpts")
            t_col = cols.get("team")
            if not (p_col and fpts_col):
                continue
            is_dst = "dst" in fname.lower() or "def" in fname.lower()
            for _, r in raw.iterrows():
                nm = str(r.get(p_col, "")).strip()
                val = pd.to_numeric(r.get(fpts_col, np.nan), errors="coerce")
                tm = _norm_team(r.get(t_col, "")) if t_col else ""
                if nm and pd.notna(val) and float(val) > 0:
                    fp_rows.append({"name_key": _norm_name(nm), "team": tm, "is_dst": is_dst, "fp_proj": float(val)})

        elif kind == "draftsharks":
            p_col = cols.get("player") or cols.get("name")
            ds_col = cols.get("ds proj") or cols.get("3d proj") or cols.get("consensus proj")
            fl_col = cols.get("floor proj")
            cl_col = cols.get("ceilingproj") or cols.get("ceiling proj")
            t_col = cols.get("team")
            pos_col = cols.get("fantasy position") or cols.get("pos")
            if not (p_col and ds_col):
                continue
            is_dst_file = "def" in fname.lower() or "dst" in fname.lower()
            for _, r in raw.iterrows():
                nm = str(r.get(p_col, "")).strip()
                val = pd.to_numeric(r.get(ds_col, np.nan), errors="coerce")
                fl = pd.to_numeric(r.get(fl_col, np.nan), errors="coerce") if fl_col else np.nan
                cl = pd.to_numeric(r.get(cl_col, np.nan), errors="coerce") if cl_col else np.nan
                tm = _norm_team(r.get(t_col, "")) if t_col else ""
                pos_val = str(r.get(pos_col, "")).strip().upper() if pos_col else ""
                is_dst = is_dst_file or pos_val in {"DEF", "DST", "D"}
                if nm and pd.notna(val) and float(val) > 0:
                    ds_rows.append({
                        "name_key": _norm_name(nm),
                        "team": tm,
                        "is_dst": is_dst,
                        "ds_proj": float(val),
                        "ds_floor": float(fl) if pd.notna(fl) else np.nan,
                        "ds_ceil": float(cl) if pd.notna(cl) else np.nan,
                    })

        elif kind == "injury":
            p_col = cols.get("player") or cols.get("name")
            st_col = cols.get("status")
            if not (p_col and st_col):
                continue
            for _, r in raw.iterrows():
                nm = _norm_name(r.get(p_col, ""))
                st = str(r.get(st_col, "")).strip().upper()
                if not nm:
                    continue
                if any(tok in st for tok in ["OUT", "IR", "INACTIVE", "DOUBTFUL", "SUSP", "RESERVE", "PUP"]):
                    inj_inactive.add(nm)
                elif "QUEST" in st or st == "Q":
                    inj_questionable.add(nm)

    if not fd_dfs:
        raise ValueError("Please include a FanDuel players-list CSV (for salaries).")
    if not fp_rows and not ds_rows:
        raise ValueError("Please include at least one FantasyPros or DraftSharks projection CSV. FanDuel FPPG is never used.")

    fd = pd.concat(fd_dfs, ignore_index=True).drop_duplicates(subset=["name", "pos", "team"]).reset_index(drop=True)
    fd["name_key"] = fd["name"].map(_norm_name)

    fp_by_name = {}
    fp_dst_by_team = {}
    for r in fp_rows:
        fp_by_name[r["name_key"]] = r["fp_proj"]
        if r["is_dst"] and r["team"]:
            fp_dst_by_team[r["team"]] = r["fp_proj"]

    ds_by_name = {}
    ds_dst_by_team = {}
    for r in ds_rows:
        ds_by_name[r["name_key"]] = (r["ds_proj"], r["ds_floor"], r["ds_ceil"])
        if r["is_dst"] and r["team"]:
            ds_dst_by_team[r["team"]] = (r["ds_proj"], r["ds_floor"], r["ds_ceil"])

    final_rows = []
    for _, r in fd.iterrows():
        nk = r["name_key"]
        tm = r["team"]
        pos = r["pos"]
        inj = r["injury"]

        if inj in INACTIVE_STATUSES or nk in inj_inactive:
            continue
        if not inj and nk in inj_questionable:
            inj = "Q"

        fp_val = fp_by_name.get(nk)
        if fp_val is None and pos == "D":
            fp_val = fp_dst_by_team.get(tm)

        ds_tuple = ds_by_name.get(nk)
        if ds_tuple is None and pos == "D":
            ds_tuple = ds_dst_by_team.get(tm)

        if fp_val is None and ds_tuple is None:
            continue

        ds_val = ds_tuple[0] if ds_tuple else None
        ds_fl = ds_tuple[1] if ds_tuple else np.nan
        ds_cl = ds_tuple[2] if ds_tuple else np.nan

        if fp_val is not None and ds_val is not None:
            proj = round(0.5 * fp_val + 0.5 * ds_val, 2)
            source = "FP+DS"
        elif ds_val is not None:
            proj = round(ds_val, 2)
            source = "DS"
        else:
            proj = round(fp_val, 2)
            source = "FP"

        floor_v = round(float(ds_fl), 2) if pd.notna(ds_fl) and ds_fl > 0 else round(proj * 0.78, 2)
        ceil_v = round(float(ds_cl), 2) if pd.notna(ds_cl) and ds_cl > 0 else round(proj * 1.24, 2)

        final_rows.append({
            "name": str(r["name"]),
            "pos": str(pos),
            "team": str(tm),
            "opp": str(r["opp"]),
            "game": str(r["game"]),
            "salary": int(r["salary"]),
            "proj": float(proj),
            "floor": float(floor_v),
            "ceiling": float(ceil_v),
            "injury": str(inj),
            "source": source,
        })

    if len(final_rows) < 9:
        raise ValueError("Fewer than 9 eligible players matched between FanDuel salaries and FantasyPros/DraftSharks projections.")

    return pd.DataFrame(final_rows)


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
    teams = pool["team"].values

    unique_teams = sorted([t for t in set(teams) if t])
    t_count = len(unique_teams)
    total_vars = n + t_count

    def pad(vec):
        out = np.zeros(total_vars, dtype=float)
        out[:n] = vec
        return out

    is_qb = (pos == "QB").astype(float)
    is_rb = (pos == "RB").astype(float)
    is_wr = (pos == "WR").astype(float)
    is_te = (pos == "TE").astype(float)
    is_d = (pos == "D").astype(float)
    is_flex = np.isin(pos, ["RB", "WR", "TE"]).astype(float)
    ones = np.ones(n, dtype=float)

    base_A = [pad(salaries), pad(ones), pad(is_qb), pad(is_d), pad(is_rb), pad(is_wr), pad(is_te), pad(is_flex)]
    base_lb = [0, 9, 1, 1, 2, 3, 1, 7]
    base_ub = [60000, 9, 1, 1, 3, 4, 2, 7]

    for ti, tm in enumerate(unique_teams):
        tm_mask = (teams == tm).astype(float)
        base_A.append(pad(tm_mask))
        base_lb.append(0.0)
        base_ub.append(4.0)
        link_row = pad(tm_mask)
        link_row[n + ti] = -1.0
        base_A.append(link_row)
        base_lb.append(0.0)
        base_ub.append(9.0)

    if t_count >= 3:
        min_teams_row = np.zeros(total_vars, dtype=float)
        min_teams_row[n:] = 1.0
        base_A.append(min_teams_row)
        base_lb.append(3.0)
        base_ub.append(float(t_count))

    for idx, nm in enumerate(names):
        if nm in locked:
            row = np.zeros(total_vars, dtype=float)
            row[idx] = 1.0
            base_A.append(row)
            base_lb.append(1.0)
            base_ub.append(1.0)

    c = np.zeros(total_vars, dtype=float)
    c[:n] = -projs
    integrality = np.ones(total_vars)
    bounds = Bounds(0, 1)

    lineups = []
    prev_vectors = []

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
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success or res.x is None:
            break

        sel = np.round(res.x[:n]).astype(int)
        prev_vec = np.zeros(total_vars, dtype=float)
        prev_vec[:n] = sel.astype(float)
        prev_vectors.append(prev_vec)
        chosen = pool[sel == 1].copy()

        slot_order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "D": 5}
        chosen["sort_key"] = chosen["pos"].map(slot_order)
        chosen = chosen.sort_values(["sort_key", "proj"], ascending=[True, False])

        players_list = []
        counts = {"RB": 0, "WR": 0, "TE": 0}
        for _, r in chosen.iterrows():
            p = str(r["pos"])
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
                "name": str(r["name"]),
                "team": str(r["team"] or ""),
                "opp": str(r["opp"] or ""),
                "salary": int(r["salary"]),
                "proj": round(float(r["proj"]), 2),
                "floor": round(float(r.get("floor", r["proj"] * 0.78)), 2),
                "ceiling": round(float(r.get("ceiling", r["proj"] * 1.24)), 2),
                "injury": str(r["injury"] or ""),
                "source": str(r.get("source", "FP/DS")),
            })

        order_map = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4, "D": 5}
        players_list.sort(key=lambda x: (order_map.get(x["slot"], 9), -x["proj"]))

        total_ev = round(sum(x["proj"] for x in players_list), 2)
        total_floor = round(sum(x["floor"] for x in players_list), 1)
        total_ceil = round(sum(x["ceiling"] for x in players_list), 1)
        total_sal = int(sum(x["salary"] for x in players_list))
        lineups.append({
            "rank": k + 1,
            "ev": total_ev,
            "floor": total_floor,
            "ceiling": total_ceil,
            "salary": total_sal,
            "remaining": 60000 - total_sal,
            "teams_count": len({x["team"] for x in players_list if x["team"]}),
            "players": players_list,
        })

    return lineups


def save_slate(payload):
    with open(SLATE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False)


def load_slate():
    if os.path.exists(SLATE_FILE):
        try:
            with open(SLATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def safe_json(obj, status=200):
    return Response(json.dumps(obj, allow_nan=False), status=status, mimetype="application/json")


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
        return {"source": url, "updated": datetime.now().strftime("%b %d, %I:%M %p"), "games": games}
    except Exception as e:
        return {"source": url, "updated": datetime.now().strftime("%b %d, %I:%M %p"), "games": [], "error": str(e)}


# ============================================================
# ROUTES
# ============================================================
@app.route("/manifest.json")
def manifest():
    return safe_json({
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
        return safe_json({"ok": False, "message": "No published slate yet."})
    return safe_json({"ok": True, "slate": data})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    pin = request.form.get("pin", "").strip()
    if pin != ADMIN_PIN:
        return safe_json({"ok": False, "error": "Invalid Admin PIN."}, 403)

    files = request.files.getlist("files")
    if not files and "file" in request.files:
        files = [request.files["file"]]
    files = [f for f in files if f and f.filename]
    if not files:
        return safe_json({"ok": False, "error": "No CSV files uploaded."}, 400)

    try:
        cleaned = load_and_merge_csvs(files)
        lineups = optimize_lineups(cleaned, num_lineups=10)
        default_title = files[0].filename if len(files) == 1 else f"Mini Sonic 921 ({len(files)} CSVs)"
        payload = {
            "title": request.form.get("title", "").strip() or default_title,
            "published_at": datetime.now().strftime("%b %d, %Y %I:%M %p"),
            "pool": cleaned.to_dict(orient="records"),
            "lineups": lineups,
            "locked": [],
            "faded": [],
        }
        save_slate(payload)
        return safe_json({"ok": True, "slate": payload})
    except Exception as e:
        return safe_json({"ok": False, "error": str(e)}, 400)


@app.route("/api/reoptimize", methods=["POST"])
def api_reoptimize():
    data = load_slate()
    if not data or not data.get("pool"):
        return safe_json({"ok": False, "error": "No slate loaded."}, 400)

    body = request.get_json(silent=True) or {}
    locked = body.get("locked", [])
    faded = body.get("faded", [])

    try:
        df = pd.DataFrame(data["pool"])
        lineups = optimize_lineups(df, num_lineups=10, locked=locked, faded=faded)
        return safe_json({"ok": True, "lineups": lineups, "locked": locked, "faded": faded})
    except Exception as e:
        return safe_json({"ok": False, "error": str(e)}, 400)


@app.route("/api/weather", methods=["GET"])
def api_weather():
    return safe_json(fetch_nfl_weather())


@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


# ============================================================
# FRONTEND (IPHONE FULL-SCREEN PENNY RUSH + EXIT TO APP)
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
    overflow-x: hidden;
  }

  #ytAudioHost {
    position: fixed; width: 1px; height: 1px; left: -9999px; top: -9999px;
    opacity: 0; pointer-events: none; overflow: hidden;
  }

  #matrixSplash {
    position: fixed; inset: 0; z-index: 9999; background: #000;
    display: flex; align-items: center; justify-content: center; flex-direction: column;
    padding-top: env(safe-area-inset-top, 44px);
    transition: opacity 0.6s ease;
  }
  #matrixSplash.hidden { opacity: 0; pointer-events: none; }
  #matrixCanvas { position: absolute; inset: 0; width: 100%; height: 100%; opacity: 0.45; }
  .splash-center { position: relative; z-index: 2; text-align: center; padding: 24px; }
  .splash-dogs-row {
    display: flex; align-items: center; justify-content: center; gap: 18px;
    margin: 0 auto 12px;
  }
  .splash-dog {
    width: 145px; height: 145px;
    filter: drop-shadow(0 0 14px rgba(255,255,255,0.65));
  }
  .splash-text {
    font-family: "Courier New", monospace; font-size: clamp(22px, 4vw, 34px);
    color: #fff; letter-spacing: 2px; text-shadow: 0 0 18px rgba(255,255,255,0.75);
    min-height: 44px;
  }
  .splash-sub {
    margin-top: 10px; font-family: "Courier New", monospace; font-size: 12px;
    color: #9ca3af; letter-spacing: 3px; text-transform: uppercase;
  }
  .splash-timer {
    margin-top: 10px; font-family: "Courier New", monospace; font-size: 11px;
    color: #6b7280; letter-spacing: 1px;
  }
  .splash-choice {
    margin-top: 22px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;
  }
  .splash-btn {
    background: rgba(255,255,255,0.08); color: #fff; border: 1px solid rgba(255,255,255,0.35);
    padding: 10px 18px; border-radius: 8px; font-weight: 700; font-size: 13px;
    cursor: pointer; letter-spacing: 0.5px; transition: all 0.2s;
  }
  .splash-btn:hover { background: #fff; color: #000; }

  @keyframes pawWave {
    0%, 100% { transform: rotate(0deg); }
    25% { transform: rotate(-24deg); }
    50% { transform: rotate(10deg); }
    75% { transform: rotate(-20deg); }
  }
  .maltese-paw, .aussie-paw {
    transform-origin: 86px 96px;
    animation: pawWave 1.1s ease-in-out infinite;
  }

  .catch-banner {
    position: relative;
    height: 116px;
    margin-bottom: 16px;
    border-radius: 12px;
    border: 1px solid var(--border);
    background:
      repeating-linear-gradient(90deg, rgba(255,255,255,0.04) 0px, rgba(255,255,255,0.04) 2px, transparent 2px, transparent 56px),
      linear-gradient(180deg, #0d1f14 0%, #0b1610 100%);
    overflow: hidden;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding: 0 24px 4px;
  }
  .catch-dog {
    width: 104px;
    height: 104px;
    position: relative;
    z-index: 2;
    filter: drop-shadow(0 0 10px rgba(255,255,255,0.35));
    animation: dogHop 1.4s ease-in-out infinite;
  }
  .catch-dog.right { transform: scaleX(-1); animation-delay: 0.7s; }
  @keyframes dogHop {
    0%, 100% { translate: 0 0; }
    50% { translate: 0 -6px; }
  }
  #catchBall {
    position: absolute;
    width: 30px;
    height: 18px;
    z-index: 3;
    pointer-events: none;
    will-change: transform, left, bottom;
    filter: drop-shadow(0 2px 6px rgba(0,0,0,0.6));
  }
  .catch-label {
    position: absolute;
    top: 7px;
    left: 50%;
    transform: translateX(-50%);
    font-family: "Courier New", monospace;
    font-size: 10px;
    letter-spacing: 2px;
    color: rgba(255,255,255,0.45);
    text-transform: uppercase;
    pointer-events: none;
  }

  .topbar {
    background: linear-gradient(90deg, #12151b 0%, #1a1f29 100%);
    border-bottom: 3px solid var(--espn-red);
    position: sticky; top: 0; z-index: 50;
  }
  body.mode-mobile .topbar {
    padding-top: max(env(safe-area-inset-top, 0px), 44px);
  }
  .topbar-inner {
    width: 100%; margin: 0 auto; padding: 12px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  body.mode-mobile .topbar-inner { max-width: 720px; padding: 12px 16px; }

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
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-red { background: var(--espn-red); border-color: var(--espn-red); color: #fff; }
  .btn-red:hover { background: var(--espn-red-bright); }
  .btn-music-on { border-color: var(--green); color: var(--green); }

  .nav-bar { background: #101319; border-bottom: 1px solid var(--border); }
  .nav-inner {
    width: 100%; margin: 0 auto; padding: 0 24px;
    display: flex; gap: 6px; overflow-x: auto;
  }
  body.mode-mobile .nav-inner { max-width: 720px; padding: 0 12px; }

  .nav-tab {
    background: transparent; border: none; color: var(--muted);
    padding: 12px 16px; font-size: 13px; font-weight: 800; cursor: pointer;
    border-bottom: 3px solid transparent; white-space: nowrap;
  }
  .nav-tab.active { color: #fff; border-bottom-color: var(--espn-red); }

  .app-shell { margin: 0 auto; padding: 16px 16px 32px; }
  body.mode-mobile .app-shell { max-width: 720px; }
  body.mode-desktop .app-shell {
    width: 100%;
    max-width: none;
    padding: 18px 28px 28px;
    min-height: calc(100vh - 110px);
  }

  .studio-grid { display: block; }
  body.mode-desktop .studio-grid {
    display: grid; grid-template-columns: 340px 1fr; gap: 24px; align-items: start;
  }

  .lineup-sidebar {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px;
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
    padding: 12px 14px;
  }
  .lu-item.active { border-color: var(--espn-red); background: rgba(204, 0, 0, 0.14); }
  .lu-rank { font-weight: 900; font-size: 14px; }
  .lu-ev { color: var(--green); font-weight: 800; font-size: 14px; }
  .lu-sal { color: var(--muted); font-size: 11px; }

  .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 14px; }
  body.mode-desktop .kpi-grid { grid-template-columns: repeat(5, 1fr); gap: 14px; }
  .kpi-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .kpi-val { font-size: 22px; font-weight: 900; margin-top: 4px; }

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

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 11px 12px; text-align: left; border-bottom: 1px solid var(--border); font-size: 13px; }
  th { background: #10141b; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; }
  body.mode-desktop th, body.mode-desktop td { padding: 14px 18px; font-size: 14px; }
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
  .src-tag {
    display: inline-block; margin-left: 6px; padding: 1px 5px; border-radius: 4px;
    background: rgba(59,130,246,0.18); color: #93c5fd; font-size: 10px; font-weight: 700;
  }
  .lf-btn {
    border: 1px solid var(--border); background: var(--panel-2); color: var(--muted);
    padding: 4px 8px; border-radius: 6px; font-size: 11px; font-weight: 800; cursor: pointer;
    margin-right: 4px;
  }
  .lf-btn.locked { background: rgba(34,197,94,0.2); border-color: var(--green); color: var(--green); }
  .lf-btn.faded { background: rgba(204,0,0,0.25); border-color: var(--espn-red); color: #f87171; }

  .compare-controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
  select {
    background: var(--panel-2); color: #fff; border: 1px solid var(--border);
    padding: 8px 12px; border-radius: 8px; font-weight: 700; font-size: 13px;
  }
  .compare-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
  body.mode-desktop .compare-grid { grid-template-columns: repeat(2, 1fr); gap: 22px; }
  .shared-row { background: rgba(34, 197, 94, 0.12); }

  .weather-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
  body.mode-desktop .weather-grid { grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 16px; }
  .w-card { background: var(--panel); border: 1px solid var(--border); border-radius: 11px; padding: 16px; }
  .w-card.alert { border-color: var(--amber); }
  .w-match { font-weight: 900; font-size: 15px; margin-bottom: 6px; }
  .w-meta { display: flex; gap: 10px; font-size: 12px; color: var(--muted); margin-bottom: 6px; }

  .bar-wrap { background: #0e1117; height: 8px; border-radius: 999px; overflow: hidden; width: 160px; }
  .bar-fill { background: var(--espn-red); height: 100%; }

  /* PENNY RUSH + FULL-SCREEN MOBILE MODE */
  .game-layout { display: block; max-width: 500px; margin: 0 auto; text-align: center; }
  body.mode-desktop .game-layout {
    max-width: none;
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 24px;
    align-items: stretch;
  }
  .game-stage-box {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
  }
  .canvas-frame {
    position: relative;
    display: inline-block;
    width: 100%;
    max-width: 440px;
  }
  body.mode-desktop .canvas-frame {
    width: auto;
    max-width: none;
  }

  /* IPHONE FULL-SCREEN OVERLAY WHEN PLAYING */
  body.mode-mobile.rush-fullscreen {
    overflow: hidden;
  }
  body.mode-mobile.rush-fullscreen .game-stage-box {
    position: fixed;
    inset: 0;
    z-index: 9000;
    background: #0b0d10;
    height: 100dvh;
    width: 100vw;
    padding: max(env(safe-area-inset-top, 12px), 44px) 10px max(env(safe-area-inset-bottom, 12px), 16px);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  body.mode-mobile.rush-fullscreen .game-hud-mobile {
    margin-bottom: 8px;
    flex-shrink: 0;
  }
  body.mode-mobile.rush-fullscreen .canvas-frame {
    flex: 1;
    width: 100%;
    max-width: none;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  body.mode-mobile.rush-fullscreen #rushCanvas {
    height: 100%;
    width: auto;
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }
  body.mode-mobile.rush-fullscreen .game-hint,
  body.mode-mobile.rush-fullscreen .game-controls {
    display: none;
  }

  .char-select-overlay, .gameover-overlay {
    position: absolute;
    inset: 0;
    z-index: 20;
    background: rgba(11, 13, 16, 0.90);
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 18px;
    gap: 14px;
  }
  .char-select-overlay.hidden, .gameover-overlay.hidden { display: none; }
  .char-cards {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    width: 100%;
    max-width: 390px;
  }
  .char-card {
    background: var(--panel-2);
    border: 2px solid var(--border);
    border-radius: 12px;
    padding: 12px 8px;
    cursor: pointer;
    transition: transform 0.15s, border-color 0.15s, background 0.15s;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 6px;
  }
  .char-card:hover {
    border-color: var(--espn-red);
    background: rgba(204, 0, 0, 0.16);
    transform: translateY(-2px);
  }
  .char-card-name { font-weight: 900; font-size: 14px; color: #fff; }
  .char-card-sub { font-size: 10px; color: var(--muted); }

  .game-hud-mobile {
    display: flex; justify-content: space-between; align-items: center;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 10px; margin-bottom: 12px; font-weight: 800; font-size: 12px; width: 100%;
    gap: 6px; flex-wrap: wrap;
  }
  body.mode-desktop .game-hud-mobile { display: none; }

  .game-side-panel {
    display: none;
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; text-align: left; flex-direction: column; justify-content: space-between;
  }
  body.mode-desktop .game-side-panel { display: flex; }

  .arcade-stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin: 14px 0; }
  .arcade-stat {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .arcade-stat-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 800; }
  .arcade-stat-val { font-size: 26px; font-weight: 900; margin-top: 4px; }

  #rushCanvas {
    width: 100%; max-width: 440px; height: auto;
    border-radius: 12px; border: 2px solid var(--border);
    background: #14532d; display: block; margin: 0 auto;
    touch-action: none; cursor: crosshair;
    will-change: transform;
  }
  body.mode-desktop #rushCanvas {
    max-width: none;
    width: auto;
    height: calc(100vh - 285px);
    min-height: 520px;
    max-height: 780px;
    aspect-ratio: 420 / 540;
  }
  .game-controls {
    display: flex; gap: 12px; justify-content: center; margin-top: 12px; flex-wrap: wrap;
  }
  body.mode-desktop .game-controls { display: none; }
  .game-touch-btn {
    min-width: 120px; padding: 12px 18px; font-size: 15px; font-weight: 900;
    border-radius: 10px; background: var(--panel-2); color: #fff;
    border: 1px solid var(--border); cursor: pointer; user-select: none;
  }
  .game-touch-btn:active { background: var(--espn-red); border-color: var(--espn-red); }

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
  .upload-error {
    display: none; margin-top: 10px; padding: 9px 11px; border-radius: 8px;
    background: rgba(204,0,0,0.18); border: 1px solid var(--espn-red);
    color: #fca5a5; font-size: 12px; font-weight: 700;
  }
  .progress-wrap { display: none; margin-top: 14px; }
  .progress-wrap.active { display: block; }
  .progress-label {
    display: flex; justify-content: space-between; font-size: 12px;
    color: var(--muted); font-weight: 700; margin-bottom: 4px;
  }
  .runner-lane { position: relative; width: 100%; height: 34px; overflow: visible; }
  @keyframes sprintBob {
    0%, 100% { transform: translate(-50%, 0px) rotate(3deg); }
    50% { transform: translate(-50%, -3px) rotate(-3deg); }
  }
  #footballRunner {
    position: absolute; bottom: 0; left: 0%;
    width: 32px; height: 32px;
    transition: left 0.35s ease;
    animation: sprintBob 0.28s linear infinite;
  }
  .progress-track {
    width: 100%; height: 10px; background: #0e1117; border: 1px solid var(--border);
    border-radius: 999px; overflow: hidden;
  }
  .progress-bar {
    height: 100%; width: 0%; background: linear-gradient(90deg, var(--espn-red), #ff4d4d);
    transition: width 0.35s ease;
  }

  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .empty-state { text-align: center; padding: 48px 20px; color: var(--muted); }
  .toast {
    position: fixed; bottom: 24px; right: 20px; background: #111827; border: 1px solid var(--green);
    color: #fff; padding: 10px 16px; border-radius: 9px; font-size: 13px; font-weight: 700;
    display: none; z-index: 9500;
  }
</style>
</head>
<body>

<div id="ytAudioHost"><div id="ytPlayer"></div></div>

<div id="matrixSplash">
  <canvas id="matrixCanvas"></canvas>
  <div class="splash-center">
    <div class="splash-dogs-row">
      <div class="splash-dog" id="splashMalteseSlot"></div>
      <div class="splash-dog" id="splashAussieSlot"></div>
    </div>
    <div id="splashType" class="splash-text"></div>
    <div class="splash-sub">MINI SONIC 921 // ESPN DFS STUDIO</div>
    <div class="splash-choice">
      <button class="splash-btn" onclick="enterApp('desktop', true)">Launch Desktop Studio</button>
      <button class="splash-btn" onclick="enterApp('mobile', true)">Launch Mobile View</button>
    </div>
    <div class="splash-timer" id="splashTimer">Auto-launching Mobile View in 15s...</div>
  </div>
</div>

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
      <button class="btn" id="btnMusicToggle" onclick="toggleMusic()">🔇 Lofi Off</button>
      <div class="mode-switch" title="Switch Desktop or Mobile layout">
        <button id="btnDesktop" onclick="setMode('desktop')">Desktop</button>
        <button id="btnMobile" onclick="setMode('mobile')">Mobile</button>
      </div>
      <button class="btn btn-red" onclick="openUploadModal()">Admin Publish CSV</button>
    </div>
  </div>
</div>

<div class="nav-bar">
  <div class="nav-inner">
    <button class="nav-tab active" onclick="switchTab('lineups', this)">Top 10 Lineups</button>
    <button class="nav-tab" onclick="switchTab('compare', this)">Compare Lineups</button>
    <button class="nav-tab" onclick="switchTab('exposure', this)">Player Exposure</button>
    <button class="nav-tab" onclick="switchTab('weather', this)">NFL Weather</button>
    <button class="nav-tab" onclick="switchTab('game', this)">🏈 Penny Rush</button>
  </div>
</div>

<div class="app-shell">

  <div class="catch-banner" id="catchBanner">
    <div class="catch-label">MINI SONIC 921 // WARMUP CATCH</div>
    <div class="catch-dog left" id="catchMaltese"></div>
    <svg id="catchBall" viewBox="0 0 36 22" fill="none" xmlns="http://www.w3.org/2000/svg">
      <ellipse cx="18" cy="11" rx="16" ry="9" fill="#92400e" stroke="#fde68a" stroke-width="1.8"/>
      <path d="M11 11 H25" stroke="#ffffff" stroke-width="1.6" stroke-linecap="round"/>
      <path d="M14 8 V14 M18 8 V14 M22 8 V14" stroke="#ffffff" stroke-width="1.4" stroke-linecap="round"/>
    </svg>
    <div class="catch-dog right" id="catchAussie"></div>
  </div>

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

  <div id="tab-weather" class="tab-pane">
    <div class="stage-toolbar">
      <div style="font-size:13px;color:var(--muted);" id="weatherMeta">Source: mysportsweather.com/nfl</div>
      <button class="btn btn-red" onclick="loadWeather()">Refresh Weather</button>
    </div>
    <div class="weather-grid" id="weatherGrid">
      <div class="empty-state">Click Refresh Weather to load live NFL forecasts.</div>
    </div>
  </div>

  <!-- PENNY RUSH MINI-GAME -->
  <div id="tab-game" class="tab-pane">
    <div class="game-layout">
      <div class="game-stage-box">
        <div class="game-hud-mobile">
          <span>Yds: <b id="hudYards" style="color:var(--green)">0</b></span>
          <span>TD: <b id="hudTDs" style="color:var(--amber)">0</b></span>
          <span>Stiff Paws: <b id="hudBonks" style="color:#f472b6">0</b></span>
          <span>Best: <b id="hudBest" style="color:var(--blue)">0</b></span>
          <button class="btn btn-red" onclick="exitRushFullscreen()">✕ Exit</button>
        </div>

        <div class="canvas-frame">
          <div class="char-select-overlay" id="charSelectOverlay">
            <div style="font-size:11px;font-weight:800;color:var(--espn-red);letter-spacing:2px;text-transform:uppercase;">ESPN ARCADE</div>
            <div style="font-size:22px;font-weight:900;">CHOOSE YOUR RUNNER</div>
            <div style="font-size:12px;color:var(--muted);">Pick your dog — the other two become the tacklers!</div>
            <div class="char-cards">
              <div class="char-card" onclick="pickRunner('penny')">
                <canvas width="64" height="64" id="previewPenny"></canvas>
                <div class="char-card-name">Penny</div>
                <div class="char-card-sub">White Maltese</div>
              </div>
              <div class="char-card" onclick="pickRunner('ambrosia')">
                <canvas width="64" height="64" id="previewAmbrosia"></canvas>
                <div class="char-card-name">Ambrosia</div>
                <div class="char-card-sub">Brown &amp; White</div>
              </div>
              <div class="char-card" onclick="pickRunner('clover')">
                <canvas width="64" height="64" id="previewClover"></canvas>
                <div class="char-card-name">Clover</div>
                <div class="char-card-sub">Black &amp; Tan</div>
              </div>
            </div>
          </div>

          <div class="gameover-overlay hidden" id="gameOverOverlay">
            <div style="font-size:28px;font-weight:900;color:#fff;">TACKLED!</div>
            <div id="gameOverStats" style="font-size:15px;font-weight:800;color:var(--green);"></div>
            <div style="display:flex;flex-direction:column;gap:10px;width:100%;max-width:240px;margin-top:6px;">
              <button class="btn btn-red" style="padding:12px;font-size:14px;" onclick="startRushGame()">Play Again</button>
              <button class="btn" style="padding:11px;font-size:13px;" onclick="openCharSelect()">Change Character</button>
              <button class="btn" style="padding:11px;font-size:13px;" onclick="exitRushFullscreen()">Exit to App</button>
            </div>
          </div>

          <canvas id="rushCanvas" width="420" height="540"></canvas>
        </div>

        <div class="game-hint" style="font-size:12px;color:var(--muted);margin-top:8px;">
          <b>Penny Rush:</b> Swipe to move &amp; <b>Tap</b> to throw a BONK football (Desktop: <b>A/D</b> + <b>Left Click</b>)!
        </div>
        <div class="game-controls">
          <button class="game-touch-btn" id="btnLeft">◀ LEFT</button>
          <button class="game-touch-btn" id="btnRight">RIGHT ▶</button>
        </div>
      </div>

      <div class="game-side-panel">
        <div>
          <div style="font-size:11px;font-weight:800;color:var(--espn-red);letter-spacing:1.5px;text-transform:uppercase;">ESPN ARCADE</div>
          <h2 style="font-size:24px;font-weight:900;margin-top:4px;">🏈 PENNY RUSH</h2>
          <p style="font-size:13px;color:var(--muted);margin-top:6px;line-height:1.5;">
            Playing as: <b id="deskRunnerName" style="color:#fff">Penny</b>
          </p>
          <div class="arcade-stat-grid">
            <div class="arcade-stat">
              <div class="arcade-stat-label">Yards</div>
              <div class="arcade-stat-val" id="deskYards" style="color:var(--green)">0</div>
            </div>
            <div class="arcade-stat">
              <div class="arcade-stat-label">Touchdowns</div>
              <div class="arcade-stat-val" id="deskTDs" style="color:var(--amber)">0</div>
            </div>
            <div class="arcade-stat">
              <div class="arcade-stat-label">Stiff Paws</div>
              <div class="arcade-stat-val" id="deskBonks" style="color:#f472b6">0</div>
            </div>
            <div class="arcade-stat">
              <div class="arcade-stat-label">Best Yards</div>
              <div class="arcade-stat-val" id="deskBest" style="color:var(--blue)">0</div>
            </div>
          </div>
          <div style="background:var(--panel-2);border:1px solid var(--border);border-radius:10px;padding:12px;font-size:13px;line-height:1.7;">
            <div><b>A / D</b> — Move Left &amp; Right</div>
            <div><b>Left Click</b> — Throw Football (<b>BONK!</b>)</div>
            <div><b>Every 100 Yds</b> — Touchdown Speed Boost</div>
            <div><b>Every 7 Sec</b> — Rival Bone Thrower</div>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:8px;margin-top:16px;">
          <button class="btn" style="width:100%;padding:10px;font-size:13px;" onclick="openCharSelect()">Change Character</button>
          <button class="btn btn-red" style="width:100%;padding:12px;font-size:14px;" onclick="startRushGame()">Start New Drive</button>
        </div>
      </div>
    </div>
  </div>

</div>

<div class="modal-bg" id="uploadModal">
  <div class="modal">
    <h3>Publish Mini Sonic 921 Slate</h3>
    <div class="field">
      <label>Admin PIN</label>
      <input type="password" id="adminPin" placeholder="Default: 9210" />
    </div>
    <div class="field">
      <label>Slate Title</label>
      <input type="text" id="slateTitle" placeholder="NFL Sunday Main Slate" />
    </div>
    <div class="field">
      <label>Upload FanDuel Salary CSV + FantasyPros / DraftSharks CSVs (+ optional Injury CSV)</label>
      <input type="file" id="csvFile" accept=".csv" multiple onchange="updateSelectedFiles()" />
      <div class="file-list-note" id="selectedFilesNote"></div>
    </div>
    <div class="upload-error" id="uploadError"></div>
    <div class="progress-wrap" id="uploadProgressWrap">
      <div class="progress-label">
        <span id="uploadProgressText">Uploading CSV(s)...</span>
        <span id="uploadProgressPct">0%</span>
      </div>
      <div class="runner-lane">
        <svg id="footballRunner" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
          <circle cx="22" cy="9" r="5.5" fill="#cc0000" stroke="#ffffff" stroke-width="1.4"/>
          <path d="M25 8 H29 V11 H25" stroke="#e5e7eb" stroke-width="1.3"/>
          <path d="M16 15 L25 15 L23 26 L15 26 Z" fill="#ffffff" stroke="#cc0000" stroke-width="1.2"/>
          <ellipse cx="26" cy="20" rx="4.5" ry="2.6" fill="#92400e" stroke="#fde68a" stroke-width="1"/>
          <path d="M24 20 H28" stroke="#ffffff" stroke-width="0.9"/>
          <path d="M17 26 L11 35" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round"/>
          <path d="M22 26 L29 34" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round"/>
          <path d="M9 35 H13" stroke="#cc0000" stroke-width="2.4" stroke-linecap="round"/>
          <path d="M28 34 H32" stroke="#cc0000" stroke-width="2.4" stroke-linecap="round"/>
        </svg>
      </div>
      <div class="progress-track">
        <div class="progress-bar" id="uploadProgressBar"></div>
      </div>
    </div>
    <div style="display:flex; gap:8px; justify-content:flex-end; margin-top:14px;">
      <button class="btn" id="btnCancelUpload" onclick="closeUploadModal()">Cancel</button>
      <button class="btn btn-red" id="btnPublishLive" onclick="uploadCSV()">Publish Live</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script src="https://www.youtube.com/iframe_api"></script>
<script>
  const MALTESE_SVG = `
    <svg viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
      <ellipse cx="32" cy="54" rx="13" ry="21" fill="#f8fafc" stroke="#d1d5db" stroke-width="2" transform="rotate(14 32 54)"/>
      <ellipse cx="88" cy="54" rx="13" ry="21" fill="#f8fafc" stroke="#d1d5db" stroke-width="2" transform="rotate(-14 88 54)"/>
      <ellipse cx="60" cy="94" rx="26" ry="20" fill="#ffffff" stroke="#d1d5db" stroke-width="2"/>
      <circle cx="60" cy="54" r="26" fill="#ffffff" stroke="#e5e7eb" stroke-width="2"/>
      <path d="M48 31 Q54 20 60 28 Q66 19 72 31" fill="#ffffff" stroke="#e5e7eb" stroke-width="2" stroke-linecap="round"/>
      <path d="M42 76 Q60 83 78 76" stroke="#cc0000" stroke-width="4" stroke-linecap="round"/>
      <circle cx="60" cy="82" r="3.2" fill="#22c55e"/>
      <circle cx="50" cy="50" r="3.6" fill="#0b0d10"/>
      <circle cx="70" cy="50" r="3.6" fill="#0b0d10"/>
      <circle cx="51" cy="49" r="1.2" fill="#ffffff"/>
      <circle cx="71" cy="49" r="1.2" fill="#ffffff"/>
      <ellipse cx="60" cy="58" rx="4.2" ry="3" fill="#0b0d10"/>
      <path d="M55 63 Q60 68 65 63" stroke="#111827" stroke-width="2" stroke-linecap="round"/>
      <ellipse cx="45" cy="106" rx="7" ry="5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.8"/>
      <g class="maltese-paw">
        <path d="M80 92 Q96 82 102 68" stroke="#ffffff" stroke-width="10" stroke-linecap="round"/>
        <circle cx="103" cy="66" r="6.5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.8"/>
        <circle cx="101" cy="64" r="1.3" fill="#94a3b8"/>
        <circle cx="105" cy="64" r="1.3" fill="#94a3b8"/>
      </g>
      <text x="12" y="24" fill="#22c55e" font-family="monospace" font-size="9" opacity="0.85">01</text>
      <text x="95" y="26" fill="#22c55e" font-family="monospace" font-size="9" opacity="0.85">10</text>
    </svg>
  `;

  const AUSSIE_SVG = `
    <svg viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
      <path d="M36 36 Q20 40 24 62 Q34 58 40 46 Z" fill="#8b5a2b" stroke="#f3e8d2" stroke-width="1.8"/>
      <path d="M84 36 Q100 40 96 62 Q86 58 80 46 Z" fill="#8b5a2b" stroke="#f3e8d2" stroke-width="1.8"/>
      <ellipse cx="60" cy="95" rx="28" ry="20" fill="#8b5a2b" stroke="#f3e8d2" stroke-width="1.8"/>
      <ellipse cx="60" cy="90" rx="17" ry="15" fill="#ffffff"/>
      <circle cx="60" cy="53" r="25" fill="#8b5a2b" stroke="#f3e8d2" stroke-width="1.8"/>
      <path d="M55 29 L65 29 L67 56 Q60 66 53 56 Z" fill="#ffffff"/>
      <ellipse cx="60" cy="62" rx="13.5" ry="9.5" fill="#ffffff"/>
      <ellipse cx="48" cy="43" rx="4.4" ry="2.6" fill="#fbbf24"/>
      <ellipse cx="72" cy="43" rx="4.4" ry="2.6" fill="#fbbf24"/>
      <ellipse cx="44" cy="59" rx="5.8" ry="4.2" fill="#f59e0b"/>
      <ellipse cx="76" cy="59" rx="5.8" ry="4.2" fill="#f59e0b"/>
      <circle cx="49" cy="50" r="3.6" fill="#7dd3fc"/>
      <circle cx="71" cy="50" r="3.6" fill="#b45309"/>
      <circle cx="49" cy="50" r="1.7" fill="#0b0d10"/>
      <circle cx="71" cy="50" r="1.7" fill="#0b0d10"/>
      <circle cx="50" cy="49" r="0.9" fill="#ffffff"/>
      <circle cx="72" cy="49" r="0.9" fill="#ffffff"/>
      <ellipse cx="60" cy="58" rx="4.4" ry="3.2" fill="#451a03"/>
      <path d="M55 63 Q60 68 65 63" stroke="#451a03" stroke-width="2" stroke-linecap="round"/>
      <path d="M42 75 Q60 82 78 75" stroke="#22c55e" stroke-width="3.8" stroke-linecap="round"/>
      <ellipse cx="44" cy="107" rx="7" ry="5" fill="#fbbf24" stroke="#ffffff" stroke-width="1.5"/>
      <g class="aussie-paw">
        <path d="M80 92 Q96 82 102 68" stroke="#fbbf24" stroke-width="10" stroke-linecap="round"/>
        <circle cx="103" cy="66" r="6.5" fill="#ffffff" stroke="#f59e0b" stroke-width="1.8"/>
      </g>
      <text x="10" y="24" fill="#22c55e" font-family="monospace" font-size="9" opacity="0.9">11</text>
      <text x="96" y="26" fill="#22c55e" font-family="monospace" font-size="9" opacity="0.9">01</text>
    </svg>
  `;

  document.getElementById("splashMalteseSlot").innerHTML = MALTESE_SVG;
  document.getElementById("splashAussieSlot").innerHTML = AUSSIE_SVG;
  document.getElementById("catchMaltese").innerHTML = MALTESE_SVG;
  document.getElementById("catchAussie").innerHTML = AUSSIE_SVG;

  function startCatchAnimation() {
    const banner = document.getElementById("catchBanner");
    const ball = document.getElementById("catchBall");
    let start = null;
    const duration = 1700;

    function step(ts) {
      if (!start) start = ts;
      const elapsed = ts - start;
      const cycle = Math.floor(elapsed / duration);
      const t = (elapsed % duration) / duration;
      const forward = cycle % 2 === 0;
      const p = forward ? t : (1 - t);

      const w = banner.clientWidth || 600;
      const xStart = 112;
      const xEnd = Math.max(w - 142, xStart + 40);
      const x = xStart + (xEnd - xStart) * p;
      const arcHeight = 62;
      const y = 38 + 4 * arcHeight * p * (1 - p);
      const spin = (elapsed * 0.45) % 360;

      ball.style.left = x + "px";
      ball.style.bottom = y + "px";
      ball.style.transform = `rotate(${spin}deg)`;
      requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  let ytPlayer = null;
  let ytReady = false;
  let musicPlaying = false;
  let pendingPlay = false;

  function onYouTubeIframeAPIReady() {
    ytPlayer = new YT.Player("ytPlayer", {
      height: "1",
      width: "1",
      videoId: "1J4a9cT2lkw",
      playerVars: { autoplay: 0, controls: 0, loop: 1, playlist: "1J4a9cT2lkw", playsinline: 1 },
      events: {
        onReady: () => {
          ytReady = true;
          ytPlayer.setVolume(45);
          if (pendingPlay) startMusic();
        },
      },
    });
  }

  function updateMusicBtn() {
    const btn = document.getElementById("btnMusicToggle");
    if (musicPlaying) {
      btn.textContent = "🔊 Lofi On";
      btn.classList.add("btn-music-on");
    } else {
      btn.textContent = "🔇 Lofi Off";
      btn.classList.remove("btn-music-on");
    }
  }

  function startMusic() {
    if (!ytReady || !ytPlayer) { pendingPlay = true; return; }
    try {
      ytPlayer.unMute();
      ytPlayer.playVideo();
      musicPlaying = true;
      pendingPlay = false;
      updateMusicBtn();
    } catch (_) {}
  }

  function toggleMusic() {
    if (!ytReady || !ytPlayer) { pendingPlay = true; showToast("Loading Lofi Beats..."); return; }
    if (musicPlaying) { ytPlayer.pauseVideo(); musicPlaying = false; }
    else { ytPlayer.unMute(); ytPlayer.playVideo(); musicPlaying = true; }
    updateMusicBtn();
  }

  let state = { slate: null, lineups: [], selectedIdx: 0, locked: new Set(), faded: new Set() };
  let splashCountdown = null;
  let splashRain = null;

  function showToast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.style.display = "block";
    setTimeout(() => { t.style.display = "none"; }, 2400);
  }

  function setMode(mode) {
    document.body.classList.remove("mode-desktop", "mode-mobile", "rush-fullscreen");
    document.body.classList.add(mode === "desktop" ? "mode-desktop" : "mode-mobile");
    document.getElementById("btnDesktop").classList.toggle("active", mode === "desktop");
    document.getElementById("btnMobile").classList.toggle("active", mode === "mobile");
    localStorage.setItem("ms921_mode", mode);
  }

  function enterApp(chosenMode, fromUserClick) {
    setMode(chosenMode || "mobile");
    if (splashCountdown) clearInterval(splashCountdown);
    if (splashRain) clearInterval(splashRain);
    sessionStorage.setItem("ms921_splash_seen", "1");
    document.getElementById("matrixSplash").classList.add("hidden");
    if (fromUserClick) startMusic();
  }

  function initMatrixSplash() {
    const saved = localStorage.getItem("ms921_mode");
    setMode(saved === "desktop" || saved === "mobile" ? saved : "mobile");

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

    splashRain = setInterval(() => {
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

    let secs = 15;
    document.getElementById("splashTimer").textContent = `Auto-launching Mobile View in ${secs}s...`;
    splashCountdown = setInterval(() => {
      secs--;
      if (secs <= 0) enterApp("mobile", false);
      else document.getElementById("splashTimer").textContent = `Auto-launching Mobile View in ${secs}s...`;
    }, 1000);
  }

  function switchTab(name, btn) {
    document.body.classList.remove("rush-fullscreen");
    document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
    document.querySelectorAll(".nav-tab").forEach(el => el.classList.remove("active"));
    document.getElementById("tab-" + name).classList.add("active");
    btn.classList.add("active");
    if (name === "compare") renderCompare();
    if (name === "exposure") renderExposure();
    if (name === "weather" && document.getElementById("weatherGrid").children.length <= 1) loadWeather();
    if (name === "game" && !rush.running && !rush.over) openCharSelect();
  }

  // ============================================================
  // PENNY RUSH (CHARACTER SELECT + IPHONE FULL-SCREEN + EXIT)
  // ============================================================
  const DOG_NAMES = { penny: "Penny", ambrosia: "Ambrosia", clover: "Clover" };

  const rush = {
    running: false,
    over: false,
    runner: "penny",
    rivals: ["ambrosia", "clover"],
    playerX: 210,
    playerY: 465,
    keys: { left: false, right: false },
    tacklers: [],
    bones: [],
    footballs: [],
    bonks: [],
    lastThrowTs: 0,
    bonkCount: 0,
    yards: 0,
    lastDisplayedYards: -1,
    tds: 0,
    best: parseInt(localStorage.getItem("ms921_rush_best") || "0", 10),
    scrollY: 0,
    spawnAcc: 0,
    boneDogAcc: 0,
    baseSpeed: 196,
    speed: 196,
    lastTs: 0,
    rafId: null,
  };

  function exitRushFullscreen() {
    if (rush.rafId) cancelAnimationFrame(rush.rafId);
    rush.running = false;
    rush.over = false;
    document.body.classList.remove("rush-fullscreen");
    document.getElementById("gameOverOverlay").classList.add("hidden");
    const firstTab = document.querySelector(".nav-tab");
    if (firstTab) switchTab("lineups", firstTab);
  }

  function drawDogSprite(ctx, dogId, x, y, rot, withFootball) {
    ctx.save();
    ctx.translate(x, y);
    if (rot) ctx.rotate(rot);

    if (dogId === "penny") {
      ctx.fillStyle = "#f1f5f9";
      ctx.beginPath(); ctx.ellipse(-15, -4, 7, 11, 0.25, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(15, -4, 7, 11, -0.25, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.ellipse(0, 12, 15, 13, 0, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(0, -6, 15, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#cc0000"; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(-10, 5); ctx.lineTo(10, 5); ctx.stroke();
      ctx.fillStyle = "#0b0d10";
      ctx.beginPath(); ctx.arc(-5, -8, 2.2, 0, Math.PI * 2); ctx.arc(5, -8, 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(0, -3, 2.8, 2, 0, 0, Math.PI * 2); ctx.fill();
    } else if (dogId === "ambrosia") {
      ctx.fillStyle = "#8b5a2b";
      ctx.beginPath(); ctx.ellipse(-15, -6, 7, 10, 0.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(15, -6, 7, 10, -0.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(0, 12, 16, 13, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.ellipse(0, 10, 9, 9, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#8b5a2b";
      ctx.beginPath(); ctx.arc(0, -5, 15, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(-3, -18, 6, 14);
      ctx.fillStyle = "#fbbf24";
      ctx.fillRect(-9, -12, 5, 2.5);
      ctx.fillRect(4, -12, 5, 2.5);
      ctx.fillStyle = "#0b0d10";
      ctx.beginPath(); ctx.arc(-5, -6, 2.2, 0, Math.PI * 2); ctx.arc(5, -6, 2.2, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(0, -1, 2.8, 2, 0, 0, Math.PI * 2); ctx.fill();
    } else {
      ctx.fillStyle = "#18181b";
      ctx.beginPath(); ctx.ellipse(-15, -6, 7, 10, 0.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(15, -6, 7, 10, -0.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(0, 12, 16, 13, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#d99b52";
      ctx.beginPath(); ctx.ellipse(0, 10, 9, 9, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#18181b";
      ctx.beginPath(); ctx.arc(0, -5, 15, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#d99b52";
      ctx.fillRect(-3, -18, 6, 14);
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(-9, -12, 5, 2.5);
      ctx.fillRect(4, -12, 5, 2.5);
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(-5.5, -6, 3.0, 0, Math.PI * 2); ctx.arc(5.5, -6, 3.0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#0b0d10";
      ctx.beginPath(); ctx.arc(-5.5, -6, 1.3, 0, Math.PI * 2); ctx.arc(5.5, -6, 1.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(0, -1, 2.8, 2, 0, 0, Math.PI * 2); ctx.fill();
    }

    if (withFootball) {
      ctx.fillStyle = "#92400e";
      ctx.strokeStyle = "#fde68a"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.ellipse(15, 10, 8, 5, -0.3, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
    ctx.restore();
  }

  function renderCharPreviews() {
    [["previewPenny", "penny"], ["previewAmbrosia", "ambrosia"], ["previewClover", "clover"]].forEach(([id, dog]) => {
      const c = document.getElementById(id);
      if (!c) return;
      const ctx = c.getContext("2d");
      ctx.clearRect(0, 0, c.width, c.height);
      drawDogSprite(ctx, dog, 32, 32, 0, false);
    });
  }

  function openCharSelect() {
    if (rush.rafId) cancelAnimationFrame(rush.rafId);
    rush.running = false;
    document.getElementById("gameOverOverlay").classList.add("hidden");
    renderCharPreviews();
    document.getElementById("charSelectOverlay").classList.remove("hidden");
  }

  function pickRunner(dogId) {
    rush.runner = dogId;
    rush.rivals = ["penny", "ambrosia", "clover"].filter(d => d !== dogId);
    document.getElementById("deskRunnerName").textContent = DOG_NAMES[dogId];
    document.getElementById("charSelectOverlay").classList.add("hidden");
    startRushGame();
  }

  function syncRushHud() {
    const y = Math.floor(rush.yards);
    document.getElementById("hudYards").textContent = y;
    document.getElementById("deskYards").textContent = y;
    document.getElementById("hudTDs").textContent = rush.tds;
    document.getElementById("deskTDs").textContent = rush.tds;
    document.getElementById("hudBonks").textContent = rush.bonkCount;
    document.getElementById("deskBonks").textContent = rush.bonkCount;
    document.getElementById("hudBest").textContent = rush.best;
    document.getElementById("deskBest").textContent = rush.best;
  }
  syncRushHud();

  function throwPennyFootball() {
    if (!rush.running) return;
    const now = performance.now();
    if (now - rush.lastThrowTs < 300) return;
    rush.lastThrowTs = now;
    rush.footballs.push({ x: rush.playerX, y: rush.playerY - 22, vy: -500, rot: 0 });
  }

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (k === "a" || e.key === "ArrowLeft") rush.keys.left = true;
    if (k === "d" || e.key === "ArrowRight") rush.keys.right = true;
  });
  window.addEventListener("keyup", (e) => {
    const k = e.key.toLowerCase();
    if (k === "a" || e.key === "ArrowLeft") rush.keys.left = false;
    if (k === "d" || e.key === "ArrowRight") rush.keys.right = false;
  });

  function bindTouchHold(id, dir) {
    const el = document.getElementById(id);
    const on = (e) => { e.preventDefault(); rush.keys[dir] = true; };
    const off = (e) => { e.preventDefault(); rush.keys[dir] = false; };
    el.addEventListener("mousedown", on);
    el.addEventListener("mouseup", off);
    el.addEventListener("mouseleave", off);
    el.addEventListener("touchstart", on, { passive: false });
    el.addEventListener("touchend", off, { passive: false });
  }
  bindTouchHold("btnLeft", "left");
  bindTouchHold("btnRight", "right");

  (function bindCanvasInputs() {
    const canvas = document.getElementById("rushCanvas");

    canvas.addEventListener("mousedown", (e) => {
      if (e.button === 0) throwPennyFootball();
    });

    let startTouchX = null;
    let lastTouchX = null;
    let movedDist = 0;

    canvas.addEventListener("touchstart", (e) => {
      if (!e.touches.length) return;
      e.preventDefault();
      startTouchX = e.touches[0].clientX;
      lastTouchX = startTouchX;
      movedDist = 0;
    }, { passive: false });

    canvas.addEventListener("touchmove", (e) => {
      if (!e.touches.length || lastTouchX === null) return;
      e.preventDefault();
      const curX = e.touches[0].clientX;
      movedDist += Math.abs(curX - lastTouchX);
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / Math.max(rect.width, 1);
      const dx = (curX - lastTouchX) * scaleX * 1.25;
      lastTouchX = curX;
      rush.playerX = Math.max(36, Math.min(canvas.width - 36, rush.playerX + dx));
    }, { passive: false });

    canvas.addEventListener("touchend", () => {
      if (movedDist < 10) throwPennyFootball();
      startTouchX = null;
      lastTouchX = null;
    });
  })();

  function startRushGame() {
    document.getElementById("charSelectOverlay").classList.add("hidden");
    document.getElementById("gameOverOverlay").classList.add("hidden");
    if (document.body.classList.contains("mode-mobile")) {
      document.body.classList.add("rush-fullscreen");
    }
    if (rush.rafId) cancelAnimationFrame(rush.rafId);
    rush.running = true;
    rush.over = false;
    rush.playerX = 210;
    rush.tacklers = [];
    rush.bones = [];
    rush.footballs = [];
    rush.bonks = [];
    rush.bonkCount = 0;
    rush.yards = 0;
    rush.lastDisplayedYards = 0;
    rush.tds = 0;
    rush.scrollY = 0;
    rush.spawnAcc = 0;
    rush.boneDogAcc = 0;
    rush.speed = rush.baseSpeed;
    rush.lastTs = performance.now();
    syncRushHud();
    rush.rafId = requestAnimationFrame(rushLoop);
  }

  function triggerGameOver() {
    rush.running = false;
    rush.over = true;
    const wholeYards = Math.floor(rush.yards);
    if (wholeYards > rush.best) {
      rush.best = wholeYards;
      localStorage.setItem("ms921_rush_best", String(rush.best));
    }
    syncRushHud();
    document.getElementById("gameOverStats").textContent =
      `Yards: ${wholeYards}  •  TDs: ${rush.tds}  •  Stiff Paws: ${rush.bonkCount}`;
    document.getElementById("gameOverOverlay").classList.remove("hidden");
  }

  function drawBone(ctx, x, y, rot) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(rot);
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.4;
    ctx.fillRect(-10, -3.5, 20, 7);
    ctx.beginPath();
    ctx.arc(-10, -4, 4.2, 0, Math.PI * 2);
    ctx.arc(-10, 4, 4.2, 0, Math.PI * 2);
    ctx.arc(10, -4, 4.2, 0, Math.PI * 2);
    ctx.arc(10, 4, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function drawThrownFootball(ctx, f) {
    ctx.save();
    ctx.translate(f.x, f.y);
    ctx.rotate(f.rot);
    ctx.fillStyle = "#92400e";
    ctx.strokeStyle = "#fde68a";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.ellipse(0, 0, 11, 6.5, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(-4, 0); ctx.lineTo(4, 0);
    ctx.moveTo(-2, -2.5); ctx.lineTo(-2, 2.5);
    ctx.moveTo(2, -2.5); ctx.lineTo(2, 2.5);
    ctx.stroke();
    ctx.restore();
  }

  function drawBonkBurst(ctx, bk) {
    const alpha = Math.max(0, bk.ttl / 0.55);
    const scale = 1 + (0.55 - bk.ttl) * 0.7;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(bk.x, bk.y);
    ctx.scale(scale, scale);
    ctx.fillStyle = "#facc15";
    ctx.strokeStyle = "#cc0000";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    const spikes = 10;
    for (let i = 0; i < spikes * 2; i++) {
      const r = i % 2 === 0 ? 28 : 15;
      const a = (i * Math.PI) / spikes;
      const px = Math.cos(a) * r;
      const py = Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#111827";
    ctx.font = "900 13px Impact, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("BONK!", 0, 1);
    ctx.restore();
  }

  function rushLoop(ts) {
    const canvas = document.getElementById("rushCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const dt = Math.min((ts - rush.lastTs) / 1000, 0.05);
    rush.lastTs = ts;

    if (rush.running) {
      const moveSpeed = 330;
      if (rush.keys.left) rush.playerX = Math.max(36, rush.playerX - moveSpeed * dt);
      if (rush.keys.right) rush.playerX = Math.min(W - 36, rush.playerX + moveSpeed * dt);

      rush.scrollY = (rush.scrollY + rush.speed * dt) % 120;
      rush.yards += (rush.speed * dt) * 0.085;

      const wholeYards = Math.floor(rush.yards);
      if (wholeYards !== rush.lastDisplayedYards) {
        rush.lastDisplayedYards = wholeYards;
        const newTDs = Math.floor(wholeYards / 100);
        if (newTDs > rush.tds) {
          rush.tds = newTDs;
          rush.speed = Math.min(rush.baseSpeed + rush.tds * 38, 480);
          showToast(`TOUCHDOWN #${rush.tds}! Speed Increased!`);
        }
        syncRushHud();
      }

      rush.spawnAcc += dt;
      const spawnInterval = Math.max(0.42, 0.86 - rush.tds * 0.07);
      if (rush.spawnAcc >= spawnInterval) {
        rush.spawnAcc = 0;
        const laneX = 44 + Math.random() * (W - 88);
        rush.tacklers.push({
          dogId: rush.rivals[0],
          x: laneX, y: -30, vx: 0, vy: rush.speed + 32 + Math.random() * 34,
          rot: 0, bonked: false, throwsBone: false, threwBone: true
        });
      }

      rush.boneDogAcc += dt;
      if (rush.boneDogAcc >= 7.0) {
        rush.boneDogAcc = 0;
        const laneX = 54 + Math.random() * (W - 108);
        rush.tacklers.push({
          dogId: rush.rivals[1],
          x: laneX, y: -34, vx: 0, vy: rush.speed + 22,
          rot: 0, bonked: false, throwsBone: true, threwBone: false
        });
      }

      for (let fi = rush.footballs.length - 1; fi >= 0; fi--) {
        const f = rush.footballs[fi];
        f.y += f.vy * dt;
        f.rot += 14 * dt;
        let hit = false;

        for (let ti = 0; ti < rush.tacklers.length; ti++) {
          const t = rush.tacklers[ti];
          if (t.bonked) continue;
          const dx = f.x - t.x, dy = f.y - t.y;
          if (dx * dx + dy * dy < 900) {
            t.bonked = true;
            t.vx = (t.x < W / 2 ? -1 : 1) * 440;
            t.vy = -120;
            rush.bonks.push({ x: t.x, y: t.y - 10, ttl: 0.55 });
            rush.bonkCount++;
            syncRushHud();
            hit = true;
            break;
          }
        }

        if (!hit) {
          for (let bi = 0; bi < rush.bones.length; bi++) {
            const b = rush.bones[bi];
            if (b.bonked) continue;
            const dx = f.x - b.x, dy = f.y - b.y;
            if (dx * dx + dy * dy < 676) {
              b.bonked = true;
              b.vx = (b.x < W / 2 ? -1 : 1) * 460;
              b.vy = -140;
              rush.bonks.push({ x: b.x, y: b.y, ttl: 0.55 });
              rush.bonkCount++;
              syncRushHud();
              hit = true;
              break;
            }
          }
        }

        if (hit || f.y < -30) rush.footballs.splice(fi, 1);
      }

      for (let i = rush.tacklers.length - 1; i >= 0; i--) {
        const t = rush.tacklers[i];
        t.x += t.vx * dt;
        t.y += t.vy * dt;
        if (t.bonked) {
          t.rot += (t.vx > 0 ? 12 : -12) * dt;
        } else {
          if (t.throwsBone && !t.threwBone && t.y >= 72) {
            t.threwBone = true;
            rush.bones.push({ x: t.x, y: t.y + 24, vx: 0, vy: rush.speed + 170, rot: 0, bonked: false });
          }
          const dx = t.x - rush.playerX, dy = t.y - rush.playerY;
          if (dx * dx + dy * dy < 729) triggerGameOver();
        }
        if (t.y > H + 50 || t.x < -60 || t.x > W + 60) rush.tacklers.splice(i, 1);
      }

      for (let i = rush.bones.length - 1; i >= 0; i--) {
        const b = rush.bones[i];
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.rot += (b.bonked ? 16 : 9.5) * dt;
        if (!b.bonked) {
          const dx = b.x - rush.playerX, dy = b.y - rush.playerY;
          if (dx * dx + dy * dy < 529) triggerGameOver();
        }
        if (b.y > H + 40 || b.x < -50 || b.x > W + 50) rush.bones.splice(i, 1);
      }

      for (let i = rush.bonks.length - 1; i >= 0; i--) {
        rush.bonks[i].ttl -= dt;
        if (rush.bonks[i].ttl <= 0) rush.bonks.splice(i, 1);
      }
    }

    ctx.fillStyle = "#166534";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#15803d";
    for (let y = -120 + rush.scrollY; y < H; y += 120) {
      ctx.fillRect(0, y, W, 60);
    }
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, 10, H);
    ctx.fillRect(W - 10, 0, 10, H);

    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let y = -120 + rush.scrollY; y < H; y += 60) {
      ctx.moveTo(10, y); ctx.lineTo(W - 10, y);
      for (let h = 15; h < 60; h += 15) {
        ctx.moveTo(135, y + h); ctx.lineTo(145, y + h);
        ctx.moveTo(W - 145, y + h); ctx.lineTo(W - 135, y + h);
      }
    }
    ctx.stroke();

    for (let i = 0; i < rush.bones.length; i++) drawBone(ctx, rush.bones[i].x, rush.bones[i].y, rush.bones[i].rot);
    for (let i = 0; i < rush.footballs.length; i++) drawThrownFootball(ctx, rush.footballs[i]);
    for (let i = 0; i < rush.tacklers.length; i++) {
      const t = rush.tacklers[i];
      drawDogSprite(ctx, t.dogId, t.x, t.y, t.rot, false);
    }
    drawDogSprite(ctx, rush.runner, rush.playerX, rush.playerY, 0, true);
    for (let i = 0; i < rush.bonks.length; i++) drawBonkBurst(ctx, rush.bonks[i]);

    if (rush.running) {
      rush.rafId = requestAnimationFrame(rushLoop);
    }
  }

  async function loadSlate() {
    const res = await fetch("/api/slate");
    const data = await res.json();
    if (!data.ok) {
      document.getElementById("slateMeta").textContent = "No slate published yet — use Admin Publish CSV";
      document.getElementById("rosterBody").innerHTML = `<tr><td colspan="6" class="empty-state">No slate published yet. Click <b>Admin Publish CSV</b> to upload your FanDuel + FantasyPros/DraftSharks CSVs.</td></tr>`;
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
      const src = p.source ? `<span class="src-tag">${p.source}</span>` : "";
      return `
        <tr>
          <td><span class="pos-badge pos-${p.slot}">${p.slot}</span></td>
          <td style="font-weight:700">${p.name}${inj}${src}</td>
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

  function openUploadModal() {
    setUploadError("");
    resetUploadUI();
    document.getElementById("uploadModal").classList.add("open");
  }
  function closeUploadModal() { document.getElementById("uploadModal").classList.remove("open"); }

  function updateSelectedFiles() {
    const files = document.getElementById("csvFile").files;
    const note = document.getElementById("selectedFilesNote");
    if (!files.length) { note.textContent = ""; return; }
    note.textContent = `${files.length} file(s) selected: ${Array.from(files).map(f => f.name).join(", ")}`;
  }

  function setUploadError(msg) {
    const el = document.getElementById("uploadError");
    if (!msg) { el.style.display = "none"; el.textContent = ""; return; }
    el.textContent = msg;
    el.style.display = "block";
  }

  function setUploadProgress(pct, label) {
    const wrap = document.getElementById("uploadProgressWrap");
    wrap.classList.add("active");
    document.getElementById("uploadProgressBar").style.width = pct + "%";
    document.getElementById("footballRunner").style.left = Math.min(Math.max(pct, 4), 96) + "%";
    document.getElementById("uploadProgressPct").textContent = pct + "%";
    document.getElementById("uploadProgressText").textContent = label;
  }

  function resetUploadUI() {
    document.getElementById("uploadProgressWrap").classList.remove("active");
    document.getElementById("uploadProgressBar").style.width = "0%";
    document.getElementById("footballRunner").style.left = "4%";
    const btn = document.getElementById("btnPublishLive");
    btn.disabled = false;
    btn.textContent = "Publish Live";
    document.getElementById("btnCancelUpload").disabled = false;
  }

  async function uploadCSV() {
    setUploadError("");
    const fileInput = document.getElementById("csvFile");
    const pin = document.getElementById("adminPin").value.trim();
    if (!pin) { setUploadError("Please enter the Admin PIN (default: 9210)."); return; }
    if (!fileInput.files.length) { setUploadError("Please select your FanDuel + FantasyPros/DraftSharks CSVs first."); return; }

    const btn = document.getElementById("btnPublishLive");
    const cancelBtn = document.getElementById("btnCancelUpload");
    btn.disabled = true;
    cancelBtn.disabled = true;
    btn.textContent = "Publishing...";

    setUploadProgress(18, "Uploading CSV file(s)...");
    const t1 = setTimeout(() => setUploadProgress(48, "Merging FanDuel salaries + FP/DS projections..."), 450);
    const t2 = setTimeout(() => setUploadProgress(78, "Optimizing Top 10 Mini Sonic 921 lineups..."), 1200);
    const t3 = setTimeout(() => setUploadProgress(92, "Finalizing & saving live slate..."), 2600);

    try {
      const fd = new FormData();
      fd.append("pin", pin);
      fd.append("title", document.getElementById("slateTitle").value || "");
      for (const f of fileInput.files) {
        fd.append("files", f);
      }

      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const rawText = await res.text();
      let data = {};
      try { data = JSON.parse(rawText); } catch (_) {
        throw new Error("Server error (" + res.status + "). Please try again.");
      }
      if (!res.ok || !data.ok) {
        throw new Error(data.error || ("Upload failed (" + res.status + ")"));
      }

      clearTimeout(t1); clearTimeout(t2); clearTimeout(t3);
      setUploadProgress(100, "Touchdown — Published live!");
      setTimeout(() => {
        resetUploadUI();
        closeUploadModal();
        showToast("Mini Sonic 921 slate published live!");
        loadSlate();
      }, 650);
    } catch (err) {
      clearTimeout(t1); clearTimeout(t2); clearTimeout(t3);
      resetUploadUI();
      setUploadError(err.message || "Upload failed. Check your PIN and CSV files.");
    }
  }

  initMatrixSplash();
  startCatchAnimation();
  loadSlate();
</script>
</body>
</html>
'''

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
