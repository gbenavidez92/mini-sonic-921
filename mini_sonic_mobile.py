import base64
import datetime
import io
import json
import os
import re
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SLATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "latest_slate.json")
LATEST_CACHE = None


def load_latest_slate():
    global LATEST_CACHE
    if LATEST_CACHE is not None:
        return LATEST_CACHE
    if os.path.exists(SLATE_FILE):
        try:
            with open(SLATE_FILE, "r", encoding="utf-8") as f:
                LATEST_CACHE = json.load(f)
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


def normalize_name(name):
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = re.sub(r"\s+(jr\.?|sr\.?|ii|iii|iv|v)$", "", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def run_mini_sonic_optimizer(files_dict, num_lineups=10, salary_cap=60000):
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

    n = len(players)
    if n < 9:
        raise ValueError("Not enough valid players to build a 9-man FanDuel lineup.")

    pos = players["pos"].values
    sal = players["salary"].values.astype(float)
    ev = players["ev"].values.astype(float)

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

    integrality = np.ones(n, dtype=int)
    bounds = Bounds(0, 1)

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

        sub = players.iloc[chosen].copy()
        pos_order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "D": 4}
        sub["ord"] = sub["pos"].map(pos_order).fillna(5)
        sub = sub.sort_values(["ord", "ev"], ascending=[True, False])

        roster = []
        for _, r in sub.iterrows():
            roster.append({
                "pos": r["pos"],
                "name": r["name"],
                "team": r["team"],
                "opp": r["opp"],
                "salary": int(r["salary"]),
                "proj": round(float(r["proj"]), 2),
                "ev": round(float(r["ev"]), 2),
                "floor": round(float(r["floor"]), 2),
                "ceiling": round(float(r["ceiling"]), 2),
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

    result = {
        "lineups": lineups,
        "player_count": n,
        "updated_at": datetime.datetime.now().strftime("%b %d, %I:%M %p"),
    }
    save_latest_slate(result)
    return result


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
      --bg: #0B0E14;
      --card: #151B26;
      --card2: #1C2433;
      --border: #283347;
      --red: #E50914;
      --red-glow: #FF2E38;
      --text: #F8FAFC;
      --muted: #94A3B8;
      --green: #22C55E;
      --blue: #38BDF8;
      --amber: #F59E0B;
      --purple: #C084FC;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding-bottom: env(safe-area-inset-bottom, 24px);
    }
    /* Matrix Monochrome Splash Screen */
    #matrixSplash {
      position: fixed;
      inset: 0;
      z-index: 9999;
      background: #000000;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      transition: opacity 0.75s ease, visibility 0.75s ease;
      cursor: pointer;
    }
    #matrixSplash.hide {
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
    }
    #matrixCanvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      opacity: 0.24;
    }
    .matrix-text-wrap {
      position: relative;
      z-index: 2;
      max-width: 90%;
      padding: 24px;
      text-align: center;
      background: radial-gradient(circle, rgba(0,0,0,0.88) 0%, rgba(0,0,0,0.45) 75%, transparent 100%);
    }
    #matrixType {
      font-family: "SF Mono", "Courier New", Courier, monospace;
      font-size: clamp(24px, 5vw, 44px);
      font-weight: 700;
      color: #FFFFFF;
      letter-spacing: 1px;
      line-height: 1.35;
      text-shadow: 0 0 18px rgba(255, 255, 255, 0.55);
    }
    .cursor {
      display: inline-block;
      width: 14px;
      height: 1em;
      background: #FFFFFF;
      vertical-align: -0.15em;
      margin-left: 6px;
      animation: blink 0.75s steps(1) infinite;
    }
    @keyframes blink { 50% { opacity: 0; } }
    .skip-hint {
      margin-top: 20px;
      font-family: "SF Mono", "Courier New", monospace;
      font-size: 12px;
      color: rgba(255, 255, 255, 0.45);
      letter-spacing: 2px;
      text-transform: uppercase;
    }

    header {
      position: sticky;
      top: 0;
      z-index: 20;
      background: linear-gradient(180deg, #121722 0%, #0B0E14 100%);
      border-bottom: 2px solid var(--red);
      padding: calc(env(safe-area-inset-top, 12px) + 10px) 16px 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .badge {
      background: var(--red);
      color: #fff;
      font-weight: 900;
      font-size: 11px;
      letter-spacing: 1px;
      padding: 4px 8px;
      border-radius: 6px;
    }
    .title { font-size: 18px; font-weight: 800; }
    .pill {
      font-size: 11px;
      font-weight: 700;
      color: var(--green);
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
    }
    main { padding: 14px; max-width: 820px; margin: 0 auto; }
    .nav-row { display: flex; gap: 8px; margin-bottom: 12px; }
    .nav-btn {
      flex: 1;
      padding: 10px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--card);
      color: var(--muted);
      font-size: 14px;
      font-weight: 800;
      cursor: pointer;
    }
    .nav-btn.active { background: var(--red); border-color: var(--red-glow); color: #fff; }
    .panel {
      background: linear-gradient(180deg, var(--card2) 0%, var(--card) 100%);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      margin-bottom: 14px;
    }
    details summary { cursor: pointer; font-weight: 700; font-size: 14px; color: var(--blue); list-style: none; }
    .upload-label {
      display: block;
      text-align: center;
      border: 2px dashed #3B4A66;
      border-radius: 12px;
      padding: 14px 10px;
      margin-top: 10px;
      background: rgba(11, 14, 20, 0.55);
      cursor: pointer;
    }
    input[type="file"] { display: none; }
    .file-list { margin-top: 8px; font-size: 12px; color: var(--blue); word-break: break-word; }
    .btn {
      width: 100%;
      margin-top: 10px;
      padding: 13px;
      border: none;
      border-radius: 12px;
      background: linear-gradient(90deg, var(--red) 0%, var(--red-glow) 100%);
      color: #fff;
      font-size: 15px;
      font-weight: 800;
      cursor: pointer;
    }
    .btn:disabled { opacity: 0.5; }
    .status { margin-top: 8px; font-size: 13px; color: var(--muted); text-align: center; }
    .tabs { display: flex; gap: 8px; overflow-x: auto; padding-bottom: 8px; margin-bottom: 10px; -webkit-overflow-scrolling: touch; }
    .tab {
      flex: 0 0 auto;
      background: var(--card);
      border: 1px solid var(--border);
      color: var(--muted);
      border-radius: 10px;
      padding: 8px 12px;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
    }
    .tab.active { background: var(--red); border-color: var(--red-glow); color: #fff; }
    .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 14px; }
    .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; }
    .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .kpi-val { font-size: 21px; font-weight: 800; margin-top: 2px; }
    .roster-row {
      display: grid;
      grid-template-columns: 44px 1fr auto;
      align-items: center;
      gap: 10px;
      padding: 10px 0;
      border-bottom: 1px solid rgba(40, 51, 71, 0.7);
    }
    .roster-row:last-child { border-bottom: none; }
    .shared-row {
      background: rgba(245, 158, 11, 0.12);
      border: 1px solid rgba(245, 158, 11, 0.5);
      border-radius: 10px;
      padding: 8px 10px;
      margin-bottom: 6px;
    }
    .pos-tag { text-align: center; font-size: 12px; font-weight: 900; padding: 5px 0; border-radius: 8px; }
    .pos-QB { background: rgba(229, 9, 20, 0.22); color: #FF6B73; }
    .pos-RB { background: rgba(34, 197, 94, 0.2); color: #4ADE80; }
    .pos-WR { background: rgba(56, 189, 248, 0.2); color: #38BDF8; }
    .pos-TE { background: rgba(245, 158, 11, 0.2); color: #FBBF24; }
    .pos-D  { background: rgba(192, 132, 252, 0.2); color: #C084FC; }
    .pname { font-size: 16px; font-weight: 700; }
    .pmeta { font-size: 12px; color: var(--muted); }
    .pnums { text-align: right; }
    .pev { font-size: 15px; font-weight: 800; color: var(--green); }
    .psal { font-size: 12px; color: var(--muted); }
    .chk-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    .chk-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--card);
      border: 1px solid var(--border);
      padding: 8px 12px;
      border-radius: 10px;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
    }
    .chk-pill input { accent-color: var(--red); width: 16px; height: 16px; }
    .shared-chip {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: rgba(245, 158, 11, 0.14);
      border: 1px solid rgba(245, 158, 11, 0.55);
      border-radius: 10px;
      padding: 8px 12px;
      margin-bottom: 6px;
      font-size: 14px;
      font-weight: 700;
    }
    .shared-badge {
      background: var(--amber);
      color: #0B0E14;
      font-size: 11px;
      font-weight: 900;
      padding: 3px 8px;
      border-radius: 6px;
    }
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
      <button class="nav-btn active" id="navStudio" onclick="showView('studio')">Top 10 Lineups</button>
      <button class="nav-btn" id="navCompare" onclick="showView('compare')">Compare Lineups</button>
    </div>

    <div id="studioView">
      <div id="resultsArea" style="display:none;">
        <div class="status" id="updatedMeta" style="margin-bottom:8px; color:#38BDF8; font-weight:700;"></div>
        <div class="tabs" id="lineupTabs"></div>
        <div class="kpis" id="kpiGrid"></div>
        <div class="panel" id="rosterCard"></div>
      </div>

      <div class="panel">
        <details id="uploadDrawer" open>
          <summary>Update / Publish Weekly Slate CSVs (Admin)</summary>
          <label class="upload-label" for="csvInput">
            <strong>Tap to Select Slate CSVs</strong>
            <span style="display:block;font-size:12px;color:#94A3B8;margin-top:4px;">FanDuel Players CSV + FantasyPros Projections</span>
          </label>
          <input id="csvInput" type="file" accept=".csv,text/csv" multiple />
          <div class="file-list" id="fileList"></div>
          <button class="btn" id="runBtn" disabled>RUN & PUBLISH FOR EVERYONE</button>
          <div class="status" id="statusMsg">Upload CSVs once — anyone opening this link will see the saved Top 10 lineups.</div>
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
  </main>

  <script>
    // Matrix Black & White Splash Animation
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
      const chars = "01アイウエオカキクケコ921SONIC";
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

    // App Logic
    const csvInput = document.getElementById("csvInput");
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

    let selectedFiles = [];
    let currentLineups = [];
    let compareSelected = new Set([0, 1]);

    function showView(v) {
      document.getElementById("studioView").style.display = v === "studio" ? "block" : "none";
      document.getElementById("compareView").style.display = v === "compare" ? "block" : "none";
      document.getElementById("navStudio").classList.toggle("active", v === "studio");
      document.getElementById("navCompare").classList.toggle("active", v === "compare");
      if (v === "compare") renderCompare();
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
      renderTabs();
      renderLineup(0);
      renderCompareChecks();
      resultsArea.style.display = "block";
      livePill.textContent = "LIVE";
      updatedMeta.textContent = "Preloaded Slate • Updated " + (data.updated_at || "Recently") + " (" + data.player_count + " players)";
    }

    csvInput.addEventListener("change", () => {
      selectedFiles = Array.from(csvInput.files || []);
      if (selectedFiles.length > 0) {
        fileList.textContent = selectedFiles.map(f => f.name).join(" • ");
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
          body: JSON.stringify({ files: payload })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Optimization failed");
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

    function renderTabs() {
      lineupTabs.innerHTML = "";
      currentLineups.forEach((lu, i) => {
        const b = document.createElement("button");
        b.className = "tab" + (i === 0 ? " active" : "");
        b.textContent = "#" + lu.rank + " • " + lu.total_ev + " EV";
        b.onclick = () => {
          document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
          b.classList.add("active");
          renderLineup(i);
        };
        lineupTabs.appendChild(b);
      });
    }

    function renderLineup(idx) {
      const lu = currentLineups[idx];
      kpiGrid.innerHTML = `
        <div class="kpi"><div class="kpi-label">Total EV</div><div class="kpi-val" style="color:#22C55E;">${lu.total_ev}</div></div>
        <div class="kpi"><div class="kpi-label">Salary Used</div><div class="kpi-val">$${lu.total_salary.toLocaleString()}</div></div>
        <div class="kpi"><div class="kpi-label">Floor</div><div class="kpi-val" style="color:#38BDF8;">${lu.total_floor}</div></div>
        <div class="kpi"><div class="kpi-label">Ceiling</div><div class="kpi-val" style="color:#F59E0B;">${lu.total_ceiling}</div></div>
      `;
      rosterCard.innerHTML = lu.roster.map(p => `
        <div class="roster-row">
          <div class="pos-tag pos-${p.pos}">${p.pos}</div>
          <div>
            <div class="pname">${p.name}</div>
            <div class="pmeta">${p.team} vs ${p.opp} • Proj ${p.proj}</div>
          </div>
          <div class="pnums">
            <div class="pev">${p.ev} EV</div>
            <div class="psal">$${p.salary.toLocaleString()}</div>
          </div>
        </div>
      `).join("");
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
          html += `<div class="shared-chip"><span>${p.pos} • ${nm} (${p.team})</span><span class="shared-badge">${cnt}/${chosen.length} LINEUPS</span></div>`;
        });
      }
      html += `</div>`;

      chosen.forEach(lu => {
        html += `<div class="panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span class="badge" style="font-size:13px;">LINEUP #${lu.rank}</span>
            <span style="font-weight:800;color:#22C55E;">${lu.total_ev} EV • $${lu.total_salary.toLocaleString()}</span>
          </div>`;
        lu.roster.forEach(p => {
          const isSh = counts[p.name] >= 2;
          html += `<div class="roster-row ${isSh ? 'shared-row' : ''}">
            <div class="pos-tag pos-${p.pos}">${p.pos}</div>
            <div>
              <div class="pname">${p.name}${isSh ? ' ★' : ''}</div>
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
                self._send(200, "application/json", json.dumps(latest).encode("utf-8"))
            else:
                self._send(404, "application/json", b'{"error":"No slate published yet"}')
        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self):
        if self.path != "/api/optimize":
            self._send(404, "application/json", b'{"error":"Not Found"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            files_b64 = body.get("files", {})
            files_bytes = {k: base64.b64decode(v) for k, v in files_b64.items()}
            result = run_mini_sonic_optimizer(files_bytes)
            self._send(200, "application/json", json.dumps(result).encode("utf-8"))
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
    print("  MINI SONIC 921 - Mobile & Shared Studio is LIVE!")
    print(f"  Local Wi-Fi: http://{ip}:{port}")
    print(f"  This PC:     http://localhost:{port}")
    print("=" * 56)
    server = ThreadingHTTPServer(("0.0.0.0", port), MiniSonicHandler)
    server.serve_forever()
