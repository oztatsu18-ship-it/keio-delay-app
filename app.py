"""
京王線 午前中特化 遅延確率・遅延分数予測 Webアプリ (Streamlit版)
"""

from __future__ import annotations

import datetime as dt
import io
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="京王線 午前中 遅延予測",
    page_icon="🚃",
    layout="wide",
)

# ==========================================
# 0. 定数・監視URL定義
# ==========================================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en-US;q=0.8,en;q=0.6",
}

CORRIDOR_POINTS = {
    "新宿": (35.6909, 139.7003),
    "調布": (35.6518, 139.5446),
    "京王八王子": (35.6556, 139.3389),
}

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CABINET_HOLIDAY_CSV_URL = "https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv"
JMA_TOKYO_WARNING_URL = "https://www.jma.go.jp/bosai/warning/data/warning/130000.json"

KEIO_OFFICIAL_URL = "https://www.keio.co.jp/unkou/unkou_pc.html"
KEIO_TRAIN_TOP_URL = "https://www.keio.co.jp/train/"
KEIO_DELAY_CERT_URLS = [
    "https://www.keio.co.jp/train/delay/",
    "https://www.keio.co.jp/train/delay/log.html",
]
EKITAN_KEIO_URL = "https://ekitan.com/transit/train-status/line/8801"
JORUDAN_KEIO_URL = "https://www.jorudan.co.jp/unk/detail/%E4%BA%AC%E7%8E%8B%E7%B7%9A/"
YAHOO_KEIO_URL = "https://transit.yahoo.co.jp/diainfo/102/0"
YAHOO_KANTO_URL = "https://transit.yahoo.co.jp/diainfo/area/4"

JMA_WARNING_CODES = {
    "32": ("暴風雪特別警報", 2.4, 35.0),
    "33": ("大雨特別警報", 2.4, 35.0),
    "35": ("暴風特別警報", 2.4, 35.0),
    "36": ("大雪特別警報", 2.4, 35.0),
    "02": ("暴風雪警報", 1.7, 25.0),
    "03": ("大雨警報", 1.4, 18.0),
    "04": ("洪水警報", 1.1, 15.0),
    "05": ("暴風警報", 1.7, 25.0),
    "06": ("大雪警報", 1.8, 30.0),
    "10": ("大雨注意報", 0.45, 5.0),
    "12": ("大雪注意報", 0.85, 12.0),
    "13": ("風雪注意報", 0.55, 8.0),
    "14": ("雷注意報", 0.35, 5.0),
    "15": ("強風注意報", 0.55, 8.0),
    "18": ("洪水注意報", 0.30, 4.0),
    "23": ("低温注意報", 0.20, 3.0),
}

WEEKDAY_MORNING_BASE_PROB = {
    5: 0.04, 6: 0.08, 7: 0.18, 8: 0.28, 9: 0.22, 10: 0.13, 11: 0.09,
}
HOLIDAY_MORNING_BASE_PROB = {
    5: 0.02, 6: 0.03, 7: 0.05, 8: 0.07, 9: 0.09, 10: 0.10, 11: 0.09,
}
WEEKDAY_MORNING_COND_MIN = {
    5: 5.0, 6: 6.0, 7: 8.5, 8: 11.0, 9: 10.0, 10: 8.0, 11: 7.0,
}
HOLIDAY_MORNING_COND_MIN = {
    5: 5.0, 6: 5.0, 7: 6.0, 8: 6.5, 9: 7.0, 10: 7.5, 11: 7.5,
}


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _clean_soup_text(soup: BeautifulSoup) -> str:
    clone = BeautifulSoup(str(soup), "html.parser")
    for tag in clone(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()
    return re.sub(r"\s+", " ", clone.get_text(" ")).strip()


def _extract_delay_minutes(text: str) -> int:
    cleaned = re.sub(r"おおむね\s*\d+\s*分以上の遅れ[^。]*", "", text)
    cleaned = re.sub(r"\d+\s*分以上の遅れが発生した場合[^。]*", "", cleaned)
    mins = [int(m) for m in re.findall(r"(?:最大|約)?\s*(\d{1,2})\s*分", cleaned)]
    mins = [m for m in mins if 5 <= m <= 90]
    return max(mins) if mins else 0


def _classify_status_strict(text: str) -> dict[str, Any]:
    t = re.sub(r"\s+", " ", text).strip()
    if not t:
        return {"ok": False, "severity": 0, "est_delay_min": 0.0, "status": "解析不能(空テキスト)", "half_life_h": 1.5, "detail": ""}

    if any(k in t for k in ["EEA", "United Kingdom", "Access Denied", "403 Forbidden", "ご利用いただけません"]):
        return {"ok": False, "severity": 0, "est_delay_min": 0.0, "status": "アクセス制限/ブロック", "half_life_h": 1.5, "detail": t[:100]}

    found_min = _extract_delay_minutes(t)

    if any(k in t for k in ["運転見合わせ", "運転を見合わせ", "運転を見合せて", "全線で運休", "一部区間で運転を見合わせ"]):
        heavy = any(k in t for k in ["人身事故", "車両故障", "信号", "停電", "架線", "沿線火災", "倒木"])
        est_min = float(max(found_min, 50 if heavy else 35))
        return {
            "ok": True, "severity": 3, "est_delay_min": est_min,
            "status": "運転見合わせ", "half_life_h": 2.8 if heavy else 2.2, "detail": t[:150],
        }

    delay_words = [
        "列車遅延", "遅れが出て", "遅れが発生", "遅れています", "大幅な遅れ",
        "ダイヤが乱れ", "ダイヤ乱れ", "運転再開", "一部運休", "直通運転中止",
        "直通運転を中止", "振替輸送を実施", "遅れや運休",
    ]
    if any(k in t for k in delay_words):
        heavy = any(k in t for k in ["人身事故", "車両点検", "車両故障", "信号", "踏切", "安全確認", "大幅"])
        est_min = float(found_min) if found_min > 0 else (25.0 if heavy else 15.0)
        sev = 3 if est_min >= 30 else 2
        hl = 2.4 if (heavy or est_min >= 25) else 1.6
        label = f"遅延/乱れ(約{int(est_min)}分)" if found_min > 0 else ("運転再開・ダイヤ乱れ" if "運転再開" in t else "遅延・ダイヤ乱れ")
        return {"ok": True, "severity": sev, "est_delay_min": est_min, "status": label, "half_life_h": hl, "detail": t[:150]}

    normal_words = [
        "平常通り運転しています", "平常どおり運転しています", "平常運転",
        "現在、運休・遅延に関する情報はありません", "運行情報はありません",
        "事故・遅延情報はありません", "平常通り運行",
    ]
    if any(k in t for k in normal_words):
        return {"ok": True, "severity": 0, "est_delay_min": 0.0, "status": "平常運転", "half_life_h": 1.0, "detail": t[:120]}

    return {"ok": False, "severity": 0, "est_delay_min": 0.0, "status": "解析不能(要確認)", "half_life_h": 1.5, "detail": t[:120]}


# ==========================================
# 1. 外部データ取得（5分間キャッシュ）
# ==========================================

def fetch_source_keio_official() -> dict[str, Any]:
    try:
        r = requests.get(KEIO_OFFICIAL_URL, headers=HEADERS, timeout=10)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        body = _clean_soup_text(BeautifulSoup(r.text, "html.parser"))

        m = re.search(r"現在の運行情報(.*?)(?:遅延証明書|振替輸送|よくあるご質問|English|$)", body)
        segment = m.group(1) if m else body
        segment = re.sub(r"列車におおむね15分以上の遅れが発生した場合[^。]*。", "", segment)
        segment = re.sub(r"日本語\s*English\s*中文\s*한국어", "", segment).strip()

        if "京王線は平常通り" in segment and "井の頭線" in segment:
            return {"source": "京王公式", "ok": True, "severity": 0, "est_delay_min": 0.0, "status": "平常運転(京王線)", "half_life_h": 1.0, "detail": segment[:140]}

        res = _classify_status_strict(segment)
        if res["ok"]:
            res["source"] = "京王公式"
            return res
    except Exception as e:
        err_msg = str(e)
    else:
        err_msg = "本文抽出失敗"

    try:
        r2 = requests.get(KEIO_TRAIN_TOP_URL, headers=HEADERS, timeout=10)
        r2.raise_for_status()
        r2.encoding = r2.apparent_encoding or "utf-8"
        text2 = re.sub(r"\s+", " ", BeautifulSoup(r2.text, "html.parser").get_text(" "))
        m2 = re.search(r"\[\d{1,2}:\d{2}\][^\n]{5,120}", text2)
        if m2:
            res2 = _classify_status_strict(m2.group(0))
            res2["source"] = "京王公式(/train)"
            return res2
    except Exception as e2:
        err_msg = f"{err_msg} / {e2}"

    return {"source": "京王公式", "ok": False, "severity": 0, "est_delay_min": 0.0, "status": f"取得失敗({err_msg[:40]})", "half_life_h": 1.0, "detail": ""}


def fetch_source_ekitan() -> dict[str, Any]:
    try:
        r = requests.get(EKITAN_KEIO_URL, headers=HEADERS, timeout=10)
        r.raise_for_status()
        body = _clean_soup_text(BeautifulSoup(r.text, "html.parser"))
        m = re.search(r"京王線（新宿.{0,10}京王八王子）の運行情報(.*?)(?:この路線を登録|周辺|関連|$)", body)
        segment = m.group(1).strip() if m else body[:400]
        res = _classify_status_strict(segment)
        res["source"] = "駅探"
        return res
    except Exception as e:
        return {"source": "駅探", "ok": False, "severity": 0, "est_delay_min": 0.0, "status": f"取得失敗({str(e)[:40]})", "half_life_h": 1.0, "detail": ""}


def fetch_source_jorudan() -> dict[str, Any]:
    try:
        r = requests.get(JORUDAN_KEIO_URL, headers=HEADERS, timeout=10)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        body = _clean_soup_text(BeautifulSoup(r.text, "html.parser"))

        m_unk = re.search(r"運行情報(.*?)(?:迂回経路|投稿情報|ジョルダンライブ|$)", body)
        unk_seg = m_unk.group(1).strip() if m_unk else body[:350]
        res = _classify_status_strict(unk_seg)

        crowd_hits, crowd_min, crowd_note = 0, 0, ""
        if "現在、投稿情報はありません" not in body:
            m_live = re.search(r"(?:投稿情報|ジョルダンライブ)(.*?)(?:過去の運行情報|関連路線|利用規約|$)", body)
            live_seg = m_live.group(1).strip() if m_live else ""
            hit_words = re.findall(r"(?:遅延|遅れ|止ま|運転見合わせ|見合わせ|人身|車両点検|急病人|ノロノロ|満員|詰まっ)", live_seg)
            crowd_hits = len(hit_words)
            crowd_min = _extract_delay_minutes(live_seg)
            if crowd_hits >= 1:
                crowd_note = f"乗客投稿検知({crowd_hits}語): {live_seg[:80]}"

        if crowd_hits >= 3 and res["severity"] < 2:
            res.update({"ok": True, "severity": 2, "est_delay_min": float(max(crowd_min, 15)), "status": f"乗客投稿で遅延急増検知({crowd_hits}件)", "half_life_h": 1.6, "detail": crowd_note})
        elif crowd_hits >= 1 and res["severity"] < 1:
            res.update({"ok": True, "severity": 1, "est_delay_min": float(max(crowd_min, 8)), "status": "乗客投稿で小遅延/混雑検知", "half_life_h": 1.2, "detail": crowd_note})
        elif crowd_note:
            res["detail"] = f"{res['detail']} | {crowd_note}"

        res["source"] = "ジョルダン(+ライブ投稿)"
        return res
    except Exception as e:
        return {"source": "ジョルダン(+ライブ投稿)", "ok": False, "severity": 0, "est_delay_min": 0.0, "status": f"取得失敗({str(e)[:40]})", "half_life_h": 1.0, "detail": ""}


def fetch_source_yahoo() -> dict[str, Any]:
    out: dict[str, Any] = {
        "main": {"source": "Yahoo!路線情報", "ok": False, "severity": 0, "est_delay_min": 0.0, "status": "未取得", "half_life_h": 1.5, "detail": ""},
        "today_history": False,
        "connected_issues": [],
        "parallel_issues": [],
    }
    try:
        r = requests.get(YAHOO_KEIO_URL, headers=HEADERS, timeout=10)
        if r.status_code in (403, 451):
            out["main"]["status"] = f"HTTP {r.status_code} ブロック(海外IP)"
            return out
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        if "EEA" in soup.get_text(" ", strip=True) or "United Kingdom" in soup.get_text(" ", strip=True):
            out["main"]["status"] = "Yahoo!海外IP制限"
            return out

        status_box = soup.find(id="mdServiceStatus")
        if status_box:
            res = _classify_status_strict(status_box.get_text(" ", strip=True))
        else:
            body = _clean_soup_text(soup)
            m = re.search(r"京王線(.*?)(?:運行情報履歴|路線図|時刻表|$)", body)
            res = _classify_status_strict(m.group(1) if m else "")
        res["source"] = "Yahoo!路線情報"
        out["main"] = res

        now_jst = dt.datetime.now(dt.timezone(dt.timedelta(hours=9)))
        today_tokens = [f"{now_jst.month}月{now_jst.day}日", f"{now_jst.month:02d}月{now_jst.day:02d}日"]
        hist_box = soup.find(id="mdServiceHistory")
        if hist_box:
            ht = hist_box.get_text(" ", strip=True)
            if any(tok in ht for tok in today_tokens) and any(k in ht for k in ["遅延", "見合わせ", "乱れ", "遅れ"]):
                out["today_history"] = True
    except Exception as e:
        out["main"]["status"] = f"取得失敗({str(e)[:40]})"

    connected_targets = ["京王相模原線", "京王高尾線", "京王新線", "都営新宿線"]
    parallel_targets = ["中央線(快速)", "中央・総武各駅停車", "小田急小田原線"]
    try:
        r2 = requests.get(YAHOO_KANTO_URL, headers=HEADERS, timeout=10)
        if r2.status_code == 200 and "EEA" not in r2.text:
            soup2 = BeautifulSoup(r2.text, "html.parser")
            for tr in soup2.find_all("tr"):
                row_txt = re.sub(r"\s+", " ", tr.get_text(" ", strip=True))
                if not row_txt or "平常運転" in row_txt:
                    continue
                for name in connected_targets:
                    if name in row_txt:
                        info = _classify_status_strict(row_txt)
                        if info["severity"] > 0:
                            out["connected_issues"].append((name, info["status"], info["severity"]))
                for name in parallel_targets:
                    if name in row_txt:
                        info = _classify_status_strict(row_txt)
                        if info["severity"] > 0:
                            out["parallel_issues"].append((name, info["status"], info["severity"]))
                if "京王線" in row_txt and not any(x in row_txt for x in ["相模原", "高尾", "井の頭"]):
                    info = _classify_status_strict(row_txt)
                    if info["severity"] > out["main"]["severity"]:
                        info["source"] = "Yahoo!路線情報(一覧)"
                        out["main"] = info
    except Exception:
        pass
    return out


def _parse_delay_cert_html(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    rows_out: list[dict[str, Any]] = []
    current_date: dt.date | None = None
    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        if not cells:
            continue
        joined = " ".join(cells)
        dm = re.search(r"(202\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", joined)
        if dm:
            current_date = dt.date(int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
        if current_date is None:
            continue

        band = None
        if "初電" in joined:
            band = "morning"
        elif "10：00" in joined or "10:00" in joined:
            band = "daytime"
        elif "17：00" in joined or "17:00" in joined:
            band = "evening"
        if band is None:
            continue

        time_idx = next((i for i, c in enumerate(cells) if any(k in c for k in ["初電", "10：00", "10:00", "17：00", "17:00"])), -1)
        keio_cells = cells[time_idx + 1 : time_idx + 3] if time_idx >= 0 else cells
        mins = [int(x) for x in re.findall(r"(\d+)\s*分", " ".join(keio_cells))]
        max_min = max(mins) if mins else 0
        rows_out.append({"date": current_date, "band": band, "max_delay_min": max_min, "is_delayed": int(max_min >= 5)})
    return rows_out


def fetch_keio_delay_certificates() -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    js_only_notice = False
    for url in KEIO_DELAY_CERT_URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                continue
            r.encoding = r.apparent_encoding or "utf-8"
            parsed = _parse_delay_cert_html(r.text)
            if parsed:
                all_rows.extend(parsed)
                continue
            if "JavaScriptを使用しています" in r.text:
                js_only_notice = True
        except Exception:
            pass

    if not all_rows:
        return {
            "ok": False, "history_df": pd.DataFrame(), "today_max_delay_min": 0,
            "source_status": {
                "source": "京王遅延証明書", "ok": False, "severity": 0, "est_delay_min": 0.0,
                "status": "JS動的生成(構造モデル使用)" if js_only_notice else "取得不可",
                "half_life_h": 1.0, "detail": "",
            },
        }

    hist_df = pd.DataFrame(all_rows).drop_duplicates(subset=["date", "band"], keep="first")
    today_jst = pd.Timestamp.now(tz="Asia/Tokyo").date()
    today_am = hist_df[(hist_df["date"] == today_jst) & (hist_df["band"] == "morning")]
    today_max = int(today_am["max_delay_min"].max()) if not today_am.empty else 0
    sev = 2 if today_max >= 15 else (1 if today_max >= 5 else 0)
    st_label = f"本日午前すでに{today_max}分遅延証明書あり" if today_max >= 5 else f"本日午前掲載なし(過去{len(hist_df)}枠取得)"

    return {
        "ok": True, "history_df": hist_df, "today_max_delay_min": today_max,
        "source_status": {
            "source": "京王遅延証明書", "ok": True, "severity": sev, "est_delay_min": float(today_max),
            "status": st_label, "half_life_h": 1.6 if today_max >= 15 else 1.1,
            "detail": f"過去午前枠の実測遅延発生率 {(hist_df[hist_df['band']=='morning']['is_delayed'].mean()*100):.1f}%",
        },
    }


def fetch_jma_tokyo_warnings() -> dict[str, Any]:
    active: dict[str, tuple[float, float]] = {}
    try:
        resp = requests.get(JMA_TOKYO_WARNING_URL, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        for area_type in resp.json().get("areaTypes", []):
            for area in area_type.get("areas", []):
                code = str(area.get("code", ""))
                if not code.startswith(("131", "132", "13001")):
                    continue
                for w in area.get("warnings", []):
                    w_code = str(w.get("code", "")).zfill(2)
                    if w.get("status", "") in ("発表", "継続") and w_code in JMA_WARNING_CODES:
                        label, weight, add_min = JMA_WARNING_CODES[w_code]
                        prev = active.get(label, (0.0, 0.0))
                        active[label] = (max(prev[0], weight), max(prev[1], add_min))
    except Exception:
        return {"ok": False, "warnings": {}, "total_weight": 0.0, "add_delay_min": 0.0}
    return {
        "ok": True, "warnings": active,
        "total_weight": min(sum(v[0] for v in active.values()), 2.2),
        "add_delay_min": min(sum(v[1] for v in active.values()), 35.0),
    }


def fetch_jp_holidays() -> set[dt.date]:
    try:
        resp = requests.get(CABINET_HOLIDAY_CSV_URL, timeout=10)
        resp.raise_for_status()
        text = resp.content.decode("cp932", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        return set(pd.to_datetime(df.iloc[:, 0], errors="coerce").dropna().dt.date)
    except Exception:
        return set()


def fetch_corridor_weather(past_days: int = 31, forecast_days: int = 7) -> pd.DataFrame:
    hourly_vars = [
        "temperature_2m", "precipitation", "precipitation_probability",
        "snowfall", "wind_speed_10m", "wind_gusts_10m", "weather_code",
    ]
    dfs = []
    for _, (lat, lon) in CORRIDOR_POINTS.items():
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": ",".join(hourly_vars),
            "wind_speed_unit": "ms", "timezone": "Asia/Tokyo",
            "past_days": past_days, "forecast_days": forecast_days,
        }
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=20)
        resp.raise_for_status()
        d = pd.DataFrame(resp.json()["hourly"])
        d["timestamp"] = pd.to_datetime(d["time"])
        d = d.drop(columns=["time"]).set_index("timestamp")
        dfs.append(d)

    merged = pd.DataFrame(index=dfs[0].index)
    merged["precipitation_mm"] = pd.concat([d["precipitation"] for d in dfs], axis=1).max(axis=1).fillna(0.0)
    merged["precip_prob"] = pd.concat([d["precipitation_probability"] for d in dfs], axis=1).max(axis=1).fillna(0.0)
    merged["snowfall_cm"] = pd.concat([d["snowfall"] for d in dfs], axis=1).max(axis=1).fillna(0.0)
    merged["wind_speed_ms"] = pd.concat([d["wind_speed_10m"] for d in dfs], axis=1).max(axis=1).fillna(0.0)
    merged["wind_gust_ms"] = pd.concat([d["wind_gusts_10m"] for d in dfs], axis=1).max(axis=1).fillna(0.0)
    merged["min_temp_c"] = pd.concat([d["temperature_2m"] for d in dfs], axis=1).min(axis=1).fillna(15.0)
    merged["is_thunder"] = pd.concat([d["weather_code"].isin([95, 96, 99]).astype(int) for d in dfs], axis=1).max(axis=1).fillna(0).astype(int)
    merged["precip_past_3h"] = merged["precipitation_mm"].rolling(window=3, min_periods=1).sum()
    return merged.reset_index()


@st.cache_data(ttl=300, show_spinner=False)
def load_all_live_data() -> dict[str, Any]:
    """外部ソースを一括取得し、5分間キャッシュする。"""
    now_jst = pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
    s_keio = fetch_source_keio_official()
    s_ekitan = fetch_source_ekitan()
    s_jorudan = fetch_source_jorudan()
    yahoo_bundle = fetch_source_yahoo()
    cert_bundle = fetch_keio_delay_certificates()
    jma_warn = fetch_jma_tokyo_warnings()
    holidays = fetch_jp_holidays()
    weather_df = fetch_corridor_weather(past_days=31, forecast_days=7)
    return {
        "fetched_at": now_jst,
        "sources": [s_keio, s_ekitan, s_jorudan, yahoo_bundle["main"], cert_bundle["source_status"]],
        "yahoo_bundle": yahoo_bundle,
        "cert_bundle": cert_bundle,
        "jma_warn": jma_warn,
        "holidays": holidays,
        "weather_df": weather_df,
    }


# ==========================================
# 2. モデル計算ロジック
# ==========================================

def fit_morning_calibrator(cert_hist: pd.DataFrame, weather_df: pd.DataFrame, holidays: set[dt.date]) -> dict[str, Any]:
    if cert_hist.empty:
        return {"fitted": False, "pipeline": None, "median_delay_min": None, "summary": "過去証明書データ未取得のため構造モデルを使用"}
    am_hist = cert_hist[cert_hist["band"] == "morning"].copy()
    if len(am_hist) < 12 or am_hist["is_delayed"].nunique() < 2:
        return {"fitted": False, "pipeline": None, "median_delay_min": None, "summary": "過去午前データ不足のため構造モデルを使用"}

    w = weather_df[weather_df["timestamp"].dt.hour.between(5, 10)].copy()
    w["date"] = w["timestamp"].dt.date
    am_weather = w.groupby("date", as_index=False).agg(
        max_rain=("precipitation_mm", "max"),
        sum_rain=("precipitation_mm", "sum"),
        max_gust=("wind_gust_ms", "max"),
        min_temp=("min_temp_c", "min"),
    )
    m = am_hist.merge(am_weather, on="date", how="inner")
    if len(m) < 12 or m["is_delayed"].nunique() < 2:
        return {"fitted": False, "pipeline": None, "median_delay_min": None, "summary": "突合データ不足のため構造モデルを使用"}

    m["dow"] = pd.to_datetime(m["date"]).dt.dayofweek
    m["is_weekday"] = (~((m["dow"] >= 5) | m["date"].isin(holidays))).astype(int)
    cols = ["is_weekday", "max_rain", "sum_rain", "max_gust", "min_temp"]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42))])
    pipe.fit(m[cols], m["is_delayed"].astype(int))

    delayed_mins = m.loc[m["is_delayed"] == 1, "max_delay_min"]
    med_min = float(delayed_mins.median()) if not delayed_mins.empty else None
    rate = m["is_delayed"].mean() * 100
    return {
        "fitted": True, "pipeline": pipe, "median_delay_min": med_min,
        "summary": f"過去午前 {len(m)}日分（朝枠発生率 {rate:.1f}% / 遅延時中央値 {med_min:.0f}分）で1時間換算ML補正済み",
    }


def format_delay_range(p_delay: float, cond_min: float, rt_min: float) -> tuple[float, str]:
    if rt_min >= 5.0:
        low = max(5, int(round(rt_min * 0.7 / 5.0) * 5))
        high = max(low + 5, int(math.ceil(rt_min * 1.25 / 5.0) * 5))
        return (float(high), "40分以上（大幅乱れ）") if low >= 40 else (float(high), f"約{low}〜{high}分")

    expected = p_delay * cond_min
    if p_delay < 0.15:
        return round(max(expected, 1.0), 1), "0分（ほぼ定刻）"
    if p_delay < 0.30:
        hi = max(5, int(round(min(cond_min, 10.0) / 5.0) * 5))
        return float(hi), f"0〜{hi}分"
    if p_delay < 0.50:
        lo = 5 if cond_min >= 10 else 0
        hi = max(10, int(math.ceil(cond_min * 1.15 / 5.0) * 5))
        return float(hi), f"{lo}〜{hi}分"

    lo = max(5, int(round(cond_min * 0.65 / 5.0) * 5))
    hi = max(lo + 5, int(math.ceil(cond_min * 1.35 / 5.0) * 5))
    return (float(hi), "40分以上") if lo >= 40 else (float(hi), f"{lo}〜{hi}分")


def compute_morning_forecast(
    weather_df: pd.DataFrame,
    holidays: set[dt.date],
    sources: list[dict[str, Any]],
    yahoo_bundle: dict[str, Any],
    jma_warn: dict[str, Any],
    calibrator: dict[str, Any],
    now_jst: pd.Timestamp,
    manual_delay_min: int = 0,
) -> pd.DataFrame:
    df = weather_df.copy().reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["dow"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["hours_from_now"] = (df["timestamp"] - now_jst).dt.total_seconds() / 3600.0
    df["is_weekday"] = (~((df["dow"] >= 5) | df["date"].isin(holidays))).astype(int)
    df = df[df["hour"].between(5, 11)].reset_index(drop=True)

    detected_sources = [s for s in sources if s["severity"] > 0]
    main_sev = max((s["severity"] for s in detected_sources), default=0)
    main_half_life = max((s["half_life_h"] for s in detected_sources), default=1.5)
    rt_init_min = max((float(s.get("est_delay_min", 0.0)) for s in detected_sources), default=0.0)
    detected_names = [f"{s['source']}:{s['status']}" for s in detected_sources]

    if manual_delay_min >= 5:
        rt_init_min = max(rt_init_min, float(manual_delay_min))
        if manual_delay_min >= 30:
            main_sev, main_half_life = max(main_sev, 3), max(main_half_life, 2.5)
        elif manual_delay_min >= 12:
            main_sev, main_half_life = max(main_sev, 2), max(main_half_life, 1.8)
        else:
            main_sev, main_half_life = max(main_sev, 1), max(main_half_life, 1.2)
        detected_names.append(f"手動指定:{manual_delay_min}分遅れ")

    connected_sev = max((x[2] for x in yahoo_bundle["connected_issues"]), default=0)
    parallel_sev = max((x[2] for x in yahoo_bundle["parallel_issues"]), default=0)
    today_history = bool(yahoo_bundle["today_history"])

    ml_hourly_probs = None
    if calibrator["fitted"]:
        X_ml = pd.DataFrame({
            "is_weekday": df["is_weekday"],
            "max_rain": df["precipitation_mm"],
            "sum_rain": df["precip_past_3h"],
            "max_gust": df["wind_gust_ms"],
            "min_temp": df["min_temp_c"],
        })
        p_band = np.clip(calibrator["pipeline"].predict_proba(X_ml)[:, 1], 0.01, 0.95)
        ml_hourly_probs = 1.0 - np.power(1.0 - p_band, 1.0 / 4.5)

    base_probs, final_probs, major_probs = [], [], []
    est_max_mins, delay_ranges, factors_list = [], [], []

    for pos, row in enumerate(df.itertuples(index=False)):
        h, is_wd, dow, month, dt_h = int(row.hour), int(row.is_weekday), int(row.dow), int(row.month), float(row.hours_from_now)
        p0 = WEEKDAY_MORNING_BASE_PROB[h] if is_wd else HOLIDAY_MORNING_BASE_PROB[h]
        cond_min = WEEKDAY_MORNING_COND_MIN[h] if is_wd else HOLIDAY_MORNING_COND_MIN[h]
        if calibrator["median_delay_min"] is not None and is_wd and h in (7, 8, 9):
            cond_min = 0.65 * cond_min + 0.35 * float(calibrator["median_delay_min"])

        base_logit = logit(p0)
        reasons: list[tuple[float, str]] = []

        if is_wd and h in (7, 8, 9):
            reasons.append((0.60, "朝ラッシュ高密度ダイヤ"))
        elif is_wd and h == 10:
            reasons.append((0.30, "朝ラッシュ後の回復帯"))
        if is_wd and dow == 0 and h in (7, 8, 9):
            base_logit += 0.25
            cond_min += 2.0
            reasons.append((0.25, "月曜朝の集中"))
        if is_wd and month in (4, 6, 12) and h in (7, 8, 9):
            base_logit += 0.12
            cond_min += 1.0

        rain, rain_3h, p_prob = float(row.precipitation_mm), float(row.precip_past_3h), float(row.precip_prob)
        snow, wind, gust, temp, thunder = float(row.snowfall_cm), float(row.wind_speed_ms), float(row.wind_gust_ms), float(row.min_temp_c), int(row.is_thunder)

        if rain >= 0.5 or p_prob >= 70:
            w = 0.65 + min(rain, 15.0) * 0.10
            base_logit += w
            cond_min += 4.5 + min(rain, 15.0) * 0.9
            reasons.append((w, f"雨天・乗降増(最大{rain:.1f}mm/h)"))
        elif rain_3h >= 1.5:
            base_logit += 0.30
            cond_min += 2.5
            reasons.append((0.30, f"直前の降雨余波(3h計{rain_3h:.1f}mm)"))

        if snow >= 0.2:
            w = 1.25 + min(snow, 5.0) * 0.55
            base_logit += w
            cond_min += 15.0 + min(snow, 5.0) * 6.0
            reasons.append((w, f"降雪リスク({snow:.1f}cm/h)"))

        if gust >= 15.0 or wind >= 10.0:
            w = 0.85 + max(0.0, gust - 15.0) * 0.08
            base_logit += w
            cond_min += 10.0 + max(0.0, gust - 15.0) * 1.5
            reasons.append((w, f"強風・突風(最大{gust:.1f}m/s)"))
        elif gust >= 11.0:
            base_logit += 0.25
            cond_min += 3.0
            reasons.append((0.25, f"やや強い突風({gust:.1f}m/s)"))

        if thunder == 1:
            base_logit += 0.85
            cond_min += 12.0
            reasons.append((0.85, "沿線雷雨・落雷警戒"))
        if temp <= 0.5:
            base_logit += 0.25
            cond_min += 3.0
            reasons.append((0.25, f"八王子側氷点下級({temp:.1f}℃)"))

        if jma_warn["total_weight"] > 0 and -1.0 <= dt_h <= 8.0:
            dec_j = math.exp(-max(0.0, dt_h) / 5.0)
            w_jma = jma_warn["total_weight"] * dec_j
            base_logit += w_jma
            cond_min += jma_warn["add_delay_min"] * dec_j
            reasons.append((w_jma, f"気象庁:{next(iter(jma_warn['warnings'].keys()))}"))

        p_struct = float(sigmoid(base_logit))
        p_base = (0.70 * p_struct + 0.30 * float(ml_hourly_probs[pos])) if ml_hourly_probs is not None else p_struct
        base_probs.append(p_base)

        rt_boost, p_floor, rt_rem_min = 0.0, 0.0, 0.0
        top_src_name = detected_names[0] if detected_names else "リアルタイム異常"

        if dt_h >= -1.0:
            elapsed = max(0.0, dt_h)
            if main_sev >= 1:
                decay = math.exp(-elapsed / main_half_life)
                rt_rem_min = rt_init_min * decay
                if main_sev == 3:
                    rt_boost, p_floor = rt_boost + 4.6 * decay, max(p_floor, 0.96 * decay)
                elif main_sev == 2:
                    rt_boost, p_floor = rt_boost + 3.4 * decay, max(p_floor, 0.90 * decay)
                else:
                    rt_boost, p_floor = rt_boost + 2.0 * decay, max(p_floor, 0.72 * decay)
                if decay >= 0.25:
                    reasons.append((4.6 * decay, f"【実測検知】{top_src_name}"))
            elif today_history and elapsed <= 2.0:
                decay = math.exp(-elapsed / 1.3)
                rt_boost += 0.9 * decay
                cond_min += 4.0 * decay
                reasons.append((0.9 * decay, "本日直近に遅延履歴あり"))

            if connected_sev > 0 and elapsed <= 3.5:
                dc = math.exp(-elapsed / 1.6)
                wc = (1.5 if connected_sev >= 2 else 0.8) * dc
                rt_boost += wc
                cond_min += (10.0 if connected_sev >= 2 else 5.0) * dc
                if dc >= 0.3:
                    names = "・".join(x[0] for x in yahoo_bundle["connected_issues"][:2])
                    reasons.append((wc, f"直通/支線異常({names})"))

            if parallel_sev >= 2 and elapsed <= 3.0:
                dp = math.exp(-elapsed / 1.5)
                wp = (1.1 if parallel_sev == 3 else 0.6) * dp
                rt_boost += wp
                cond_min += (8.0 if parallel_sev == 3 else 4.0) * dp
                if dp >= 0.3:
                    names = "・".join(x[0] for x in yahoo_bundle["parallel_issues"][:2])
                    reasons.append((wp, f"並走路線異常・振替流入({names})"))

        p_final = min(max(float(sigmoid(logit(p_base) + rt_boost)), p_floor), 0.98)
        final_probs.append(p_final)

        eff_min = max(cond_min, rt_rem_min)
        if rt_rem_min >= 15.0:
            p_major = min(p_final * 0.92, 0.95)
        else:
            p_major = min(p_final * float(sigmoid((eff_min - 14.0) / 4.5)), p_final * 0.90)
        major_probs.append(p_major)

        max_m, rng_str = format_delay_range(p_final, cond_min, rt_rem_min)
        est_max_mins.append(max_m)
        delay_ranges.append(rng_str)

        reasons.sort(key=lambda x: x[0], reverse=True)
        factors_list.append(" / ".join(r[1] for r in reasons[:3]) if reasons else "平常見込み")

    df["base_prob"] = base_probs
    df["delay_prob"] = final_probs
    df["major_delay_prob"] = major_probs
    df["est_max_min"] = est_max_mins
    df["delay_range"] = delay_ranges
    df["top_factors"] = factors_list
    return df


def risk_level(prob: float, major_prob: float) -> str:
    if prob >= 0.70 or major_prob >= 0.45:
        return "極高 (遅延中/要注意)"
    if prob >= 0.45 or major_prob >= 0.25:
        return "高 (警戒)"
    if prob >= 0.22:
        return "中 (小遅延注意)"
    return "低 (平常寄り)"


def build_plotly_figure(display_df: pd.DataFrame) -> go.Figure:
    labels = display_df["timestamp"].dt.strftime("%m/%d(%a) %H:00")
    p5_pct = (display_df["delay_prob"] * 100).round(1)
    p15_pct = (display_df["major_delay_prob"] * 100).round(1)
    est_min = display_df["est_max_min"].round(1)
    rain_mm = display_df["precipitation_mm"].round(1)
    max_rain = max(5.0, float(rain_mm.max()) * 1.3)
    max_min_axis = max(25.0, float(est_min.max()) * 1.25)

    customdata = list(zip(
        display_df["delay_range"],
        display_df["top_factors"],
        display_df["wind_gust_ms"].round(1).map(lambda v: f"{v:.1f}"),
    ))

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
        row_heights=[0.55, 0.45],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        subplot_titles=(
            "① 午前中の遅延リスク推移（5分以上遅延 ／ 15分以上の大幅遅延）",
            "② 予想遅延分数（目安上限）＆ 沿線最大降水量",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=labels, y=p5_pct, name="5分以上遅延リスク (%)",
            mode="lines+markers", line=dict(color="#d62728", width=2.6), marker=dict(size=6),
            customdata=customdata,
            hovertemplate=(
                "5分以上遅延リスク: %{y:.1f}%<br>"
                "予想遅延目安: %{customdata[0]}<br>"
                "最大突風: %{customdata[2]} m/s<br>"
                "主な要因: %{customdata[1]}<extra></extra>"
            ),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=labels, y=p15_pct, name="15分以上大幅遅延リスク (%)",
            mode="lines+markers", line=dict(color="#8b0000", width=1.8, dash="dot"), marker=dict(size=5),
            hovertemplate="15分以上大幅遅延リスク: %{y:.1f}%<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="crimson", row=1, col=1)
    fig.add_hline(y=45, line_dash="dot", line_color="darkorange", row=1, col=1)

    fig.add_trace(
        go.Bar(
            x=labels, y=est_min, name="予想遅延目安・上限 (分)",
            marker_color="rgba(255, 127, 14, 0.65)",
            customdata=display_df["delay_range"],
            hovertemplate="予想遅延目安: %{customdata}（上限目安 %{y:.0f}分）<extra></extra>",
        ),
        row=2, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=labels, y=rain_mm, name="沿線最大降水量 (mm/h)",
            marker_color="rgba(54, 162, 235, 0.45)",
            hovertemplate="沿線最大降水量: %{y:.1f} mm/h<extra></extra>",
        ),
        row=2, col=1, secondary_y=True,
    )

    fig.update_yaxes(title_text="遅延リスク (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="予想遅延 (分)", range=[0, max_min_axis], row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="降水量 (mm/h)", range=[0, max_rain], showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text="日時（午前 5:00〜11:00）", tickangle=-45, row=2, col=1)

    fig.update_layout(
        barmode="group",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        template="plotly_white",
        height=620,
        margin=dict(l=50, r=50, t=70, b=80),
    )
    return fig


# ==========================================
# 3. Streamlit 画面レイアウト
# ==========================================

st.title("🚃 京王線 午前中 遅延予測ダッシュボード")

with st.sidebar:
    st.header("表示・補正設定")
    forecast_days = st.slider("何日先までの午前中を表示するか", min_value=1, max_value=7, value=3)
    manual_delay_min = st.slider(
        "手動遅延補正（分）",
        min_value=0,
        max_value=60,
        value=0,
        step=5,
        help="公式にまだ載っていない5〜15分遅延などを今すぐ回復予測へ反映したいときに使います。",
    )
    if st.button("🔄 最新データに更新", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

with st.spinner("運行情報・沿線気象・警報データを取得中..."):
    live = load_all_live_data()

now_jst: pd.Timestamp = live["fetched_at"]
sources = live["sources"]
yahoo_bundle = live["yahoo_bundle"]
cert_bundle = live["cert_bundle"]
jma_warn = live["jma_warn"]
holidays = live["holidays"]
weather_df = live["weather_df"]

calibrator = fit_morning_calibrator(cert_bundle["history_df"], weather_df, holidays)
result_df = compute_morning_forecast(
    weather_df=weather_df,
    holidays=holidays,
    sources=sources,
    yahoo_bundle=yahoo_bundle,
    jma_warn=jma_warn,
    calibrator=calibrator,
    now_jst=now_jst,
    manual_delay_min=manual_delay_min,
)

now_hour = now_jst.floor("h")
end_date = (now_jst + pd.Timedelta(days=forecast_days)).date()
display_df = result_df[(result_df["timestamp"] >= now_hour) & (result_df["date"] <= end_date)].copy()

# 上部サマリーカード
max_sev = max((s["severity"] for s in sources), default=0)
if max_sev >= 3 or manual_delay_min >= 30:
    live_label = "🚨 大幅遅延 / 見合わせ"
elif max_sev >= 2 or manual_delay_min >= 12:
    live_label = "⚠️ 遅延・乱れ検知"
elif max_sev == 1 or manual_delay_min >= 5:
    live_label = "⚠️ 小遅延の兆候"
else:
    live_label = "✅ 平常検知"

st.caption(f"最終取得: {now_jst.strftime('%Y-%m-%d %H:%M')} JST（5分ごとに自動更新）")

col1, col2, col3, col4 = st.columns(4)
col1.metric("現在のリアルタイム監視", live_label)
if not display_df.empty:
    nxt = display_df.iloc[0]
    nxt_time = nxt["timestamp"].strftime("%m/%d %H:00")
    col2.metric(f"直近の午前枠 ({nxt_time})", f"{nxt['delay_prob']*100:.1f}%", risk_level(nxt["delay_prob"], nxt["major_delay_prob"]))
    col3.metric("予想遅延目安", nxt["delay_range"], f"15分+確率 {nxt['major_delay_prob']*100:.1f}%")
else:
    col2.metric("直近の午前枠", "対象なし")
    col3.metric("予想遅延目安", "-")

warn_txt = "・".join(jma_warn["warnings"].keys()) if jma_warn["warnings"] else "発表なし"
col4.metric("気象庁 警報/注意報", warn_txt)

# 遅延検知時は監視詳細を自動で展開、平常時は折りたたみ
with st.expander("リアルタイム5ソース監視＆モデル詳細を見る", expanded=(max_sev > 0)):
    for s in sources:
        mark = "🚨" if s["severity"] >= 2 else ("⚠️" if s["severity"] == 1 else ("✅" if s["ok"] else "❌"))
        min_note = f" [推定{int(s['est_delay_min'])}分]" if s.get("est_delay_min", 0) >= 5 else ""
        detail = f" — {s['detail'][:80]}" if s["detail"] else ""
        st.markdown(f"- {mark} **{s['source']}**: {s['status']}{min_note}{detail}")
    st.caption(f"モデル状態: {calibrator['summary']}")
    if yahoo_bundle["connected_issues"]:
        st.warning("直通/支線の異常: " + ", ".join(f"{n}({s})" for n, s, _ in yahoo_bundle["connected_issues"]))
    if yahoo_bundle["parallel_issues"]:
        st.warning("並走路線(振替流入源): " + ", ".join(f"{n}({s})" for n, s, _ in yahoo_bundle["parallel_issues"]))

# メイングラフと予測テーブル
if display_df.empty:
    st.info("指定日数内に今後の午前中（5:00〜11:00）がありません。左のスライダーで日数を増やしてください。")
else:
    st.plotly_chart(build_plotly_figure(display_df), use_container_width=True)

    st.subheader("午前中（5:00〜11:00）時間帯別 予測一覧")
    table = pd.DataFrame({
        "日時": display_df["timestamp"].dt.strftime("%m/%d(%a) %H:00"),
        "降水(mm)": display_df["precipitation_mm"].round(1),
        "突風(m/s)": display_df["wind_gust_ms"].round(1),
        "5分+確率": (display_df["delay_prob"] * 100).round(1).astype(str) + "%",
        "15分+確率": (display_df["major_delay_prob"] * 100).round(1).astype(str) + "%",
        "予想遅延目安": display_df["delay_range"],
        "判定": [risk_level(p, mp) for p, mp in zip(display_df["delay_prob"], display_df["major_delay_prob"])],
        "主な要因": display_df["top_factors"],
    })
    st.dataframe(table, use_container_width=True, hide_index=True)
