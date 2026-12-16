#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
投研總台 資料更新程式（GitHub Actions / 本機皆可執行）
- 以 data/index.json 內既有的股票清單為範圍（TW 2,354 檔 + US 1,520 檔）
- 透過 yfinance 抓最近 N 日 K 線，增量合併進 data/chunks/cNNN.json
- 更新 data/indices.json（加權、櫃買、S&P 500、那斯達克、費半、美債 10 年）
- 更新 data/index.json 的 date / generated
格式：chunks 與 indices 為 {"z": base64(gzip(json))}；index.json 為明文 JSON。
"""
import base64, gzip, json, os, sys, time, datetime as dt
from concurrent.futures import ThreadPoolExecutor

try:
    import yfinance as yf
    import pandas as pd
except ImportError:
    sys.exit("請先安裝套件：pip install yfinance pandas")

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
CHUNKS = os.path.join(DATA, "chunks")
LOOKBACK_DAYS = int(os.environ.get("LOOKBACK_DAYS", "20"))   # 每次抓最近幾個日曆日
KEEP_BARS = int(os.environ.get("KEEP_BARS", "560"))          # 每檔保留幾根 K
BATCH = 150
INDEX_MAP = {"TWII": "^TWII", "TWOII": "^TWOII", "GSPC": "^GSPC", "IXIC": "^IXIC", "SOX": "^SOX", "TNX": "^TNX"}


def load_z(path):
    with open(path, "r", encoding="utf-8") as f:
        o = json.load(f)
    if isinstance(o, dict) and "z" in o and len(o) == 1:
        return json.loads(gzip.decompress(base64.b64decode(o["z"])).decode("utf-8"))
    return o


def save_z(path, obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    z = base64.b64encode(gzip.compress(raw, 9)).decode("ascii")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"z": z}, f)


def r4(x):
    return None if x is None or x != x else round(float(x), 4)


def df_to_bars(df):
    bars = []
    if df is None or df.empty:
        return bars
    for idx, row in df.iterrows():
        try:
            o, h, l, c, v = row["Open"], row["High"], row["Low"], row["Close"], row["Volume"]
        except KeyError:
            continue
        if pd.isna(c) or pd.isna(o):
            continue
        bars.append([idx.strftime("%Y%m%d"), r4(o), r4(h), r4(l), r4(c), int(0 if pd.isna(v) else v)])
    return bars


def merge(old, new):
    if not new:
        return old
    by = {b[0]: b for b in (old or [])}
    for b in new:
        by[b[0]] = b
    out = [by[k] for k in sorted(by)]
    return out[-KEEP_BARS:]


def merge_all(old, new):
    by = {b[0]: b for b in (old or [])}
    for b in new:
        by[b[0]] = b
    return [by[k] for k in sorted(by)]


def download(tickers, start):
    """回傳 {ticker: bars}；失敗的 ticker 不在結果裡"""
    out = {}
    if not tickers:
        return out
    for attempt in range(3):
        try:
            df = yf.download(tickers, start=start, group_by="ticker", threads=True,
                             auto_adjust=False, progress=False, timeout=60)
            break
        except Exception as e:
            print("  下載失敗，重試", attempt + 1, e)
            time.sleep(5 * (attempt + 1))
    else:
        return out
    if df is None or df.empty:
        return out
    if len(tickers) == 1:
        out[tickers[0]] = df_to_bars(df)
        return out
    for t in tickers:
        try:
            sub = df[t].dropna(how="all")
            b = df_to_bars(sub)
            if b:
                out[t] = b
        except KeyError:
            pass
    return out


def _tpex_get(url):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def _num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def fetch_twoii_tpex(since):
    """櫃買指數改抓櫃買中心官方資料（Yahoo ^TWOII 自 2026/10/13 後不再更新）。
    since: 'YYYYMMDD'，從該月抓到本月；回傳 [[yyyymmdd,o,h,l,c,成交金額(元)]]"""
    y, m = int(since[:4]), int(since[4:6])
    today = dt.date.today()
    bars = {}
    while (y, m) <= (today.year, today.month):
        roc = f"{y - 1911}/{m:02d}"
        try:
            j = _tpex_get(f"https://www.tpex.org.tw/web/stock/iNdex_info/inxh/Inx_result.php?l=zh-tw&d={roc}&o=json")
            rows = (j.get("tables") or [{}])[0].get("data") or j.get("aaData") or []
            amt = {}
            try:
                k = _tpex_get(f"https://www.tpex.org.tw/web/stock/aftertrading/daily_trading_index/st41_result.php?l=zh-tw&d={roc}&o=json")
                for r in (k.get("tables") or [{}])[0].get("data") or k.get("aaData") or []:
                    p = str(r[0]).split("/")
                    if len(p) == 3:
                        a = _num(r[2])
                        amt[f"{int(p[0]) + 1911}{int(p[1]):02d}{int(p[2]):02d}"] = int(a * 1000) if a else 0
            except Exception as e:
                print("  櫃買成交金額抓取失敗", roc, e)
            for r in rows:
                p = str(r[0]).replace("-", "/").split("/")
                if len(p) != 3:
                    continue
                yy = int(p[0]); yy = yy + 1911 if yy < 1911 else yy
                d = f"{yy}{int(p[1]):02d}{int(p[2]):02d}"
                o, h, l, c = (_num(v) for v in r[1:5])
                if c is None:
                    continue
                bars[d] = [d, o, h, l, c, amt.get(d, 0)]
        except Exception as e:
            print("  櫃買指數抓取失敗", roc, e)
        m += 1
        if m > 12:
            y, m = y + 1, 1
        time.sleep(1)
    return [bars[k] for k in sorted(bars)]


def yahoo_symbol(s, suffix_pref):
    if s["m"] == "US":
        return s["c"].replace(".", "-")
    return s["c"] + suffix_pref.get(s["c"], ".TW")


def main():
    t0 = time.time()
    index = load_z(os.path.join(DATA, "index.json"))
    stocks = index["stocks"]
    start = (dt.date.today() - dt.timedelta(days=LOOKBACK_DAYS)).isoformat()
    print(f"股票 {len(stocks)} 檔，抓取起日 {start}")

    # 記住台股哪些代號在櫃買（.TWO），省掉每次重試
    pref_path = os.path.join(DATA, "tw_suffix.json")
    suffix_pref = {}
    if os.path.exists(pref_path):
        suffix_pref = json.load(open(pref_path, encoding="utf-8"))

    # 依 chunk 分組
    by_chunk = {}
    for s in stocks:
        by_chunk.setdefault(s["k"], []).append(s)

    latest_tw, latest_us, ok, fail = "", "", 0, 0
    for k in sorted(by_chunk):
        path = os.path.join(CHUNKS, k + ".json")
        chunk = load_z(path) if os.path.exists(path) else {}
        group = by_chunk[k]
        sym2stock = {yahoo_symbol(s, suffix_pref): s for s in group}
        got = {}
        syms = list(sym2stock)
        for i in range(0, len(syms), BATCH):
            got.update(download(syms[i:i + BATCH], start))
        # 台股抓不到的改試 .TWO
        retry = [s for sym, s in sym2stock.items() if sym not in got and s["m"] == "TW" and sym.endswith(".TW")]
        if retry:
            two = {s["c"] + ".TWO": s for s in retry}
            got2 = download(list(two), start)
            for sym, bars in got2.items():
                got[sym] = bars
                sym2stock[sym] = two[sym]
                suffix_pref[two[sym]["c"]] = ".TWO"
        for sym, s in sym2stock.items():
            bars = got.get(sym)
            if bars:
                chunk[s["c"]] = merge(chunk.get(s["c"], []), bars)
                ok += 1
                d = chunk[s["c"]][-1][0]
                if s["m"] == "TW":
                    latest_tw = max(latest_tw, d)
                else:
                    latest_us = max(latest_us, d)
            else:
                fail += 1
        save_z(path, chunk)
        print(f"  {k}: {len(group)} 檔完成（累計成功 {ok}、失敗 {fail}）")
    json.dump(suffix_pref, open(pref_path, "w", encoding="utf-8"))

    # 指數
    ind_path = os.path.join(DATA, "indices.json")
    ind = load_z(ind_path) if os.path.exists(ind_path) else {"names": {}, "bars": {}}
    got = download(list(INDEX_MAP.values()), (dt.date.today() - dt.timedelta(days=max(LOOKBACK_DAYS, 40))).isoformat())
    for key, sym in INDEX_MAP.items():
        if got.get(sym):
            ind["bars"][key] = merge_all(ind["bars"].get(key, []), got[sym])
            print(f"  指數 {key}: 最新 {ind['bars'][key][-1][0]}")
    # 櫃買指數：一律以櫃買中心官方資料補齊／覆蓋（Yahoo ^TWOII 已停更）
    try:
        tw_old = ind["bars"].get("TWOII", [])
        since = os.environ.get("TWOII_SINCE") or (tw_old[-1][0] if tw_old else (dt.date.today() - dt.timedelta(days=400)).strftime("%Y%m%d"))
        tp = fetch_twoii_tpex(since)
        if tp:
            ind["bars"]["TWOII"] = merge_all(tw_old, tp)
            print(f"  指數 TWOII（櫃買中心）: 最新 {ind['bars']['TWOII'][-1][0]}，本次 {len(tp)} 根")
        else:
            print("  指數 TWOII：櫃買中心沒有回資料，維持原值")
    except Exception as e:
        print("  指數 TWOII：櫃買中心抓取例外", e)
    save_z(ind_path, ind)

    # index.json
    d = latest_tw or latest_us or index.get("date", "").replace("-", "")
    index["date"] = f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else index.get("date")
    index["generated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    index["src"] = "yfinance"
    with open(os.path.join(DATA, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))
    print(f"完成：資料日 {index['date']}，成功 {ok}、失敗 {fail}，耗時 {time.time() - t0:.0f} 秒")
    if ok == 0:
        sys.exit("沒有任何資料更新成功，請檢查網路或 Yahoo 限流")


if __name__ == "__main__":
    main()
