#!/usr/bin/env python3
"""IP-ZTL 문헌 병렬 수집기.

OpenAlex (200편/페이지) + arXiv (200편/질의)를 병렬로 긁어
6개 축에 대한 고유 논문 2,000편 이상을 확보한다.

- OpenAlex: ThreadPoolExecutor 4워커, 429/503 지수 백오프, 응답 페이지 로컬 캐시
- arXiv: 1워커 + 3.5초 간격(공식 예절), 백오프
- 중복 제거: DOI / arXiv ID / 정규화 제목

사용:
  python3 lit_survey.py            # 캐시 사용, 네트워크는 빠진 것만
  python3 lit_survey.py --refresh  # 캐시 무시
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "lit_cache")
OUT = os.path.join(HERE, "literature_2000.json")
UA = "IP-ZTL-literature-survey/1.0 (academic literature review; python-urllib)"
FROM_DATE = "2019-01-01"

# ---------------------------------------------------------------- 축 정의
AXES = {
    1: {
        "name": "Zeroth-order / forward-only fine-tuning",
        "short": "ZO",
        "oa": [
            "zeroth-order fine-tuning",
            "memory-efficient zeroth-order optimizer",
            "forward-only fine-tuning",
            "gradient-free fine-tuning language model",
            "SPSA stochastic approximation gradient estimation",
            "zeroth-order gradient estimation neural network",
            "training during inference",
            "single forward pass training",
            "reuse activations gradient",
            "training on user data stream model update",
            "on-device personalization without backpropagation",
        ],
        "arxiv": [
            'all:"zeroth-order" AND all:"fine-tuning"',
            'all:"forward-only" AND all:"fine-tuning"',
            'all:"MeZO"',
            'all:"gradient-free" AND all:"fine-tuning"',
            'all:"zeroth-order optimization"',
            'all:"SPSA"',
            'all:"training during inference"',
            'all:"single forward pass" AND all:"training"',
            'all:"learning during inference"',
        ],
    },
    2: {
        "name": "On-device / edge fine-tuning and LoRA memory",
        "short": "EDGE",
        "oa": [
            "on-device fine-tuning",
            "on-device large language model",
            "mobile edge inference memory efficiency",
            "parameter-efficient fine-tuning memory",
            "low-rank adaptation memory footprint",
            "quantized training large language model memory",
            "on-device continual learning",
            "smartphone energy training deep learning",
        ],
        "arxiv": [
            'all:"on-device" AND all:"fine-tuning"',
            'all:"on-device" AND all:"large language model"',
            'all:"LoRA" AND all:"memory"',
            'all:"parameter-efficient" AND all:"memory"',
            'all:"edge" AND all:"fine-tuning" AND all:"transformer"',
        ],
    },
    3: {
        "name": "Mobile SoC thermal management / RC model / DRAM energy",
        "short": "THERM",
        "oa": [
            "thermal management mobile system-on-chip",
            "thermal throttling smartphone",
            "resistive-capacitive thermal model chip",
            "DRAM energy consumption mobile",
            "dynamic voltage frequency scaling thermal",
            "skin temperature mobile device",
            "thermal-aware learning scheduling",
            "energy-aware on-device training",
            "thermal-aware inference scheduling large language model",
            "energy-efficient on-device continual learning",
            "thermal-aware federated learning",
            "intermittent computing energy harvesting inference",
            "battery-aware on-device training",
        ],
        "arxiv": [
            'all:"thermal" AND all:"mobile" AND all:"SoC"',
            'all:"thermal throttling"',
            'all:"DVFS" AND all:"thermal"',
            'all:"DRAM" AND all:"energy"',
            'all:"thermal model" AND all:"chip"',
        ],
    },
    4: {
        "name": "Test-time / continual adaptation (TTA)",
        "short": "TTA",
        "oa": [
            "test-time adaptation",
            "continual test-time adaptation",
            "online test-time adaptation",
            "source-free test-time adaptation",
            "on-device test-time adaptation",
            "test-time training",
        ],
        "arxiv": [
            'all:"test-time adaptation"',
            'all:"continual test-time adaptation"',
            'all:"online test-time adaptation"',
            'all:"test-time training"',
            'all:"source-free" AND all:"domain adaptation"',
        ],
    },
    5: {
        "name": "Fused cross-entropy / online log-sum-exp / kernel fusion",
        "short": "FUSE",
        "oa": [
            "fused cross-entropy loss",
            "log-sum-exp numerical stability",
            "online softmax",
            "kernel fusion transformer",
            "memory-efficient cross entropy",
            "attention kernel fusion GPU memory",
        ],
        "arxiv": [
            'all:"fused cross-entropy"',
            'all:"log-sum-exp"',
            'all:"online softmax"',
            'all:"kernel fusion" AND all:"transformer"',
            'all:"cross-entropy" AND all:"memory-efficient"',
            'all:"FlashAttention"',
        ],
    },
    6: {
        "name": "Inference-time adaptation / hidden-state reuse / speculative draft",
        "short": "INFADAPT",
        "oa": [
            "inference-time adaptation",
            "hidden state reuse",
            "speculative decoding draft model",
            "activation reuse inference",
            "KV cache reuse",
            "test-time adaptation large language model",
            "fast weights inference update",
            "free lunch adaptation inference",
            "update model during serving",
            "continuous learning from inference requests",
        ],
        "arxiv": [
            'all:"inference-time adaptation"',
            'all:"hidden state" AND all:"reuse"',
            'all:"speculative decoding"',
            'all:"KV cache" AND all:"reuse"',
            'all:"inference-time" AND all:"intervention"',
        ],
    },
}

# ------------------------------------------------------------------ 유틸
def norm_title(t):
    if not t:
        return ""
    t = t.lower()
    t = re.sub(r"&[a-z]+;", " ", t)
    t = re.sub(r"[^a-z0-9가-힣 ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def cache_path(key):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, hashlib.sha1(key.encode()).hexdigest() + ".json")


def http_get(url, tries=4, timeout=40):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (2 ** i))
                continue
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (2 ** i))
    raise RuntimeError(f"GET failed {url}: {last}")


# ---------------------------------------------------------------- OpenAlex
def oa_url(axis, query, page, per_page=200):
    filt = f'title_and_abstract.search:{query},from_publication_date:{FROM_DATE}'
    params = {
        "filter": filt,
        "per-page": str(per_page),
        "page": str(page),
        "select": "id,doi,title,display_name,publication_year,publication_date,"
                  "cited_by_count,authorships,primary_location,type,"
                  "abstract_inverted_index,keywords,referenced_works_count",
        "sort": "relevance_score:desc",
    }
    return "https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":,|")


def rebuild_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    if not pos:
        return ""
    n = max(pos) + 1
    return " ".join(pos.get(i, "") for i in range(n)).strip()


def fetch_oa(task, refresh=False):
    axis, query, page = task
    key = f"oa|{axis}|{query}|{page}"
    cp = cache_path(key)
    if os.path.exists(cp) and not refresh:
        with open(cp) as f:
            return json.load(f)
    url = oa_url(axis, query, page)
    body = http_get(url)
    data = json.loads(body)
    recs = []
    for w in data.get("results", []):
        auths = []
        for a in (w.get("authorships") or [])[:8]:
            nm = (a.get("author") or {}).get("display_name")
            if nm:
                auths.append(nm)
        pl = w.get("primary_location") or {}
        src = (pl.get("source") or {}) if isinstance(pl.get("source"), dict) else {}
        recs.append({
            "src": "openalex",
            "id": (w.get("id") or "").rsplit("/", 1)[-1],
            "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower() or None,
            "title": w.get("display_name") or w.get("title") or "",
            "year": w.get("publication_year"),
            "date": w.get("publication_date"),
            "cites": w.get("cited_by_count", 0),
            "authors": auths,
            "venue": src.get("display_name") or "",
            "type": w.get("type") or "",
            "abstract": rebuild_abstract(w.get("abstract_inverted_index"))[:2200],
            "keywords": [k.get("display_name") for k in (w.get("keywords") or [])][:8],
            "n_refs": w.get("referenced_works_count"),
            "axis": axis,
            "query": query,
            "url": f"https://openalex.org/{w.get('id','').rsplit('/',1)[-1]}",
        })
    payload = {"count": data.get("meta", {}).get("count"), "records": recs,
               "remaining_usd": None}
    with open(cp, "w") as f:
        json.dump(payload, f)
    return payload


# ------------------------------------------------------------------- arXiv
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_arxiv_lock = threading.Lock()
_last_arxiv = [0.0]


def fetch_arxiv(task, refresh=False, per_query=200):
    axis, query = task
    key = f"ax|{axis}|{query}"
    cp = cache_path(key)
    if os.path.exists(cp) and not refresh:
        with open(cp) as f:
            return json.load(f)
    with _arxiv_lock:
        wait = 3.5 - (time.time() - _last_arxiv[0])
        if wait > 0:
            time.sleep(wait)
        params = {"search_query": query, "start": 0, "max_results": per_query,
                  "sortBy": "relevance", "sortOrder": "descending"}
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
        try:
            body = http_get(url, tries=3)
        finally:
            _last_arxiv[0] = time.time()
    root = ET.fromstring(body)
    recs = []
    for e in root.findall("a:entry", NS):
        aid = (e.findtext("a:id", default="", namespaces=NS) or "").rsplit("/abs/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        title = re.sub(r"\s+", " ", e.findtext("a:title", default="", namespaces=NS)).strip()
        summ = re.sub(r"\s+", " ", e.findtext("a:summary", default="", namespaces=NS)).strip()
        pub = e.findtext("a:published", default="", namespaces=NS)
        auths = [a.findtext("a:name", default="", namespaces=NS)
                 for a in e.findall("a:author", NS)][:8]
        cats = [c.get("term") for c in e.findall("a:category", NS)]
        doi = e.findtext("arxiv:doi", default="", namespaces=NS) or None
        jref = e.findtext("arxiv:journal_ref", default="", namespaces=NS) or ""
        recs.append({
            "src": "arxiv",
            "id": aid,
            "doi": doi.lower() if doi else None,
            "title": title,
            "year": int(pub[:4]) if pub[:4].isdigit() else None,
            "date": pub[:10],
            "cites": None,
            "authors": [a for a in auths if a],
            "venue": jref or "arXiv",
            "type": "preprint",
            "abstract": summ[:2200],
            "keywords": cats[:6],
            "n_refs": None,
            "axis": axis,
            "query": query,
            "url": f"https://arxiv.org/abs/{aid}",
        })
    payload = {"count": len(recs), "records": recs}
    with open(cp, "w") as f:
        json.dump(payload, f)
    return payload


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    oa_tasks = []
    for axis, cfg in AXES.items():
        for q in cfg["oa"]:
            oa_tasks.append((axis, q, 1))
    ax_tasks = [(axis, q) for axis, cfg in AXES.items() for q in cfg["arxiv"]]

    t0 = time.time()
    print(f"[start] openalex tasks={len(oa_tasks)} arxiv tasks={len(ax_tasks)}", flush=True)

    all_recs = []
    meta = {"openalex_queries": [], "arxiv_queries": []}

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_oa, t, args.refresh): t for t in oa_tasks}
        for fu in cf.as_completed(futs):
            t = futs[fu]
            try:
                d = fu.result()
                all_recs.extend(d["records"])
                meta["openalex_queries"].append({"axis": t[0], "query": t[1], "page": t[2],
                                                 "total": d["count"], "got": len(d["records"])})
                print(f"  OA axis{t[0]} '{t[1]}' p{t[2]} -> total={d['count']} got={len(d['records'])}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  OA FAIL {t}: {e}", flush=True)
                meta["openalex_queries"].append({"axis": t[0], "query": t[1], "page": t[2], "error": str(e)})

    # arXiv sequential (politeness lock already serialises, but keep executor size 1)
    with cf.ThreadPoolExecutor(max_workers=1) as ex:
        futs = {ex.submit(fetch_arxiv, t, args.refresh): t for t in ax_tasks}
        for fu in cf.as_completed(futs):
            t = futs[fu]
            try:
                d = fu.result()
                all_recs.extend(d["records"])
                meta["arxiv_queries"].append({"axis": t[0], "query": t[1], "got": len(d["records"])})
                print(f"  AX axis{t[0]} '{t[1]}' -> got={len(d['records'])}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  AX FAIL {t}: {e}", flush=True)
                meta["arxiv_queries"].append({"axis": t[0], "query": t[1], "error": str(e)})

    raw_n = len(all_recs)

    # ------------------------------------------------------------ 중복 제거
    by_doi, by_ax, by_title = {}, {}, {}
    unique = []

    def merge_into(existing, rec):
        # richer abstract / citation counts from any source
        if len(rec.get("abstract") or "") > len(existing.get("abstract") or ""):
            existing["abstract"] = rec["abstract"]
        if rec.get("cites") is not None and (existing.get("cites") is None or rec["cites"] > existing["cites"]):
            existing["cites"] = rec["cites"]
        if rec.get("doi") and not existing.get("doi"):
            existing["doi"] = rec["doi"]
        if rec.get("id") and rec["src"] == "arxiv":
            existing["arxiv_id"] = rec["id"]
        for a in rec.get("keywords") or []:
            if a and a not in existing.setdefault("keywords", []):
                existing["keywords"].append(a)
        for ax in depend_axes(rec):
            if ax not in existing["axes"]:
                existing["axes"].append(ax)

    def depend_axes(rec):
        return [rec["axis"]] if rec.get("axis") else []

    for r in all_recs:
        if not r.get("title"):
            continue
        r["axes"] = [r["axis"]] if r.get("axis") else []
        key_t = norm_title(r["title"])
        hit = None
        if r.get("doi") and r["doi"] in by_doi:
            hit = by_doi[r["doi"]]
        elif r["src"] == "arxiv" and r["id"] in by_ax:
            hit = by_ax[r["id"]]
        elif key_t and key_t in by_title:
            hit = by_title[key_t]
        if hit is not None:
            merge_into(hit, r)
            continue
        r["norm_title"] = key_t
        unique.append(r)
        if r.get("doi"):
            by_doi[r["doi"]] = r
        if r["src"] == "arxiv":
            by_ax[r["id"]] = r
        if key_t:
            by_title[key_t] = r

    # primary axis = first (query order defines provenance), keep list
    for r in unique:
        r["axis_primary"] = r["axes"][0] if r["axes"] else None

    unique.sort(key=lambda r: (-(r.get("cites") or 0), -(r.get("year") or 0)))

    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_raw": raw_n,
        "n_unique": len(unique),
        "axes": {str(k): v["name"] for k, v in AXES.items()},
        "meta": meta,
        "papers": unique,
    }
    with open(OUT, "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[done] raw={raw_n} unique={len(unique)} in {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
