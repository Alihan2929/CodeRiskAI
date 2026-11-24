"""
Defectors line_bug_prediction verisinden metot duzeyinde ozellik tablosu uretir.

Girdi : data/raw/line_bug_prediction_splits/<split>/{train,val,test}.parquet.gzip
Cikti : data/processed/defectors/<split>/{train,val,test}.parquet

Her satir bir Python dosyasidir; "lines" sutunu o dosyadaki hatali satir
numaralaridir (1'den baslar). Dosyadaki her metot icin:
  - backend/py_features.py ile metrikler hesaplanir (sunucudaki ile ayni kod)
  - metodun kendi satirlarindan (ic fonksiyonlar haric) en az biri hatali
    satirsa etiket 1, degilse 0 olur.

Ayni metot ayni haliyle bircok commit'te tekrar eder. Sisirmeyi onlemek icin:
  - her kume icinde ayni kaynak metni bir kez tutulur (etiketlerden biri 1 ise 1)
  - val/test'te, train'de birebir ayni metni olan metotlar cikarilir
    (model ezber yapmis gibi gorunmesin diye).

Kullanim:
  python src/defectors/build_dataset.py            # time split (varsayilan)
  python src/defectors/build_dataset.py random
"""

import hashlib
import os
import sys
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.py_features import FEATURE_NAMES, extract_methods  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "line_bug_prediction_splits"
OUT_DIR = ROOT / "data" / "processed" / "defectors"
COLUMNS = ["repo", "filepath", "commit", "content", "lines"]
BATCH_SIZE = 1000
IN_FLIGHT = 4


META_COLUMNS = ["repo", "filepath", "commit", "qualname", "src_hash", "label"]
ALL_COLUMNS = META_COLUMNS + FEATURE_NAMES


def process_file(record):
    """Tek dosya -> metot kayitlari (ALL_COLUMNS sirasiyla tuple listesi).
    Ayristirilamayan dosya bos liste doner."""
    repo, filepath, commit, content, buggy_lines = record
    try:
        source = content.decode("utf-8")
        methods = extract_methods(source, "file.py")
    except Exception:
        return []

    buggy = set(int(x) for x in buggy_lines) if buggy_lines is not None else set()
    src_lines = source.splitlines()
    rows = []
    for m in methods:
        text = "\n".join(src_lines[m["start_line"] - 1:m["end_line"]])
        f = m["features"]
        rows.append((repo, filepath, commit, m["qualname"],
                     hashlib.md5(text.encode("utf-8")).hexdigest(),
                     int(bool(buggy & m["own_lines"])))
                    + tuple(f[name] for name in FEATURE_NAMES))
    return rows


def build(split, name, pool):
    path = RAW_DIR / split / f"{name}.parquet.gzip"
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    print(f"[{split}/{name}] {total} dosya okunuyor...", flush=True)
    started = time.time()
    # Ayni metin -> tek kayit (okurken elenir); etiketlerden biri hataliysa hatali
    unique = {}
    seen, done, failed = 0, 0, 0
    def collect(result_lists):
        nonlocal seen, failed
        for result in result_lists:
            if not result:
                failed += 1
            for row in result:
                seen += 1
                key = row[4]
                old = unique.get(key)
                if old is None or (row[5] and not old[5]):
                    unique[key] = row

    # Birkac parti ayni anda islenir; boylece cok yavas bir dosya
    # diger worker'lari bekletmez.
    pending = deque()
    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=COLUMNS):
        d = batch.to_pydict()
        records = list(zip(d["repo"], d["filepath"], d["commit"], d["content"], d["lines"]))
        del d
        pending.append((len(records), pool.map_async(process_file, records, chunksize=4)))
        while len(pending) >= IN_FLIGHT:
            n, job = pending.popleft()
            collect(job.get())
            done += n
            rate = done / max(time.time() - started, 1e-9)
            print(f"  {done}/{total} dosya, {seen} metot ({len(unique)} benzersiz), "
                  f"{rate:.0f} dosya/sn", flush=True)
    while pending:
        n, job = pending.popleft()
        collect(job.get())
        done += n
    print(f"  {done}/{total} dosya tamamlandi ({time.time() - started:.0f} sn)", flush=True)

    df = pd.DataFrame(list(unique.values()), columns=ALL_COLUMNS)
    print(f"  metot bulunmayan veya ayristirilamayan dosya: {failed}")
    print(f"  tekrar eden metin cikarildi: {seen} -> {len(df)} "
          f"(hatali oran %{100 * df.label.mean():.2f})", flush=True)
    return df


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "time"
    out = OUT_DIR / split
    out.mkdir(parents=True, exist_ok=True)

    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        frames = {name: build(split, name, pool) for name in ("train", "val", "test")}

    train_hashes = set(frames["train"].src_hash)
    for name in ("val", "test"):
        df = frames[name]
        keep = ~df.src_hash.isin(train_hashes)
        print(f"[{name}] train'de birebir bulunan {int((~keep).sum())} metot cikarildi")
        frames[name] = df[keep].reset_index(drop=True)

    for name, df in frames.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"[{name}] {len(df)} metot, {df.repo.nunique()} proje, "
              f"hatali %{100 * df.label.mean():.2f} -> {out / (name + '.parquet')}")
    print("Ozellikler:", ", ".join(FEATURE_NAMES))


if __name__ == "__main__":
    main()
