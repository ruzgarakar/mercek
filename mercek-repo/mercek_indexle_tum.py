# -*- coding: utf-8 -*-
# Mercek: tum Vikipedi'yi vektore cevirir (kesilirse kaldigi yerden devam eder).
#   Calistirma:  caffeinate -i python mercek_indexle_tum.py
#   Durdurma:    Control+C   (en fazla son 2000 maddelik parca bastan yapilir)
#   Deneme:      python mercek_indexle_tum.py --adet 600
import os, sys, json, time, sqlite3, argparse, signal

JSONL = os.environ.get("MERCEK_JSONL") or os.path.expanduser("~/vikipedi-tr.jsonl")
CIKIS = os.environ.get("MERCEK_CIKIS") or os.path.expanduser("~/mercek-index-tum")
EMB = os.environ.get("MERCEK_EMBEDDING") or os.path.expanduser("~/mercek-model/Bilge-embedding-1B")


def parcala(metin, hedef=600, ust=1100):
    """Satirlari birlestirip ~hedef karakterlik paragraflar yapar, '==' basliklarini atar."""
    cikti, buf = [], ""

    def bosalt():
        nonlocal buf
        if buf:
            cikti.append(buf)
        buf = ""

    for satir in metin.split("\n"):
        satir = satir.strip()
        if not satir or satir.startswith("="):
            continue
        parcalar = []
        while len(satir) > ust:  # cok uzun satiri cumle sinirinda bol
            kes = satir.rfind(". ", 0, ust)
            kes = ust if kes < hedef // 2 else kes + 1
            parcalar.append(satir[:kes].strip())
            satir = satir[kes:].strip()
        parcalar.append(satir)
        for p in parcalar:
            if buf and len(buf) + 1 + len(p) > ust:
                bosalt()
            buf = (buf + " " + p).strip()
            if len(buf) >= hedef:
                bosalt()
    bosalt()
    return [c for c in cikti if len(c) >= 80]


def tarama(adet):
    """Her maddenin dosyadaki konumunu ve uzunlugunu bulur; uzundan kisaya siralar (onbellekli)."""
    import numpy as np
    onbellek = os.path.join(CIKIS, "siralama.npy")
    if adet is None and os.path.exists(onbellek):
        return np.load(onbellek)
    print("Dosya taraniyor (1-2 dakika surer)...", flush=True)
    konum, uzun = [], []
    with open(JSONL, "rb") as f:
        while True:
            k = f.tell()
            satir = f.readline()
            if not satir:
                break
            try:
                d = json.loads(satir)
            except Exception:
                continue
            m = d.get("metin") or ""
            if len(m) < 300 or m.lstrip().upper().startswith(("#YÖNLENDİRME", "#REDIRECT")):
                continue
            konum.append(k)
            uzun.append(len(m))
            if adet is not None and len(konum) >= adet:
                break
    konum, uzun = np.array(konum, dtype=np.int64), np.array(uzun, dtype=np.int64)
    sira = np.argsort(-uzun, kind="stable")
    tablo = np.stack([konum[sira], uzun[sira]], axis=1)
    if adet is None:
        np.save(onbellek, tablo)
    return tablo


class SahteEmb:
    """--deneme icin: modelsiz, rastgele ama sabit vektorler."""
    def encode_document(self, metinler, **kw):
        import numpy as np
        out = []
        for m in metinler:
            r = np.random.default_rng(abs(hash(m)) % (2**32))
            v = r.standard_normal(2048).astype("float32")
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adet", type=int, default=None, help="sadece ilk N madde (deneme)")
    ap.add_argument("--parca-basina", type=int, default=3, help="her maddeden en fazla kac paragraf")
    ap.add_argument("--grup", type=int, default=2000, help="bir seferde kac madde")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--deneme", action="store_true", help="modelsiz sahte vektorlerle dene")
    a = ap.parse_args()

    global CIKIS
    import numpy as np
    if a.deneme:
        CIKIS = CIKIS + "-deneme"
    elif a.adet:
        CIKIS = CIKIS + "-test"
    os.makedirs(CIKIS, exist_ok=True)
    tablo = tarama(a.adet)
    toplam_madde = len(tablo)
    grup_sayisi = (toplam_madde + a.grup - 1) // a.grup
    print("Indekslenecek madde: %d  |  grup sayisi: %d" % (toplam_madde, grup_sayisi), flush=True)

    db = sqlite3.connect(os.path.join(CIKIS, "parcalar.db"))
    db.execute("CREATE TABLE IF NOT EXISTS p (grup INTEGER, sira INTEGER, baslik TEXT, url TEXT, metin TEXT)")
    db.execute("CREATE INDEX IF NOT EXISTS ix ON p (grup, sira)")
    db.execute("CREATE TABLE IF NOT EXISTS biten (grup INTEGER PRIMARY KEY, adet INTEGER)")
    db.commit()
    biten = {g: n for g, n in db.execute("SELECT grup, adet FROM biten")}

    if a.deneme:
        emb = SahteEmb()
    else:
        import torch
        from sentence_transformers import SentenceTransformer
        emb = SentenceTransformer(EMB, trust_remote_code=True, model_kwargs={"dtype": torch.bfloat16})
        emb.max_seq_length = 512

    dur = {"x": False}
    signal.signal(signal.SIGINT, lambda s, f: dur.__setitem__("x", True))

    t0 = time.time()
    islenen = 0
    ort_parca = None
    f = open(JSONL, "rb")
    for g in range(grup_sayisi):
        if g in biten:
            continue
        if dur["x"]:
            break
        parcalar, metinler = [], []
        for konum, _ in tablo[g * a.grup:(g + 1) * a.grup]:
            f.seek(int(konum))
            d = json.loads(f.readline())
            for c in parcala(d["metin"])[:a.parca_basina]:
                parcalar.append((d["baslik"], d.get("url", ""), c))
                metinler.append(d["baslik"] + ": " + c)
        if not parcalar:
            db.execute("INSERT OR REPLACE INTO biten VALUES (?,?)", (g, 0))
            db.commit()
            continue
        vek_parcalari = []
        for i in range(0, len(metinler), 256):
            if dur["x"]:
                break
            v = emb.encode_document(metinler[i:i + 256], batch_size=a.batch, normalize_embeddings=True,
                                    show_progress_bar=False)
            vek_parcalari.append(np.asarray(v, dtype=np.float32))
            islenen_simdi = islenen + sum(len(x) for x in vek_parcalari)
            gecen = time.time() - t0
            hiz = islenen_simdi / gecen if gecen > 0 else 0
            ort = ort_parca or len(parcalar) / max(len(tablo[g * a.grup:(g + 1) * a.grup]), 1)
            kalan = (toplam_madde - g * a.grup) * ort - (i + len(vek_parcalari[-1]))
            sa = kalan / hiz / 3600 if hiz > 0 else 0
            print("\rGrup %d/%d | %d/%d paragraf | %.1f paragraf/sn | kalan ~%.1f saat   " %
                  (g + 1, grup_sayisi, min(i + 256, len(metinler)), len(metinler), hiz, sa), end="", flush=True)
        if dur["x"]:
            break
        vek = np.concatenate(vek_parcalari).astype(np.float16)
        gecici = os.path.join(CIKIS, "v_%04d.tmp.npy" % g)
        np.save(gecici, vek)
        os.replace(gecici, os.path.join(CIKIS, "v_%04d.npy" % g))
        db.execute("DELETE FROM p WHERE grup=?", (g,))
        db.executemany("INSERT INTO p VALUES (?,?,?,?,?)",
                       [(g, j, b, u, c) for j, (b, u, c) in enumerate(parcalar)])
        db.execute("INSERT OR REPLACE INTO biten VALUES (?,?)", (g, len(parcalar)))
        db.commit()
        islenen += len(parcalar)
        ort_parca = len(parcalar) / len(tablo[g * a.grup:(g + 1) * a.grup])
        print()
    f.close()
    biten = {g: n for g, n in db.execute("SELECT grup, adet FROM biten")}
    print("\n%s | biten grup: %d/%d | toplam paragraf: %d" %
          ("DURDURULDU (tekrar calistirirsan kaldigi yerden devam eder)" if dur["x"] else "BITTI",
           len(biten), grup_sayisi, sum(biten.values())), flush=True)


if __name__ == "__main__":
    main()
