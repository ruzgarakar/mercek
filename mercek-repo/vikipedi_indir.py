# -*- coding: utf-8 -*-
"""Turkce Vikipedi'yi (Kasim 2023 goruntusu) indirip Mercek'in indeksleyecegi JSONL dosyasina cevirir.

Calistirma:  python vikipedi_indir.py
Cikti:       ~/vikipedi-tr.jsonl   (MERCEK_JSONL ile degistirilebilir)

Veri kaynagi: Hugging Face "wikimedia/wikipedia" (20231101.tr). Icerik CC BY-SA 4.0 lisanslidir (bkz. NOTICE.md).
Indirme birkac yuz MB'tir; internet baglantisi gerekir.
"""
import os, json

CIKTI = os.environ.get("MERCEK_JSONL") or os.path.expanduser("~/vikipedi-tr.jsonl")


def main():
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit("Once su paketi kur:  pip install datasets")
    print("Vikipedi indiriliyor (ilk seferde birkac dakika surer)...", flush=True)
    veri = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train")
    sayi = 0
    gecici = CIKTI + ".tmp"
    with open(gecici, "w", encoding="utf-8") as f:
        for d in veri:
            f.write(json.dumps({"baslik": d["title"], "url": d["url"], "metin": d["text"]}, ensure_ascii=False) + "\n")
            sayi += 1
            if sayi % 50000 == 0:
                print("  %d madde yazildi" % sayi, flush=True)
    os.replace(gecici, CIKTI)
    print("Bitti: %d madde -> %s" % (sayi, CIKTI))
    print("Siradaki adim:  caffeinate -i python mercek_indexle_tum.py")


if __name__ == "__main__":
    main()
