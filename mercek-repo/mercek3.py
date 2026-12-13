import os, json, re
from collections import defaultdict

# Yollar: ortam degiskeniyle degistirilebilir (MERCEK_INDEKS, MERCEK_EMBEDDING, MERCEK_LLM)
IDX = os.path.expanduser("~/mercek-index")  # eski kucuk indeks (yoksa kullanilmaz)
IDX2 = os.environ.get("MERCEK_INDEKS") or os.path.expanduser("~/mercek-index-tum")  # tum Vikipedi indeksi
ADAY = 400  # buyuk indekste once vektore gore bu kadar aday alinir, sonra anahtar kelimeyle yeniden siralanir
EMB = os.environ.get("MERCEK_EMBEDDING") or os.path.expanduser("~/mercek-model/Bilge-embedding-1B")
LLM = os.environ.get("MERCEK_LLM") or os.path.expanduser("~/mercek-model/Bilge-9B-8bit")
ESIK = 0.45
TOPLAM = 5
ANA_MADDE_PARCA = 3
KAPSAM_ORAN = 0.75  # baska maddeden paragraf: sorudaki anlamli kelimelerin en az bu kadari hem metinde hem BASLIKTA gecmeli
YAKIN_FARK = 0.15  # baska maddeden paragraf, ancak puani en iyi puana bu kadar yakinsa alinir

# Kelime govdesi (ilk 5 harf) olarak atlanacak genel kelimeler
DURAK_KOK = {
    "nedir", "nasil", "nasıl", "nerede", "kimdi", "hangi", "neler", "icin", "için", "olan",
    "anlat", "tarih", "zaman", "söyle", "soyle", "bilgi", "hakkı", "hakki", "neden", "nicin",
    "kadar", "midir", "mudur", "müdür", "olmuş", "olmus", "bana", "lütfe", "lutfe", "açıkl",
    "acikl", "ver", "verir", "nelerd", "nedenl", "kaç", "olara", "yapıl", "yapil",
}
KAYNAKCA = ("ISBN", "Wayback", "Arşivlendi", "Erişim tarihi", "doi:")

S = {}


def tr_kucuk(s):
    return s.replace("İ", "i").replace("I", "ı").lower()


_FOLD = str.maketrans("üöşçğı", "uoscgi")


def katla(k):
    """Turkce harfleri sadelestirir (yazim hatasi karsilastirmasi icin)."""
    return k.translate(_FOLD)


def bir_harf_farki(a, b):
    """a ve b arasinda en fazla bir harf eksik/fazla/yanlis (ya da iki harf yer degistirmis) mi?"""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        fark = [i for i in range(len(a)) if a[i] != b[i]]
        if len(fark) == 1:
            return True
        return len(fark) == 2 and fark[1] == fark[0] + 1 and a[fark[0]] == b[fark[1]] and a[fark[1]] == b[fark[0]]
    kisa, uzun = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(kisa) and kisa[i] == uzun[i]:
        i += 1
    return kisa[i:] == uzun[i + 1:]


def durak_yazim_hatasi(q):
    """'zman', 'nerde', 'kimdr' gibi genel soru kelimelerinin eksik harfli halleri mi?"""
    if len(q) < 4:
        return False
    qk = katla(q)
    for d in DURAK_KOK:
        dk = katla(d)
        if len(qk) == len(dk) - 1 and bir_harf_farki(qk, dk):
            return True
        if len(qk) == len(dk) and qk != dk and sorted(qk) == sorted(dk) and bir_harf_farki(qk, dk):
            return True
    return False


def kok_var_mi(q, metin_kokleri, katli=None):
    """q govdesi metin govdeleri arasinda var mi? Once birebir, sonra yazim hatasi toleransiyla (5+ harfli govdelerde)."""
    if q in metin_kokleri:
        return True
    if katli is None:
        katli = {katla(t) for t in metin_kokleri}
    qk = katla(q)
    if qk in katli:
        return True
    if len(q) < 5:
        return False
    return any(len(t) in (len(qk) - 1, len(qk), len(qk) + 1) and t[:1] == qk[:1] and bir_harf_farki(qk, t)
               for t in katli)


def kokler(s):
    toks = [k[:5] for k in re.findall(r"\w+", tr_kucuk(s)) if len(k) >= 4]
    ayik = {k for k in toks if k not in DURAK_KOK}
    return ayik if ayik else set(toks)


KISA_DURAK = {"bir", "ile", "kim", "gibi", "veya", "bana", "beni", "için", "icin", "hem", "ama"}


def kapsam_kokler(s):
    """Sorudaki anlamli kelime govdeleri (3 harfliler dahil)."""
    out = {}
    for k in re.findall(r"\w+", tr_kucuk(s)):
        if len(k) < 3 or k in KISA_DURAK:
            continue
        g = k[:5]
        if g in DURAK_KOK:
            continue
        out[g] = k
    return out


def eksik_kelimeler(soru, sonuc):
    """Sorudaki kelimelerden kaynak paragraflarinda hic gecmeyenleri dondurur."""
    q = kapsam_kokler(soru)
    metin_kokleri = set()
    for p, s in sonuc:
        for k in re.findall(r"\w+", tr_kucuk(p["baslik"] + " " + p["metin"])):
            metin_kokleri.add(k[:5])
    katli = {katla(t) for t in metin_kokleri}
    eksik = [orj for g, orj in q.items()
             if not kok_var_mi(g, metin_kokleri, katli) and not durak_yazim_hatasi(g)]
    izin = len(q) // 3
    return eksik, len(eksik) > izin


def tum_indeks_var():
    return os.path.exists(os.path.join(IDX2, "parcalar.db"))


def tum_indeks_oku():
    """Biten gruplarin vektorlerini tek bir fp16 matrise yukler; metinler sqlite'ta kalir."""
    import numpy as np
    import sqlite3
    db = sqlite3.connect(os.path.join(IDX2, "parcalar.db"), check_same_thread=False)
    biten = dict(db.execute("SELECT grup, adet FROM biten ORDER BY grup"))
    gruplar = [g for g, n in sorted(biten.items())
               if n > 0 and os.path.exists(os.path.join(IDX2, "v_%04d.npy" % g))]
    toplam = sum(biten[g] for g in gruplar)
    ilk = np.load(os.path.join(IDX2, "v_%04d.npy" % gruplar[0]), mmap_mode="r")
    arr = np.empty((toplam, ilk.shape[1]), dtype=np.float16)
    ofs = [0]
    for g in gruplar:
        v = np.load(os.path.join(IDX2, "v_%04d.npy" % g))
        arr[ofs[-1]:ofs[-1] + len(v)] = v
        ofs.append(ofs[-1] + len(v))
    return db, arr, gruplar, np.array(ofs)


def satir_getir(i):
    """Genel sira numarasindan (i) paragrafin baslik/url/metin bilgisini getirir."""
    np = S["np"]
    k = int(np.searchsorted(S["ofs"], i, side="right")) - 1
    grup, sira = S["gruplar"][k], int(i - S["ofs"][k])
    b, u, m = S["db"].execute("SELECT baslik, url, metin FROM p WHERE grup=? AND sira=?", (grup, sira)).fetchone()
    return {"baslik": b, "url": u, "metin": m, "grup": grup, "sira": sira}


TANIM_KALIP = re.compile(r"\b(nedir|nelerdir|ne demek|kimdir|kimdi|ne anlama gelir|nedir ki)\b")


def tanim_mi(soru):
    """'X nedir / kimdir' gibi tanim sorusu mu?"""
    return TANIM_KALIP.search(tr_kucuk(soru)) is not None


def ilk_parca(p):
    """Paragrafin ait oldugu maddenin ilk (tanim) paragrafini dondurur; bulamazsa None."""
    if S.get("mod") != "tum" or "sira" not in p:
        return None
    s_ = p["sira"]
    for _ in range(4):
        if s_ <= 0:
            break
        r = S["db"].execute("SELECT baslik FROM p WHERE grup=? AND sira=?", (p["grup"], s_ - 1)).fetchone()
        if r and r[0] == p["baslik"]:
            s_ -= 1
        else:
            break
    if s_ == p["sira"]:
        return p
    b, u, m = S["db"].execute("SELECT baslik, url, metin FROM p WHERE grup=? AND sira=?", (p["grup"], s_)).fetchone()
    return {"baslik": b, "url": u, "metin": m, "grup": p["grup"], "sira": s_}


def yukle():
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from mlx_lm import load
    S["np"] = np
    S["torch"] = torch
    if tum_indeks_var():
        print("Tum Vikipedi indeksi yukleniyor (10-30 saniye)...", flush=True)
        db, arr, gruplar, ofs = tum_indeks_oku()
        S["db"], S["gruplar"], S["ofs"], S["mod"] = db, gruplar, ofs, "tum"
        S["cihaz"] = "mps" if torch.backends.mps.is_available() else "cpu"
        S["vek"] = torch.from_numpy(arr).to(S["cihaz"])
        del arr
        print("Indeks: %d paragraf" % int(ofs[-1]), flush=True)
    else:
        S["mod"] = "eski"
        S["vek"] = torch.from_numpy(np.load(os.path.join(IDX, "vektorler.npy")))
        with open(os.path.join(IDX, "parcalar.json"), encoding="utf-8") as f:
            S["parcalar"] = json.load(f)
        S["kok"] = [kokler(p["baslik"] + " " + p["metin"]) for p in S["parcalar"]]
    S["emb"] = SentenceTransformer(EMB, trust_remote_code=True, model_kwargs={"dtype": torch.bfloat16})
    S["llm"], S["tok"] = load(LLM)


def emb_skor(soru):
    """Vektor benzerligine gore (paragraflar, skorlar) dondurur. Buyuk indekste sadece en iyi ADAY tanesi."""
    np, torch = S["np"], S["torch"]
    q = torch.from_numpy(S["emb"].encode_query([soru], normalize_embeddings=True)[0]).float()
    if S.get("mod") == "tum":
        sk = (S["vek"] @ q.to(S["cihaz"]).half()).float().cpu().numpy()
        k = min(ADAY, len(sk))
        idx = np.argpartition(-sk, k - 1)[:k]
        idx = idx[np.argsort(-sk[idx])]
        return [satir_getir(i) for i in idx], sk[idx]
    return S["parcalar"], (S["vek"].float() @ q).numpy()


def baslik_uyumu(soru, baslik):
    """Sorudaki anlamli kelimelerin kacta kaci madde basliginda geciyor (0-1). Anlamli kelime yoksa 1."""
    q = set(kapsam_kokler(soru).keys())
    if not q:
        return 1.0
    b = {k[:5] for k in re.findall(r"\w+", tr_kucuk(baslik)) if len(k) >= 3}
    return len(q & b) / len(q)


def ara(soru):
    np = S["np"]
    parcalar, emb = emb_skor(soru)
    koklist = S["kok"] if S.get("mod") != "tum" else [kokler(p["baslik"] + " " + p["metin"]) for p in parcalar]
    sk = kokler(soru)
    skor = np.zeros(len(parcalar))
    for i, p in enumerate(parcalar):
        e = sum(1 for q in sk if kok_var_mi(q, koklist[i]))
        hepsi = 0.30 if sk and e == len(sk) else 0.0
        kismi = 0.10 * e / max(len(sk), 1)
        ceza = -0.40 if any(k in p["metin"] for k in KAYNAKCA) else 0.0
        skor[i] = emb[i] + hepsi + kismi + ceza
    ilk = list(np.argsort(-skor)[:12])
    en_iyi = skor[ilk[0]]
    toplam = defaultdict(float)
    for i in ilk:
        if skor[i] > ESIK - 0.15:
            toplam[parcalar[i]["baslik"]] += skor[i]
    ana = max(toplam, key=toplam.get) if toplam else parcalar[ilk[0]]["baslik"]
    secilen = []
    for i in ilk:
        if parcalar[i]["baslik"] == ana and len(secilen) < ANA_MADDE_PARCA:
            secilen.append(i)
    for i in ilk:
        if len(secilen) >= TOPLAM:
            break
        kapsam = sum(1 for q in sk if kok_var_mi(q, koklist[i])) / max(len(sk), 1)
        if (i not in secilen and skor[i] >= en_iyi - YAKIN_FARK and kapsam >= KAPSAM_ORAN
                and baslik_uyumu(soru, parcalar[i]["baslik"]) >= KAPSAM_ORAN):
            secilen.append(i)
    sonuc = [(parcalar[i], skor[i]) for i in secilen]
    ana_p = [(p, sk_) for p, sk_ in sonuc if p["baslik"] == ana]
    diger = [(p, sk_) for p, sk_ in sonuc if p["baslik"] != ana]
    if ana_p and tanim_mi(soru):
        lead = ilk_parca(ana_p[0][0])
        if lead is not None and all(p.get("sira") != lead.get("sira") for p, _ in ana_p):
            ana_p.append((lead, max(sk_ for _, sk_ in ana_p)))
    # ana maddenin paragraflari Vikipedi'deki orijinal sirasiyla (tanim paragrafi basta)
    ana_p.sort(key=lambda t: (t[0].get("grup", 0), t[0].get("sira", 0)))
    if tanim_mi(soru):
        ana_p = ana_p[:2]
    return en_iyi, ana_p + diger


# ---------- Guncel bilgi: zaman gerektiren sorularin tespiti ----------
GUNCEL_KALIP = re.compile(
    r"\b(bugün|bugun|dün|yarın|şu an|şuan|şimdi|şimdiki|şu anki|güncel|son dakika|son durum|son gelişme|haber|haberler|"
    r"bu hafta|bu ay|bu yıl|geçen hafta|2025|2026|fiyat|fiyatı|kaç tl|kaç lira|dolar|euro|altın|borsa|bitcoin|"
    r"hava durumu|maç|maçı|skor|puan durumu|seçim|kim kazandı|enflasyon|faiz|asgari ücret|deprem|"
    r"açıkladı|mevcut|halen|hâlâ|yeni model|çıkış tarihi|hava nasıl|sıcaklık|kaç derece|sterlin|döviz|kuru|değeri|değerli|piyasa değeri|en son|ne zaman çıkacak|ne zaman çıkar|çıkacak mı|vizyona girecek|vizyona girer|ne zaman vizyona|ne zaman başlayacak|ne zaman olacak|ne zaman yapılacak|kaç kişi yaşıyor|nüfusu kaç)\b")
HABER_KALIP = re.compile(r"\b(haber|haberler|son dakika|son durum|son gelişme|bugün|bugun|dün|açıkladı|deprem|maç|skor)\b")


def guncel_mi(soru):
    """Soru zamanla degisebilecek bir bilgi mi soruyor? (Vikipedi Kasim 2023 verisi eski kalabilir.)"""
    return GUNCEL_KALIP.search(tr_kucuk(soru)) is not None


def tarih_duzelt(t):
    """RSS/ISO tarihini '13 Ara 2026' bicimine cevirir; cozemezse bos dondurur."""
    if not t:
        return ""
    try:
        import datetime
        from email.utils import parsedate_to_datetime
        try:
            d = parsedate_to_datetime(str(t))
        except Exception:
            d = datetime.datetime.fromisoformat(str(t).replace("Z", "+00:00"))
        ay = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"][d.month - 1]
        return "%d %s %d" % (d.day, ay, d.year)
    except Exception:
        return ""


# ---------- Guncel bilgi: RSS haber akislari + anahtarsiz resmi kaynaklar (API anahtari gerekmez) ----------
RSS_KAYNAKLARI = [
    ("https://www.trthaber.com/manset_articles.rss", "TRT Haber"),
    ("https://www.aa.com.tr/tr/rss/default?cat=guncel", "Anadolu Ajansı"),
    ("https://www.ntv.com.tr/gundem.rss", "NTV"),
    ("https://www.aa.com.tr/tr/rss/default?cat=spor", "AA Spor"),
    ("https://www.aa.com.tr/tr/rss/default?cat=ekonomi", "AA Ekonomi"),
]
RSS_SURE = 600            # saniye: haber akislari bu kadar sure onbellekte tutulur
RSS_ESKI_GUN = 7          # bundan eski haberler atilir
VARSAYILAN_SEHIR = "Arsuz"
_HABER = {"zaman": 0.0, "liste": []}
GUNCEL_DURAK = {"haber", "bugün", "bugun", "dün", "dun", "son", "dakik", "durum", "geliş", "gelis", "günce", "gunce",
                "oldu", "olmuş", "yarın", "şimdi", "simdi", "hakkı", "hakki", "neler", "nedir", "güncel", "guncel"}
KUR_KALIP = re.compile(r"\b(dolar|doları|euro|avro|sterlin|pound|frank|yen|ruble|riyal|döviz|kur|kuru|kaç tl|kaç lira)\b")
HAVA_KALIP = re.compile(r"\b(hava|havalar|sıcaklık|kaç derece|yağmur|yağış|kar yağ)")
KUR_KODLARI = [("dolar", "USD"), ("euro", "EUR"), ("avro", "EUR"), ("sterlin", "GBP"), ("pound", "GBP"),
               ("frank", "CHF"), ("yen", "JPY"), ("ruble", "RUB"), ("riyal", "SAR")]
HAVA_DURAK = {"bugün", "bugun", "yarın", "yarin", "şu", "şuan", "an", "anda", "hava", "havası", "havalar", "durumu", "durum",
              "nasıl", "nasil", "kaç", "kac", "derece", "mi", "mı", "mu", "mü", "ne", "kadar", "var", "olacak", "bu", "hafta",
              "sıcaklık", "sicaklik", "yağmur", "yağış", "yağacak", "yağıyor", "acaba", "bana", "söyle", "olur", "şimdi",
              "sıcak", "soğuk", "bugünkü", "yarınki", "ve", "için", "icin", "bir", "şehirde", "ilde", "kar", "yağ", "mı", "mi"}
WMO = {0: "açık", 1: "çoğunlukla açık", 2: "parçalı bulutlu", 3: "kapalı", 45: "sisli", 48: "kırağılı sis",
       51: "hafif çisenti", 53: "çisenti", 55: "yoğun çisenti", 56: "dondurucu çisenti", 57: "yoğun dondurucu çisenti",
       61: "hafif yağmurlu", 63: "yağmurlu", 65: "kuvvetli yağmurlu", 66: "dondurucu yağmur", 67: "kuvvetli dondurucu yağmur",
       71: "hafif karlı", 73: "karlı", 75: "yoğun karlı", 77: "kar taneli", 80: "hafif sağanak", 81: "sağanak",
       82: "şiddetli sağanak", 85: "hafif kar sağanağı", 86: "kar sağanağı", 95: "gök gürültülü fırtına",
       96: "dolu ihtimalli fırtına", 99: "şiddetli dolulu fırtına"}


def _indir(url, sure=8):
    import urllib.request
    istek = urllib.request.Request(url, headers={"User-Agent": "Mercek/1.0 (yerel arastirma asistani)",
                                                 "Accept": "application/xml,application/rss+xml,application/atom+xml,application/json,*/*"})
    with urllib.request.urlopen(istek, timeout=sure) as r:
        return r.read()


def _yerel(etiket):
    return etiket.rsplit("}", 1)[-1]


def _html_temizle(t):
    import html as _h
    t = re.sub(r"<[^>]*>", " ", t or "")
    return re.sub(r"\s+", " ", _h.unescape(t)).strip()


def _zaman(t):
    """RSS/Atom tarihini epoch saniyeye cevirir; cozemezse 0."""
    if not t:
        return 0.0
    try:
        import datetime
        from email.utils import parsedate_to_datetime
        try:
            d = parsedate_to_datetime(str(t))
        except Exception:
            d = datetime.datetime.fromisoformat(str(t).strip().replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=datetime.timezone.utc)
        return d.timestamp()
    except Exception:
        return 0.0


def rss_oku(veri, ad):
    """RSS 2.0 ya da Atom icerigini (bytes) haber listesine cevirir."""
    import xml.etree.ElementTree as ET
    kok = ET.fromstring(veri)
    sonuc = []
    for el in kok.iter():
        if _yerel(el.tag) not in ("item", "entry"):
            continue
        alan = {}
        for c in list(el):
            ad_ = _yerel(c.tag)
            if ad_ == "link":
                href = c.attrib.get("href")
                if href and c.attrib.get("rel", "alternate") == "alternate":
                    alan["link"] = href
                elif (c.text or "").strip() and "link" not in alan:
                    alan["link"] = c.text.strip()
            elif ad_ in ("title", "description", "summary", "pubDate", "published", "updated", "id", "guid"):
                alan.setdefault(ad_, c.text or "")
        baslik = _html_temizle(alan.get("title"))
        link = (alan.get("link") or alan.get("id") or alan.get("guid") or "").strip()
        if not baslik or not link.startswith("https://"):
            continue
        ozet = _html_temizle(alan.get("description") or alan.get("summary"))
        if ozet.lower().startswith(baslik.lower()[:40]):
            ozet = ozet[len(baslik):].lstrip(" .:-")
        tarih = alan.get("pubDate") or alan.get("published") or alan.get("updated") or ""
        metin = baslik + ("." if baslik[-1] not in ".!?" else "") + ((" " + ozet) if ozet else "")
        sonuc.append({"baslik": baslik[:160], "url": link, "metin": metin[:900], "tur": "web", "alan": ad,
                      "tarih": tarih_duzelt(tarih), "zaman": _zaman(tarih)})
    return sonuc


def haberleri_yukle():
    """Tum RSS akislarini ceker (10 dk onbellek). (liste, hata_mesaji) dondurur."""
    import time
    simdi = time.time()
    if _HABER["liste"] and simdi - _HABER["zaman"] < RSS_SURE:
        return _HABER["liste"], None
    toplam, gorulen, basarili = [], set(), 0
    for url, ad in RSS_KAYNAKLARI:
        try:
            for h in rss_oku(_indir(url), ad):
                if h["url"] in gorulen:
                    continue
                if h["zaman"] and simdi - h["zaman"] > RSS_ESKI_GUN * 86400:
                    continue
                gorulen.add(h["url"])
                toplam.append(h)
            basarili += 1
        except Exception:
            continue
    if not basarili:
        return _HABER["liste"], ("Haber akışlarına ulaşılamadı" if not _HABER["liste"] else None)
    _HABER["zaman"], _HABER["liste"] = simdi, toplam
    return toplam, None


def haber_ara(soru, n=3):
    """Sorunun kelimeleriyle en iyi eslesen guncel haberleri dondurur. (liste, hata) dondurur."""
    liste, hata = haberleri_yukle()
    if not liste:
        return [], hata
    q = {g: k for g, k in kapsam_kokler(soru).items() if g not in GUNCEL_DURAK}
    if not q:
        # konu belirtilmemis genel haber sorusu: en yeni haberler, Vikipedi kartlari gosterilmez
        return [dict(h, ozel=True, genel_haber=True) for h in sorted(liste, key=lambda h: -h["zaman"])[:n]], None
    puanli = []
    for h in liste:
        kok = kokler(h["baslik"] + " " + h["metin"])
        katli = {katla(t) for t in kok}
        e = sum(1 for g in q if kok_var_mi(g, kok, katli))
        oran = e / len(q)
        if oran >= 0.6:
            puanli.append((oran, h["zaman"], h))
    puanli.sort(key=lambda t: (-t[0], -t[1]))
    return [h for _, _, h in puanli[:n]], None


def _sayi(x, basamak=2):
    return (("%." + str(basamak) + "f") % float(x)).replace(".", ",")


def kur_bilgisi(soru):
    """TCMB gunluk gosterge kurlarindan sorulan dovizi dondurur (anahtarsiz). Basarisizsa None."""
    import xml.etree.ElementTree as ET
    try:
        kok = ET.fromstring(_indir("https://www.tcmb.gov.tr/kurlar/today.xml"))
    except Exception:
        return None
    t = tr_kucuk(soru)
    istenen = []
    for kelime, kod in KUR_KODLARI:
        if kelime in t and kod not in istenen:
            istenen.append(kod)
    if not istenen:
        istenen = ["USD", "EUR", "GBP"]
    tarih = kok.attrib.get("Tarih", "")
    satirlar = []
    for c in kok.iter("Currency"):
        if c.attrib.get("CurrencyCode") not in istenen:
            continue
        al, sat = (c.findtext("ForexBuying") or "").strip(), (c.findtext("ForexSelling") or "").strip()
        if not al or not sat:
            continue
        birim = (c.findtext("Unit") or "1").strip()
        satirlar.append("%s %s = %s TL (döviz alış), %s TL (döviz satış)" % (
            birim, (c.findtext("Isim") or c.attrib.get("CurrencyCode")).strip(),
            al.replace(".", ","), sat.replace(".", ",")))
    if not satirlar:
        return None
    metin = ("TCMB gösterge kurları (%s tarihli bülten): " % tarih) + "; ".join(satirlar) + \
            ". Bunlar Merkez Bankası gösterge kurlarıdır; piyasadaki anlık kurdan farklı olabilir."
    return {"baslik": "TCMB günlük döviz kurları", "url": "https://www.tcmb.gov.tr/kurlar/today.xml", "metin": metin,
            "tur": "web", "alan": "tcmb.gov.tr", "tarih": tarih_duzelt_gg(tarih), "ozel": True}


def tarih_duzelt_gg(t):
    """'11.12.2026' -> '11 Ara 2026'."""
    try:
        g, a, y = [int(x) for x in t.split(".")]
        ay = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"][a - 1]
        return "%d %s %d" % (g, ay, y)
    except Exception:
        return ""


def sehir_cikar(soru):
    """Sorudaki yer adi adaylarini dondurur: en sondaki (en ozel) once. Her aday icin once tam, sonra ekleri atilmis hali."""
    gruplar = []
    for tok in re.findall(r"[\wçğıöşü]+(?:['’][\wçğıöşü]+)?", tr_kucuk(soru)):
        govde = re.split(r"['’]", tok)[0]
        if len(govde) < 3 or govde in HAVA_DURAK:
            continue
        g = [govde]
        if "'" not in tok and "’" not in tok:
            for ek in ("daki", "deki", "taki", "teki", "da", "de", "ta", "te"):
                if govde.endswith(ek) and len(govde) - len(ek) >= 4:
                    g.append(govde[:-len(ek)])
                    break
        gruplar.append(g)
    adaylar = [ad for g in reversed(gruplar) for ad in g]
    return adaylar or [tr_kucuk(VARSAYILAN_SEHIR)]


def hava_bilgisi(soru):
    """Open-Meteo (anahtarsiz) ile 3 gunluk hava durumu. Basarisizsa None."""
    import urllib.parse
    yer = None
    for ad in sehir_cikar(soru):
        try:
            g = json.loads(_indir("https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&language=tr&countryCode=TR"
                                  % urllib.parse.quote(ad)).decode("utf-8"))
            if g.get("results"):
                yer = g["results"][0]
                break
        except Exception:
            return None
    if not yer:
        return None
    try:
        url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
               "&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code"
               "&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
               "&timezone=auto&forecast_days=3" % (yer["latitude"], yer["longitude"]))
        d = json.loads(_indir(url).decode("utf-8"))
        c, gun = d["current"], d["daily"]
    except Exception:
        return None
    sehir = yer.get("name", "") + (" (%s)" % yer["admin1"] if yer.get("admin1") and yer.get("admin1") != yer.get("name") else "")
    ilk = "%s: şu an %s °C (hissedilen %s °C), %s, nem %%%s, rüzgâr %s km/sa." % (
        sehir, _sayi(c["temperature_2m"], 1), _sayi(c["apparent_temperature"], 1),
        WMO.get(int(c["weather_code"]), "durum bilinmiyor"), int(round(c["relative_humidity_2m"])),
        _sayi(c["wind_speed_10m"], 0))
    etiket = ["Bugün", "Yarın", "Ertesi gün"]
    gunler = []
    for i in range(min(3, len(gun["time"]))):
        yagis = gun.get("precipitation_probability_max", [None] * 3)[i]
        gunler.append("%s (%s): %s, en düşük %s °C, en yüksek %s °C%s" % (
            etiket[i], tarih_duzelt_gg(".".join(reversed(gun["time"][i].split("-")))),
            WMO.get(int(gun["weather_code"][i]), "durum bilinmiyor"), _sayi(gun["temperature_2m_min"][i], 0),
            _sayi(gun["temperature_2m_max"][i], 0), (", yağış ihtimali %%%d" % yagis) if yagis is not None else ""))
    return {"baslik": "%s hava durumu" % sehir, "url": "https://open-meteo.com/",
            "metin": ilk + " " + "; ".join(gunler) + ".", "tur": "web", "alan": "open-meteo.com",
            "tarih": tarih_duzelt(c.get("time")), "ozel": True}


def web_ara(soru, n=4):
    """Guncel kaynaklar (API anahtari gerekmez): TCMB kur, Open-Meteo hava, RSS haberleri. (liste, not) dondurur."""
    t = tr_kucuk(soru)
    sonuc, notlar = [], []
    kur_mu, hava_mu = KUR_KALIP.search(t) is not None, HAVA_KALIP.search(t) is not None
    if kur_mu:
        r = kur_bilgisi(soru)
        if r:
            sonuc.append(r)
        else:
            notlar.append("TCMB kur bilgisine ulaşılamadı")
    if hava_mu:
        r = hava_bilgisi(soru)
        if r:
            sonuc.append(r)
        else:
            notlar.append("hava durumu alınamadı")
    if HABER_KALIP.search(t) or not (kur_mu or hava_mu):
        haberler, hata = haber_ara(soru, 3)
        sonuc.extend(haberler)
        if hata:
            notlar.append(hata)
    if sonuc:
        return sonuc[:n], None
    return [], "; ".join(notlar) or "güncel kaynaklarda (haber akışları, TCMB, Open-Meteo) bu konuda bir şey bulunamadı"


def canli_vikipedi(baslik):
    """tr.wikipedia.org ozet servisinden maddenin GUNCEL giris paragrafini ceker. Basarisizsa None."""
    import urllib.request, urllib.parse
    try:
        url = "https://tr.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(baslik.replace(" ", "_"), safe="")
        istek = urllib.request.Request(url, headers={"User-Agent": "Mercek/1.0 (yerel arastirma asistani)", "Accept": "application/json"})
        with urllib.request.urlopen(istek, timeout=6) as r:
            d = json.loads(r.read().decode("utf-8"))
        if d.get("type") != "standard":
            return None
        metin = (d.get("extract") or "").strip()
        if len(metin) < 40:
            return None
        if len(metin) > 1200:
            kes = metin[:1200]
            k = max(kes.rfind(". "), kes.rfind("? "), kes.rfind("! "))
            metin = kes[:k + 1] if k > 300 else kes
        link = ((d.get("content_urls") or {}).get("desktop") or {}).get("page") or ""
        if not link.startswith("https://"):
            link = "https://tr.wikipedia.org/wiki/" + urllib.parse.quote(baslik.replace(" ", "_"))
        tarih = tarih_duzelt(d.get("timestamp"))
        return {"baslik": d.get("title") or baslik, "url": link, "metin": metin, "tur": "wiki-canli",
                "alan": "tr.wikipedia.org", "tarih": ("Canlı Vikipedi" + (" · " + tarih if tarih else ""))}
    except Exception:
        return None


def canli_yenile(wiki):
    """Ana maddenin eski paragraflarini canli Vikipedi ozetiyle degistirir. (yeni_liste, basarili_mi) dondurur."""
    if not wiki:
        return wiki, False
    ana = wiki[0][0]["baslik"]
    canli = canli_vikipedi(ana)
    if canli is None:
        return wiki, False
    return [(canli, wiki[0][1])] + [(p, sk) for p, sk in wiki if p["baslik"] != ana], True


def kaynak_satiri(n, p):
    if p.get("tur") == "web":
        etiket = "%s, web%s" % (p["baslik"], (", " + p["tarih"]) if p.get("tarih") else "")
        return "Kaynak [%d] (%s): %s\n" % (n, etiket, p["metin"])
    return "Kaynak [%d] (%s): %s\n" % (n, p["baslik"], p["metin"])


def noktalama_oncesi_ekle(cumle, ek):
    if cumle and cumle[-1] in ".!?":
        return cumle[:-1] + " " + ek + cumle[-1]
    return cumle + " " + ek


KISALTMA = re.compile(r"(?:^|\s)(?:M\.Ö|M\.S|Dr|Prof|Doç|St|vb|vs|bk|yy|örn|Müh|Gen|Alb)\.$")


def cumle_bol(metin):
    """Cumleleri boler; 'M.O.' gibi kisaltmalarda ve '17. yuzyil' gibi sira sayilarinda bolmez."""
    parcalar = re.split(r"(?<=[.!?])\s+", metin.strip())
    cikti = []
    for p in parcalar:
        if cikti:
            onceki = cikti[-1]
            kucuk_basla = p[:1].islower()
            rakam_basla = p[:1].isdigit()
            kisaltma = KISALTMA.search(onceki) is not None
            sira_sayi = re.search(r"(?:^|\s)\d{1,2}(?:[-–]\d{1,2})?\.$", onceki) is not None
            if (kisaltma and (kucuk_basla or rakam_basla)) or (sira_sayi and kucuk_basla):
                cikti[-1] = onceki + " " + p
                continue
        cikti.append(p)
    return cikti


def atif_ekle(cevap, kaynaklar):
    """Her cumleyi kaynak paragraflariyla karsilastirip numara ekler.
    Zayif ortusme veya kaynakta olmayan sayi varsa isaretler."""
    kok_k = [kokler(p["metin"]) for p, s in kaynaklar]
    cumleler = cumle_bol(cevap)
    cikti, kullanilan, dogrulanamayan = [], set(), 0
    for c in cumleler:
        temiz = re.sub(r"\s*\[\d+\]", "", c).strip()
        if not temiz:
            continue
        ks = kokler(temiz)
        en, en_skor = None, 0.0
        for n in range(len(kaynaklar)):
            skor = len(ks & kok_k[n]) / max(len(ks), 1)
            if skor > en_skor:
                en, en_skor = n, skor
        sayilar = re.findall(r"\d+(?:\.\d+)*", temiz)
        kaynak_sayilar = set(re.findall(r"\d+(?:\.\d+)*", kaynaklar[en][0]["metin"])) if en is not None else set()
        sayi_ok = en is not None and all(x in kaynak_sayilar for x in sayilar)
        if en is not None and en_skor >= 0.5 and sayi_ok:
            cikti.append(noktalama_oncesi_ekle(temiz, "[%d]" % (en + 1)))
            kullanilan.add(en + 1)
        else:
            cikti.append(noktalama_oncesi_ekle(temiz, "[kaynakta doğrulanamadı]"))
            dogrulanamayan += 1
    return " ".join(cikti), kullanilan, dogrulanamayan


TALIMAT = (
    "Aşağıdaki kaynak metinlere dayanarak soruyu Türkçe, akıcı ve tek bir paragraf halinde, "
    "en az üç cümleyle yanıtla. Madde işareti veya liste kullanma. Sadece kaynaklarda yazan bilgileri kullan; "
    "kaynakta olmayan tarih, sayı veya isim ekleme. Kaynaklarda farklı bilgiler varsa ikisini de belirt. Tarihli web kaynağı ile Vikipedi çelişirse web kaynağının tarihini belirterek onu esas al.\n\n"
    "Kaynak [1] (Van Gölü): Van Gölü Türkiye'nin en büyük gölüdür. Suyu sodalı ve tuzludur. "
    "Gölün yüzölçümü yaklaşık 3.700 kilometrekaredir.\n"
    "Kaynak [2] (Van): Van şehri, Van Gölü'nün doğu kıyısında yer alır. Şehrin tarihi Urartulara kadar uzanır.\n"
    "Soru: Van Gölü nasıl bir göldür?\n"
    "Cevap: Van Gölü Türkiye'nin en büyük gölüdür ve suyu sodalı ve tuzludur. "
    "Gölün yüzölçümü yaklaşık 3.700 kilometrekare olarak verilir. "
    "Van şehri gölün doğu kıyısında bulunur ve şehrin tarihi Urartulara kadar uzanır.\n\n"
)


TALIMAT_TANIM = TALIMAT.replace(
    "akıcı ve tek bir paragraf halinde, en az üç cümleyle yanıtla.",
    "akıcı ve tek bir paragraf halinde, en fazla üç cümleyle yanıtla; önce Kaynak [1]'deki tanımı ver, ayrıntıya girme.")


def talimat_sec(soru):
    return TALIMAT_TANIM if tanim_mi(soru) else TALIMAT


def tekrar_kes(metin):
    """Ayni cumle ikinci kez geliyorsa metni ilk tekrarin oncesinde keser. (kesildi_mi, metin) dondurur."""
    cumleler = cumle_bol(metin)
    gorulen = set()
    for j, c in enumerate(cumleler):
        k = re.sub(r"\W+", " ", tr_kucuk(c)).strip()
        if len(k) >= 15 and k in gorulen:
            return True, " ".join(cumleler[:j])
        gorulen.add(k)
    return False, metin


def uret(prompt, sicaklik=0.0):
    """Cevabi uretir. sicaklik=0 -> hep ayni cevap; >0 ('yeniden uret') -> biraz farkli cevap."""
    from mlx_lm import stream_generate
    ek = {}
    if sicaklik and sicaklik > 0:
        try:
            from mlx_lm.sample_utils import make_sampler
            ek["sampler"] = make_sampler(temp=sicaklik, top_p=0.9)
        except Exception:
            ek = {}
    metin = ""
    for r in stream_generate(S["llm"], S["tok"], prompt, max_tokens=450, **ek):
        metin += r.text
        kes = len(metin)
        dur_var = False
        for dur in ("\nSoru:", "\nKaynak [", "\n\n"):
            k = metin.find(dur)
            if k != -1 and k < kes:
                kes = k
                dur_var = True
        if dur_var:
            metin = metin[:kes]
            break
        if "." in r.text:
            kesildi, metin2 = tekrar_kes(metin)
            if kesildi:
                metin = metin2
                break
    return tekrar_kes(metin.strip())[1].strip()


def cevapla(soru):
    en_iyi, sonuc = ara(soru)
    S["son"] = sonuc
    if en_iyi < ESIK:
        print("\nBu konuda kaynaklarda yeterli bilgi bulamadım.")
        return
    eksik, yetersiz = eksik_kelimeler(soru, sonuc)
    if yetersiz:
        print("\nBu konuda kaynaklarda yeterli bilgi bulamadım. "
              "(Sorudaki şu kelimeler bulunan metinlerde geçmiyor: %s)" % ", ".join(eksik))
        return
    if tanim_mi(soru) or guncel_mi(soru):
        sonuc, _ = canli_yenile(sonuc)
        S["son"] = sonuc
    prompt = talimat_sec(soru)
    for n, (p, s) in enumerate(sonuc, 1):
        prompt += "Kaynak [%d] (%s): %s\n" % (n, p["baslik"], p["metin"])
    prompt += "Soru: %s\nCevap:" % soru
    print("\nYazıyorum...", flush=True)
    ham = uret(prompt)
    if not ham:
        print("\nCevap üretilemedi.")
        return
    metin, kullanilan, dogrulanamayan = atif_ekle(ham, sonuc)
    print("\nCevap: " + metin)
    print("\nKaynaklar:")
    for n, (p, s) in enumerate(sonuc, 1):
        isaret = "*" if n in kullanilan else " "
        print("  %s[%d] %s  %s" % (isaret, n, p["baslik"], p["url"]))
    print("  (* = cevapta kullanılan kaynak)")
    if dogrulanamayan:
        print("\nNot: %d cümle kaynaklarla yeterince eşleşmedi, '!kaynak' yazıp paragrafları kendin kontrol et." % dogrulanamayan)


def main():
    yukle()
    print("Mercek hazir. Cikmak icin bos satir. '!kaynak' = son kaynak paragraflarini goster.")
    while True:
        soru = input("\nSoru: ").strip()
        if not soru:
            break
        if soru == "!kaynak":
            for n, (p, s) in enumerate(S.get("son", []), 1):
                print("\n[%d] %s (puan %.2f)\n%s" % (n, p["baslik"], s, p["metin"]))
            continue
        cevapla(soru)


if __name__ == "__main__":
    main()
