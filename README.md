# mercek
Tübitak dil modelleri ile geliştirilen tamamen yerli yapay zeka araştırma ve bilgi alma aracı

# Mercek

Mercek, **tamamen kendi bilgisayarında çalışan**, Türkçe bir araştırma ve öğrenme asistanıdır. TÜBİTAK'ın **Bilge** modelleriyle Türkçe Vikipedi'de arama yapar, bulduğu paragraflara dayanarak kısa bir cevap yazar ve **her cümlenin hangi kaynaktan geldiğini** gösterir. Kaynakla eşleşmeyen cümleleri "kaynakta doğrulanamadı" diye işaretler.

- Sorun, geçmişin ve hiçbir verin bir sunucuya gitmez. Hesap, giriş, reklam yok.
- Güncel konular için anahtar gerektirmeyen kaynakları kullanır: haber akışları (TRT, AA, NTV), TCMB döviz kurları, Open-Meteo hava durumu, canlı Vikipedi özeti. Hangi kaynağın ne zaman kullanılacağına soruya bakarak kendisi karar verir.
- Sohbet geçmişi, takip sorusu, "yeniden üret" ve geçmişte arama vardır. Geçmiş yalnızca `~/mercek-gecmis` klasöründe durur.

> Mercek bir araştırma yardımcısıdır, doğruluk garantisi vermez. Özellikle "en son / kaç kez / hangi yıl" gibi ayrıntı sorularında yanılabilir. Önemli bilgileri kaynaktan doğrula.

## Gereksinimler

- Apple Silicon (M serisi) Mac. 24 GB RAM ile test edildi. Daha az bellekte Bilge-9B zorlanabilir.
- Python 3.9+
- Yaklaşık 40 GB boş disk (modeller + Vikipedi + indeks)
- Bilge modellerini indirme ve lisansını kabul etme (aşağıda)

## Kurulum

```bash
git clone https://github.com/KULLANICI_ADIN/mercek.git
cd mercek
python3 -m venv mercek-env && source mercek-env/bin/activate
pip install -r requirements.txt
```

### 1. Bilge modelleri

TÜBİTAK'ın Bilge sayfasından **Bilge-9B-base** ve **Bilge-embedding-1B** modellerini indir ve lisans koşullarını kendin kabul et. (Modeller bu depoda yoktur.)
Klasörler şu adlarda olmalı, ya da aşağıdaki ortam değişkenleriyle yol gösterirsin:

```
~/mercek-model/Bilge-embedding-1B
~/mercek-model/Bilge-9B-8bit        # MLX biçiminde, 8 bit
```

9B modeli MLX 8 bit biçimine şöyle çevirebilirsin:

```bash
python -m mlx_lm convert --hf-path /yol/Bilge-9B-base -q --q-bits 8 --mlx-path ~/mercek-model/Bilge-9B-8bit
```

### 2. Vikipedi'yi indir ve indeksle

```bash
python vikipedi_indir.py                    # ~/vikipedi-tr.jsonl dosyasını oluşturur
caffeinate -i python mercek_indexle_tum.py  # ~/mercek-index-tum klasörünü oluşturur
```

İndeksleme birkaç saat sürer. Durdurup tekrar çalıştırırsan kaldığı yerden devam eder. Önce küçük bir deneme için: `python mercek_indexle_tum.py --adet 600`.

### 3. Çalıştır

```bash
python mercek_web.py
```

Terminalde "Mercek hazir" yazınca tarayıcıda `http://127.0.0.1:8765` adresini aç. İlk açılışta indeksin yüklenmesi 10–30 saniye sürer.

## Ayarlar (isteğe bağlı)

| Ortam değişkeni | Varsayılan | Anlamı |
|---|---|---|
| `MERCEK_LLM` | `~/mercek-model/Bilge-9B-8bit` | Dil modeli klasörü |
| `MERCEK_EMBEDDING` | `~/mercek-model/Bilge-embedding-1B` | Arama (embedding) modeli |
| `MERCEK_INDEKS` | `~/mercek-index-tum` | Vikipedi indeksi |
| `MERCEK_GECMIS` | `~/mercek-gecmis` | Sohbet geçmişi klasörü |
| `MERCEK_JSONL` | `~/vikipedi-tr.jsonl` | İndirilen Vikipedi dosyası |

## Gizlilik

Sorun ve cevapların bu bilgisayardan çıkmaz. Dışarıya yalnızca şunlar gider: haber akışı ve TCMB adresleri (herkese açık dosyalar), hava sorularında **şehir adı** (Open-Meteo) ve tanım/güncel sorularda **madde başlığı** (Vikipedi). Soru metninin kendisi hiçbir servise gönderilmez. Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka cihazlar erişemez.

## Bilinen sınırlar

- Vikipedi görüntüsü Kasım 2023 tarihlidir. Güncel haber kaynaklarında bulunamayan güncel sorularda cevabın altında uyarı çıkar.
- Her maddeden yalnızca ilk 3 paragraf indekslenir; derindeki ayrıntılar cevaba girmez.
- Sunucu aynı anda tek soruya cevap verir. Tek kullanıcı için tasarlandı; internete açmak için yazılmadı.
- Tek kullanıcı için tasarlandığından hesap/giriş yoktur.

## Lisans

Kod: MIT (`LICENSE`). Veriler ve modeller için `NOTICE.md` dosyasına bak.
