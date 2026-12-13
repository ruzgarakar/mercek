# Mercek

Tübitak dil modelleri ile geliştirilen, tamamen yerli yapay zeka araştırma ve bilgi alma aracı.

**Built with Bilge** · **Bilge ile geliştirilmiştir** — https://bilge.gov.tr/license

> Mercek bağımsız bir projedir. TÜBİTAK BİLGEM ile bağlantılı değildir, onun resmî bir ürünü veya görüşü değildir.

Mercek, **tamamen kendi bilgisayarında çalışan**, Türkçe bir araştırma ve öğrenme asistanıdır. TÜBİTAK'ın **Bilge** modelleriyle Türkçe Vikipedi'de arama yapar, bulduğu paragraflara dayanarak kısa bir cevap yazar ve **her cümlenin hangi kaynaktan geldiğini** gösterir. Kaynakla eşleşmeyen cümleleri "kaynakta doğrulanamadı" diye işaretler.

## Özellikler

- **Kaynaklı cevap:** Her cevabın yanında kaynak kartları vardır, cümle sonundaki numaraya tıklayınca ilgili Vikipedi paragrafı açılır.
- **Gizlilik:** Soruların, cevapların ve sohbet geçmişin hiçbir sunucuya gitmez. Hesap, giriş ve reklam yoktur.
- **Güncel bilgi:** Anahtar (API) gerektirmeyen kaynaklar kullanılır: haber akışları (TRT, AA, NTV), TCMB döviz kurları, Open-Meteo hava durumu ve canlı Vikipedi özeti. Hangi kaynağın ne zaman kullanılacağına soruya bakarak Mercek kendisi karar verir.
- **Sohbet geçmişi:** Sol panelde geçmiş listesi, takip sorusu ("peki onun doğum yeri?"), "yeniden üret" ve geçmişte arama vardır. Geçmiş yalnızca `~/mercek-gecmis` klasöründe durur.
- **Dürüst uyarılar:** Kaynağında doğrulanamayan cümleler ve güncel olmayabilecek cevaplar ekranda işaretlenir.

> Mercek bir araştırma yardımcısıdır, doğruluk garantisi vermez. Özellikle "en son / kaç kez / hangi yıl" gibi ayrıntı sorularında yanılabilir. Önemli bilgileri kaynaktan doğrula.

## Gereksinimler

- Apple Silicon (M1/M2/M3/M4/M5) Mac modellerine uygundur. Windows, Linux ve Intel tabanlı Mac'lerde çalışmaz, çünkü model MLX ile çalışır ve MLX yalnızca Apple çipleri içindir. 24 GB RAM ile test edildi; daha az bellekte Bilge-9B zorlanabilir.
- Python 3.9 veya üstü
- Yaklaşık 40 GB boş disk (modeller + Vikipedi + indeks)
- Bilge modellerini indirme ve lisansını kabul etme (aşağıda)

## Kurulum

```bash
git clone https://github.com/ruzgarakar/mercek.git
cd mercek
python3 -m venv mercek-env && source mercek-env/bin/activate
pip install -r requirements.txt
```

### 1. Bilge modelleri

**Bilge-9B-base** ve **Bilge-embedding-1B** modellerini TÜBİTAK'ın resmî sayfasından indir. İndirirken lisans koşullarını kendin okuyup kabul edersin. Modeller bu depoda **yoktur**.

- Model sayfası ve indirme formları: https://bilge.gov.tr/acik-modellerimiz/
- Lisans: https://bilge.gov.tr/license

Klasörler şu adlarda olmalı, ya da aşağıdaki ortam değişkenleriyle yol gösterirsin:

```
~/mercek-model/Bilge-embedding-1B
~/mercek-model/Bilge-9B-8bit        # MLX biçiminde, 8 bit
```

9B modeli MLX 8 bit biçimine şöyle çevirebilirsin (indirdiğin dosyaların biçimine göre değişebilir):

```bash
python -m mlx_lm convert --hf-path /yol/Bilge-9B-base -q --q-bits 8 --mlx-path ~/mercek-model/Bilge-9B-8bit
```

### 2. Vikipedi'yi indir ve indeksle

```bash
python vikipedi_indir.py                    # ~/vikipedi-tr.jsonl dosyasını oluşturur
caffeinate -i python mercek_indexle_tum.py  # ~/mercek-index-tum klasörünü oluşturur
```

İndeksleme birkaç saat sürer. Durdurup (Control+C) tekrar çalıştırırsan kaldığı yerden devam eder. Önce küçük bir deneme için: `python mercek_indexle_tum.py --adet 600`.

### 3. Çalıştır

```bash
python mercek_web.py
```

Terminalde "Mercek hazir" yazınca tarayıcıda `http://127.0.0.1:8765` adresini aç. İlk açılışta indeksin yüklenmesi 10–30 saniye sürer. Kapatmak için Terminal'de Control+C.

## Nasıl çalışır?

1. Sorun, Bilge-embedding ile sayısal bir vektöre çevrilir.
2. Vikipedi indeksinde en yakın paragraflar bulunur, anahtar kelimelerle yeniden sıralanır.
3. Güncel bir soruysa haber akışları, kur veya hava durumu da kaynak olarak eklenir.
4. Bilge-9B, **yalnızca bu kaynaklara dayanarak** kısa bir cevap yazar.
5. Her cümle kaynak paragraflarla karşılaştırılır; eşleşmeyenler işaretlenir.

## Proje dosyaları

| Dosya | Görevi |
|---|---|
| `mercek3.py` | Arama, kaynak seçimi, cevap üretimi, güncel veri kaynakları |
| `mercek_web.py` | Web arayüzü ve sohbet geçmişi (Flask) |
| `vikipedi_indir.py` | Türkçe Vikipedi'yi indirip JSONL dosyasına çevirir |
| `mercek_indexle_tum.py` | Vikipedi'yi vektörlere çevirir (kesilirse devam eder) |
| `NOTICE.md` | Kullanılan veri ve modellerin lisansları |

## Ayarlar (isteğe bağlı)

| Ortam değişkeni | Varsayılan | Anlamı |
|---|---|---|
| `MERCEK_LLM` | `~/mercek-model/Bilge-9B-8bit` | Dil modeli klasörü |
| `MERCEK_EMBEDDING` | `~/mercek-model/Bilge-embedding-1B` | Arama (embedding) modeli |
| `MERCEK_INDEKS` | `~/mercek-index-tum` | Vikipedi indeksi |
| `MERCEK_GECMIS` | `~/mercek-gecmis` | Sohbet geçmişi klasörü |
| `MERCEK_JSONL` | `~/vikipedi-tr.jsonl` | İndirilen Vikipedi dosyası |

## Sorun giderme

- **Sayfa açılmıyor / "port kullanımda":** Eski Mercek hâlâ açıktır. `lsof -nP -iTCP:8765 -sTCP:LISTEN` ile PID'yi bul, `kill PID` ile kapat.
- **`NotOpenSSLWarning` uyarısı:** macOS'in Python'unda çıkan zararsız bir uyarıdır.
- **"Bu konuda kaynaklarda yeterli bilgi bulamadım":** Soruyu başka kelimelerle yaz. Sorudaki bir kelime kaynaklarda hiç geçmiyorsa cevap verilmez; bu bilerek böyledir.
- **İlk açılış yavaş:** İndeksin belleğe yüklenmesi 10–30 saniye sürer, sonraki sorular hızlıdır.
- **Bellek yetmiyor:** Başka uygulamaları kapat. 24 GB'tan az RAM'de 9B model yavaşlayabilir.

## Gizlilik

Soruların ve cevapların bu bilgisayardan çıkmaz. Dışarıya yalnızca şunlar gider: haber akışı ve TCMB adresleri (herkese açık dosyalar), hava sorularında **şehir adı** (Open-Meteo) ve tanım/güncel sorularda **madde başlığı** (Vikipedi). Soru metninin kendisi hiçbir servise gönderilmez. Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka cihazlar erişemez.

## Bilinen sınırlar

- Vikipedi görüntüsü Kasım 2023 tarihlidir. Güncel haber kaynaklarında bulunamayan güncel sorularda cevabın altında uyarı çıkar.
- Her maddeden yalnızca ilk 3 paragraf indekslenir; derindeki ayrıntılar cevaba girmez.
- Sunucu aynı anda tek soruya cevap verir. Tek kullanıcı için tasarlandı, internete açmak için yazılmadı. Bu yüzden hesap/giriş yoktur.
- Altın, borsa, kripto gibi piyasa verileri için kaynak yoktur.

## Katkı

Hata bildirimi ve öneriler için GitHub'da **Issues** bölümünü kullanabilirsin.

## Lisans ve atıflar

- Kod: MIT (`LICENSE`).
- Modeller: **Built with Bilge** — https://bilge.gov.tr/license. Mercek, TÜBİTAK BİLGEM ile bağlantılı değildir ve cevapları TÜBİTAK'ın görüşü değildir.
- Türkçe Vikipedi içeriği CC BY-SA 4.0 lisanslıdır; diğer veri kaynakları için `NOTICE.md` dosyasına bak.
