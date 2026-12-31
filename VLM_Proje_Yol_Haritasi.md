# Proje Yol Haritası

SEC 401.2, Project 3: Text and Diagram Reasoning

## Ne araştırıyoruz?

Bir görsel dil modeline aynı yön bulma sorusunu Türkçe metin, İngilizce metin ve resim olarak soruyoruz. Sorunun veriliş biçimi modelin başarısını değiştiriyor mu, buna bakıyoruz.

Her sahneyi üç koşulda da aynı modele, aynı ayarlarla soracağız. Ana modelimiz Qwen3.5-9B. Diğer modeller aşağıdaki **Modeller** bölümünde.

## Modeller

Ana model `Qwen/Qwen3.5-9B`. Yanına Türkçe eğitilmiş modelleri, temel aldıkları orijinal modelle çift olarak koyuyoruz. Bir çiftin iki modeli arasındaki fark, Türkçe eğitimin etkisini gösteriyor. Bütün modeller aynı 64 sahneyi aynı promptlarla çözüyor.

| # | Model (Hugging Face) | Rol | Çifti | Koşullar | Donanım |
|---|---|---|---|---|---|
| 1 | `Qwen/Qwen3.5-9B` | Ana model | — | Hepsi | A100 (T4'te 8-bit) |
| 2 | `google/gemma-3-4b-it` | Temel model | #3 | Hepsi | T4 |
| 3 | `ytu-ce-cosmos/CulTURLU-Gemma3-4B` | Türkçe (YTÜ Cosmos, kültür odaklı) | #2 | Hepsi | T4 |
| 4 | `google/gemma-4-E4B-it` | Temel model | #5 | Hepsi | A100 (T4'te 8-bit) |
| 5 | `AlicanKiraz0/Kizagan-E4B-Turkish-Reasoning-Model` | Türkçe (akıl yürütme odaklı) | #4 | Hepsi | A100 (T4'te 8-bit) |
| 6 | `Qwen/Qwen3.5-27B` | Temel model | #7 | Hepsi | A100 |
| 7 | `Trendyol/Trendyol-Vision-Master` | Türkçe (Trendyol) | #6 | Hepsi | A100 |
| 8 | `AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16` | Türkçe metin modeli | — | Sadece TR ve EN metin | A100 (T4'te 8-bit) |
| 9 | `Qwen/Qwen3.5-4B` | Fine-tuning öncesi | #10 | Hepsi | T4 |
| 10 | Qwen3.5-4B + bizim QLoRA adaptörümüz | Fine-tuning sonrası | #9 | Hepsi | T4 |

Elediğimiz modeller (README'de gerekçesiyle yazılacak):

- `BILGEM-AI/Bilge-gemma3-27b-translate`: çeviri modeli, soru cevaplamak için yapılmamış.
- `BILGEM-AI/Bilge-9B-base`: talimat eğitimi yok. Yerine #8'i kullanıyoruz.
- `Trendyol-Vision-Flash`: 1B, e-ticarete özel.
- `Turkish-LLaVA-v0.1`: 2024'ten kalma, eski kod.

Kurallar:

- Her modelin commit hash'i (`revision=`) sabitlenir ve README'ye yazılır.
- Cevaplar `do_sample=False` ile üretilir, yani her çalıştırmada aynı çıkar.
- Qwen3.5 varsayılan olarak "thinking" modunda açılır. Biz `enable_thinking=False` ile kapatıyoruz.
- Gemma modelleri fp16'da bozuk çıktı veriyor (hep `<pad>`). Bu yüzden her zaman bf16 kullanıyoruz.
- CulTURLU'nun ve Kızağan'ın kendi resim işlemcisi (processor) ayarı yok. Temel modelinkini kullanıyoruz, tokenizer'ları aynı.
- Ana deney A100'de bf16 ile yapılacak. T4'te 8-bit ile yaptığımız denemeler sadece pilot.
- Fine-tuning için eğitim sahneleri ayrı bir seed ile üretilir ve test sahneleriyle çakışmadığı kontrol edilir.

### Ana deney ayarları (31 Aralık 2026'da donduruldu, etiket `v1-frozen`)

- Çekirdek modeller: Qwen3.5-9B, gemma-3-4b-it ↔ CulTURLU-Gemma3-4B, Bilge-9B-Instruct (sadece metin). Diğerleri zaman kalırsa.
- Koşullar: `text_tr`, `text_en`, `image_tr`, `image_en` (resim sorusu iki dilde).
- Prompt düz: "Yalnızca yönün adını yaz." / "Write only the direction." CoT gerekirse iyileştirme çalışması olarak ayrıca koşulur.
- Thinking'i destekleyen modellerde (Qwen3.5) açık, token sınırı 8192. Desteklemeyenlerde kapalı, sınır 64. Sınıra dayanıp cevap yazamayan yanıt geçersiz (`truncated`).
- Motor: llama.cpp `b13854`, bütün modeller 4-bit `Q4_K_M` GGUF; görsel kodlayıcı (mmproj) f16. `temperature=0`, `seed=0`.
- CulTURLU'nun GGUF'unda mmproj yok; görsel kodlayıcısı gemma-3-4b ile bayt bayt aynı olduğu için gemma-3-4b'nin mmproj'u kullanılıyor.
- Donanım: Kaggle 2 x T4. Tam koşu: `kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4`.

Pilot denemenin kodu ve sonuçları `pilot/` klasöründe.

## Sahneler

64 sahnemiz var. Ders sayfası en az 50 istiyor.

- Kişiler 5x5'lik bir alanda duruyor. Metindeki her ilişki bir karelik mesafeyi anlatıyor.
- Sorulan iki kişi aynı satırda, aynı sütunda ya da tam çaprazda. Böylece her sorunun tek bir doğru cevabı oluyor.
- Sekiz yönün her birinden 8 sahne var. Hep aynı yönü söyleyen bir model yüksek puan alamıyor.
- Sahnelerin yarısı 2, yarısı 4 adımda çözülüyor.
- Yarısında cevabı etkilemeyen fazladan bir cümle var.

## İş bölümü

**1. kişi: sahneler.** `generate_cases.py` sahneleri, Türkçe ve İngilizce metinleri ve doğru cevapları üretip `cases.json` dosyasına yazar.

**2. kişi: resimler.** `render_diagram.py` her sahneyi `cases.json` dosyasından okuyup PNG olarak çizer. Kuzey hep yukarıdadır ve resimde kuzey oku bulunur.

**3. kişi: deney ve puanlama.** `run_eval.py` soruları modele gönderir ve yanıtları hiç değiştirmeden kaydeder. `score.py` bu yanıtları puanlar.

Puanlarken "kuzeybatı" yanıtı, içinde "kuzey" geçiyor diye "kuzey" sayılmamalı. Boş, anlamsız ya da birden fazla yön içeren yanıtlar yanlış sayılır. Kaç tane olduklarını ayrıca yazarız.

## Sırayla yapılacaklar

1. **Kısa planı doldurmak.** Araştırma sorusu, koşullar, model ve sahne sayısı ders sayfasındaki plan şablonuna yazılacak.
2. **Pilot yapmak.** 5-10 sahneyi üç koşulda da deneyeceğiz. Metinler doğru mu, resimler okunuyor mu, puanlama çalışıyor mu, modelin kullanım limiti yetiyor mu, bunlara bakacağız.
3. **Deneyi çalıştırmak.** Pilottaki hataları düzelttikten sonra sahneleri, promptları ve ayarları bir daha değiştirmeyeceğiz. Üç koşulda toplam 192 soru soracağız.
4. **Sonuçları incelemek.** Her koşul için doğru sayısını, doğruluk oranını ve geçersiz yanıt sayısını çıkaracağız. Sonra bir koşulda doğru, diğerinde yanlış cevaplanan sahnelere bakıp hataları gruplayacağız.
5. **Raporu yazmak.** Final raporu `README.md` olacak. Yöntemi, sonuçları, hata analizini, çalışmanın sınırlarını, kaynakları ve yapay zekâ araçlarını nasıl kullandığımızı anlatacak.
6. **Videoyu çekmek.** 5-10 dakikalık videoda üçümüz de görünüp işin bir kısmını anlatacağız. Video linki README'nin en üstünde duracak.

Teslimde kodların, sahnelerin, resimlerin, promptların ve modelin ham yanıtlarının hepsi repoda olmalı.
