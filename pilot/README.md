# Pilot: duman testi (smoke test)

29 Aralık 2026'da Colab T4'te yapıldı. Amaç, modellerin yüklenip yüklenmediğini, resmi okuyup okumadığını ve cevap biçimini görmekti. Bu bir sonuç değil. A100 o gün yoktu, 9B'lik modeller 8-bit çalıştı.

Tek sahne kullandık: `sample_case.json` ile aynı (Ada, Bora'nın batısında; Ceren, Bora'nın güneyinde). Soru "Ada, Ceren'e göre hangi yönde?", doğru cevap kuzeybatı / northwest. Resmi `smoke_scene.png`.

| Model | Hassasiyet | TR metin | EN metin | Resim + TR | Resim + EN | Resmi okuma |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | fp16 | Kuzey | north | sağ | north | doğru |
| Qwen3.5-9B | 8-bit | Kuzey | North | Kuzey | **northwest** | doğru |
| CulTURLU-Gemma3-4B | bf16 | Kuzey | North | Kuzey | South | Ceren'in sütununu yanlış verdi |
| Kızağan-E4B | 8-bit | cümle, "batı" | Northeast | cümle, "batı" | **Northwest** | doğru |
| Bilge-9B-Instruct | 8-bit | Kuzey | North | — | — | — |

"Resmi okuma" sorusu: "Görselde hangi isimler yazıyor? Her ismin ızgarada hangi satır ve sütunda olduğunu yaz."

Gördüklerimiz:

- Modellerin çoğu çapraz yönün bir parçasını atıp "Kuzey" dedi.
- Kızağan Türkçede "Yalnızca yönün adını yaz" talimatına uymayıp cümle kurdu, İngilizcede uydu.
- Qwen3.5-4B resmi doğru okudu ama yönü yanlış buldu. Yani hata görmede değil, akıl yürütmede.

## Dosyalar

- `smoke_setup.py`: Colab'da çalışan kod. Önce bu dosya çalıştırılır, sonra her model için `run_model(i)` çağrılır.
- `smoke_results_t4.jsonl`: model 0-2'nin ham cevapları.
- `smoke_results_t4_9b.jsonl`: model 3-4'ün ham cevapları.
- `smoke_m3.log`, `smoke_m4.log`: 9B modellerin debug çıktıları.
- `smoke_session_log.md`: ilk oturumun Colab kaydı. Bu kayıttaki kodda T4 için hâlâ fp16 seçiliyor. Gemma'nın bozuk çıktısından sonra bf16'ya geçtik.

## Gerçek sahnelerle ikinci smoke test (31 Aralık 2026)

`run_eval.py` ve `score.py` ile `cases.json`'dan 8 sahne (her yönden bir tane), 4 koşulda Qwen3.5-9B'ye soruldu. A100 ve G4 yoktu, T4'te 8-bit çalıştı.

| Koşul | Doğru | Doğruluk |
|---|---|---|
| TR metin | 2/8 | %25 |
| EN metin | 1/8 | %12,5 |
| Resim + TR soru | 4/8 | %50 |
| Resim + EN soru | 4/8 | %50 |

Ana yönlerde resim koşulları 4/4 doğru, çapraz yönlerde bütün koşullar yanlış (çapraz yönün bir yarısını atıyor). Bu seçimde "fazladan cümle var" sahnelerinin hepsi çapraz yöne denk geldi, o tablodaki fark çapraz yönden kaynaklanıyor olabilir.

- `pilot_t4.jsonl`: ham yanıtlar
- `pilot_t4_scored.jsonl`: puanlanmış yanıtlar
- `pilot_t4_summary.md`: `score.py` özeti
- `pilot_t4_run.log`: çalıştırma çıktısı

## Thinking testi (31 Aralık 2026)

Soru: Metin skorları düşünmeye izin verilmediği için mi düşük?

Önce Qwen3.5-4B (bf16, T4) aynı 8 sahnede thinking kapalı çalıştı. Sonra başarısız olduğu 3 sahne (case_008, case_010, case_019) dört koşulda thinking açık (`--thinking --max-new-tokens 3072`) tekrar soruldu.

| Sahne (doğru cevap) | Koşul | Thinking kapalı | Thinking açık | Süre (açık) |
|---|---|---|---|---|
| case_008 (güneybatı) | TR metin | ✗ Kuzu | ⚠️ token sınırı doldu | 204 sn |
| | EN metin | ✗ North | ⚠️ token sınırı doldu (döngü) | 202 sn |
| | Resim TR | ✗ Kuzu | ✓ Güney-Batı | 142 sn |
| | Resim EN | ✗ South | ✓ South-West | 103 sn |
| case_010 (güney) | TR metin | ✗ | ✓ Güney | 54 sn |
| | EN metin | ✓ | ✓ South | 28 sn |
| | Resim TR | ✗ Kuzu | ✓ Güney | 36 sn |
| | Resim EN | ✓ | ✓ South | 35 sn |
| case_019 (batı) | TR metin | ✗ | ✓ Batı | 110 sn |
| | EN metin | ✗ East | ✓ West | 98 sn |
| | Resim TR | ✗ | ✓ Batı | 39 sn |
| | Resim EN | ✓ | ✓ West | 33 sn |

Thinking kapalı 3/12, açık 10/12 doğru. Kalan 2 soruda model doğru cevabı düşünce içinde bulmuş ama sınıra kadar yazmaya devam edip cevabı yazamadan kesilmiş.

### Çıkarımlar

1. **Düşük metin skorlarının büyük kısmı düşünmeye izin vermemekten geliyor.** "Yalnızca yönün adını yaz" + thinking kapalı, modeli 2-4 adımlık zinciri tek seferde çözmeye zorluyor. Resimde zincir olmadığı için resim koşulu metinden iyi çıkıyor. Yani bu ayarla ölçülen metin/resim farkı kısmen prompt kararının sonucu.
2. **Thinking çapraz yönde de işe yarıyor.** case_008'i model resimde thinking kapalıyken bilemedi, açıkken iki dilde de doğru buldu.
3. **"Kuzu" hatası.** Thinking kapalıyken 4B, Türkçe sorularda 6 kez "Kuzey" yerine "Kuzu" yazdı. Türkçeye özgü bir üretim hatası. Puanlamada geçersiz sayıldı. Hata analizi için örnek.
4. **Aşırı şüphe.** TR metinde model "Güneybatı"yı buluyor, sonra "batı belki yazım hatasıdır, bu bulmacalar genelde tek yönle biter" diye kendini sorgulayıp sınıra kadar tartışıyor. Modellerin çapraz yönü ana yöne indirme eğilimini açıklayan bir ipucu.
5. **Döngü.** EN metinde "South-West mi, South West mi yazayım?" cümlesini yüzlerce kez tekrarlıyor (`do_sample=False` ile bilinen tekrar sorunu).
6. **Model Türkçe soruda da İngilizce düşünüyor** ("Thinking Process: ...").
7. **Süre.** Thinking açık soru başına 30-200 sn, kapalı 1-15 sn. Tam deney (64 sahne x 4 koşul x 10 model) thinking açık T4'te yaklaşık 60-80 saat sürer.

### Karar bekleyen konu

| Seçenek | Artısı | Eksisi |
|---|---|---|
| A) Thinking kapalı (şimdiki) | Hızlı, bütün modeller aynı şartta | Metin skorları yapay olarak düşük |
| B) Modelin kendi thinking modu | En yüksek skor | Gemma 3, CulTURLU, Bilge'de yok, karşılaştırma adil olmaz; yavaş, döngü riski |
| C) Promptla "adım adım düşün, son satıra yönü yaz" | Her modele aynı talimat, thinking'den kısa | Henüz denenmedi |

Öneri: C, tam deneyden önce aynı 8 sahnede denenmeli. Sınırlılık: 3 sahne, tek model; sonuç bir yön gösteriyor, bulgu değil.

- `think_t4.jsonl`: ham yanıtlar (thinking açık satırlarda düşünce metni `reasoning` alanında)
- `think_t4_scored.jsonl`, `think_t4_summary.md`: puanlama
- `think_t4_run.log`: çalıştırma çıktısı (düşünce metinleri dahil)

## llama.cpp testi (31 Aralık 2026)

transformers ile T4'te Qwen3.5-9B saniyede 4-12 token üretiyordu; thinking açık tam deney 13-30 saat sürecekti. Bu yüzden ana deney için llama.cpp + 4-bit GGUF'a geçtik. Kaggle 2 x T4'te 2 sahne x 4 koşul:

| Model | Doğru | Hız |
|---|---|---|
| Qwen3.5-9B Q4 (thinking açık) | 7/8 (1 yanıt 4096 token sınırında kesildi) | 42 tok/s, soru başına 14-185 sn |
| CulTURLU-Gemma3-4B Q4 | 1/8 | < 1 sn |
| Bilge-9B-Instruct Q4 (sadece metin) | 2/4 | < 1 sn |

İlk denemede llama.cpp CUDA kütüphanelerini bulamayıp sessizce CPU'ya düştü (2,6 tok/s); `llamacpp_server.py` artık GPU görmezse hata veriyor. Kesilen yanıt yüzünden token sınırı 8192'ye çıkarıldı.

- `llamacpp_t4.jsonl`, `llamacpp_t4_scored.jsonl`, `llamacpp_t4_summary.md`, `llamacpp_t4_run.log`
