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
