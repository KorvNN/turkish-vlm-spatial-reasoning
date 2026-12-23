# SEC 401.2 — VLM Proje Yol Haritası (Project 3: Text & Diagram Reasoning)

**3 kişilik grup** için sıfırdan teslimata proje adımları (`index.html`, `projects.html`, `method.html`, `plan.html`).

---

## 0. Başlamadan Önce: Neler Gerekli?

4 ana parça gerekli:

1. **Araştırma Sorusu + Koşullar:** 1 ana soru, net deney koşulları.
2. **Tek VLM + Erişim:** Tüm koşullarda aynı model, aynı ayar (`temperature=0` önerilir).
3. **3 Python Scripti:**
   - **Üretici (Generator):** Sabit kurallarla `json` sahne üretir; **Türkçe metin**, **İngilizce metin**, **PNG diyagram** ve doğru cevap çıkarır.
   - **Çalıştırıcı (Runner):** Sabit promptlarla senaryoları VLM'e gönderir; **ham yanıtları düzenlemeden** kaydeder.
   - **Skorlayıcı (Scorer):** Ham yanıtları normalize eder, doğruluk ve hata istatistiği hesaplar.
4. **GitHub Reposu + 5–10 dk Grup Videosu:** Ayrı PDF yok; `README.md` final raporu olur.

---

## 1. Aşama: Karar ve Kısa Proje Planı (Kodlamadan Önce)

Tam test setinden önce `plan.html` formatında kısa plan hazırla:

- [ ] **Ana Araştırma Sorusunu Seçin (1 adet):**
  - *Örnek:* *"Aynı uzamsal problem Türkçe metin, İngilizce metin, yalnızca PNG diyagram ve metin+diyagram olarak verildiğinde VLM doğruluğu nasıl değişir?"*
  - Alternatif: Basit vs. karmaşık (cluttered) diyagram, harita/pusula döndürme, bakış açısı değişimi.
- [ ] **Deney Koşullarını Belirleyin:**
  - Koşul 1: Yalnızca Türkçe metin
  - Koşul 2: Yalnızca İngilizce metin
  - Koşul 3: Yalnızca PNG diyagram (+ kısa standart soru)
  - *(Opsiyonel)* Koşul 4: Türkçe metin + PNG diyagram
- [ ] **VLM Modelini Seçin ve Test Edin:**
  - Erişilebilir tek model seç (Ollama `qwen2.5vl` / `gemma3`, Google AI Studio Gemini API, Hugging Face / OpenRouter, `Trendyol Asure`).
  - Tam model adı, sürüm ve erişim yöntemini kaydet.
- [ ] **Kısa Proje Planını Doldurun (`plan.html` şablonu):**
  - Grup üyeleri, proje, araştırma sorusu, 1 örnek base case, koşullar tablosu, model, planlanan base case sayısı (varsayılan **min. 50**), otomatik skorlama kuralı, boş sonuç tablosu.

---

## 2. Aşama: Kod Altyapısını Kurma (3 Kişilik İş Bölümü Önerisi)

### Kişi 1 — Sahne & Metin Üretici (`generate_cases.py`)
- [ ] Sabit kurallı sahne üretici yaz (`5x5` veya `4x4` grid, 3–5 kişi/nesne).
- [ ] **Kurallar:**
  - Her hareket **1 birim** (kuzey, güney, doğu, batı).
  - Sorulan 2 nesne **aynı satır, aynı sütun veya tam çaprazda** olmalı (çakışma ve 5 batı 1 kuzey gibi eşitsiz kayma yasak).
  - 8 yön cevabı (kuzey, güney, doğu, batı, kuzeydoğu, kuzeybatı, güneydoğu, güneybatı) **dengeli** dağılmalı.
- [ ] Her sahneyi `case_id` ile JSON kaydet (`relations`, `question_entities`, `answer_tr`, `answer_en`).
- [ ] Aynı JSON'dan eşdeğer **Türkçe** ve **İngilizce** soru üret.

### Kişi 2 — PNG Diyagram Üretici (`render_diagrams.py`)
- [ ] `matplotlib` veya `Pillow` ile JSON sahnelerden **gerçek PNG** çiz (ASCII kabul edilmez).
- [ ] **Görsel kurallar:**
  - Döndürme çalışılmıyorsa **kuzey yukarıda**, görünür **Kuzey (`N` ↑) oku** olmalı.
  - Düğüm/isimler net ve çakışmasız olmalı.

### Kişi 3 — Model Runner & Otomatik Skorlayıcı (`run_eval.py` & `score.py`)
- [ ] VLM'e metin ve PNG gönderen script yaz.
- [ ] Tüm koşullarda aynı/eşdeğer prompt ve ayarları (`temperature`, `max_tokens`) kullan.
- [ ] **Tam, düzenlenmemiş ham yanıtları** (`raw_response`) JSON/CSV kaydet.
- [ ] **Otomatik skorlayıcı yaz (`score.py`):**
  - Küçük harf + noktalama temizliği yap.
  - **Tuzak:** Alt-string eşleşmesi yapma! `kuzey`, `kuzeybatı` içinde geçtiği için doğru sayılmamalı (tam kelime / regex sınır kontrolü kullan).
  - Boş, anlamsız veya çoklu yön içeren yanıtlar **geçersiz** sayılır: toplamdan düşülmez, **yanlış** sayılır, ayrıca **"geçersiz cevap sayısı"** olarak raporlanır.

---

## 3. Aşama: Pilot Deneme (5–10 Senaryo)

- [ ] **5–10 senaryo** üret, tüm koşullarda (TR, EN, PNG) çalıştır.
- [ ] Kontrol et:
  - TR ve EN sorular birebir eşdeğer mi?
  - PNG yazıları ve kuzey oku net mi?
  - VLM formata uyuyor mu? (Gerekirse promptu netleştir: *"Yalnızca yönün adını yaz."* / *"Write only the direction."*)
  - Skorlayıcı hatasız mı?
  - API limiti / GPU süresi 50+ senaryoya yetiyor mu?

---

## 4. Aşama: Deneyi Sabitle ve Tam Çalıştır (En Az 50 Senaryo)

- [ ] Pilot hatalarını düzelt.
- [ ] **Fix the experiment:** **50+ base case, koşullar, promptlar ve ayarları sabitle (değiştirme).**
- [ ] Tüm 50+ senaryoyu her koşulda çalıştır (ör. 50 × 3 = 150 sorgu).
- [ ] Zor soruları setten çıkarma.
- [ ] Tüm ham yanıtları repoda sakla.

---

## 5. Aşama: Sonuçlar ve Hata Analizi (Puanın Büyük Kısmı Burada)

25 puan buradan gelir:

- [ ] **Sayısal Tablo (her koşul için):**
  - Doğru / Toplam (ör. 38 / 50)
  - Doğruluk (Accuracy %)
  - Geçersiz / puanlanamayan yanıt sayısı
  - Doğru etiket dağılımı (dengesizse en sık sınıf baseline'ı)
- [ ] **Koşullar Arası Çapraz Karşılaştırma:**
  - Aynı `case_id` için TR'de doğru / PNG'de yanlış, EN'de doğru / TR'de yanlış vakaları bul.
- [ ] **Hata Kategorileri:**
  - Tekrarlayan hataları 3–4 grupta topla (ör. *çapraz yön karıştırma*, *kuzey-güney tersliği*, *görsel okuma hatası*, *format dışı yanıt*) ve her birine 1–2 somut örnek ekle.
- [ ] *(Opsiyonel)* İyileştirme deneyi: Aynı sabit 50+ set üzerinde yeni prompt/CoT dene, farkı raporla (tam puan için şart değil).

---

## 6. Aşama: GitHub Teslimatı ve Video (Son Adım)

- [ ] **Tek GitHub Reposu:** Kodlar, 50+ veri seti (JSON + PNG), ham çıktılar, skorlama scripti.
- [ ] **`README.md` (Final Raporu):**
  - Başlık, grup üyeleri, **en üstte video linki**
  - Özet, araştırma sorusu, kısa ilgili çalışmalar
  - Test seti, yöntem, yeniden çalıştırma talimatları
  - Model adı/sürümü, ayarlar, promptlar, skorlama kuralı
  - Sonuç tablosu, hata analizi, örnekler
  - Sonuç, kısıtlar (limitations), kaynakça, AI asistanı kullanım beyanı
- [ ] **5–10 Dakikalık Video (ZORUNLU — 10 Puan):**
  - **3 üye de** kamerada görünüp çalışmanın bir kısmını anlatmalı.
  - Video dosyasını GitHub'a yükleme; erişilebilir linki `README.md` üstüne koy.
