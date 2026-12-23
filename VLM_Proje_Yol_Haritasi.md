# Proje Yol Haritası

SEC 401.2, Project 3: Text and Diagram Reasoning

## Ne araştırıyoruz?

Bir görsel dil modeline aynı yön bulma sorusunu Türkçe metin, İngilizce metin ve resim olarak soruyoruz. Sorunun veriliş biçimi modelin başarısını değiştiriyor mu, buna bakıyoruz.

Her sahneyi üç koşulda da aynı modele, aynı ayarlarla soracağız. Kullanacağımız modeli henüz seçmedik.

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
