## Koşul başına doğruluk

| Model | Koşul | Doğru / Toplam | Doğruluk | Geçersiz | En sık cevap |
|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B | image_en | 4/8 | 50.0% | 0 | south (3) |
| Qwen/Qwen3.5-4B | image_en +think | 3/3 | 100.0% | 0 | southwest (1) |
| Qwen/Qwen3.5-4B | image_tr | 0/8 | 0.0% | 5 | GEÇERSİZ (5) |
| Qwen/Qwen3.5-4B | image_tr +think | 3/3 | 100.0% | 0 | southwest (1) |
| Qwen/Qwen3.5-4B | text_en | 2/8 | 25.0% | 0 | north (5) |
| Qwen/Qwen3.5-4B | text_en +think | 2/3 | 66.7% | 1 | GEÇERSİZ (1) |
| Qwen/Qwen3.5-4B | text_tr | 1/8 | 12.5% | 1 | east (3) |
| Qwen/Qwen3.5-4B | text_tr +think | 2/3 | 66.7% | 1 | GEÇERSİZ (1) |

Her yönden eşit sayıda sahne olduğu için hep aynı yönü söyleyen bir model %12,5 alır.

## Adım sayısı ve fazladan cümleye göre

| Model | Koşul | 2 adım | 4 adım | Fazladan cümle yok | Var |
|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B | image_en | 2/4 | 2/4 | 4/4 | 0/4 |
| Qwen/Qwen3.5-4B | image_en +think | 2/2 | 1/1 | 2/2 | 1/1 |
| Qwen/Qwen3.5-4B | image_tr | 0/4 | 0/4 | 0/4 | 0/4 |
| Qwen/Qwen3.5-4B | image_tr +think | 2/2 | 1/1 | 2/2 | 1/1 |
| Qwen/Qwen3.5-4B | text_en | 2/4 | 0/4 | 2/4 | 0/4 |
| Qwen/Qwen3.5-4B | text_en +think | 1/2 | 1/1 | 2/2 | 0/1 |
| Qwen/Qwen3.5-4B | text_tr | 0/4 | 1/4 | 1/4 | 0/4 |
| Qwen/Qwen3.5-4B | text_tr +think | 1/2 | 1/1 | 2/2 | 0/1 |

## Geçersiz yanıtlar

- Qwen/Qwen3.5-4B / case_008 / image_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_010 / image_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_016 / image_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_034 / image_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_041 / text_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_041 / image_tr (no_direction): 'Kuzu'
- Qwen/Qwen3.5-4B / case_008 / text_tr (multiple): 'Thinking Process:  1.  **Analyze the Request:**     *   Input: A logic puzzle involving relative directions (North, Sout… [9376 karakter]'
- Qwen/Qwen3.5-4B / case_008 / text_en (multiple): 'Thinking Process:  1.  **Analyze the Request:** The user wants to know the direction of Deniz relative to Ali based on a… [10153 karakter]'

## Koşullar arasında sonucu değişen sahneler

| Model | Sahne | image_en | image_en +think | image_tr | image_tr +think | text_en | text_en +think | text_tr | text_tr +think |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B | case_008 | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ |
| Qwen/Qwen3.5-4B | case_010 | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ |
| Qwen/Qwen3.5-4B | case_016 | ✓ | - | ✗ | - | ✗ | - | ✓ | - |
| Qwen/Qwen3.5-4B | case_019 | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✗ | ✓ |
| Qwen/Qwen3.5-4B | case_034 | ✓ | - | ✗ | - | ✓ | - | ✗ | - |
