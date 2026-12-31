## Koşul başına doğruluk

| Model | Koşul | Doğru / Toplam | Doğruluk | Geçersiz | En sık cevap |
|---|---|---|---|---|---|
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | text_en | 1/2 | 50.0% | 0 | north (2) |
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | text_tr | 1/2 | 50.0% | 0 | north (2) |
| Qwen/Qwen3.5-9B | image_en +think | 2/2 | 100.0% | 0 | southwest (1) |
| Qwen/Qwen3.5-9B | image_tr +think | 2/2 | 100.0% | 0 | southwest (1) |
| Qwen/Qwen3.5-9B | text_en +think | 1/2 | 50.0% | 1 | GEÇERSİZ (1) |
| Qwen/Qwen3.5-9B | text_tr +think | 2/2 | 100.0% | 0 | southwest (1) |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | image_en | 0/2 | 0.0% | 0 | south (2) |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | image_tr | 1/2 | 50.0% | 0 | east (1) |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | text_en | 0/2 | 0.0% | 0 | south (2) |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | text_tr | 0/2 | 0.0% | 0 | south (2) |

Her yönden eşit sayıda sahne olduğu için hep aynı yönü söyleyen bir model %12,5 alır.

## Adım sayısı ve fazladan cümleye göre

| Model | Koşul | 2 adım | 4 adım | Fazladan cümle yok | Var |
|---|---|---|---|---|---|
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | text_en | 1/2 | 0/0 | 1/1 | 0/1 |
| AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16 | text_tr | 1/2 | 0/0 | 1/1 | 0/1 |
| Qwen/Qwen3.5-9B | image_en +think | 2/2 | 0/0 | 1/1 | 1/1 |
| Qwen/Qwen3.5-9B | image_tr +think | 2/2 | 0/0 | 1/1 | 1/1 |
| Qwen/Qwen3.5-9B | text_en +think | 1/2 | 0/0 | 1/1 | 0/1 |
| Qwen/Qwen3.5-9B | text_tr +think | 2/2 | 0/0 | 1/1 | 1/1 |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | image_en | 0/2 | 0/0 | 0/1 | 0/1 |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | image_tr | 1/2 | 0/0 | 1/1 | 0/1 |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | text_en | 0/2 | 0/0 | 0/1 | 0/1 |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | text_tr | 0/2 | 0/0 | 0/1 | 0/1 |

## Geçersiz yanıtlar

- Qwen/Qwen3.5-9B / case_008 / text_en (truncated): ''

## Koşullar arasında sonucu değişen sahneler

| Model | Sahne | image_en | image_en +think | image_tr | image_tr +think | text_en | text_en +think | text_tr | text_tr +think |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-9B | case_008 | - | ✓ | - | ✓ | - | ✗ | - | ✓ |
| ytu-ce-cosmos/CulTURLU-Gemma3-4B | case_034 | ✗ | - | ✓ | - | ✗ | - | ✗ | - |
