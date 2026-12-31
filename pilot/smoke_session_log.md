# Colab Session: vlm-smoke

## Session Created: 2026-12-29 06:21:59
- Endpoint: `gpu-t4-s-euw4c0-1ygwavwe2rncs`

### Execution (2026-12-29 06:22:39)
```python
# Smoke test — kurulum ve yardımcı fonksiyonlar (Colab VM'de çalışır).
# Kernel durumu korunur; ardından her model için `run_model(i)` çağrılır.
import subprocess, sys, os, time, json, gc, datetime, platform

print("=== ORTAM ===")
subprocess.run([sys.executable, "-m", "pip", "install", "-U", "-q", "transformers", "accelerate", "bitsandbytes"], check=True)
import torch, transformers
from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
try:
    from transformers import AutoModelForMultimodalLM
except ImportError:
    AutoModelForMultimodalLM = None
print("python", platform.python_version(), "| torch", torch.__version__, "| transformers", transformers.__version__)
print("GPU:", torch.cuda.get_device_name(0), f"| VRAM {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
# T4 (compute 7.5) bf16'yı donanımda desteklemez → fp16; A100/L4/H100 → bf16
DTYPE = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
print("dtype:", DTYPE)
print(subprocess.run(["df", "-h", "/content"], capture_output=True, text=True).stdout)

# ---------- sahne (hocanın örneği) ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
SCENE = {"Ada": (0, 1), "Bora": (1, 1), "Ceren": (1, 0)}  # (sütun, satır), satır 0 en altta
GRID = 3
fig, ax = plt.subplots(figsize=(8, 8), dpi=96)
for i in range(GRID + 1):
    ax.plot([0, GRID], [i, i], color="#999", lw=1); ax.plot([i, i], [0, GRID], color="#999", lw=1)
for name, (c, r) in SCENE.items():
    ax.add_patch(plt.Circle((c + .5, r + .5), .38, facecolor="#dbe9ff", edgecolor="#1f4e99", lw=2))
    ax.text(c + .5, r + .5, name, ha="center", va="center", fontsize=20, weight="bold")
ax.annotate("", xy=(GRID + .45, GRID - .1), xytext=(GRID + .45, GRID - .9),
            arrowprops=dict(arrowstyle="-|>", lw=3, color="black"), annotation_clip=False)
ax.text(GRID + .45, GRID + .05, "N", ha="center", va="bottom", fontsize=22, weight="bold")
ax.set_xlim(-.1, GRID + .8); ax.set_ylim(-.1, GRID + .4); ax.set_aspect("equal"); ax.axis("off")
fig.savefig("/content/smoke_scene.png", dpi=96); plt.close(fig)
IMAGE = Image.open("/content/smoke_scene.png").convert("RGB")
print("sahne:", IMAGE.size)

PROMPTS = {
    "text_tr": "Ada, Bora'nın bir kare batısındadır. Ceren, Bora'nın bir kare güneyindedir. "
               "Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.",
    "text_en": "Ada is one square west of Bora. Ceren is one square south of Bora. "
               "In which direction is Ada from Ceren? Write only the direction.",
    "img_tr": "Görseldeki sahneye göre Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.",
    "img_en": "Based on the scene in the image, in which direction is Ada from Ceren? Write only the direction.",
    "vision_check": "Görselde hangi isimler yazıyor? Her ismin ızgarada hangi satır ve sütunda olduğunu yaz.",
}
EXPECTED = {"text_tr": "kuzeybatı", "text_en": "northwest", "img_tr": "kuzeybatı", "img_en": "northwest"}
IMAGE_CONDS = {"img_tr", "img_en", "vision_check"}
GEN_KW = dict(do_sample=False, max_new_tokens=32)

MODELS = [
    {"id": "Qwen/Qwen3.5-4B", "rev": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"},
    {"id": "ytu-ce-cosmos/CulTURLU-Gemma3-4B", "rev": "696e39cae2f9328f1e906f3bf46e690e2019512c",
     # depoda görsel işlemci ayarı yok → aynı görsel kodlayıcılı orijinalin açık aynasından
     "processor_id": "unsloth/gemma-3-4b-it", "processor_rev": "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"},
    {"id": "AlicanKiraz0/Kizagan-E4B-Turkish-Reasoning-Model", "rev": "cd4faaf3957c1e68772cdfac7a462b477688fec9",
     "processor_id": "google/gemma-4-E4B-it", "processor_rev": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
     "size_gb": 16.0},  # 16 GB → T4'e (15 GB) sığmaz, 8-bit yüklenir
]
LOG = "/content/smoke_results.jsonl"

def vram():
    return f"{torch.cuda.memory_allocated()/2**30:.1f} GiB ayrılmış / tepe {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"

def load(cfg):
    pid, prev = cfg.get("processor_id", cfg["id"]), cfg.get("processor_rev", cfg["rev"])
    t = time.time()
    proc = AutoProcessor.from_pretrained(pid, revision=prev)
    print(f"  işlemci: {pid}@{prev[:8]} → {type(proc).__name__} ({time.time()-t:.0f} sn)")
    kw = dict(revision=cfg["rev"], dtype=DTYPE, device_map="cuda")
    if cfg.get("size_gb", 0) > VRAM_GB * 0.8:
        from transformers import BitsAndBytesConfig
        # Sadece dil kısmı 8-bit; görsel/ses kodlayıcıları ve projector tam hassasiyette kalır
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "embed_vision",
                                   "audio_tower", "embed_audio", "lm_head"])
        print(f"  ! {cfg['size_gb']} GB > VRAM'in %80'i ({VRAM_GB:.0f} GB) → 8-bit yükleniyor")
    cfg["quant"] = "8bit" if "quantization_config" in kw else str(DTYPE).replace("torch.", "")
    errs = []
    for cls in (AutoModelForImageTextToText, AutoModelForMultimodalLM):
        if cls is None:
            continue
        try:
            t = time.time()
            model = cls.from_pretrained(cfg["id"], **kw)
            print(f"  model sınıfı: {cls.__name__} → {type(model).__name__} ({time.time()-t:.0f} sn)")
            return model.eval(), proc
        except Exception as e:
            errs.append(f"{cls.__name__}: {repr(e)[:300]}")
            print("  ! sınıf başarısız:", errs[-1])
    raise RuntimeError(" | ".join(errs))

def inspect(model, proc, cfg):
    n_total = sum(p.numel() for p in model.parameters())
    n_vis = sum(p.numel() for n, p in model.named_parameters() if any(k in n for k in ("vision", "visual", "multi_modal_projector", "embed_vision")))
    print(f"  parametre: toplam {n_total/1e9:.2f} B | görsel+projector {n_vis/1e6:.0f} M | {vram()}")
    print(f"  dtype: {next(model.parameters()).dtype} | config: {model.config.model_type}")
    # Modelin kendi tokenizer'ı ile işlemcinin tokenizer'ı aynı mı?
    if "processor_id" in cfg:
        own = AutoTokenizer.from_pretrained(cfg["id"], revision=cfg["rev"])
        pt = proc.tokenizer
        same = len(own) == len(pt) and own.convert_tokens_to_ids(["<start_of_turn>", "<end_of_turn>"]) == pt.convert_tokens_to_ids(["<start_of_turn>", "<end_of_turn>"])
        print(f"  tokenizer karşılaştırma: model {len(own)} / işlemci {len(pt)} token → {'AYNI' if same else 'FARKLI!'}")
        probe = "Ada, Ceren'e göre hangi yöndedir?"
        print(f"  örnek tokenizasyon eşit mi: {own(probe)['input_ids'] == pt(probe)['input_ids']}")
        own_tpl = getattr(own, "chat_template", None)
        print(f"  modelin kendi chat template'i: {'var' if own_tpl else 'yok'}"
              f"{' (işlemcininkiyle aynı)' if own_tpl == getattr(proc, 'chat_template', None) else ' (farklı → işlemcininki kullanılıyor)' if own_tpl else ''}")
    return {"params_b": round(n_total/1e9, 3), "vision_params_m": round(n_vis/1e6, 1)}

@torch.inference_mode()
def ask(model, proc, text, image=None, max_new_tokens=None, show_prompt=False):
    content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
    inputs = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt",
                                      enable_thinking=False).to(model.device)
    ids = inputs["input_ids"][0]
    tok = proc.tokenizer
    img_tok_id = getattr(model.config, "image_token_id", None) or getattr(model.config, "image_token_index", None)
    n_img = int((ids == img_tok_id).sum()) if img_tok_id is not None else -1
    if show_prompt:
        s = tok.decode(ids, skip_special_tokens=False)
        if img_tok_id is not None:
            it = tok.decode([img_tok_id])
            s = s.replace(it * max(n_img, 1), f"<{n_img}×{it}>") if n_img > 0 else s
        print("  --- işlenmiş prompt ---\n  " + s.replace("\n", "\n  ") + "\n  -----------------------")
    kw = dict(GEN_KW)
    if max_new_tokens:
        kw["max_new_tokens"] = max_new_tokens
    t = time.time()
    out = model.generate(**inputs, **kw)
    dt = time.time() - t
    new = out[0, ids.shape[0]:]
    return {"answer": tok.decode(new, skip_special_tokens=True).strip(),
            "raw": tok.decode(new, skip_special_tokens=False),
            "prompt_tokens": int(ids.shape[0]), "image_tokens": n_img,
            "new_tokens": int(new.shape[0]), "gen_sec": round(dt, 2),
            "hit_max_tokens": int(new.shape[0]) >= kw["max_new_tokens"]}

def run_model(i):
    cfg = MODELS[i]
    print("=" * 90, f"\n[{i}] {cfg['id']}@{cfg['rev'][:8]}")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, proc = load(cfg)
    print(f"  toplam yükleme (indirme dahil): {time.time()-t0:.0f} sn")
    info = inspect(model, proc, cfg)
    rows = []
    for j, (cond, prompt) in enumerate(PROMPTS.items()):
        try:
            r = ask(model, proc, prompt, image=IMAGE if cond in IMAGE_CONDS else None,
                    max_new_tokens=96 if cond == "vision_check" else None,
                    show_prompt=(cond in ("text_tr", "img_tr")))
            ok = ""
            if cond in EXPECTED:
                ok = "✓" if r["answer"].lower().strip(" .") in (EXPECTED[cond],) else "✗"
            leak = " <think> SIZINTISI" if "think" in r["raw"].lower() else ""
            print(f"  [{cond:12}] {ok} {r['answer']!r}{leak}\n"
                  f"                 raw={r['raw']!r}\n"
                  f"                 prompt={r['prompt_tokens']} tok, görsel={r['image_tokens']} tok, "
                  f"yeni={r['new_tokens']} tok, {r['gen_sec']} sn{' (max_new_tokens doldu!)' if r['hit_max_tokens'] else ''}")
        except Exception as e:
            import traceback; traceback.print_exc()
            r = {"answer": None, "error": repr(e)}
        r.update({"model": cfg["id"], "rev": cfg["rev"], "processor": cfg.get("processor_id", cfg["id"]),
                  "processor_rev": cfg.get("processor_rev", cfg["rev"]), "condition": cond, "prompt": prompt,
                  "expected": EXPECTED.get(cond), "precision": cfg["quant"], "gpu": torch.cuda.get_device_name(0), "gen_kwargs": GEN_KW, "enable_thinking": False,
                  "transformers": transformers.__version__, **info,
                  "timestamp": datetime.datetime.now().isoformat(timespec="seconds")})
        rows.append(r)
    with open(LOG, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  {vram()}")
    del model, proc
    gc.collect(); torch.cuda.empty_cache()
    print(f"  bellek boşaltıldı → {torch.cuda.memory_allocated()/2**30:.1f} GiB")

if os.path.exists(LOG):
    os.remove(LOG)
print("kurulum tamam")

```

**Output**:
```
=== ORTAM ===
```

**Output**:
```
python 3.13.18 | torch 2.14.1+cu130 | transformers 5.27.1
GPU: Tesla T4 | VRAM 14.6 GiB
dtype: torch.float16
Filesystem      Size  Used Avail Use% Mounted on
overlay         236G  449M  236G   1% /

sahne: (768, 768)
kurulum tamam
```

### Execution (2026-12-29 06:31:35)
```python
run_model(1)

```

**Output**:
```
========================================================================================== 
[1] ytu-ce-cosmos/CulTURLU-Gemma3-4B@696e39ca
```

**Output**:
```
  işlemci: unsloth/gemma-3-4b-it@bf46152c → Gemma3Processor (6 sn)
```

**Output**:
```
  model sınıfı: AutoModelForImageTextToText → Gemma3ForConditionalGeneration (184 sn)
  toplam yükleme (indirme dahil): 190 sn
  parametre: toplam 4.30 B | görsel+projector 420 M | 8.0 GiB ayrılmış / tepe 8.0 GiB
  dtype: torch.float16 | config: gemma3
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
[transformers] Keyword argument `enable_thinking` is not a valid argument for this processor and will be ignored.
```

**Output**:
```
  tokenizer karşılaştırma: model 262145 / işlemci 262145 token → AYNI
  örnek tokenizasyon eşit mi: True
  modelin kendi chat template'i: var (işlemcininkiyle aynı)
  --- işlenmiş prompt ---
  <bos><start_of_turn>user
  Ada, Bora'nın bir kare batısındadır. Ceren, Bora'nın bir kare güneyindedir. Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<end_of_turn>
  <start_of_turn>model
  
  -----------------------
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [text_tr     ] ✗ ''
                 raw='<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>'
                 prompt=53 tok, görsel=0 tok, yeni=32 tok, 2.9 sn (max_new_tokens doldu!)
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [text_en     ] ✗ ''
                 raw='<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>'
                 prompt=38 tok, görsel=0 tok, yeni=32 tok, 2.22 sn (max_new_tokens doldu!)
  --- işlenmiş prompt ---
  <bos><start_of_turn>user
  
  
  <start_of_image><256×<image_soft_token>><end_of_image>
  
  Görseldeki sahneye göre Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<end_of_turn>
  <start_of_turn>model
  
  -----------------------
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [img_tr      ] ✗ ''
                 raw='<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>'
                 prompt=297 tok, görsel=256 tok, yeni=32 tok, 2.72 sn (max_new_tokens doldu!)
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [img_en      ] ✗ ''
                 raw='<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>'
                 prompt=289 tok, görsel=256 tok, yeni=32 tok, 2.69 sn (max_new_tokens doldu!)
```

**Output**:
```
  [vision_check]  ''
                 raw='<pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad><pad>'
                 prompt=294 tok, görsel=256 tok, yeni=96 tok, 7.86 sn (max_new_tokens doldu!)
  8.0 GiB ayrılmış / tepe 8.1 GiB
```

**Output**:
```
  bellek boşaltıldı → 0.0 GiB
```

### Execution (2026-12-29 06:32:37)
```python
DTYPE = torch.bfloat16
print("bf16 destekli mi (torch):", torch.cuda.is_bf16_supported(including_emulation=True))
# önceki fp16 satırlarını log'dan çıkar, bf16 ile tekrar
rows = [l for l in open(LOG, encoding="utf-8") if '"ytu-ce-cosmos' not in l]
open(LOG, "w", encoding="utf-8").writelines(rows)
run_model(1)

```

**Output**:
```
bf16 destekli mi (torch): True
========================================================================================== 
[1] ytu-ce-cosmos/CulTURLU-Gemma3-4B@696e39ca
```

**Output**:
```
  işlemci: unsloth/gemma-3-4b-it@bf46152c → Gemma3Processor (3 sn)
```

**Output**:
```
  model sınıfı: AutoModelForImageTextToText → Gemma3ForConditionalGeneration (30 sn)
  toplam yükleme (indirme dahil): 32 sn
  parametre: toplam 4.30 B | görsel+projector 420 M | 8.0 GiB ayrılmış / tepe 8.0 GiB
  dtype: torch.bfloat16 | config: gemma3
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  tokenizer karşılaştırma: model 262145 / işlemci 262145 token → AYNI
  örnek tokenizasyon eşit mi: True
  modelin kendi chat template'i: var (işlemcininkiyle aynı)
  --- işlenmiş prompt ---
  <bos><start_of_turn>user
  Ada, Bora'nın bir kare batısındadır. Ceren, Bora'nın bir kare güneyindedir. Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<end_of_turn>
  <start_of_turn>model
  
  -----------------------
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [text_tr     ] ✗ 'Kuzey'
                 raw='Kuzey<end_of_turn>'
                 prompt=53 tok, görsel=0 tok, yeni=4 tok, 0.65 sn
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [text_en     ] ✗ 'North'
                 raw='North<end_of_turn>'
                 prompt=38 tok, görsel=0 tok, yeni=2 tok, 0.28 sn
  --- işlenmiş prompt ---
  <bos><start_of_turn>user
  
  
  <start_of_image><256×<image_soft_token>><end_of_image>
  
  Görseldeki sahneye göre Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<end_of_turn>
  <start_of_turn>model
  
  -----------------------
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [img_tr      ] ✗ 'Kuzey'
                 raw='Kuzey<end_of_turn>'
                 prompt=297 tok, görsel=256 tok, yeni=4 tok, 3.85 sn
```

**Output**:
```
[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`
```

**Output**:
```
  [img_en      ] ✗ 'South'
                 raw='South<end_of_turn>'
                 prompt=289 tok, görsel=256 tok, yeni=2 tok, 3.69 sn
```

**Output**:
```
  [vision_check]  'Ada: 1. satır, 1. sütun\nBora: 1. satır, 2. sütun\nCeren: 2. satır, 1. sütun'
                 raw='Ada: 1. satır, 1. sütun\nBora: 1. satır, 2. sütun\nCeren: 2. satır, 1. sütun<end_of_turn>'
                 prompt=294 tok, görsel=256 tok, yeni=44 tok, 7.21 sn
  8.0 GiB ayrılmış / tepe 10.4 GiB
```

**Output**:
```
  bellek boşaltıldı → 0.0 GiB
```

### Execution (2026-12-29 06:37:46)
```python
run_model(2)

```

**Output**:
```
========================================================================================== 
[2] AlicanKiraz0/Kizagan-E4B-Turkish-Reasoning-Model@cd4faaf3
```

**Output**:
```
  işlemci: google/gemma-4-E4B-it@4ecc2ba6 → Gemma4Processor (5 sn)
  ! 16.0 GB > VRAM'in %80'i (15 GB) → 8-bit yükleniyor
```

**Output**:
```
  model sınıfı: AutoModelForImageTextToText → Gemma4ForConditionalGeneration (233 sn)
  toplam yükleme (indirme dahil): 238 sn
  parametre: toplam 7.94 B | görsel+projector 169 M | 10.7 GiB ayrılmış / tepe 10.7 GiB
  dtype: torch.bfloat16 | config: gemma4
```

**Output**:
```
  tokenizer karşılaştırma: model 262144 / işlemci 262144 token → AYNI
  örnek tokenizasyon eşit mi: True
  modelin kendi chat template'i: var (farklı → işlemcininki kullanılıyor)
```

**Output**:
```
WARNING:bitsandbytes.autograd._functions:MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization
```

**Output**:
```
  --- işlenmiş prompt ---
  <bos><|turn>user
  Ada, Bora'nın bir kare batısındadır. Ceren, Bora'nın bir kare güneyindedir. Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<turn|>
  <|turn>model
  
  -----------------------
```

**Output**:
```
  [text_tr     ] ✗ "Ada, Bora'nın batısındadır. Bora, Bora'nın güneyindedir. Bu durumda Ada, Ceren'e göre **batı** yön"
                 raw="Ada, Bora'nın batısındadır. Bora, Bora'nın güneyindedir. Bu durumda Ada, Ceren'e göre **batı** yön"
                 prompt=53 tok, görsel=0 tok, yeni=32 tok, 10.92 sn (max_new_tokens doldu!)
```

**Output**:
```
WARNING:bitsandbytes.autograd._functions:MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization
```

**Output**:
```
  [text_en     ] ✗ 'Northeast'
                 raw='Northeast<turn|>'
                 prompt=38 tok, görsel=0 tok, yeni=3 tok, 1.07 sn
  --- işlenmiş prompt ---
  <bos><|turn>user
  <|image><256×<|image|>><image|>Görseldeki sahneye göre Ada, Ceren'e göre hangi yöndedir? Yalnızca yönün adını yaz.<turn|>
  <|turn>model
  
  -----------------------
```

**Output**:
```
  [img_tr      ] ✗ "Ada, Ceren'in bulunduğu hücrenin sol üst köşesindedir, bu nedenle Ada'nın Ceren'e göre **batı** yönünde olduğunu söyle"
                 raw="Ada, Ceren'in bulunduğu hücrenin sol üst köşesindedir, bu nedenle Ada'nın Ceren'e göre **batı** yönünde olduğunu söyle"
                 prompt=296 tok, görsel=256 tok, yeni=32 tok, 11.24 sn (max_new_tokens doldu!)
```

**Output**:
```
  [img_en      ] ✓ 'Northwest'
                 raw='Northwest<turn|>'
                 prompt=288 tok, görsel=256 tok, yeni=3 tok, 1.47 sn
```

**Output**:
```
  [vision_check]  'Izgara üzerinde isimler şu şekilde yer almaktadır:\n\n* **Ada**: 1. satır, 1. sütun\n* **Bora**: 1. satır, 2. sütun\n* **Ceren**: 2. satır, 2. sütun'
                 raw='Izgara üzerinde isimler şu şekilde yer almaktadır:\n\n* **Ada**: 1. satır, 1. sütun\n* **Bora**: 1. satır, 2. sütun\n* **Ceren**: 2. satır, 2. sütun<turn|>'
                 prompt=293 tok, görsel=256 tok, yeni=62 tok, 21.27 sn
  10.7 GiB ayrılmış / tepe 10.9 GiB
```

**Output**:
```
  bellek boşaltıldı → 0.0 GiB
```

*File Operation*: `download` on `/content/smoke_results.jsonl`

