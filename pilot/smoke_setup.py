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
# Her zaman bf16: Gemma 3 fp16'da taşıyor (duman testinde sadece <pad> üretti).
# A100/L4/H100'de donanım desteği var; T4'te PyTorch yazılımla çalıştırıyor (daha yavaş ama doğru).
DTYPE = torch.bfloat16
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
    {"id": "Qwen/Qwen3.5-9B", "rev": "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "size_gb": 19.3},
    {"id": "AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16", "rev": "bb6f638dd555e4f89882d8de5f8f67c923b45d0f",
     "size_gb": 18.1, "kind": "text"},  # sadece metin modeli → görsel koşullara girmez
]
LOG = "/content/smoke_results.jsonl"

def vram():
    return f"{torch.cuda.memory_allocated()/2**30:.1f} GiB ayrılmış / tepe {torch.cuda.max_memory_allocated()/2**30:.1f} GiB"

def load(cfg):
    pid, prev = cfg.get("processor_id", cfg["id"]), cfg.get("processor_rev", cfg["rev"])
    t = time.time()
    if cfg.get("kind") == "text":
        proc = AutoTokenizer.from_pretrained(pid, revision=prev)
    else:
        proc = AutoProcessor.from_pretrained(pid, revision=prev)
    print(f"  işlemci: {pid}@{prev[:8]} → {type(proc).__name__} ({time.time()-t:.0f} sn)")
    kw = dict(revision=cfg["rev"], dtype=DTYPE, device_map="cuda")
    if cfg.get("size_gb", 0) > VRAM_GB * 0.8:
        from transformers import BitsAndBytesConfig
        # Sadece dil kısmı 8-bit; görsel/ses kodlayıcıları ve projector tam hassasiyette kalır
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=["vision_tower", "visual", "multi_modal_projector", "embed_vision",
                                   "audio_tower", "embed_audio", "lm_head"])
        print(f"  ! {cfg['size_gb']} GB > VRAM'in %80'i ({VRAM_GB:.0f} GB) → 8-bit yükleniyor")
    cfg["quant"] = "8bit" if "quantization_config" in kw else str(DTYPE).replace("torch.", "")
    errs = []
    classes = (AutoModelForCausalLM,) if cfg.get("kind") == "text" else (AutoModelForImageTextToText, AutoModelForMultimodalLM)
    for cls in classes:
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
def ask(model, proc, text, image=None, max_new_tokens=None, show_prompt=False, kind="vlm"):
    if kind == "text":
        content = text  # metin modelinin chat template'i düz string bekler
    else:
        content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": text}]
    inputs = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                      tokenize=True, return_dict=True, return_tensors="pt",
                                      enable_thinking=False).to(model.device)
    ids = inputs["input_ids"][0]
    tok = getattr(proc, "tokenizer", proc)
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
    kind = cfg.get("kind", "vlm")
    for j, (cond, prompt) in enumerate(PROMPTS.items()):
        if kind == "text" and cond in IMAGE_CONDS:
            print(f"  [{cond:12}] — atlandı (metin modeli)")
            continue
        try:
            r = ask(model, proc, prompt, image=IMAGE if cond in IMAGE_CONDS else None,
                    max_new_tokens=96 if cond == "vision_check" else None,
                    show_prompt=(cond in ("text_tr", "img_tr")), kind=kind)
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
