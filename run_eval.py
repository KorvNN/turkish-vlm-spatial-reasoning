"""Sahneleri bir modele sorar ve ham yanıtları düzenlemeden JSONL dosyasına yazar.

Kullanım (Colab, repo kökünde):
    python run_eval.py --model qwen3.5-9b
    python run_eval.py --model qwen3.5-9b --cases case_001,case_002 --out results/pilot.jsonl

Koşullar:
    text_tr  : Türkçe metin + Türkçe soru
    text_en  : İngilizce metin + İngilizce soru
    image_tr : PNG + Türkçe soru (metin verilmez)
    image_en : PNG + İngilizce soru (metin verilmez)

Aynı (model, case_id, koşul) satırı çıktı dosyasında zaten varsa tekrar sorulmaz,
yani yarıda kalan bir çalıştırma aynı komutla kaldığı yerden devam eder.
"""
import argparse
import datetime
import json
import os
import time

# Model kayıtları: commit hash'leri sabit. Yeni model eklerken revision'ı da yazın.
MODELS = {
    "qwen3.5-9b": {"id": "Qwen/Qwen3.5-9B", "rev": "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "size_gb": 19.3},
    "qwen3.5-4b": {"id": "Qwen/Qwen3.5-4B", "rev": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "size_gb": 9.1},
    "gemma-3-4b": {"id": "google/gemma-3-4b-it", "rev": "093f9f388b31de276ce2de164bdc2081324b9767", "size_gb": 8.6},
    "culturlu-gemma3-4b": {
        "id": "ytu-ce-cosmos/CulTURLU-Gemma3-4B", "rev": "696e39cae2f9328f1e906f3bf46e690e2019512c", "size_gb": 8.6,
        # Depoda görsel işlemci ayarı yok: aynı görsel kodlayıcıyı kullanan orijinalin açık aynası
        "processor_id": "unsloth/gemma-3-4b-it", "processor_rev": "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"},
    "gemma-4-e4b": {"id": "google/gemma-4-E4B-it", "rev": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "size_gb": 16.0},
    "kizagan-e4b": {
        "id": "AlicanKiraz0/Kizagan-E4B-Turkish-Reasoning-Model", "rev": "cd4faaf3957c1e68772cdfac7a462b477688fec9",
        "size_gb": 16.0,
        "processor_id": "google/gemma-4-E4B-it", "processor_rev": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"},
    "bilge-9b-instruct": {
        "id": "AlicanKiraz0/AlicanKiraz0-Bilge-9B-Instruct-BF16", "rev": "bb6f638dd555e4f89882d8de5f8f67c923b45d0f",
        "size_gb": 18.1, "kind": "text"},
}

CONDITIONS = ["text_tr", "text_en", "image_tr", "image_en"]
INSTRUCTION = {"tr": "Yalnızca yönün adını yaz.", "en": "Write only the direction."}
IMAGE_INTRO = {"tr": "Görseldeki sahneye göre", "en": "Based on the scene in the image,"}
GEN_KWARGS = dict(do_sample=False, max_new_tokens=64)


def build_prompt(case, condition):
    kind, lang = condition.split("_")
    question = case[f"question_{lang}"]
    if kind == "text":
        return f"{case[f'text_{lang}']} {question} {INSTRUCTION[lang]}"
    if lang == "en":
        question = question[0].lower() + question[1:]  # "In which ..." -> "..., in which ..."
    return f"{IMAGE_INTRO[lang]} {question} {INSTRUCTION[lang]}"


def load_model(cfg, quant):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    if quant == "auto":
        quant = "8bit" if cfg["size_gb"] > 0.8 * vram_gb else "none"
    pid, prev = cfg.get("processor_id", cfg["id"]), cfg.get("processor_rev", cfg["rev"])
    text_only = cfg.get("kind") == "text"
    proc = (AutoTokenizer if text_only else AutoProcessor).from_pretrained(pid, revision=prev)

    # Gemma fp16'da taşıyor (çıktı hep <pad>), bu yüzden her zaman bf16. T4'te bf16 yavaş ama doğru.
    kw = dict(revision=cfg["rev"], dtype=torch.bfloat16, device_map="cuda")
    if quant in ("8bit", "4bit"):
        from transformers import BitsAndBytesConfig
        skip = ["vision_tower", "visual", "multi_modal_projector", "embed_vision", "audio_tower", "embed_audio", "lm_head"]
        kw["quantization_config"] = (
            BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip) if quant == "8bit" else
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip))
    cls = AutoModelForCausalLM if text_only else AutoModelForImageTextToText
    model = cls.from_pretrained(cfg["id"], **kw).eval()
    precision = quant if quant != "none" else "bf16"
    return model, proc, precision


def generate(model, proc, prompt, image, text_only, thinking=False):
    import torch
    content = prompt if text_only else (
        ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": prompt}])
    inputs = proc.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt", enable_thinking=thinking).to(model.device)
    n_prompt = inputs["input_ids"].shape[1]
    tok = getattr(proc, "tokenizer", proc)
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, **GEN_KWARGS)
    new = out[0, n_prompt:]
    text = tok.decode(new, skip_special_tokens=True)
    reasoning = None
    if "</think>" in text:  # thinking açıkken: düşünce </think>'ten önce, cevap sonra
        reasoning, text = text.rsplit("</think>", 1)
        reasoning = reasoning.replace("<think>", "").strip()
    return {
        "response": text.strip(),
        "reasoning": reasoning,
        "response_raw": tok.decode(new, skip_special_tokens=False),
        "prompt_tokens": int(n_prompt),
        "new_tokens": int(new.shape[0]),
        "hit_max_tokens": int(new.shape[0]) >= GEN_KWARGS["max_new_tokens"],
        "gen_sec": round(time.time() - t, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--cases-file", default="cases.json")
    ap.add_argument("--diagrams", default="diagrams")
    ap.add_argument("--cases", default="", help="Virgülle ayrılmış case_id listesi (boşsa hepsi)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--quant", default="auto", choices=["auto", "none", "8bit", "4bit"])
    ap.add_argument("--out", default="results/raw_responses.jsonl")
    ap.add_argument("--thinking", action="store_true", help="Modelin düşünme modunu aç (varsayılan kapalı)")
    ap.add_argument("--max-new-tokens", type=int, default=GEN_KWARGS["max_new_tokens"])
    ap.add_argument("--show-prompts", action="store_true", help="İlk sorunun işlenmiş promptunu yazdır")
    args = ap.parse_args()

    import torch
    import transformers
    from PIL import Image

    cfg = MODELS[args.model]
    GEN_KWARGS["max_new_tokens"] = args.max_new_tokens
    text_only = cfg.get("kind") == "text"
    cases = json.load(open(args.cases_file, encoding="utf-8"))
    if args.cases:
        wanted = args.cases.split(",")
        cases = [c for c in cases if c["case_id"] in wanted]
        missing = set(wanted) - {c["case_id"] for c in cases}
        if missing:
            raise SystemExit(f"Bulunamayan case_id: {sorted(missing)}")
    conditions = [c for c in args.conditions.split(",") if not (text_only and c.startswith("image"))]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["model"], r["case_id"], r["condition"], r.get("enable_thinking", False)))
    todo = [(c, cond) for c in cases for cond in conditions if (cfg["id"], c["case_id"], cond, args.thinking) not in done]
    print(f"{cfg['id']} (thinking={'açık' if args.thinking else 'kapalı'}): {len(cases)} sahne x {len(conditions)} koşul, {len(todo)} soru kaldı")
    if not todo:
        return

    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} | torch {torch.__version__} | transformers {transformers.__version__}")
    t0 = time.time()
    model, proc, precision = load_model(cfg, args.quant)
    print(f"Yüklendi: {precision}, {time.time() - t0:.0f} sn, VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for i, (case, cond) in enumerate(todo, 1):
            prompt = build_prompt(case, cond)
            image = None
            if cond.startswith("image"):
                image = Image.open(os.path.join(args.diagrams, f"{case['case_id']}.png")).convert("RGB")
            if args.show_prompts and i == 1:
                print("PROMPT:", prompt)
            try:
                r = generate(model, proc, prompt, image, text_only, args.thinking)
            except Exception as e:  # hata da kayda girer, sonra elle bakılır
                r = {"response": None, "error": repr(e)}
            row = {
                "case_id": case["case_id"], "condition": cond, "model": cfg["id"], "model_key": args.model,
                "revision": cfg["rev"], "processor": cfg.get("processor_id", cfg["id"]),
                "processor_revision": cfg.get("processor_rev", cfg["rev"]),
                "precision": precision, "gpu": gpu, "transformers": transformers.__version__,
                "gen_kwargs": GEN_KWARGS, "enable_thinking": args.thinking,
                "prompt": prompt, "image": f"{args.diagrams}/{case['case_id']}.png" if image is not None else None,
                "expected_tr": case["answer_tr"], "expected_en": case["answer_en"],
                "steps_needed": case["steps_needed"], "has_distractor": case["has_distractor"],
                **r,
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            exp = case[f"answer_{cond.split('_')[1]}"]
            print(f"[{i}/{len(todo)}] {case['case_id']} {cond:8} beklenen={exp:10} yanıt={r.get('response')!r}"
                  f" ({r.get('gen_sec', '-')} sn{', max_new_tokens doldu' if r.get('hit_max_tokens') else ''})")
    print(f"Bitti: {time.time() - t0:.0f} sn -> {args.out}")


if __name__ == "__main__":
    main()
