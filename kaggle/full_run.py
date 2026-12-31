"""Tam deney: Kaggle'da (2 x T4) bütün çekirdek modelleri 64 sahne x 4 koşulda çalıştırır.

Kaggle'a gönderme (yerelden):
    kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4

Repo sabit bir etiketten (TAG) klonlanır, yani hangi kodla koşulduğu bellidir.
Qwen3.5-9B (thinking açık, yavaş) iki GPU'ya bölünür; diğer modeller sonra sırayla koşar.
Sonuçlar /kaggle/working/results altına yazılır; bir model hata verirse diğerleri devam eder.
"""
import glob
import json
import os
import subprocess
import sys
import time

TAG = "v1-frozen"
REPO = "https://github.com/KorvNN/turkish-vlm-spatial-reasoning"
OUT = "/kaggle/working/results"
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} dk] {msg}", flush=True)


def run(args, logfile):
    """run_eval.py'yi başlatır; çıktısını hem dosyaya hem ekrana yazar."""
    f = open(logfile, "w")
    return subprocess.Popen([sys.executable, "-u", "run_eval.py"] + args, cwd="repo",
                            stdout=f, stderr=subprocess.STDOUT)


def wait(procs):
    for name, p in procs:
        log(f"{name} bitti (çıkış kodu {p.wait()})")


subprocess.run(f"git clone -q --branch {TAG} {REPO} repo", shell=True, check=True)
log(subprocess.run("cd repo && git log -1 --format='%h %s'", shell=True, capture_output=True, text=True).stdout.strip())
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, "repo")
import llamacpp_server  # noqa: E402

# 1) Qwen3.5-9B: soruları ikiye böl, her yarısı ayrı GPU'da
llamacpp_server.prefetch("qwen3.5-9b")
log("Qwen3.5-9B başlıyor (2 GPU paralel)")
wait([(f"qwen shard {i}", run(["--model", "qwen3.5-9b", "--gpu", str(i), "--port", str(8080 + i),
                                 "--shard", f"{i}/2", "--out", f"{OUT}/qwen3.5-9b.shard{i}.jsonl"],
                                f"{OUT}/qwen3.5-9b.shard{i}.log")) for i in range(2)])

# 2) Thinking'siz modeller: GPU0'da gemma çifti sırayla, GPU1'de Bilge
for m in ("gemma-3-4b", "culturlu-gemma3-4b", "bilge-9b-instruct"):
    llamacpp_server.prefetch(m)
log("gemma-3-4b, CulTURLU (GPU0) ve Bilge (GPU1) başlıyor")
p_bilge = run(["--model", "bilge-9b-instruct", "--gpu", "1", "--port", "8091",
               "--out", f"{OUT}/bilge-9b-instruct.jsonl"], f"{OUT}/bilge-9b-instruct.log")
for m in ("gemma-3-4b", "culturlu-gemma3-4b"):
    wait([(m, run(["--model", m, "--gpu", "0", "--port", "8090", "--out", f"{OUT}/{m}.jsonl"], f"{OUT}/{m}.log"))])
wait([("bilge-9b-instruct", p_bilge)])

# 3) Hepsini tek dosyada birleştir ve puanla
rows = []
for path in sorted(glob.glob(f"{OUT}/*.jsonl")):
    if not path.endswith(("_scored.jsonl", "raw_responses.jsonl")):
        rows += [json.loads(line) for line in open(path, encoding="utf-8")]
rows.sort(key=lambda r: (r["model"], r["case_id"], r["condition"]))
with open(f"{OUT}/raw_responses.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
log(f"{len(rows)} yanıt birleştirildi")
subprocess.run([sys.executable, "score.py", f"{OUT}/raw_responses.jsonl"], cwd="repo")
log("Bitti")
