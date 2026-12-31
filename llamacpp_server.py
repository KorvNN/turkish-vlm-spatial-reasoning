"""llama.cpp sunucusunu (llama-server) indirir, GGUF modeli indirir ve başlatır.

run_eval.py --backend llamacpp bu dosyayı kullanır. Elle de çalıştırılabilir:
    python llamacpp_server.py qwen3.5-9b      # sunucuyu başlatır, Ctrl+C ile kapanır

Her şey sabit sürümlü: llama.cpp derlemesi (LLAMACPP_TAG) ve GGUF dosyaları (commit hash).
Sadece Linux x64 + NVIDIA GPU (Kaggle, Colab, yerel) için yazıldı.
"""
import os
import subprocess
import sys
import tarfile
import time
import urllib.request

LLAMACPP_TAG = "b13854"  # 31 Aralık 2026
LLAMACPP_ASSETS = [f"llama-{LLAMACPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
                   f"cudart-llama-{LLAMACPP_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
CACHE = os.environ.get("LLAMACPP_CACHE", os.path.expanduser("~/.cache/vlm-eval"))

# 4-bit (Q4_K_M) GGUF dosyaları. mmproj = görsel kodlayıcı + projector (f16, nicemlenmemiş).
# CulTURLU'nun GGUF deposunda mmproj yok; görsel kodlayıcısı ve projector'ü gemma-3-4b-it ile
# bayt bayt aynı olduğu için (31.12.2026'da kontrol edildi) gemma-3-4b'nin mmproj'u kullanılır.
GEMMA3_MMPROJ = ("ggml-org/gemma-3-4b-it-GGUF", "d0976223747697cb51e056d85c532013931fe52e", "mmproj-model-f16.gguf")
GGUF = {
    "qwen3.5-9b": {
        "model": ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "Qwen3.5-9B-Q4_K_M.gguf"),
        "mmproj": ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", "mmproj-F16.gguf")},
    "gemma-3-4b": {
        "model": ("ggml-org/gemma-3-4b-it-GGUF", "d0976223747697cb51e056d85c532013931fe52e", "gemma-3-4b-it-Q4_K_M.gguf"),
        "mmproj": GEMMA3_MMPROJ},
    "culturlu-gemma3-4b": {
        "model": ("mradermacher/CulTURLU-Gemma3-4B-GGUF", "7f16bcce85e4645b46aa960ca1ea203538ef85c7", "CulTURLU-Gemma3-4B.Q4_K_M.gguf"),
        "mmproj": GEMMA3_MMPROJ},
    "bilge-9b-instruct": {
        "model": ("ggufvault/AlicanKiraz0-Bilge-9B-Instruct-BF16-GGUF", "74f79fabb8c9344d6fa50ff40fb04f01e19e67f3",
                  "AlicanKiraz0-Bilge-9B-Instruct-BF16-Q4_K_M.gguf")},
}


def _download(url, path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"indiriliyor: {url}", flush=True)
    tmp = path + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)
    return path


def llama_server_bin():
    root = os.path.join(CACHE, f"llama-{LLAMACPP_TAG}")
    binary = None
    for asset in LLAMACPP_ASSETS:
        tgz = _download(f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMACPP_TAG}/{asset}",
                        os.path.join(CACHE, asset))
        marker = os.path.join(root, "." + asset)
        if not os.path.exists(marker):
            with tarfile.open(tgz) as t:
                t.extractall(root)
            open(marker, "w").close()
    for d, _, files in os.walk(root):
        if "llama-server" in files:
            binary = os.path.join(d, "llama-server")
    # cudart paketindeki kütüphaneleri llama-server'ın yanına bağla (ayrı klasöre açılıyor)
    for d, _, files in os.walk(root):
        for f in files:
            if f.startswith(("libcudart", "libcublas")) and not os.path.exists(os.path.join(os.path.dirname(binary), f)):
                os.symlink(os.path.join(d, f), os.path.join(os.path.dirname(binary), f))
    os.chmod(binary, 0o755)
    return binary


def library_path(binary):
    """llama-server'ın ihtiyaç duyduğu .so klasörleri: kendi klasörü, cudart paketi, CUDA ve GPU sürücüsü."""
    dirs = []
    for d, _, files in os.walk(os.path.dirname(os.path.dirname(binary))):
        if any(f.startswith(("libcudart", "libcublas", "libggml", "libllama")) for f in files):
            dirs.append(d)
    out = subprocess.run("ldconfig -p", shell=True, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "libcuda.so.1" in line and "=>" in line:
            dirs.append(os.path.dirname(line.split("=>")[1].strip()))
    for d in ("/usr/local/nvidia/lib64", "/usr/lib64-nvidia", "/usr/local/cuda/lib64",
              "/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/compat"):
        if os.path.isdir(d):
            dirs.append(d)
    dirs += os.environ.get("LD_LIBRARY_PATH", "").split(":")
    return ":".join(dict.fromkeys(d for d in dirs if d))


def gguf_path(spec):
    repo, rev, fname = spec
    return _download(f"https://huggingface.co/{repo}/resolve/{rev}/{fname}",
                     os.path.join(CACHE, "gguf", repo.replace("/", "__"), rev[:12], fname))


def start(model_key, port=8080, ctx=12288, log_path=None, gpu=None):
    """Sunucuyu başlatır, hazır olunca (Popen, url, bilgi) döndürür."""
    cfg = GGUF[model_key]
    binary = llama_server_bin()
    cmd = [binary, "-m", gguf_path(cfg["model"]), "--port", str(port), "--host", "127.0.0.1",
           "-ngl", "999", "-c", str(ctx), "-np", "1", "--jinja", "--reasoning-format", "deepseek",
           "--temp", "0", "--seed", "0"]
    if "mmproj" in cfg:
        cmd += ["--mmproj", gguf_path(cfg["mmproj"])]
    env = dict(os.environ, LD_LIBRARY_PATH=library_path(binary))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # GPU görünmüyorsa CPU'ya sessizce düşmesin: önce kontrol et
    devices = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, env=env)
    print(devices.stdout.strip(), flush=True)
    if "CUDA" not in devices.stdout:
        raise RuntimeError("llama.cpp GPU göremiyor (CPU'da çok yavaş olur).\n" + devices.stdout + devices.stderr[-2000:])
    log = open(log_path or os.path.join(CACHE, f"server-{model_key}-{port}.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server kapandı, log: {log.name}\n" + open(log.name).read()[-3000:])
        try:
            if urllib.request.urlopen(url + "/health", timeout=2).status == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        proc.kill()
        raise RuntimeError("llama-server 10 dakikada hazır olmadı")
    info = {"engine": f"llama.cpp {LLAMACPP_TAG}", "gguf": "/".join(cfg["model"]),
            "mmproj": "/".join(cfg["mmproj"]) if "mmproj" in cfg else None, "quant": "Q4_K_M"}
    return proc, url, info


def prefetch(model_key):
    """Paralel koşudan önce dosyaları bir kez indir (iki süreç aynı dosyayı aynı anda indirmesin)."""
    llama_server_bin()
    for k in ("model", "mmproj"):
        if k in GGUF[model_key]:
            gguf_path(GGUF[model_key][k])


if __name__ == "__main__":
    p, u, i = start(sys.argv[1])
    print("hazır:", u, i)
    try:
        p.wait()
    except KeyboardInterrupt:
        p.terminate()
