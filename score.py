"""run_eval.py'nin ham yanıtlarını puanlar.

Kullanım:
    python score.py results/raw_responses.jsonl
    python score.py --selftest

Kurallar (yol haritasındaki gibi):
- Yanıtta tek bir yön geçiyorsa o yön modelin cevabıdır. "Ada kuzeybatısındadır" -> kuzeybatı.
- "kuzeybatı" yanıtı, içinde "kuzey" geçiyor diye "kuzey" sayılmaz.
- "kuzey batı", "kuzey-batı", "north west", "north-west" birleşik yön sayılır.
- Boş, yön içermeyen ya da birden fazla farklı yön içeren yanıt GEÇERSİZ'dir:
  toplamda kalır, yanlış sayılır, ayrıca raporlanır.
- Türkçe ve İngilizce yön adlarının ikisi de her koşulda kabul edilir.
"""
import argparse
import collections
import json
import os
import re
import sys

# Türkçe kök -> ortak etiket (İngilizce). Uzun kökler önce denenir: "kuzeybatı" "kuzey"den önce.
STEMS = {
    "kuzeybatı": "northwest", "kuzeydoğu": "northeast", "güneybatı": "southwest", "güneydoğu": "southeast",
    "kuzey": "north", "güney": "south", "doğu": "east", "batı": "west",
    "northwest": "northwest", "northeast": "northeast", "southwest": "southwest", "southeast": "southeast",
    "north": "north", "south": "south", "east": "east", "west": "west",
}
STEM_ORDER = sorted(STEMS, key=len, reverse=True)
# Kökten sonra gelebilecek ekler: kuzeyinde, batısındadır, kuzeybatıya, northern, eastward ...
SUFFIX_OK = re.compile(r"^(s?[ıi]?n?d?[ae]?(d[ıi]r)?|y[ae]|s?[ıi]|n?d[ae]n|ern|ward|wards|erly)$")


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def normalize(text):
    s = tr_lower(text)
    s = s.rsplit("</think>", 1)[-1]  # düşünce kısmı puanlanmaz, sadece son cevap
    s = s.replace("’", "'")
    # "kuzey batı", "kuzey-batı", "north west" -> birleşik yazım
    s = re.sub(r"\b(kuzey|güney)[\s\-]+(doğu|batı)", r"\1\2", s)
    s = re.sub(r"\b(north|south)[\s\-]+(east|west)", r"\1\2", s)
    return s


def extract_directions(text):
    """Yanıttaki yönleri sırasıyla döndürür (ortak etiketle)."""
    found = []
    for word in re.findall(r"[a-zçğıöşü']+", normalize(text)):
        word = word.split("'")[0]  # "bora'nın" -> "bora", "kuzey'de" -> "kuzey"
        for stem in STEM_ORDER:
            if word.startswith(stem) and SUFFIX_OK.match(word[len(stem):]):
                found.append(STEMS[stem])
                break
    return found


def parse_answer(text):
    """(etiket, durum) döndürür. durum: 'ok', 'empty', 'no_direction', 'multiple'."""
    if text is None or not text.strip():
        return None, "empty"
    dirs = set(extract_directions(text))
    if not dirs:
        return None, "no_direction"
    if len(dirs) > 1:
        return None, "multiple"
    return dirs.pop(), "ok"


def score_rows(rows):
    for r in rows:
        label, status = parse_answer(r.get("response"))
        if status == "empty" and r.get("hit_max_tokens"):
            status = "truncated"  # thinking token sınırında kesildi, cevap yazılamadı
        r["parsed"] = label
        r["parse_status"] = status
        r["correct"] = label == r["expected_en"]
    return rows


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def short(text, n=120):
    """Özet tabloda uzun yanıtları (ör. kesilen düşünce metni) kısalt; tam hali _scored.jsonl'de."""
    if text is None:
        return "None"
    text = text.replace("\n", " ")
    return repr(text if len(text) <= n else text[:n] + f"… [{len(text)} karakter]")


def summarize(rows):
    lines = []
    by = collections.defaultdict(list)
    for r in rows:
        cond = r["condition"] + (" +think" if r.get("enable_thinking") else "")
        by[(r["model"], cond)].append(r)

    lines.append("## Koşul başına doğruluk\n")
    lines.append("| Model | Koşul | Doğru / Toplam | Doğruluk | Geçersiz | En sık cevap |")
    lines.append("|---|---|---|---|---|---|")
    for (model, cond), rs in sorted(by.items()):
        n, ok = len(rs), sum(r["correct"] for r in rs)
        inv = sum(r["parse_status"] != "ok" for r in rs)
        common = collections.Counter(r["parsed"] or "GEÇERSİZ" for r in rs).most_common(1)[0]
        lines.append(f"| {model} | {cond} | {ok}/{n} | {pct(ok, n)} | {inv} | {common[0]} ({common[1]}) |")
    lines.append("\nHer yönden eşit sayıda sahne olduğu için hep aynı yönü söyleyen bir model %12,5 alır.\n")

    lines.append("## Adım sayısı ve fazladan cümleye göre\n")
    lines.append("| Model | Koşul | 2 adım | 4 adım | Fazladan cümle yok | Var |")
    lines.append("|---|---|---|---|---|---|")
    for (model, cond), rs in sorted(by.items()):
        cells = []
        for key, val in (("steps_needed", 2), ("steps_needed", 4), ("has_distractor", False), ("has_distractor", True)):
            sub = [r for r in rs if r[key] == val]
            cells.append(f"{sum(r['correct'] for r in sub)}/{len(sub)}")
        lines.append(f"| {model} | {cond} | " + " | ".join(cells) + " |")

    lines.append("\n## Geçersiz yanıtlar\n")
    inv = [r for r in rows if r["parse_status"] != "ok"]
    if not inv:
        lines.append("Yok.")
    for r in inv:
        lines.append(f"- {r['model']} / {r['case_id']} / {r['condition']} ({r['parse_status']}): {short(r.get('response'))}")

    lines.append("\n## Koşullar arasında sonucu değişen sahneler\n")
    per_case = collections.defaultdict(dict)
    for r in rows:
        cond = r["condition"] + (" +think" if r.get("enable_thinking") else "")
        per_case[(r["model"], r["case_id"])][cond] = "✓" if r["correct"] else "✗"
    conds = sorted({r["condition"] + (" +think" if r.get("enable_thinking") else "") for r in rows})
    lines.append("| Model | Sahne | " + " | ".join(conds) + " |")
    lines.append("|---|---|" + "---|" * len(conds))
    for (model, cid), res in sorted(per_case.items()):
        if len(set(res.values())) > 1:
            lines.append(f"| {model} | {cid} | " + " | ".join(res.get(c, "-") for c in conds) + " |")
    return "\n".join(lines) + "\n"


SELFTEST = [
    ("kuzeybatı", "northwest"), ("Kuzeybatı.", "northwest"), ("KUZEYBATI", "northwest"),
    ("kuzey batı", "northwest"), ("Kuzey-Batı", "northwest"), ("Northwest", "northwest"),
    ("north-west", "northwest"), ("North West.", "northwest"), ("kuzey", "north"), ("Kuzey", "north"),
    ("Ada, Ceren'in kuzeybatısındadır.", "northwest"), ("Ada, Ceren'in batısında.", "west"),
    ("Güneydoğuda", "southeast"), ("doğuya", "east"), ("Doğu", "east"), ("ISTANBUL", None),
    ("", None), ("   ", None), (None, None), ("bilmiyorum", None), ("sağ", None),
    ("kuzey veya kuzeybatı", None), ("north or northeast", None), ("Batı Doğu", None),
    ("<think>\n\n</think>\n\nKuzeydoğu", "northeast"), ("önce kuzey, sonra batı...</think>\n\nKuzeybatı", "northwest"), ("Bora'nın güneyinde, batı", None),
    ("The answer is southwest.", "southwest"), ("Batı'da", "west"), ("İleri", None),
    ("Kuzeyde", "north"), ("güneyindedir", "south"), ("easterly", "east"),
]


def selftest():
    bad = 0
    for text, want in SELFTEST:
        got, status = parse_answer(text)
        mark = "ok " if got == want else "HATA"
        bad += got != want
        print(f"{mark} {text!r:40} -> {got} ({status})")
    print(f"{len(SELFTEST) - bad}/{len(SELFTEST)} doğru")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", nargs="?", default="results/raw_responses.jsonl")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)

    rows = [json.loads(l) for l in open(args.raw, encoding="utf-8") if l.strip()]
    score_rows(rows)
    base = os.path.splitext(args.raw)[0]
    with open(base + "_scored.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    with open(base + "_summary.md", "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)
    print(f"Yazıldı: {base}_scored.jsonl, {base}_summary.md")


if __name__ == "__main__":
    main()
