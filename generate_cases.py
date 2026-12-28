"""Kişi 1: Sabit kurallı sahne ve Türkçe/İngilizce metin üretici.

Kullanım:  python generate_cases.py [--repeats 2] [--seed 42] [--out cases.json]
Sahne sayısı = 8 yön x 2 zorluk x çeldirici var/yok x repeats (varsayılan 64).
Aynı seed her zaman aynı veri setini üretir.
"""
import argparse
import json
import random
from collections import Counter

# (dx, dy) -> yön; kuzey = +y, doğu = +x (render_diagram.py ile aynı)
DIRECTIONS = {
    (0, 1): ("kuzey", "north"),
    (0, -1): ("güney", "south"),
    (1, 0): ("doğu", "east"),
    (-1, 0): ("batı", "west"),
    (1, 1): ("kuzeydoğu", "northeast"),
    (-1, 1): ("kuzeybatı", "northwest"),
    (1, -1): ("güneydoğu", "southeast"),
    (-1, -1): ("güneybatı", "southwest"),
}
STEPS = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
TR_LOCATIVE = {
    "north": "kuzeyindedir",
    "south": "güneyindedir",
    "east": "doğusundadır",
    "west": "batısındadır",
}
# İsim -> (tamlayan, yönelme). En fazla 5 harf: diyagramdaki daireye sığmalı.
NAMES = {
    "Ada": ("Ada'nın", "Ada'ya"),
    "Ali": ("Ali'nin", "Ali'ye"),
    "Bora": ("Bora'nın", "Bora'ya"),
    "Ceren": ("Ceren'in", "Ceren'e"),
    "Deniz": ("Deniz'in", "Deniz'e"),
    "Ece": ("Ece'nin", "Ece'ye"),
    "Kaan": ("Kaan'ın", "Kaan'a"),
    "Mert": ("Mert'in", "Mert'e"),
    "Selin": ("Selin'in", "Selin'e"),
    "Umut": ("Umut'un", "Umut'a"),
}
# 5x5 grid; sol üst köşe diyagramdaki kuzey okuna ayrıldı.
CELLS = [(x, y) for x in range(-2, 3) for y in range(-2, 3) if (x, y) != (-2, 2)]
DIFFICULTIES = (2, 4)  # cevap için birleştirilmesi gereken ilişki sayısı


def direction(dx, dy):
    """8 yönden birini döndürür; aynı satır/sütun/tam çapraz değilse None."""
    if (dx, dy) == (0, 0) or (dx and dy and abs(dx) != abs(dy)):
        return None
    return DIRECTIONS[((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))]


def add_neighbor(rng, positions, relations, ref, name):
    """name'i ref'in boş bir komşu karesine koyar; boş kare yoksa False döner."""
    x, y = positions[ref]
    options = []
    for rel, (dx, dy) in STEPS.items():
        cell = (x + dx, y + dy)
        if cell in CELLS and cell not in positions.values():
            options.append((rel, cell))
    if not options:
        return False
    rel, positions[name] = rng.choice(options)
    if rng.random() < 0.5:  # "A, B'nin kuzeyinde" yerine "B, A'nın güneyinde"
        name, ref, rel = ref, name, OPPOSITE[rel]
    relations.append({"subject": name, "relation": rel, "reference": ref, "steps": 1})
    return True


def build_scene(rng, wanted_en, steps, distractor):
    """Adım 2 ve 3: yolu çizer, gerekirse çeldirici ekler. Olmazsa None döner."""
    names = rng.sample(list(NAMES), steps + 1 + distractor)
    path = names[: steps + 1]  # ilk kişi: göre sorulan, son kişi: yönü sorulan
    positions, relations = {path[0]: rng.choice(CELLS)}, []
    for ref, name in zip(path, path[1:]):
        if not add_neighbor(rng, positions, relations, ref, name):
            return None
    (ox, oy), (tx, ty) = positions[path[0]], positions[path[-1]]
    answer = direction(tx - ox, ty - oy)
    if answer is None or answer[1] != wanted_en:
        return None
    if distractor:
        # Yolun ortasındaki birine bağlanır; sorulan iki kişi bu cümlede geçmez.
        middle = rng.choice(path[1:-1])
        if not add_neighbor(rng, positions, relations, middle, names[-1]):
            return None
    return positions, relations, path[-1], path[0], answer


def make_case(rng, wanted_en, steps, distractor):
    scene = None
    while scene is None:
        scene = build_scene(rng, wanted_en, steps, distractor)
    positions, relations, target, origin, (answer_tr, answer_en) = scene
    rng.shuffle(relations)
    return {
        "relations": relations,
        # Alfabetik sıra: liste sırası cevap hakkında ipucu vermesin.
        "positions": {name: list(positions[name]) for name in sorted(positions)},
        "query": {"target": target, "from": origin},
        "steps_needed": steps,
        "has_distractor": distractor,
        "text_tr": " ".join(
            f"{r['subject']}, {NAMES[r['reference']][0]} bir kare {TR_LOCATIVE[r['relation']]}."
            for r in relations
        ),
        "text_en": " ".join(
            f"{r['subject']} is one square {r['relation']} of {r['reference']}."
            for r in relations
        ),
        "question_tr": f"{target}, {NAMES[origin][1]} göre hangi yöndedir?",
        "question_en": f"In which direction is {target} from {origin}?",
        "answer_tr": answer_tr,
        "answer_en": answer_en,
    }


def scene_key(case):
    """Cümle sırası ve isimlerden bağımsız kimlik: aynı şekil iki kez sorulmasın."""
    ox, oy = case["positions"][case["query"]["from"]]
    pos = {n: (x - ox, y - oy) for n, (x, y) in case["positions"].items()}
    edges = sorted(sorted((pos[r["subject"]], pos[r["reference"]])) for r in case["relations"])
    return str((edges, pos[case["query"]["target"]]))


def generate(repeats, seed):
    rng = random.Random(seed)
    # Adım 1: sipariş listesi. Her kombinasyondan eşit sayıda.
    orders = [
        (en, steps, distractor)
        for _, en in DIRECTIONS.values()
        for steps in DIFFICULTIES
        for distractor in (False, True)
        for _ in range(repeats)
    ]
    rng.shuffle(orders)
    cases, seen = [], set()
    for order in orders:
        # 2 adımlı düz sorularda tek şekil var; yeni şekil bulunamazsa tekrar kabul edilir.
        for _ in range(50):
            case = make_case(rng, *order)
            if scene_key(case) not in seen:
                break
        seen.add(scene_key(case))
        cases.append({"case_id": f"case_{len(cases) + 1:03d}", **case})
    return cases


def solve(relations, origin):
    """Yalnızca ilişkilerden {isim: (x, y, origin'e adım sayısı)} hesaplar."""
    found, queue = {origin: (0, 0, 0)}, [origin]
    for cur in queue:
        x, y, n = found[cur]
        for r in relations:
            dx, dy = STEPS[r["relation"]]
            if r["reference"] == cur:
                other, new = r["subject"], (x + dx, y + dy, n + 1)
            elif r["subject"] == cur:
                other, new = r["reference"], (x - dx, y - dy, n + 1)
            else:
                continue
            if other not in found:
                found[other] = new
                queue.append(other)
    return found


def validate(cases):
    """Adım 5: her sahneyi, üretim kodundan bağımsız olarak yeniden kontrol eder."""
    texts = [c["text_en"] + c["question_en"] for c in cases]
    assert len(set(texts)) == len(texts), "Aynı soru iki kez var"
    for c in cases:
        cid, pos, rels = c["case_id"], c["positions"], c["relations"]
        target, origin = c["query"]["target"], c["query"]["from"]
        solved = solve(rels, origin)
        assert set(solved) == set(pos), f"{cid}: bağlantısız kişi"
        assert len(rels) == len(pos) - 1, f"{cid}: fazla ilişki"
        assert len({tuple(p) for p in pos.values()}) == len(pos), f"{cid}: çakışma"
        assert all(tuple(p) in CELLS for p in pos.values()), f"{cid}: grid dışı"
        ox, oy = pos[origin]
        for name, (x, y, _) in solved.items():
            assert pos[name] == [ox + x, oy + y], f"{cid}: konum ilişkilerle uyumsuz"
        x, y, steps = solved[target]
        assert direction(x, y) == (c["answer_tr"], c["answer_en"]), f"{cid}: cevap yanlış"
        assert steps == c["steps_needed"], f"{cid}: adım sayısı yanlış"
        assert len(rels) - steps == int(c["has_distractor"]), f"{cid}: çeldirici yanlış"
        touching = sum({target, origin} & {r["subject"], r["reference"]} != set() for r in rels)
        assert touching == 2, f"{cid}: çeldirici sorulan kişiye değiyor"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=2, help="her kombinasyondan kaç sahne")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="cases.json")
    args = parser.parse_args()

    cases = generate(args.repeats, args.seed)
    validate(cases)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"{len(cases)} sahne yazıldı: {args.out}")
    print("Yön:", dict(Counter(c["answer_tr"] for c in cases)))
    print("(adım, çeldirici):", dict(Counter((c["steps_needed"], c["has_distractor"]) for c in cases)))
