import json
import os
import matplotlib.pyplot as plt


def render_case(case, output_path):
    # Tuval
    fig, ax = plt.subplots(figsize=(5, 5))

    # eksen oranını eşitliyormuşuz
    ax.set_aspect("equal")

    # Sabit ızgara
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)

    # Tam sayı noktaları ve grid çizgileri
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.grid(True, alpha=0.3)

    positions = case["positions"]
    # İlişkisi olan kişiler arasına bağlantı çiziyoruz
    for rel in case["relations"]:
        x1, y1 = positions[rel["subject"]]
        x2, y2 = positions[rel["reference"]]
        ax.plot([x1, x2], [y1, y2], color="#334155", linewidth=2, zorder=1)

    # Sonra her kişinin koordinatına beyaz daire + isim koyuyoruz
    for name, (x, y) in positions.items():
        circle = plt.Circle((x, y), radius=0.32, facecolor="white", edgecolor="#0f172a", linewidth=2, zorder=2)
        ax.add_patch(circle)
        ax.text(x, y, name, ha="center", va="center", fontsize=10, fontweight="bold", zorder=3)

    # Ok yönü ve N harfi
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.annotate(
        "",
        xy=(-2, 2.15),       # Okun ucu (yukarı)
        xytext=(-2, 1.65),   # Okun başlangıcı (aşağı)
        arrowprops=dict(arrowstyle="->", lw=2, color="black")
    )
    ax.text(-2, 2.20, "N", ha="center", va="bottom", fontsize=12, fontweight="bold")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    input_file = "sample_case.json"  # İleride Kişi 1'den gelince "cases.json" yapacağız
    output_dir = "diagrams"
    os.makedirs(output_dir, exist_ok=True)

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Tek bir senaryo (dict) geldiyse tek elemanlı listeye çevir, zaten listeyse olduğu gibi kullan
    cases = [data] if isinstance(data, dict) else data

    for case in cases:
        file_path = os.path.join(output_dir, f"{case['case_id']}.png")
        render_case(case, file_path)
        print(f"Oluşturuldu: {file_path}")