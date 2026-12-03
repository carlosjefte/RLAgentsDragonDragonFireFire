
import os
import math
from PIL import Image

# ============================================================
# CONFIGURAÇÕES
# ============================================================

OUTPUT_DIR = "logs/sb3/training_plots"

GROUPED_DIR = os.path.join(
    OUTPUT_DIR,
    "grouped"
)

os.makedirs(GROUPED_DIR, exist_ok=True)


# ============================================================
# AGRUPAR TODOS OS GRÁFICOS EM 4 IMAGENS
# ============================================================

def group_plots():

    plot_files = [
        os.path.join(OUTPUT_DIR, filename)
        for filename in os.listdir(OUTPUT_DIR)
        if filename.lower().endswith(".png")
        and os.path.isfile(os.path.join(OUTPUT_DIR, filename))
    ]

    plot_files.sort()

    if not plot_files:
        print("[AVISO] Nenhum gráfico encontrado.")
        return

    # Distribui todos os gráficos entre 4 grupos
    groups = [
        plot_files[i::4]
        for i in range(4)
    ]

    print("\nAGRUPANDO GRÁFICOS EM 4 IMAGENS")
    print("=" * 60)

    for group_index, group in enumerate(groups):

        images = []

        for file in group:
            try:
                img = Image.open(file).convert("RGB")
                images.append(img)
            except Exception as error:
                print(f"[ERRO] {file}: {error}")

        if not images:
            continue

        columns = 2
        rows = math.ceil(len(images) / columns)

        cell_width = 900
        cell_height = 450
        spacing = 25

        canvas_width = (
            columns * cell_width +
            (columns + 1) * spacing
        )

        canvas_height = (
            rows * cell_height +
            (rows + 1) * spacing
        )

        canvas = Image.new(
            "RGB",
            (canvas_width, canvas_height),
            "white"
        )

        for i, img in enumerate(images):

            img.thumbnail((cell_width, cell_height))

            row = i // columns
            col = i % columns

            x = spacing + col * (cell_width + spacing)
            y = spacing + row * (cell_height + spacing)

            x += (cell_width - img.width) // 2
            y += (cell_height - img.height) // 2

            canvas.paste(img, (x, y))

        output_path = os.path.join(
            GROUPED_DIR,
            f"graficos_agrupados_{group_index + 1}.png"
        )

        canvas.save(
            output_path,
            format="PNG",
            optimize=True
        )

        print(
            f"[IMAGEM {group_index + 1}/4] "
            f"{len(images)} gráficos: {output_path}"
        )

    print("\n[OK] Agrupamento finalizado!")
    print(f"[PASTA] {GROUPED_DIR}")


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    group_plots()
