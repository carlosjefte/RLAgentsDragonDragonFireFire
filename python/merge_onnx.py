
import os
import onnx

# ============================================================
# CONFIGURAÇÕES
# ============================================================

MODEL_DIR = "logs/sb3/onnx_exports"
OUTPUT_DIR = os.path.join(MODEL_DIR, "merged")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PROCESSAR UM MODELO ONNX
# ============================================================

def merge_model(input_path, output_path):

    try:
        print(f"\n[PROCESSANDO] {input_path}")

        # Carrega o modelo e incorpora os dados externos
        model = onnx.load_model(
            input_path,
            load_external_data=True
        )

        # Salva todos os pesos dentro do próprio ONNX
        onnx.save_model(
            model,
            output_path,
            save_as_external_data=False
        )

        # Verifica a integridade do modelo gerado
        onnx.checker.check_model(output_path)

        original_size = os.path.getsize(input_path)
        merged_size = os.path.getsize(output_path)

        print("[OK] Modelo convertido!")
        print(f"[ORIGINAL] {original_size / 1024 / 1024:.2f} MB")
        print(f"[FINAL]    {merged_size / 1024 / 1024:.2f} MB")

        return True

    except Exception as error:
        print(f"[ERRO] {input_path}: {error}")
        return False


# ============================================================
# PERCORRER TODAS AS ARQUITETURAS
# ============================================================

def merge_onnx_files():

    if not os.path.isdir(MODEL_DIR):
        print(f"[ERRO] Diretório não encontrado: {MODEL_DIR}")
        return

    success = 0
    errors = 0
    architectures = 0

    print("\nCONVERTENDO MODELOS ONNX")
    print("=" * 65)

    for architecture in sorted(os.listdir(MODEL_DIR)):

        architecture_path = os.path.join(
            MODEL_DIR,
            architecture
        )

        if not os.path.isdir(architecture_path):
            continue

        if architecture == "merged":
            continue

        architectures += 1

        print(f"\n{'=' * 65}")
        print(f"ARQUITETURA: {architecture}")
        print(f"{'=' * 65}")

        output_architecture = os.path.join(
            OUTPUT_DIR,
            architecture
        )

        os.makedirs(output_architecture, exist_ok=True)

        onnx_files = [
            file for file in os.listdir(architecture_path)
            if file.lower().endswith(".onnx")
            and os.path.isfile(
                os.path.join(architecture_path, file)
            )
        ]

        if not onnx_files:
            print("[AVISO] Nenhum modelo ONNX encontrado.")
            continue

        for filename in sorted(onnx_files):

            input_path = os.path.join(
                architecture_path,
                filename
            )

            output_path = os.path.join(
                output_architecture,
                filename
            )

            if merge_model(input_path, output_path):
                success += 1
            else:
                errors += 1

    # ========================================================
    # RESUMO
    # ========================================================

    print("\n" + "=" * 65)
    print("CONVERSÃO FINALIZADA")
    print("=" * 65)

    print(f"Arquiteturas encontradas: {architectures}")
    print(f"Modelos convertidos: {success}")
    print(f"Erros: {errors}")
    print(f"Arquivos salvos em: {OUTPUT_DIR}")


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    merge_onnx_files()
