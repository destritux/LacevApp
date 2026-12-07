import argparse
import os
import sys
import subprocess
import platform
from pathlib import Path


def run_command(command):
    print(f"Executando: {' '.join(command)}")
    result = subprocess.run(command, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"Erro ao executar o comando. Codigo de retorno: {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="LacevApp - Compilador Cross-Platform (Linux / Windows)")
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Compila em arquivo unico (--onefile). Sem esta flag, usa LacevApp.spec (--onedir, recomendado para CUDA e inicializacao rapida).",
    )
    args = parser.parse_args()

    print("=== LacevApp - Compilador de Executavel (Cross-Platform) ===")
    current_os = platform.system()
    print(f"Sistema Operacional Detectado: {current_os}")

    try:
        import PyInstaller  # noqa: F401
        print("PyInstaller detectado com sucesso.")
    except ImportError:
        print("PyInstaller nao esta instalado no ambiente Python atual.")
        sys.exit(1)

    assets_dir = Path("assets")
    if not assets_dir.exists() or not assets_dir.is_dir():
        print("Erro: A pasta 'assets' nao foi encontrada no diretorio atual.")
        sys.exit(1)

    if not args.onefile and Path("LacevApp.spec").exists():
        pyinstaller_cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--clean",
            "--noconfirm",
            "LacevApp.spec",
        ]
    else:
        sep = ';' if current_os == 'Windows' else ':'
        pyinstaller_cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--clean",
            "--noconfirm",
            "--onefile",
            "--windowed",
            "--name=LacevApp",
            "--collect-all=nolds",
            "--collect-all=antropy",
            "--collect-all=ttkthemes",
            "--collect-all=PIL",
            "--collect-all=numba",
            "--collect-all=llvmlite",
            "--hidden-import=PIL._tkinter_finder",
            "--hidden-import=cuda_backend",
            f"--add-data=assets{sep}assets",
            "main.py",
        ]
        icon_path = assets_dir / "lacev-App.ico"
        if icon_path.exists():
            pyinstaller_cmd.append(f"--icon={icon_path}")

    print("\nIniciando a compilacao do executavel com o PyInstaller...")
    success = run_command(pyinstaller_cmd)

    if success:
        out_dir = Path("dist").resolve()
        exe_name = "LacevApp.exe" if current_os == "Windows" else "LacevApp"
        candidate = out_dir / "LacevApp" / exe_name if not args.onefile else out_dir / exe_name
        print("\n=======================================================")
        print("Executavel gerado com sucesso!")
        print(f" -> {candidate}")
        print("=======================================================")
    else:
        print("\nOcorreu um erro durante a compilacao do executavel.")
        sys.exit(1)


if __name__ == "__main__":
    main()
