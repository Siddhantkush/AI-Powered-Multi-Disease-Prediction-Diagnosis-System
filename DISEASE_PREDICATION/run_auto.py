import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT.parent / 'models'
REPORTS_DIR = ROOT.parent / 'reports'


def ensure_dirs():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def install_requirements():
    req_path = ROOT / 'requirements.txt'
    if req_path.exists():
        os.system(f'python -m pip install --upgrade pip')
        os.system(f'python -m pip install -r "{req_path}"')
    else:
        print('requirements.txt not found; skipping dependency install.')


def compile_sources():
    print('Compiling Python sources...')
    for folder in [ROOT / 'src', ROOT.parent / 'MediPredict' / 'src']:
        if folder.exists():
            for path in folder.rglob('*.py'):
                try:
                    compile(path.read_text(encoding='utf-8'), str(path), 'exec')
                except Exception as exc:
                    print(f'Compile failed for {path}: {exc}')
                    return False
    return True


def main():
    ensure_dirs()
    install_requirements()
    ok = compile_sources()
    if not ok:
        print('Source compilation failed.')
        sys.exit(1)

    print('Automation complete. Models and reports directories are ready.')
    print('Use the existing scripts in DISEASE_PREDICATION/src to train or predict.')


if __name__ == '__main__':
    main()
