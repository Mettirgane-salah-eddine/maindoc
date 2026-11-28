# Installation CUDA pour l'étape 2 (fine-tuning).
# À lancer après requirements.txt, depuis la racine du projet.
# --no-deps évite que PyPI ne réinstalle torch CPU à la version 2.15.

$venvPython = ".venv\Scripts\python.exe"

uv pip install --python $venvPython --index-url https://download.pytorch.org/whl/cu128 --reinstall --no-deps torch==2.11.0
uv pip install --python $venvPython --no-deps setuptools==81.0.0
uv pip install --python $venvPython --no-deps peft==0.22.0 accelerate==1.16.0

uv pip check --python $venvPython
