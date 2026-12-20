import nbformat as nbf
from pathlib import Path

ROOT_CODE = '''from pathlib import Path
import sys
import importlib.util


def find_project_root(start=None):
    start = Path(start or Path.cwd()).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "src" / "common.py").is_file():
            return candidate
    raise FileNotFoundError("Не найден корень проекта: src/common.py")


ROOT = find_project_root()
SRC = ROOT / "src"
print(f"ROOT: {ROOT}")

# Загружаем именно локальный src/common.py по абсолютному пути.
# Это не зависит от установленного пакета common в site-packages.
common_spec = importlib.util.spec_from_file_location("project_common", SRC / "common.py")
project_common = importlib.util.module_from_spec(common_spec)
assert common_spec.loader is not None
common_spec.loader.exec_module(project_common)

add_features = project_common.add_features
clean_data = project_common.clean_data
load_raw_data = project_common.load_raw_data
resolve_data_path = project_common.resolve_data_path
split_data = project_common.split_data

# Аналогично загружаем локальный src/experiments.py.
experiments_spec = importlib.util.spec_from_file_location("project_experiments", SRC / "experiments.py")
experiments = importlib.util.module_from_spec(experiments_spec)
assert experiments_spec.loader is not None
experiments_spec.loader.exec_module(experiments)'''

nb02 = nbf.v4.new_notebook()
nb02.cells = [
    nbf.v4.new_markdown_cell('# Этап 3. Дерево решений (Decision Tree)\n\nСравнение критериев gini/entropy и анализ переобучения.'),
    nbf.v4.new_code_cell(ROOT_CODE + '\nrun_decision_tree_experiment = experiments.run_decision_tree_experiment'),
    nbf.v4.new_code_cell('''df = add_features(clean_data(load_raw_data(resolve_data_path(ROOT))))
X_train, X_test, y_train, y_test = split_data(df)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")'''),
    nbf.v4.new_code_cell('''results = run_decision_tree_experiment(
    X_train, X_test, y_train, y_test,
    results_dir=ROOT / "results",
    figures_dir=ROOT / "figures",
)

print("\\n=== ДЕРЕВО РЕШЕНИЙ ===\\n")
print("Сравнение gini vs entropy:")
print(results["criterion_table"].to_string(index=False))
print("\\nИнформационный выигрыш по признакам:")
print(results["feature_importance"].to_string(index=False))
print("\\nАнализ переобучения:")
print(results["depth_table"].to_string(index=False))'''),
]
Path('notebooks/02_decision_tree.ipynb').write_text(nbf.writes(nb02), encoding='utf-8')

nb03 = nbf.v4.new_notebook()
nb03.cells = [
    nbf.v4.new_markdown_cell('# Этапы 4–6. Ансамблевые модели\n\nRandom Forest, LightGBM и Soft Voting с GridSearchCV.'),
    nbf.v4.new_code_cell(ROOT_CODE + '\nrun_ensemble_comparison = experiments.run_ensemble_comparison'),
    nbf.v4.new_code_cell('''df = add_features(clean_data(load_raw_data(resolve_data_path(ROOT))))
X_train, X_test, y_train, y_test = split_data(df)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")'''),
    nbf.v4.new_code_cell('''print("Запуск GridSearchCV (может занять несколько минут)...")
results = run_ensemble_comparison(
    X_train, X_test, y_train, y_test,
    results_dir=ROOT / "results",
    figures_dir=ROOT / "figures",
    cv_splits=5,
)

comparison = results["comparison"][
    ["model", "cv_roc_auc", "cv_std", "oob_roc_auc", "test_roc_auc", "test_f1", "test_recall"]
]
print("\\n=== СРАВНЕНИЕ МОДЕЛЕЙ ===")
print(comparison.to_string(index=False))
print(f"\\nЛучшая модель по CV ROC-AUC: {results['best_model_name']}")'''),
]
Path('notebooks/03_ensembles_comparison.ipynb').write_text(nbf.writes(nb03), encoding='utf-8')
print('notebooks updated')
