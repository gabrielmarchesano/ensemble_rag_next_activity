"""Consolida os relatórios de tests/validation/*.txt numa tabela única (CSV).

Uso (da raiz do repositório):
    python3 src/collect_results.py                      # gera tests/validation/resumo_runs.csv
    python3 src/collect_results.py --log sepsis.xes     # só as runs de um log
    python3 src/collect_results.py --out resumo.csv

Não altera nenhum relatório; só lê o cabeçalho (INFORMATION ON THE RUN + OVERALL METRICS +
EARLYNESS ANALYSIS) de cada .txt e grava uma linha por run.
"""
import argparse
import ast
import csv
import glob
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
VALIDATION_DIR = os.path.join(ROOT, 'tests', 'validation')

# Campos do cabeçalho que viram colunas (nome no relatório -> nome da coluna)
INFO_FIELDS = {
    'Event Log': 'log',
    'Strategy': 'strategy',
    'LLM ID': 'llm',
    'Ensemble Mode': 'ensemble_mode',
    'Number of Documents in the Context': 'k_docs',
    'KNN k': 'knn_k',
    'KNN Weighting': 'knn_weighting',
    'Bagging Pool Size': 'bag_pool',
    'Bagging Sampling': 'bag_sampling',
    'Bagging Seed': 'bag_seed',
    'Embedding Model ID': 'embedding',
    'Reasoning Effort': 'reasoning_effort',
    'Test Set Size': 'test_traces',
    'Resumed From Checkpoint': 'resumed',
}
OVERALL_FIELDS = {
    'Accuracy': 'accuracy',
    'Precision (macro)': 'precision_macro',
    'Recall (macro)': 'recall_macro',
    'F1-score (macro)': 'f1_macro',
    'Elapsed time': 'elapsed',
}
SUMMARY_SCALARS = ('samples', 'label_in_context_rate', 'any_member_correct_rate', 'unanimous_rate')
SUMMARY_DICTS = ('member_accuracy', 'member_wrong_format_rate', 'member_label_in_context_rate')


def _literal(value):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def parse_report(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        text = f.read()
    # Só o cabeçalho: as predições individuais começam depois do 3º separador
    head = text.split('Prompt: ', 1)[0]
    row = {'report': os.path.basename(path)}

    info_block = head.split('OVERALL METRICS', 1)[0]
    for line in info_block.splitlines():
        if ': ' not in line:
            continue
        key, value = line.split(': ', 1)
        key = key.strip()
        if key in INFO_FIELDS:
            v = _literal(value.strip())
            row[INFO_FIELDS[key]] = ','.join(v) if isinstance(v, list) else v
        elif key == 'Strategy Summary':
            summary = _literal(value.strip())
            if isinstance(summary, dict):
                for s in SUMMARY_SCALARS:
                    if s in summary:
                        row[s] = summary[s]
                for d in SUMMARY_DICTS:
                    for member, v in (summary.get(d) or {}).items():
                        row[f'{d}[{member}]'] = v

    if 'OVERALL METRICS' in head:
        overall = head.split('OVERALL METRICS', 1)[1].split('EARLYNESS ANALYSIS', 1)[0]
        for line in overall.splitlines():
            if ': ' in line:
                key, value = line.split(': ', 1)
                if key.strip() in OVERALL_FIELDS:
                    row[OVERALL_FIELDS[key.strip()]] = value.strip()

    # Acurácia por bucket de earlyness: "<bucket>:\n  Sample Count: n\n  Accuracy: x"
    if 'EARLYNESS ANALYSIS' in head:
        early = head.split('EARLYNESS ANALYSIS', 1)[1]
        for bucket, count, acc in re.findall(
                r'^(\S[^\n]*):\n\s+Sample Count: (\d+)\n\s+Accuracy: ([\d.]+)', early, flags=re.M):
            row[f'acc[{bucket}]'] = acc
            row[f'n[{bucket}]'] = count
    return row


def main():
    parser = argparse.ArgumentParser(description='Consolida os relatórios de tests/validation em um CSV')
    parser.add_argument('--dir', default=VALIDATION_DIR)
    parser.add_argument('--out', default=os.path.join(VALIDATION_DIR, 'resumo_runs.csv'))
    parser.add_argument('--log', default=None, help='Filtra por log (ex.: sepsis.xes)')
    args = parser.parse_args()

    rows = [parse_report(p) for p in sorted(glob.glob(os.path.join(args.dir, '*.txt')))]
    if args.log:
        rows = [r for r in rows if r.get('log') == args.log]
    if not rows:
        print(f'Nenhum relatório encontrado em {args.dir}')
        return

    first = ['report', 'log', 'strategy', 'ensemble_mode', 'llm', 'k_docs', 'knn_k', 'bag_pool',
             'bag_sampling', 'bag_seed', 'accuracy', 'f1_macro', 'precision_macro', 'recall_macro',
             'samples', 'label_in_context_rate', 'any_member_correct_rate', 'unanimous_rate']
    extra = sorted({k for r in rows for k in r} - set(first))
    columns = [c for c in first if any(c in r for r in rows)] + extra
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f'{len(rows)} runs -> {args.out}\n')
    print(f"{'report':<24} {'strategy':<9} {'mode':<10} {'acc':>7} {'f1':>7} {'in_ctx':>7}  llm")
    for r in rows:
        print(f"{r['report']:<24} {str(r.get('strategy', '')):<9} {str(r.get('ensemble_mode') or ''):<10} "
              f"{str(r.get('accuracy', '')):>7} {str(r.get('f1_macro', '')):>7} "
              f"{str(r.get('label_in_context_rate', '')):>7}  {r.get('llm') or 'kNN k=' + str(r.get('knn_k'))}")


if __name__ == '__main__':
    main()
