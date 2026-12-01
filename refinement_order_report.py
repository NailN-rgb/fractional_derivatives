"""Report observed orders from saved, independently verified model experiments.
Run after plot_spatial_refinement.py and plot_temporal_refinement.py.
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('comparison_results')


def main():
    report = []
    for kind, folder, parameter, step in (
        ('space', 'spatial_refinement', 'beta', 'h'),
        ('time', 'temporal_refinement', 'alpha', 'tau'),
    ):
        with (ROOT/folder/'metrics.csv').open() as stream:
            data = list(csv.DictReader(stream))
        groups = sorted({(r.get('case', 'constant'), float(r[parameter])) for r in data})
        for case, value in groups:
            rows = [r for r in data if r.get('case', 'constant') == case and float(r[parameter]) == value]
            rows.sort(key=lambda r: float(r[step]), reverse=True)
            expected = 2. if kind == 'space' else 2-value
            for coarse, fine in zip(rows, rows[1:]):
                delta0, delta1 = float(coarse[step]), float(fine[step])
                error0, error1 = float(coarse['linf']), float(fine['linf'])
                assert delta0 > delta1 > 0 and error0 > error1 > 0
                order = np.log(error0/error1)/np.log(delta0/delta1)
                assert abs(order-float(fine['order'])) < 1e-12
                assert abs(order-expected) < (.15 if kind == 'space' else .12)
                report.append(dict(test=kind, case=case, parameter=parameter, value=value,
                                   coarse_step=delta0, fine_step=delta1,
                                   coarse_error=error0, fine_error=error1,
                                   observed_order=float(order), expected_order=expected))
    output = ROOT/'convergence_orders'
    output.mkdir(parents=True, exist_ok=True)
    with (output/'orders.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
    for kind, title in [('space', 'Пространственная сходимость (k=1)'), ('time', 'Временная сходимость (k=1, β=2)')]:
        selected = [r for r in report if r['test'] == kind and r['case'] == 'constant']
        table_rows = []
        for value in sorted({r['value'] for r in selected}):
            group = [r for r in selected if r['value'] == value]
            table_rows.append([f'{value:g}']+[f"{r['observed_order']:.4f}" for r in group]+[f"{group[0]['expected_order']:g}"])
        fig, ax = plt.subplots(figsize=(9, 2.6), constrained_layout=True)
        ax.axis('off')
        ax.set_title(title+'\n'+r'$p=\ln(E_\Delta/E_{\Delta/2})/\ln 2$', pad=14)
        table = ax.table(cellText=table_rows, colLabels=['β' if kind == 'space' else 'α', '20 → 40', '40 → 80', '80 → 160', 'Ожидаемый p'], loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.65)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#e5edf5')
        fig.savefig(output/f'{kind}_orders.png', dpi=180)
        plt.close(fig)
    print(f'Checked {len(report)} observed orders; saved to {output}')


if __name__ == '__main__':
    main()
