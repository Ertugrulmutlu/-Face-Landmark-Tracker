"""Plot aggregate frame-to-frame RMS landmark displacement from a CSV."""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def aggregate(path, size=20):
    if size < 1:
        raise ValueError('Bin size must be positive')
    bins = {}
    previous = None
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            idx = int(row['frame_idx'])
            coords = [float(row[f'{axis}{j}']) for axis in ('x', 'y') for j in range(68)]
            if not all(map(math.isfinite, coords)):
                raise ValueError('Non-finite landmark coordinate')
            if previous is not None and idx <= previous[0]:
                raise ValueError('Expected strictly increasing single-face frame indices')
            if previous is not None and idx == previous[0] + 1:
                rms = math.sqrt(sum((a-b)**2 for a,b in zip(coords, previous[1]))/68)
                bins.setdefault((idx-1)//size, []).append(rms)
            previous = idx, coords
    return [(k*size+1, len(v), sum(v)/len(v)) for k,v in sorted(bins.items())]


def plot(bins, output, size=20):
    import matplotlib.pyplot as plt
    if not bins:
        raise ValueError('No consecutive frame pairs')
    fig, ax = plt.subplots(figsize=(11, 4.2), layout='constrained')
    fig.patch.set_facecolor('#101827'); ax.set_facecolor('#101827')
    x = [b[0]+(b[1]-1)/2 for b in bins]; y = [b[2] for b in bins]
    ax.bar(x, y, width=[b[1]*.83 for b in bins], color='#40c5bb')
    ax.set(title='Landmark motion | recorded output', xlabel='Frame index', ylabel='Mean RMS displacement (px)')
    ax.title.set_color('#f0f5ff'); ax.xaxis.label.set_color('#b6c4d9'); ax.yaxis.label.set_color('#b6c4d9')
    ax.tick_params(colors='#b6c4d9'); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    for spine in ax.spines.values(): spine.set_color('#38465c')
    ax.text(.99,.97,f'{size}-frame bins · consecutive pairs only · not accuracy',transform=ax.transAxes,ha='right',va='top',color='#b6c4d9',fontsize=9)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output,dpi=160,facecolor=fig.get_facecolor()); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, default=ROOT/'output/landmarks.csv')
    p.add_argument('--output', type=Path, default=ROOT/'docs/assets/landmark-motion.png')
    p.add_argument('--bin-size', type=int, default=20)
    a = p.parse_args()
    plot(aggregate(a.csv,a.bin_size),a.output,a.bin_size)
