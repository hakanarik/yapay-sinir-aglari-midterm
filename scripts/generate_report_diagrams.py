"""Bilimsel rapordaki Şekil 4 ve Şekil 5'i kodla üretir.

Çıktılar:
- figures/report_nested_cv_flow.png  (Şekil 4)
- figures/report_mlp_architecture.png (Şekil 5)

Matplotlib dışında bağımlılık yoktur. Bu çizimler deney verisini değiştirmez;
Şekil 4 metodolojik protokolü, Şekil 5 nihai M5 ağını açıklar.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'figures'
BG = '#ffffff'
FILL = '#eaf1f5'
BLUE = '#1c3c59'
TEAL = '#087e8b'
BORDER = '#9eb7ca'


def box(ax, xy, w, h, label, *, color=FILL, font=13, bold=True):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.018,rounding_size=0.1',
                       facecolor=color, edgecolor=BORDER, linewidth=1.5)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, label, ha='center', va='center', color=BLUE,
            fontsize=font, weight='bold' if bold else 'normal', linespacing=1.18)


def arrow(ax, xy1, xy2, *, lw=1.7, c='#54738d'):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle='-|>', mutation_scale=15,
                                 linewidth=lw, color=c, connectionstyle='arc3,rad=0'))


def diagram_nested_cv():
    fig, ax = plt.subplots(figsize=(14.5, 4.8), dpi=160)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, 14.5); ax.set_ylim(0, 4.8); ax.axis('off')

    box(ax, (.45, 3.60), 2.55, .84, '4.119 gözlem\n(duration hariç)', font=11)
    box(ax, (4.05, 3.60), 3.05, .84, 'Development · %80\n3.295 gözlem', color='#e2f1f1', font=11)
    box(ax, (10.45, 3.60), 3.25, .84, 'Bağımsız test · %20\n824 gözlem · SAKLI', color='#f0f1f3', font=11)
    arrow(ax, (3.02, 4.02), (4.02, 4.02))
    arrow(ax, (7.12, 4.02), (10.40, 4.02))

    box(ax, (.45, 2.12), 3.15, .83, '3 dış kat (outer CV)\nOuter-train / outer-eval', font=10)
    box(ax, (4.18, 2.12), 3.15, .83, 'Her outer-train içinde\n3 iç kat: M1–M6 / R1–R6', font=10)
    box(ax, (8.06, 2.12), 2.95, .83, 'İç CV: AP ile seçim\nDış kat: yalnızca ölçüm', font=10)
    box(ax, (11.60, 2.12), 2.10, .83, 'Dış CV\nMean ± SD', font=10)
    arrow(ax, (5.2, 3.58), (2.05, 2.98))
    arrow(ax, (3.62, 2.54), (4.15, 2.54))
    arrow(ax, (7.35, 2.54), (8.03, 2.54))
    arrow(ax, (11.03, 2.54), (11.57, 2.54))

    box(ax, (1.40, .46), 4.05, .90, 'Tüm development: yeniden iç CV\nNihai M5 seçimi', font=10)
    box(ax, (6.12, .46), 3.45, .90, 'M5: 3 seed ile eğitim\nEtiketsiz tahmin kilidi', color='#e2f1f1', font=10)
    box(ax, (10.17, .46), 3.53, .90, 'Kilit commit → test etiketleri\nTek seferlik değerlendirme', color='#f0f1f3', font=10)
    arrow(ax, (5.47, .90), (6.09, .90))
    arrow(ax, (9.60, .90), (10.14, .90))
    out = OUT / 'report_nested_cv_flow.png'
    fig.savefig(out, dpi=160, bbox_inches='tight', pad_inches=.09, facecolor=BG)
    plt.close(fig)
    return out


def diagram_mlp():
    fig, ax = plt.subplots(figsize=(14.5, 3.6), dpi=160)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, 14.5); ax.set_ylim(0, 3.6); ax.axis('off')
    widths = (2.36, 2.48, 2.48, 2.30)
    xs = (.55, 4.00, 7.53, 11.08)
    labels = ('62 giriş\nözelliği', '64 nöron\nReLU', '32 nöron\nReLU', '1 logit\nz')
    for x, w, t in zip(xs,widths,labels): box(ax, (x,2.13),w,1.02,t,font=15)
    for i in range(3): arrow(ax, (xs[i]+widths[i]+.02,2.64),(xs[i+1]-.02,2.64),lw=2)
    # Ayrı eğitim ve çıkarım dalları (logit üzerinde sigmoid uygulanmadan BCE kullanılır)
    arrow(ax, (12.21,2.09),(12.21,1.50))
    box(ax, (7.64,.26),3.18,.77,'Eğitim:\nBCEWithLogitsLoss(z, y)',font=11.6,bold=False,color='#e2f1f1')
    box(ax, (11.13,.26),2.96,.77,'Tahmin:\nsigmoid(z), eşik 0,50',font=11.6,bold=False,color='#f1f3f5')
    arrow(ax,(12.21,1.48),(9.35,1.05),lw=1.4)
    arrow(ax,(12.21,1.48),(12.58,1.05),lw=1.4)
    ax.text(3.45,.64,'M5 · AdamW · StandardScaler · Dropout 0,0',
            fontsize=12,color=BLUE,ha='center',weight='medium')
    out=OUT/'report_mlp_architecture.png'
    fig.savefig(out, dpi=160, bbox_inches='tight', pad_inches=.07, facecolor=BG)
    plt.close(fig)
    return out


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for p in (diagram_nested_cv(),diagram_mlp()): print('Üretildi:',p.relative_to(ROOT))
