import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Ensure figures directory exists
os.makedirs('figures', exist_ok=True)

# --- 1. Fig 5: SDM Fusion Curve ---
def plot_fusion_curve():
    weights = np.linspace(0.0, 1.0, 11)
    map_scores = [0.3973, 0.3976, 0.3986, 0.4016, 0.4207, 0.4870, 0.6652, 0.8633, 0.8666, 0.8677, 0.8660]

    plt.figure(figsize=(8, 5))
    plt.plot(weights, map_scores, marker='o', linestyle='-', color='#1f77b4', linewidth=2, markersize=8)

    plt.axvline(x=0.9, color='green', linestyle='--', alpha=0.5)
    plt.axvline(x=0.7, color='red', linestyle='--', alpha=0.5)
    plt.axhline(y=0.8660, color='gray', linestyle=':', alpha=0.5)

    plt.annotate('Empirical Peak (w=0.9)\nval_mAP: 0.8677', xy=(0.9, 0.8677), xytext=(0.6, 0.75),
                 arrowprops=dict(facecolor='green', shrink=0.05, alpha=0.5), fontsize=10, fontweight='bold')
                 
    plt.annotate('Deployed Heuristic (w=0.7)\nval_mAP: 0.8633', xy=(0.7, 0.8633), xytext=(0.35, 0.70),
                 arrowprops=dict(facecolor='red', shrink=0.05, alpha=0.5), fontsize=10, fontweight='bold')

    plt.title('SDM Fusion Weight vs. Validation mAP', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Segmentation Weight (w)', fontsize=12)
    plt.ylabel('TGS mAP (IoU > 0.5)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('figures/Fig_SDM_Fusion_Curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figures/Fig_SDM_Fusion_Curve.png")

# --- 2. Fig 8: Efficiency Bubble Chart ---
    # Data: [Params in Millions, mAP, Label]
    models = [
        (1000.0, 0.896, "ResNet34 Ens. (Kaggle Winners)"),
        (85.0, 0.785, "mit_b5 Teacher (Overfit)"), 
        (5.75, 0.863, "SaltFormer mit_b0 (Ours)")
    ]
    
    params = [m[0] for m in models]
    maps = [m[1] for m in models]
    labels = [m[2] for m in models]
    colors = ['#ff7f0e', '#2ca02c', '#d62728']

    plt.figure(figsize=(9, 6))
    
    # Use square root scaling so the 1 Billion param circle doesn't dwarf the others excessively
    sizes = [np.sqrt(p) * 60 + 100 for p in params]
    
    for i in range(len(models)):
        plt.scatter(params[i], maps[i], s=sizes[i], c=colors[i], alpha=0.7, edgecolors='k', linewidth=1.5, label=labels[i])
        
    plt.xscale('log')
    plt.title('Architectural Efficiency vs. Performance', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Number of Parameters (Log Scale)', fontsize=12)
    plt.ylabel('Validation mAP', fontsize=12)
    
    # Custom annotations to point out the story
    plt.annotate('Massive params\nRigid edge deployment', xy=(1000.0, 0.896), xytext=(150, 0.88),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3"), fontsize=9)
    plt.annotate('Bloated architecture\nOverfits small dataset', xy=(85.0, 0.785), xytext=(10, 0.80),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3"), fontsize=9)
    plt.annotate('Ultra-Lightweight\nHigh Generalization', xy=(5.75, 0.863), xytext=(1.5, 0.84),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3"), fontsize=9)
    
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('figures/Fig_Efficiency_Chart.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved figures/Fig_Efficiency_Chart.png")

if __name__ == '__main__':
    plot_fusion_curve()
