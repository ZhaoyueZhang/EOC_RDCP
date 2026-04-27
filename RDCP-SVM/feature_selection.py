import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, 
    recall_score, average_precision_score, precision_recall_curve
)
from sklearn.feature_selection import mutual_info_classif

def generate_pair_features(expr_df, top_pairs_input):
    features = []
    feature_names = []
    available = set(expr_df.index)

    if isinstance(top_pairs_input, list):
        top_pairs_df = pd.DataFrame(top_pairs_input, columns=['proteina', 'proteinb'])
    elif isinstance(top_pairs_input, pd.DataFrame):
        top_pairs_df = top_pairs_input
        if 'proteina' not in top_pairs_df.columns: top_pairs_df.columns = ['proteina', 'proteinb']
    else:
        return np.empty((expr_df.shape[1], 0)), []

    for _, row in top_pairs_df.iterrows():
        a, b = row['proteina'], row['proteinb']
        if a in available and b in available:
            vals = np.where(expr_df.loc[a] > expr_df.loc[b], 1, -1)
            features.append(vals)
            feature_names.append(f"{a}_vs_{b}")

    if not features:
        return np.empty((expr_df.shape[1], 0)), []

    return np.array(features).T, feature_names
    
def mrmr_feature_ranking(X, y, output_dir, k=50, feature_type="exp", seed=42):
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
    if X.ndim != 2 or X.shape[1] == 0: return None, []

    n_features = X.shape[1]
    k = n_features
    print(f"[{feature_type}] mRMR Ranking (k={k})...")

    relevance = mutual_info_classif(X, y, random_state=seed)
    if n_features > 5000: return None, np.argsort(relevance)[::-1][:k]

    corr_mat = np.nan_to_num(np.abs(np.corrcoef(X.T)))
    selected = [np.argmax(relevance)]
    not_selected = [i for i in range(n_features) if i != selected[0]]

    for _ in range(1, k):
        if not not_selected: break
        candidates = not_selected
        redundancy = np.mean(corr_mat[np.ix_(candidates, selected)], axis=1)
        score = relevance[candidates] - redundancy
        best_local = np.argmax(score)
        selected.append(candidates[best_local])
        not_selected.pop(best_local)

    return None, selected

def ifs_analysis(X, y, selected_indices, pool, output_dir, prefix="pair", seed=42):
    
    X_sorted = X[:, selected_indices]
    result_list = []
    
    scoring = {
        'auc': 'roc_auc',
        'acc': 'accuracy',
        'pre': 'precision',
        'rec': 'recall',
        'auprc': 'average_precision'
    }

    total_feats = len(selected_indices)
    if total_feats <= 50:
        step = 1
    elif total_feats <= 200:
        step = 5
    else:
        step = 10
    print(f"  [{prefix}] Starting IFS iterations (Total {total_feats} features)...")
    
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    
    for i in range(1, total_feats + 1, step):
        X_sub = X_sorted[:, :i]
        
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(kernel='linear', C=1.0, probability=True, class_weight='balanced', random_state=42))
        ])
        
        cv_res = cross_validate(pipe, X_sub, y, cv=5, scoring=scoring)

        res = {
            "feature_count": i,
            "auc": np.mean(cv_res['test_auc']),
            "acc": np.mean(cv_res['test_acc']),
            "pre": np.mean(cv_res['test_pre']),
            "rec": np.mean(cv_res['test_rec']),
            "auprc": np.mean(cv_res['test_auprc'])
        }
        
        result_list.append(res)
        
        if i % 20 == 0 or i == 1:
            print(f"    Features: {i} | AUROC: {res['auc']:.4f}")

    ifs_df = pd.DataFrame(result_list)
    best_idx = np.argmax(ifs_df['auc'].values)
    best_row = ifs_df.iloc[best_idx]
    best_k = int(best_row['feature_count'])

    if prefix.lower() == "exp" and best_k < 5:
        robust_candidates = ifs_df[ifs_df['feature_count'] >= 5]
        if not robust_candidates.empty:
            robust_idx = robust_candidates['auc'].idxmax()
            robust_row = ifs_df.loc[robust_idx]

            if robust_row['auc'] > 0.85:
                print(f"  [Robust Check] Global best K={best_k} is too small. Switching to robust peak at K={int(robust_row['feature_count'])} (AUROC: {robust_row['auc']:.4f})")
                best_row = robust_row
                best_k = int(best_row['feature_count'])

    current_summary = {
        "Dataset": f"IFS_{prefix.upper()}",
        "Model_Type": "SVM_Fixed",
        "AUROC": best_row['auc'],
        "AUPRC": best_row['auprc'],
        "Accuracy (%)": best_row['acc'] * 100,
        "Recall (%)": best_row['rec'] * 100,
        "Precision (%)": best_row['pre'] * 100
    }
    
    print("\n" + "="*40)
    print(f" IFS Final Results Summary ({prefix.upper()})")
    print("-" * 40)
    for key, value in current_summary.items():
        if isinstance(value, float):
            if "%" in key:
                print(f"{key:<25}: {value:>8.2f}%")
            else:
                print(f"{key:<25}: {value:>8.4f}")
        else:
            print(f"{key:<25}: {value:>8}")
    print("="*40 + "\n")
    
    plot_data = ifs_df[['feature_count', 'auc']].values
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)
    
    color_map_main = {"Pair": '#D62728', "Exp": '#1F77B4'}
    color_map_scatter = {"Pair": '#8C1B1B', "Exp": '#084F91'} 
    current_color = color_map_main.get(prefix, 'black')
    current_scatter = color_map_scatter.get(prefix, 'gray')

    ax.plot(plot_data[:, 0], plot_data[:, 1], lw=2, color=current_color, zorder=1)
    ax.scatter(x=plot_data[:, 0], y=plot_data[:, 1], s=15, c=current_scatter, 
                marker="o", edgecolors='white', linewidths=0.3, zorder=2, alpha=0.8)
    ax.scatter(best_k, best_row['auc'], s=25, facecolors='white', 
                edgecolors=current_scatter, linewidths=1.2, marker="o", zorder=3)

    start_x, end_x = int(min(plot_data[:, 0])), int(max(plot_data[:, 0]))
    x_step = 5 if end_x <= 30 else (20 if end_x <= 100 else 40)
    xticks = np.arange(0, end_x + x_step, x_step)
    xticks[0] = 1 
    ax.set_xticks(xticks)
    ax.set_xlim(start_x * 0.95, end_x * 1.05)
    ax.set_ylim(0.80, 1.02)
    
    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontsize(11) 

    ax.scatter(best_k, best_row['auc'], marker='*', s=180, color='gold', 
               edgecolors='black', label='Optimal', zorder=5)
    
    text_content = f"({best_k}, {best_row['auc']:.4f})"
    x_offset_val = 0
    y_offset_val = 0.01

    if prefix.lower() == "exp":
        x_offset_val = (end_x - start_x) * 0.08 
        y_offset_val = 0.01 
    
    ax.text(best_k + x_offset_val, best_row['auc'] + y_offset_val, text_content, 
            ha='center', va='bottom', fontsize=10, fontweight='bold')

    label_font = {'fontsize': 12}
    ax.set_xlabel("Feature Number", fontdict=label_font)
    ax.set_ylabel("AUROC", fontdict=label_font)
    ax.set_title(f"IFS - {prefix.upper()} Selection", fontweight='bold', fontsize=13, pad=12)
    ax.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    if output_dir:
        save_path = os.path.join(output_dir, f"{prefix}_ifs_selection.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

    best_info = {
        "best_k": best_k,
        "best_auc": best_row['auc'],
        "feature_names": [pool[j] for j in selected_indices[:best_k]],
        "ifs_history": ifs_df,
        "X_selected": X_sorted[:, :best_k],
        "summary_stats": current_summary,  
        "ifs_figure": fig,                 
        "ifs_axes": ax                     
    }

    return best_info