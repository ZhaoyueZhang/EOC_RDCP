import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC                   
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    roc_curve, auc, roc_auc_score, precision_recall_curve,
    average_precision_score, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)

class ROC_Controller:
    def plot(self, axs, clfs, train_x, train_y, cv_fold=5, refit=True, classifier_names=["Model"], figsize=(8, 6)): 
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']
        
        if axs is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            ax = axs
            
        cv = StratifiedKFold(n_splits=cv_fold, shuffle=True, random_state=42)
        mean_fpr = np.linspace(0, 1, 100)
        summary_data = []

        for clf, name in zip(clfs, classifier_names):
            tprs, aucs = [], []

            for train, test in cv.split(train_x, train_y):
                clf.fit(train_x[train], train_y[train])
                y_prob = clf.decision_function(train_x[test])
                fpr, tpr, _ = roc_curve(train_y[test], y_prob)
                tprs.append(np.interp(mean_fpr, fpr, tpr))
                tprs[-1][0] = 0.0
                aucs.append(auc(fpr, tpr))

            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = np.mean(aucs)
            std_auc = np.std(aucs)
            
            ax.plot(mean_fpr, mean_tpr, label=f'{name} (AUC = {mean_auc:.3f} ± {std_auc:.2f})', lw=2.5)
            std_tpr = np.std(tprs, axis=0)
            ax.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0), np.minimum(mean_tpr + std_tpr, 1), alpha=.2)

            if refit:
                clf.fit(train_x, train_y)
                
            summary_data.append({"Model": name, "Mean_AUC": mean_auc, "Std_AUC": std_auc})

        ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5, label='Random', lw=2)
        
        ax.set_xlabel('False Positive Rate (1-Specificity)', fontsize=16, fontweight='bold')
        ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=16, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.legend(loc="lower right", frameon=False, fontsize=14)
        
        if axs is None:
            fig.tight_layout()
            
        return pd.DataFrame(summary_data), np.array([ax])

class PRC_Controller:
    def plot(self, axs, clfs, train_x, train_y, cv_fold=5, refit=True, classifier_names=["Model"], figsize=(6, 5)):
        if axs is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            ax = axs
            
        cv = StratifiedKFold(n_splits=cv_fold, shuffle=True, random_state=42)
        mean_recall = np.linspace(0, 1, 100)
        summary_data = []

        for clf, name in zip(clfs, classifier_names):
            precisions, auprcs = [], []
            for train, test in cv.split(train_x, train_y):
                clf.fit(train_x[train], train_y[train])
                y_prob = clf.predict_proba(train_x[test])[:, 1]
                p, r, _ = precision_recall_curve(train_y[test], y_prob)
                precisions.append(np.interp(mean_recall, r[::-1], p[::-1]))
                auprcs.append(average_precision_score(train_y[test], y_prob))

            mean_precision = np.mean(precisions, axis=0)
            mean_auprc = np.mean(auprcs)
            ax.plot(mean_recall, mean_precision, label=f'{name} (AUPRC = {mean_auprc:.3f} ± {np.std(auprcs):.2f})', lw=2.5)
            std_pre = np.std(precisions, axis=0)
            ax.fill_between(mean_recall, np.maximum(mean_precision - std_pre, 0), np.minimum(mean_precision + std_pre, 1), alpha=.2)

            if refit:
                clf.fit(train_x, train_y)
                
            summary_data.append({"Model": name, "Mean_AUPRC": mean_auprc})

        ax.set_xlabel('Recall (Sensitivity)', fontsize=12)
        ax.set_ylabel('Precision (PPV)', fontsize=12)
        ax.legend(loc="lower left", frameon=False)
        return pd.DataFrame(summary_data), np.array([ax])

def plot_confusion_matrix(y_true, y_pred, title, output_dir, filename):
    if len(y_true) == 0: return
    os.makedirs(output_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    labels = ['Normal', 'Tumor']

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=labels, yticklabels=labels,
                annot_kws={"size": 18, "weight": "bold"},
                linewidths=1.5, linecolor='black')

    plt.title(title, fontsize=15, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')

    texts = [['TN', 'FP'], ['FN', 'TP']]
    for i in range(2):
        for j in range(2):
            text_color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            plt.text(j + 0.5, i + 0.75, texts[i][j],
                     ha='center', va='center', color=text_color,
                     fontsize=12, fontstyle='italic', alpha=0.7)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

def calibrate_and_plot(model, X_test, y_test, output_dir, model_name ):
    os.makedirs(output_dir, exist_ok=True)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
        y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
    else:
        y_prob = model.predict(X_test)

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[idx]
    if best_threshold > 1: best_threshold = 0.5 

    y_pred = (y_prob >= best_threshold).astype(int)

    auc_val = auc(fpr, tpr)
    auprc_val = average_precision_score(y_test, y_prob)
    
    metrics = {
        "AUROC": auc_val,
        "AUPRC": auprc_val,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Sensitivity": recall_score(y_test, y_pred, zero_division=0),
        "Specificity": precision_score(y_test, y_pred, zero_division=0), 
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "Best_Threshold": best_threshold
    }

    plot_confusion_matrix(y_test, y_pred, 
                          f"{model_name}\n(Opt. Threshold={best_threshold:.2f})", 
                          output_dir, f"{model_name}_CM.png")

    plt.figure(figsize=(6.5, 5))
    sns.kdeplot(y_prob[y_test == 0], fill=True, color='#2878b5', label='Normal', alpha=0.3)
    sns.kdeplot(y_prob[y_test == 1], fill=True, color='#c82423', label='Tumor', alpha=0.3)
    plt.axvline(best_threshold, color='black', linestyle='--', lw=2, label=f'Cut-off: {best_threshold:.2f}')
    plt.title(f'{model_name} Score Distribution', fontweight='bold', fontsize=14)
    plt.xlabel('Predicted Probability / Score', fontsize=12)
    plt.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_name}_Separation.png"), dpi=300, bbox_inches='tight')
    plt.close()

    return {**metrics, "y_true": y_test, "y_prob": y_prob}

def train_final_models(selected_feature_info, train_labels, output_dir, param_grid):
    trained_models = {}
    final_models_root = os.path.join(output_dir, "Final_Models")
    os.makedirs(final_models_root, exist_ok=True)

    color_map = {"Pair": '#D62728', "Exp": '#1F77B4'}

    for model_type in ["Pair", "Exp"]:
        if model_type not in selected_feature_info: continue
        
        info = selected_feature_info[model_type]
        best_k = info["best_k"]
        X_train_selected = info["X_selected"] 
        
        print(f"\n>>> [寻参优化] 正在为 {model_type} 模型寻找最佳超参数 (K={best_k})...")
        
        search_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('svc', SVC(probability=True, class_weight='balanced', random_state=42))
        ])
        
        grid_search = GridSearchCV(
            search_pipe, 
            param_grid, 
            cv=5, 
            scoring='roc_auc', 
            n_jobs=-1,
            refit=True
        )
        grid_search.fit(X_train_selected, train_labels)
        
        final_pipe = grid_search.best_estimator_
        print(f"    最佳参数: {grid_search.best_params_}")

        model_dir = os.path.join(final_models_root, f"{model_type}_Model")
        os.makedirs(model_dir, exist_ok=True)
        current_color = color_map.get(model_type, 'black')

        for plot_type in ["ROC", "PR"]:
            ctrl = ROC_Controller() if plot_type == "ROC" else PRC_Controller()
            metric_full = "AUROC" if plot_type == "ROC" else "AUPRC"

            res_df, axs = ctrl.plot(
                axs=None, 
                clfs=[final_pipe], 
                train_x=X_train_selected, 
                train_y=train_labels, 
                cv_fold=5, 
                refit=True, 
                classifier_names=[f"{model_type}_SVM"],
                figsize=(6, 5)
            )

            for ax in axs.flatten():
                ax.get_lines()[0].set_color(current_color)                
                for poly in ax.get_children():
                    if 'PolyCollection' in str(type(poly)) or isinstance(poly, plt.Polygon):
                        poly.set_facecolor(current_color)
                        poly.set_alpha(0.2)

                h, l = ax.get_legend_handles_labels()
                new_labels = [label.replace("AUC", metric_full) for label in l]
                ax.legend(handles=h, labels=new_labels, loc='lower right' if plot_type=="ROC" else 'lower left', frameon=False)
                ax.set_title(f"{model_type} Model {plot_type} (Training CV)", fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(os.path.join(model_dir, f"{model_type}_Training_{plot_type}.png"), dpi=300)
            plt.show()

        trained_models[model_type] = {
            "Model": final_pipe,
            "Selected_Feature_Names": info["feature_names"],
            "Best_K": best_k,
            "Best_Params": grid_search.best_params_
        }   

    return trained_models

def validate_final_models(trained_models, val_sets, output_dir):

    if not trained_models: 
        print("Error: No trained models available.")
        return {}
    
    all_summary = []
    final_results = {name: {} for name in val_sets.keys()}
    validation_root = os.path.join(output_dir, "External_Validation")
    os.makedirs(validation_root, exist_ok=True)
    
    order = ["Pair", "Exp"]
    colors = {"Pair": '#D62728', "Exp": '#1F77B4'}

    for v_name, (df_v, y_v) in val_sets.items():
        if df_v is None: continue
        print(f"\n>>> 正在验证外部独立数据集: {v_name}")
        y_v = np.array(y_v).astype(int)
        dataset_plot_dir = os.path.join(validation_root, v_name)
        os.makedirs(dataset_plot_dir, exist_ok=True)

        for model_type in order:
            if model_type not in trained_models: continue
            
            info = trained_models[model_type]
            selected_names = info["Selected_Feature_Names"]
            
            model = info["Model"]
            
            if model_type == "Exp":
                X_v = df_v.reindex(index=selected_names, fill_value=0).T.values
            else:
                X_list = []
                for feat in selected_names:
                    try:
                        a, b = feat.split("_vs_")
                        if a in df_v.index and b in df_v.index:
                            X_list.append(np.where(df_v.loc[a] > df_v.loc[b], 1, -1))
                        else:
                            X_list.append(np.zeros(df_v.shape[1]))
                    except:
                        X_list.append(np.zeros(df_v.shape[1]))
                X_v = np.array(X_list).T
            
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_v)[:, 1]
            else:
                y_prob = model.decision_function(X_v)
                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-9)
            
            res = calibrate_and_plot(info["Model"], X_v, y_v, dataset_plot_dir, f"{model_type}_{v_name}")
            final_results[v_name][model_type] = res

            
            
            all_summary.append({
                "Dataset": v_name, 
                "Model_Type": model_type,
                "AUROC": round(res["AUROC"], 4), 
                "AUPRC": round(res["AUPRC"], 4),
                "Accuracy (%)": round(res["Accuracy"] * 100, 2), 
                "Precision (%)": round(res.get("Specificity", 0) * 100, 2), 
                "Recall (%)": round(res["Sensitivity"] * 100, 2),
                "Threshold": round(res["Best_Threshold"], 2)
            })

        for plot_type in ["ROC", "PR"]:
            plt.figure(figsize=(6, 6))
            
            for m_type in order:
                if m_type in final_results[v_name]:
                    m_res = final_results[v_name][m_type]
                    
                    if plot_type == "ROC":
                        fpr, tpr, _ = roc_curve(m_res['y_true'], m_res['y_prob'])
                        plt.plot(fpr, tpr, color=colors[m_type], lw=3, 
                                 label=f"{m_type} Model (AUROC={m_res['AUROC']:.3f})")
                        plt.xlabel('False Positive Rate (1-Specificity)', fontsize=12, fontweight='bold')
                        plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
                    else:
                        p, r, _ = precision_recall_curve(m_res['y_true'], m_res['y_prob'])
                        plt.plot(r, p, color=colors[m_type], lw=3, 
                                 label=f"{m_type} Model (AUPRC={m_res['AUPRC']:.3f})")
                        plt.xlabel('Recall (Sensitivity)', fontsize=12, fontweight='bold')
                        plt.ylabel('Precision (PPV)', fontsize=12, fontweight='bold')
            
            if plot_type == "ROC":
                plt.plot([0, 1], [0, 1], '--', color='gray', alpha=0.5)
                plt.legend(loc='lower right', frameon=False, fontsize=10)
            else:
                plt.legend(loc='lower left', frameon=False, fontsize=10)
            
            plt.grid(alpha=0.2, linestyle='--')
            plt.title(f'{plot_type} Comparison: {v_name}', fontsize=14, fontweight='bold', pad=15)
            plt.tight_layout()
            plt.savefig(os.path.join(dataset_plot_dir, f"{v_name}_{plot_type}_Compare.png"), dpi=300)
            plt.show()

    summary_df = pd.DataFrame(all_summary)
    summary_df.to_csv(os.path.join(validation_root, "External_Validation_Summary.csv"), index=False)
    print(f"\n汇总表与图表已保存至: {validation_root}")

    return final_results,all_summary