from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, RocCurveDisplay

ROOT=Path(__file__).resolve().parents[1]
CH=ROOT/"outputs"/"charts"; RP=ROOT/"outputs"/"reports"; DATA=ROOT/"data"
def models():
    return {
      "Logistic Regression":Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",LogisticRegression(max_iter=3000,random_state=42))]),
      "Decision Tree":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",DecisionTreeClassifier(max_depth=5,min_samples_leaf=4,random_state=42))]),
      "Random Forest":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",RandomForestClassifier(n_estimators=250,min_samples_leaf=2,random_state=42,n_jobs=-1))]),
      "Support Vector Machine":Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler()),("model",SVC(kernel="rbf",probability=True,random_state=42))]),
      "Gradient Boosting":Pipeline([("imputer",SimpleImputer(strategy="median")),("model",GradientBoostingClassifier(random_state=42))])
    }
def run_pipeline():
    for p in [CH,RP,DATA]: p.mkdir(parents=True,exist_ok=True)
    ds=load_breast_cancer(as_frame=True); X=ds.data; y=ds.target
    df=X.copy(); df["diagnosis"]=y.map({0:"malignant",1:"benign"}); df.to_csv(DATA/"breast_cancer_wisconsin.csv",index=False)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scoring={"accuracy":"accuracy","precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc"}
    fitted={}; rows=[]
    for name,m in models().items():
        c=cross_validate(m,Xtr,ytr,cv=cv,scoring=scoring,return_train_score=True,n_jobs=-1)
        m.fit(Xtr,ytr); fitted[name]=m
        pred=m.predict(Xte); prob=m.predict_proba(Xte)[:,1]
        rows.append({"model":name,"cv_accuracy_mean":c["test_accuracy"].mean(),"cv_accuracy_std":c["test_accuracy"].std(),"cv_f1_mean":c["test_f1"].mean(),"cv_roc_auc_mean":c["test_roc_auc"].mean(),"train_accuracy_cv_mean":c["train_accuracy"].mean(),"test_accuracy":accuracy_score(yte,pred),"test_precision":precision_score(yte,pred,zero_division=0),"test_recall":recall_score(yte,pred,zero_division=0),"test_f1":f1_score(yte,pred,zero_division=0),"test_roc_auc":roc_auc_score(yte,prob),"generalization_gap":c["train_accuracy"].mean()-c["test_accuracy"].mean()})
    res=pd.DataFrame(rows).sort_values("test_f1",ascending=False); res.to_csv(RP/"model_comparison.csv",index=False)
    best=res.iloc[0]["model"]; bm=fitted[best]; pred=bm.predict(Xte); prob=bm.predict_proba(Xte)[:,1]
    # Comparison plot
    metrics=["test_accuracy","test_f1","test_roc_auc"]
    xx=np.arange(len(res)); width=0.24
    plt.figure(figsize=(11,6))
    for i,metric in enumerate(metrics):
        plt.bar(xx+(i-1)*width,res[metric].values,width,label=metric.replace("test_",""))
    plt.xticks(xx,res["model"],rotation=20,ha="right"); plt.ylim(0,1.05)
    plt.title("Held-out test model comparison"); plt.ylabel("Score"); plt.legend()
    plt.tight_layout(); plt.savefig(CH/"model_comparison.png",dpi=150); plt.close()
    # Confusion matrix
    plt.figure(figsize=(6,5)); sns.heatmap(confusion_matrix(yte,pred),annot=True,fmt="d",cmap="Blues",xticklabels=ds.target_names,yticklabels=ds.target_names); plt.title("Confusion matrix: "+best); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(CH/"best_model_confusion_matrix.png",dpi=150); plt.close()
    # ROC
    fig,ax=plt.subplots(figsize=(8,6))
    for n,m in fitted.items(): RocCurveDisplay.from_estimator(m,Xte,yte,ax=ax,name=n)
    ax.plot([0,1],[0,1],"k--"); ax.set_title("ROC curves - test set"); fig.tight_layout(); fig.savefig(CH/"roc_curves.png",dpi=150); plt.close(fig)
    # Learning curve
    sizes,tr,va=learning_curve(bm,Xtr,ytr,cv=cv,scoring="accuracy",train_sizes=np.linspace(.2,1,5),n_jobs=-1)
    plt.figure(figsize=(8,5)); plt.plot(sizes,tr.mean(axis=1),marker="o",label="Training"); plt.plot(sizes,va.mean(axis=1),marker="o",label="Cross-validation"); plt.title("Learning curve: "+best); plt.xlabel("Training examples"); plt.ylabel("Accuracy"); plt.ylim(.8,1.02); plt.legend(); plt.tight_layout(); plt.savefig(CH/"best_model_learning_curve.png",dpi=150); plt.close()
    # Class balance
    counts=pd.Series(y).map({0:"malignant",1:"benign"}).value_counts()
    plt.figure(figsize=(6,5)); plt.bar(counts.index.astype(str),counts.values); plt.title("Diagnosis class distribution"); plt.ylabel("Records"); plt.tight_layout(); plt.savefig(CH/"class_distribution.png",dpi=150); plt.close()
    (RP/"best_model_classification_report.json").write_text(json.dumps(classification_report(yte,pred,target_names=ds.target_names,output_dict=True),indent=2),encoding="utf-8")
    meta={"dataset":"Wisconsin Diagnostic Breast Cancer","source":"scikit-learn load_breast_cancer (UCI dataset)","records":len(X),"features":X.shape[1],"train_records":len(Xtr),"test_records":len(Xte),"validation":"5-fold StratifiedKFold on training partition","holdout":"80/20 stratified split; random_state=42","selected_model":best,"selection_metric":"highest held-out test F1 for this educational comparison"}
    (RP/"experiment_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    with (RP/"model_selection_summary.md").open("w",encoding="utf-8") as f:
        f.write("# Model Selection Summary\n\n")
        f.write(f"- Dataset: Wisconsin Diagnostic Breast Cancer.\n- Target: malignant or benign.\n- Validation: 5-fold stratified cross-validation on training data.\n- Holdout: stratified 80/20 split.\n- Selected model: **{best}** (highest test F1 in this experiment).\n")
        f.write(f"- Test accuracy: {accuracy_score(yte,pred):.4f}; precision: {precision_score(yte,pred):.4f}; recall: {recall_score(yte,pred):.4f}; F1: {f1_score(yte,pred):.4f}; ROC-AUC: {roc_auc_score(yte,prob):.4f}.\n\n")
        f.write("## Overfitting and underfitting\n\nCompare training accuracy, cross-validation accuracy and generalization gap in model_comparison.csv. A large positive gap may indicate overfitting; similarly low training and validation scores may indicate underfitting. Review the learning curve as an additional diagnostic.\n\n")
        f.write("## Model comparison\n\n```\n"+res.round(4).to_string(index=False)+"\n```")
        f.write("\n\n## Caution\n\nThis is an educational classification exercise, not a medical diagnostic tool. Real clinical use requires independent validation, calibration, threshold analysis and expert oversight.\n")
    print("TASK 3 PIPELINE COMPLETED")
    print(f"Dataset: {len(X)} records, {X.shape[1]} features")
    print(f"Train: {len(Xtr)} | Test: {len(Xte)}")
    print(res[["model","cv_accuracy_mean","test_accuracy","test_f1","test_roc_auc","generalization_gap"]].round(4).to_string(index=False))
    print("Selected model:",best)
    print("Charts:",CH)
    print("Reports:",RP)
