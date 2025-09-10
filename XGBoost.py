import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import time
from sklearn.metrics import confusion_matrix

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

data_path = "../features"
result_path = "" # change to your result path
if not os.path.exists(result_path):
    os.makedirs(result_path)

eeg_data_path = os.path.join(data_path, "EEG")
ecg_data_path = os.path.join(data_path, "ECG")
spo2_data_path = os.path.join(data_path, "SPO2")
label_path = os.path.join(data_path, "labels")


def load_data():
    data = {}
    # EEG 
    data = load_data_category(data, "eeg", eeg_data_path)
    # ECG 
    data = load_data_category(data, "ecg", ecg_data_path)
    # SPO2 
    data = load_data_category(data, "spo2", spo2_data_path)
    # labels
    data = load_data_category(data, "labels", label_path)
    return data


def load_data_category(data, category, data_path):
    for file in os.listdir(data_path):
        if file.endswith(".npy"):
            subject_id = file.split("_")[0]
            if subject_id not in data:
                data[subject_id] = {} 
            if "eeg" in category:
                data[subject_id]["eeg"] = np.load(os.path.join(data_path, file))
            elif "ecg" in category:
                data[subject_id]["ecg"] = np.load(os.path.join(data_path, file))
            elif "spo2" in category:
                data[subject_id]["spo2"] = np.load(os.path.join(data_path, file))
            elif "labels" in category:
                data[subject_id]["labels"] = np.load(os.path.join(data_path, file))
    return data

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="weighted", zero_division=0)
    }

def run_experiment():
    data = load_data()
    
    tasks = [
        ("eeg", "binary", lambda y: (y > 0).astype(int)),   # EEG binary-class
        ("eeg", "multi", lambda y: y),  # EEG multi-class

        ("ecg", "binary", lambda y: (y > 0).astype(int)),   # ECG binary-class
        ("ecg", "multi", lambda y: y),  # ECG multi-class

        ("spo2", "binary", lambda y: (y > 0).astype(int)),  # SPO2 binary-class
        ("spo2", "multi", lambda y: y),  # SPO2 multi-class

        ("combined", "binary", lambda y: (y > 0).astype(int)),  # combined features binary-class
        ("combined", "multi", lambda y: y)   # combined features multi-class
    ]
    
    results = []
    
    for signal, task, label_transform in tasks:
        print(f"\n🚀 Running: {signal} - {task}")
        subject_ids = list(data.keys()) 
        X_all, y_all, groups = [], [], []
        
        for subject_id in subject_ids:
            subject_data = data[subject_id]
            if signal == "combined":
                X = np.hstack([subject_data["eeg"], subject_data["ecg"], subject_data["spo2"]])
            else:
                X = subject_data[signal]

            # filter out bad segments
            valid_idx = subject_data["labels"] != -1

            y = label_transform(subject_data["labels"])

            X = X[valid_idx]
            y = y[valid_idx]

            X_all.append(X)
            y_all.append(y)
            groups.extend([subject_id] * len(y))
        
        X_all = np.vstack(X_all)
        y_all = np.concatenate(y_all)

        skf = GroupKFold(n_splits=5)
        fold_metrics = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X_all, y_all, groups=groups)):
            print(f"  Fold {fold + 1}/5")

            X_train, X_test = X_all[train_idx], X_all[test_idx]
            y_train, y_test = y_all[train_idx], y_all[test_idx]

            start_time = time.time()

            model = XGBClassifier(
                subsample=1,
                colsample_bytree=1,
                tree_method='hist',
                device='cuda',              # ✅ GPU
                random_state=42
            )
            model.fit(X_train, y_train)
            
            end_time = time.time()
            
            print(f"    Training time for fold {fold + 1}: {end_time - start_time:.2f} seconds")
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            print(f"    Confusion Matrix for fold {fold + 1}:\n{cm}")
            fold_metrics.append(evaluate(y_test, y_pred))
        
        avg_metrics = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
        results.append({"signal": signal, "task": task, **avg_metrics})
        
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(result_path, "xgboost_20250909try1.csv"), index=False)
    print("Finished all experiments!")

# run the experiment
if __name__ == "__main__":
    run_experiment()
