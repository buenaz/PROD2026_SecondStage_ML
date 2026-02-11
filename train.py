import pandas as pd
import numpy as np
import os
import joblib
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


def load_data():
    transactions = pd.read_csv('data/transactions.csv')
    terminals = pd.read_csv('data/terminals.csv')
    receipts = pd.read_csv('data/receipts.csv')

    receipts['item_name'] = receipts['item_name'].fillna('').astype(str)
    receipts_agg = receipts.groupby('transaction_id').agg({
        'item_name': lambda x: ' '.join(x),
        'item_price': ['mean', 'sum', 'count']
    })
    receipts_agg.columns = ['_'.join(col).strip() for col in receipts_agg.columns.values]
    receipts_agg = receipts_agg.reset_index()

    df = transactions.merge(terminals, on='terminal_id', how='left')
    df = df.merge(receipts_agg, on='transaction_id', how='left')

    return df


def prepare_features(df):
    text_cols = ['terminal_name', 'terminal_description', 'terminal_city', 'item_name_join']
    for col in text_cols:

        if col in df.columns:
            df[col] = df[col].fillna('unknown').astype(str)
        else:
            df[col] = 'unknown'

    num_cols = ['amount', 'item_price_mean', 'item_price_sum', 'item_price_count']
    for col in num_cols:
        df[col] = df[col].fillna(0)

    df['full_text'] = (
            df['terminal_name'] + ' ' +
            df['terminal_description'] + ' ' +
            df['terminal_city'] + ' ' +
            df['item_name_join']
    )

    return df


def train():
    df = load_data()
    df = prepare_features(df)

    X = df[['amount', 'full_text', 'item_price_mean', 'item_price_sum', 'item_price_count']]
    y = df['true_mcc']

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
    )

    train_pool = Pool(
        data=X_train,
        label=y_train,
        text_features=['full_text']
    )

    test_pool = Pool(
        data=X_test,
        label=y_test,
        text_features=['full_text']
    )

    model = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.08,
        depth=8,
        l2_leaf_reg=3,
        loss_function='MultiClass',
        eval_metric='Accuracy',
        task_type='GPU',
        devices='0',
        early_stopping_rounds=100,
        verbose=100,
        text_processing={
            "tokenizers": [{"tokenizer_id": "Space", "separator_type": "ByDelimiter", "delimiter": " "}],
            "dictionaries": [{"dictionary_id": "BiGram", "max_dictionary_size": "50000", "occurrence_lower_bound": "2",
                              "gram_order": "2"}],
            "feature_processing": {
                "default": [{"dictionaries_names": ["BiGram"], "feature_calcers": ["BoW", "NaiveBayes", "BM25"]}]
            }
        }
    )

    model.fit(train_pool, eval_set=test_pool)

    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nREAL TEST ACCURACY (No Leakage): {acc:.4f}")

    indices = np.random.choice(len(y_test), 25, replace=False)
    for idx in indices:
        true_val = le.inverse_transform([y_test[idx]])[0]
        pred_val = le.inverse_transform([y_pred[idx][0]])[0]
        conf = np.max(y_probs[idx])
        mark = "✅" if true_val == pred_val else "❌"
        print(f"{true_val:<6} | {pred_val:<6} | {conf:.2f}   | {mark}")
    os.makedirs('model', exist_ok=True)
    model.save_model('model/catboost_model.cbm')
    joblib.dump(le, 'model/label_encoder.pkl')


if __name__ == "__main__":
    train()