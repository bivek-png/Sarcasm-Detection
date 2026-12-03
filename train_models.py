import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

def texts(d):
    return (d.platform+' [LANG] '+d.language_mix+' [PARENT] '+d.parent_comment+' [REPLY] '+d.reply).tolist()

def vectorizer():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=8000, sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(3,5), min_df=2, max_features=10000, sublinear_tf=True))
    ])

def models():
    return {
        'run1': LogisticRegression(C=2, class_weight='balanced', max_iter=1000, random_state=42),
        'run2': MLPClassifier(hidden_layer_sizes=(32,), max_iter=35, random_state=42, learning_rate_init=.002, alpha=.01, batch_size=64)
    }

def fit(model, name, x, y):
    model.fit(x, y, **({'sample_weight': compute_sample_weight('balanced', y)} if name=='run2' else {}))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', default=Path('results'), type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tr=pd.read_csv(args.data/'train.csv')
    te=pd.read_csv(args.data/'test.csv')
    ss=pd.read_csv(args.data/'sample_submission.csv')
    a,b=train_test_split(tr,test_size=.2,random_state=42,stratify=tr.ground_truth)
    v=vectorizer()
    X=v.fit_transform(texts(a))
    V=v.transform(texts(b))
    y=a.ground_truth
    yt=b.ground_truth
    def metric(p):
        return {'macro_f1':float(f1_score(yt,p,average='macro',zero_division=0)),
                'accuracy':float(accuracy_score(yt,p))}
    results={'majority':metric([y.mode()[0]]*len(b))}
    with threadpool_limits(limits=2):
        for name,m in models().items():
            fit(m,name,X,y)
            results[name]=metric(m.predict(V))
        v=vectorizer()
        X=v.fit_transform(texts(tr))
        T=v.transform(texts(te))
        for name,m in models().items():
            fit(m,name,X,tr.ground_truth)
            pred=pd.Series(m.predict(T),index=te.id)
            sub=ss.copy()
            sub['ground_truth']=sub.id.map(pred)
            assert sub.ground_truth.notna().all()
            sub.to_csv(args.output/f'{name}_submission.csv',index=False)
    (args.output/'metrics.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
