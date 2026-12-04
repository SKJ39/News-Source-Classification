"""Run from repository root: python exploratory_analysis.py
Fixed exploratory holdout stress test; no leaderboard calls or tuning.
"""
from pathlib import Path
from collections import Counter
import json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from data_split import load_splits, describe
from model_tfidf import NewsClassifier
from train_tfidf import fit_lr, transform_texts


def tokens(t):
    return t.strip('/').split('-') if t.strip('/') else []


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='exploratory_results'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    s=load_splits('url_train.csv','data/scraped_matched.csv',seed=42)
    print(describe(s),flush=True)
    cfg=json.loads(Path('data/tfidf/best.json').read_text())
    train=[s.texts[i] for i in s.idx_trval]; test=[s.texts[i] for i in s.idx_test]; y=s.y[s.idx_test]
    m=NewsClassifier()
    clf=fit_lr(cfg['C'],cfg['scraped_w'],42,transform_texts(m,train),s.y[s.idx_trval],transform_texts(m,s.scr_texts),s.y_scr)
    print('Refit finished',flush=True)
    scores=clf.decision_function(transform_texts(m,test)); pred=(scores>0).astype(int); acc=np.mean(pred==y)
    # Approximate unigram bucket coefficients, not full token importance.
    # Candidate words from training only; collisions with other ngrams remain possible.
    counts=Counter(w for t in train+s.scr_texts for w in set(tokens(t)))
    vocab=sorted(w for w,n in counts.items() if n>=30)
    W=m.word.transform(vocab); weights=np.asarray(W@clf.coef_[0,:m.word.n_features]).ravel()
    words=pd.DataFrame(dict(word=vocab,train_document_count=[counts[w] for w in vocab],bucket=W.indices,coefficient_NBC=weights))
    words['candidate_bucket_count']=words.groupby('bucket').word.transform('size'); words=words.sort_values('coefficient_NBC'); words.to_csv(out/'word_coefficients.csv',index=False)
    unique=words[words.candidate_bucket_count==1]; top=pd.concat([unique.head(10),unique.tail(10)]).sort_values('coefficient_NBC')
    fig,ax=plt.subplots(figsize=(8,7)); ax.barh(top.word,top.coefficient_NBC); ax.axvline(0,color='black',lw=.8); ax.set_xlabel('LR unigram hash coefficient (positive = NBC)'); ax.set_title('Approximate training-vocabulary word signals'); fig.tight_layout(); fig.savefig(out/'word_signals.png',dpi=160); plt.close(fig)
    # All possible one-word deletions. Target maximizes original predicted-class
    # margin reduction (without label); random is exact uniform-position expectation.
    variants=[]; spans=[]
    for t in test:
        ws=tokens(t); start=len(variants); variants.extend('/'+'-'.join(ws[:i]+ws[i+1:]) for i in range(len(ws))); spans.append((start,len(variants)))
    vs=clf.decision_function(transform_texts(m,variants))
    target=[]; rand=[]; removed=[]; perturbed=[]
    for j,(a,b) in enumerate(spans):
        if a==b:
            target.append(pred[j]); rand.append(float(pred[j]==y[j])); removed.append(''); perturbed.append(test[j]); continue
        local=vs[a:b]; k=int(np.argmax((2*pred[j]-1)*(scores[j]-local)))
        target.append(int(local[k]>0)); rand.append(float(np.mean((local>0)==y[j]))); removed.append(tokens(test[j])[k]); perturbed.append(variants[a+k])
    target=np.array(target); rand=np.array(rand)
    rows=pd.DataFrame(dict(slug=test,label=y,prediction=pred,margin_NBC=scores,word_count=[len(tokens(t)) for t in test],removed_word=removed,perturbed_slug=perturbed,targeted_prediction=target,random_deletion_expected_correct=rand)); rows.to_csv(out/'holdout_predictions.csv',index=False)
    cm=confusion_matrix(y,pred,labels=[0,1]); metrics=dict(holdout_rows=len(y),original_accuracy=float(acc),random_one_word_deletion_expected_accuracy=float(rand.mean()),targeted_one_word_deletion_accuracy=float(np.mean(target==y)),targeted_prediction_flip_rate=float(np.mean(target!=pred)),confusion_matrix=cm.tolist(),config=cfg)
    rows['length_group']=pd.cut(rows.word_count,bins=[0,5,10,15,np.inf],labels=['1-5','6-10','11-15','16+'],include_lowest=True)
    by=rows.assign(correct=pred==y).groupby('length_group',observed=True).correct.agg(['size','mean']).rename(columns={'size':'n','mean':'accuracy'}); by.to_csv(out/'accuracy_by_length.csv')
    fig,ax=plt.subplots(figsize=(7,4)); bars=ax.bar(['Original','Random deletion\n(expected)','Targeted deletion'],100*np.array([acc,rand.mean(),np.mean(target==y)])); ax.bar_label(bars,fmt='%.1f%%'); ax.set_ylim(0,105); ax.set_ylabel('Accuracy (%)'); ax.set_title(f'One-word deletion stress test (n={len(y)})'); fig.tight_layout(); fig.savefig(out/'robustness.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay(cm,display_labels=['Fox','NBC']).plot(ax=ax,cmap='Blues',colorbar=False); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); bars=ax.bar(by.index.astype(str),by.accuracy*100); ax.bar_label(bars,labels=[f'{v:.1%}\nn={n}' for v,n in zip(by.accuracy,by.n)],fontsize=9); ax.set_ylim(0,115); ax.set_xlabel('Words per headline slug'); ax.set_ylabel('Accuracy (%)'); fig.tight_layout(); fig.savefig(out/'length_accuracy.png',dpi=160); plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); print(by.to_string()); print(top[['word','coefficient_NBC']].to_string(index=False))

if __name__=='__main__': main()
