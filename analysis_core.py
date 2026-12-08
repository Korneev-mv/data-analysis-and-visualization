"""Pure calculations; no UI or file-system dependencies."""
import numpy as np
import pandas as pd


def valid_predictions(df):
    p = pd.to_numeric(df['y_pred_proba'], errors='coerce')
    y = pd.to_numeric(df['y'], errors='coerce')
    return df.loc[y.isin([0, 1]) & p.between(0, 1)].assign(y=y, y_pred_proba=p).copy()


def confusion(df, threshold):
    d = valid_predictions(df)
    y = d.y.to_numpy(dtype=int)
    p = d.y_pred_proba.to_numpy() >= threshold
    d['outcome'] = np.select([(y == 1) & p, (y == 1) & ~p, (y == 0) & p], ['TP', 'FN', 'FP'], default='TN')
    return d


def metrics(df, threshold):
    counts = confusion(df, threshold).outcome.value_counts().reindex(['TP','FN','FP','TN'], fill_value=0)
    tp, fn, fp, tn = map(int, counts)
    def div(n, d): return n / d if d else np.nan
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, recall=div(tp,tp+fn), miss_rate=div(fn,tp+fn), precision=div(tp,tp+fp), review_rate=div(tp+fp,tp+fn+fp+tn), accuracy=div(tp+tn,tp+fn+fp+tn), fpr=div(fp,fp+tn))


def threshold_sweep(df, thresholds):
    # Search sorted class-specific scores, not a row-by-threshold cross join.
    d = valid_predictions(df)
    a = np.sort(d.loc[d.y.eq(1),'y_pred_proba'].to_numpy())
    b = np.sort(d.loc[d.y.eq(0),'y_pred_proba'].to_numpy())
    t = np.asarray(thresholds, dtype=float)
    fn = np.searchsorted(a,t,side='left'); tn = np.searchsorted(b,t,side='left')
    tp = len(a)-fn; fp = len(b)-tn
    def div(n,d):
        n,d=np.broadcast_arrays(np.asarray(n,float),np.asarray(d,float))
        return np.divide(n,d,out=np.full(n.shape,np.nan),where=d!=0)
    return pd.DataFrame(dict(threshold=t,TP=tp,FN=fn,FP=fp,TN=tn,recall=div(tp,len(a)),miss_rate=div(fn,len(a)),precision=div(tp,tp+fp),review_rate=div(tp+fp,len(a)+len(b)),fpr=div(fp,len(b))))


def sigmoid(z):
    z=np.asarray(z,dtype=float)
    return np.exp(-np.logaddexp(0,-z))


def local_shap(rows, top=10):
    """One card, one model, one slice. Preserve signed remainder."""
    if rows.empty or rows.source_column.duplicated().any():
        raise ValueError('Нужны уникальные признаки одной карточки в одном срезе')
    if rows.base.nunique(dropna=False)!=1 or rows.scale.nunique(dropna=False)!=1 or rows.scale.iloc[0] not in ('log_odds','logit'):
        raise ValueError('Несовместимые базовые линии или шкалы')
    s=rows.set_index('source_column').shap.astype(float)
    if not np.isfinite(s).all() or not np.isfinite(float(rows.base.iloc[0])):
        raise ValueError('Неизвестный вклад или базовая линия')
    ordered=s.loc[s.abs().sort_values(ascending=False,kind='stable').index]
    head=ordered.iloc[:top].copy()
    if len(ordered)>top: head.loc[f'Прочие ({len(ordered)-top})']=ordered.iloc[top:].sum()
    base=float(rows.base.iloc[0]); total=base+s.sum()
    return head, base, total, float(sigmoid(total))


def card_level_shap(shap, cards, scores):
    """Join at card grain; reject contradictory scores instead of multiplying contributions."""
    keys=['entity_id','model']
    s=scores[keys+['score','y_pred']].drop_duplicates()
    if s.duplicated(keys).any():
        raise ValueError('В выбранном срезе обнаружены неоднозначные оценки карточки')
    shap=shap.assign(shap=shap.shap.astype('float64'))
    summary=shap.groupby(keys,as_index=False).agg(base=('base','first'),nbase=('base','nunique'),scale=('scale','first'),nscale=('scale','nunique'),n_features=('source_column','nunique'),n_rows=('source_column','size'),sum_shap=('shap','sum'))
    summary['p_reconstructed']=sigmoid(summary.base+summary.sum_shap)
    summary=summary.merge(s,on=keys,how='left',validate='one_to_one').merge(cards,left_on='entity_id',right_on='EntityId',how='left',validate='many_to_one')
    summary['residual']=(summary.p_reconstructed-summary.score).abs()
    summary['valid_shap']=(summary.nbase==1)&(summary.nscale==1)&summary.scale.isin(['log_odds','logit'])&(summary.n_features==73)&(summary.n_rows==73)&(summary.residual<=5e-7)
    summary['outcome']=np.select([summary.y.eq(1)&summary.y_pred.eq(1),summary.y.eq(1)&summary.y_pred.eq(0),summary.y.eq(0)&summary.y_pred.eq(1),summary.y.eq(0)&summary.y_pred.eq(0)],['TP','FN','FP','TN'],default='Без метки')
    return summary


def rule_evidence(shap, summary, features, min_support=20):
    """Candidate cases, not causal evidence. Compare observed rule with other labelled cards of same rule and criticality."""
    f=features.fillna('')
    mask=f.source_column.astype(str).str.contains(r'Наименование|^rule$|^freq_rule$',case=False,regex=True)|f.card_field.astype(str).str.contains(r'Наименование|Правило корреляции SIEM|^rule$',case=False,regex=True)
    rule_features=f.loc[mask,'source_column']
    if rule_features.empty: return pd.DataFrame()
    sums=shap[shap.source_column.isin(rule_features)].groupby(['entity_id','model'],as_index=False).shap.sum().rename(columns={'shap':'rule_shap'})
    s=summary.merge(sums,on=['entity_id','model'],how='inner',validate='one_to_one')
    labelled=s[s.valid_shap&s.y.isin([0,1])].dropna(subset=['rule','criticality']).copy()
    if labelled.empty:return labelled
    g=labelled.groupby(['rule','criticality']).y
    labelled['other_n']=g.transform('size')-1
    labelled['other_rate']=(g.transform('sum')-labelled.y)/labelled.other_n.replace(0,np.nan)
    baseline=labelled.y.mean()
    labelled['baseline']=baseline
    eligible=labelled[labelled.other_n>=min_support].copy()
    high=eligible.other_rate>baseline; low=eligible.other_rate<baseline
    positive=eligible.rule_shap>0; negative=eligible.rule_shap<0
    eligible['evidence_strength']=eligible.rule_shap.abs()*(eligible.other_rate-baseline).abs()
    a=eligible[(eligible.outcome.eq('TP')&positive&high)|(eligible.outcome.eq('TN')&negative&low)].nlargest(1,'evidence_strength').assign(case='Согласуется с данными')
    b=eligible[(eligible.outcome.eq('FN')&negative&high)|(eligible.outcome.eq('FP')&positive&low)].nlargest(1,'evidence_strength').assign(case='Требует проверки')
    return pd.concat([a,b],ignore_index=True)
