"""SOC educational dashboard: three datasets, separated models and scopes."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analysis_core import metrics, confusion, valid_predictions, threshold_sweep, local_shap, card_level_shap, rule_evidence

st.set_page_config(page_title='SOC · Аналитика и доверие',layout='wide')
ROOT=Path(os.environ.get('SOC_DATA_DIR',str(Path(__file__).parent/'data')))
BLUE='#356b92'; RED='#b43a45'; GRAY='#9aabb7'; TEAL='#33877e'
VERDICTS={'False Positive':GRAY,'Решён':TEAL,'Не указан':'#c8cdd3','Дубликат':'#a8b8c5'}

def path(name):
    p=list(ROOT.rglob(name)) if ROOT.exists() else []
    if len(p)!=1: raise FileNotFoundError(f'Нужен ровно один файл {name} внутри {ROOT} (найдено: {len(p)})')
    return p[0]

@st.cache_data(show_spinner=False)
def read(name,cols=None):
    return pd.read_parquet(path(name),columns=cols)

def plot(fig):
    fig.update_layout(template='plotly_white',margin=dict(l=12,r=20,t=20,b=14),font=dict(size=13),legend_title_text='',hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig,use_container_width=True)

def why(text): st.caption(text)

def pct(v):return '—' if pd.isna(v) else f'{v:.1%}'

def count(v):return f'{int(v):,}'.replace(',',' ')

def select_filter(d,field,label):
    options=sorted(d[field].dropna().astype(str).unique())
    selected=st.sidebar.multiselect(label,options)
    return d[d[field].astype(str).isin(selected)] if selected else d

def date_filter(d,col):
    d=d.copy(); d[col]=pd.to_datetime(d[col],errors='coerce')
    if d[col].notna().any():
        lo,hi=d[col].min().date(),d[col].max().date()
        rng=st.sidebar.date_input('Период создания / инференса',(lo,hi),min_value=lo,max_value=hi)
        if isinstance(rng,(tuple,list)) and len(rng)==2:
            # Include dates to end of day, and report unknown timestamps separately.
            mask=d[col].dt.date.between(rng[0],rng[1])
            st.sidebar.caption(f'Без даты: {d[col].isna().sum()} (не входят в срез)')
            d=d[mask]
    return d

def page1():
    st.header('01 · Поток карточек SOC')
    st.caption('Операционный обзор: одна строка — одна карточка, а не одно исходное событие.')
    fields=['EntityId','Создан','Вердикт','Наименование','Критичность','Источник инцидента','Группа устранения','Время решения','Дата закрытия (факт)']
    d=read('iavd_incidents_raw_target.parquet',fields).copy()
    if d.EntityId.duplicated().any(): raise ValueError('EntityId не уникален')
    d=date_filter(d,'Создан');d=select_filter(d,'Источник инцидента','Источник');d=select_filter(d,'Критичность','Критичность');d=select_filter(d,'Группа устранения','Группа устранения')
    if d.empty:st.warning('Нет карточек в срезе');return
    d['verdict']=d['Вердикт'].fillna('Нет значения');d['is_fp']=d.verdict.eq('False Positive')
    raw=pd.to_numeric(d['Время решения'],errors='coerce')/3600
    closed=pd.to_datetime(d['Дата закрытия (факт)'],errors='coerce',utc=True)
    created=pd.to_datetime(d['Создан'],errors='coerce',utc=True)
    t=(closed-created).dt.total_seconds()/3600
    d['hours']=t.where(t.ge(0)&np.isfinite(t))
    a,b,c,e=st.columns(4);a.metric('Карточки',count(len(d)));b.metric('Ложные срабатывания',count(d.is_fp.sum()));c.metric('Доля FP среди всех',pct(d.is_fp.mean()));e.metric('Медиана до закрытия, ч',f'{d.hours.median():,.1f}' if d.hours.notna().any() else '—')
    st.subheader('1. Каков состав потока по вердиктам?')
    v=d.verdict.value_counts().rename_axis('Вердикт').reset_index(name='Карточки');v['Доля']=v['Карточки']/len(d)
    fig=px.bar(v.sort_values('Карточки'),x='Карточки',y='Вердикт',orientation='h',color='Вердикт',color_discrete_map=VERDICTS,text=v.sort_values('Карточки')['Доля'].map(lambda x:f'{x:.1%}'))
    fig.update_layout(showlegend=False);fig.update_xaxes(rangemode='tozero');plot(fig)
    why('2.1 / 2.3: общая нулевая линия позволяет сравнивать длины, а подписи показывают долю. «Не указан» не считается ни подтверждённым инцидентом, ни FP; это отдельный статус.')
    st.subheader('2. Какие правила создают больше всего шума?')
    rule=d.assign(rule=d['Наименование'].fillna('Нет значения')).groupby('rule',dropna=False).agg(total=('EntityId','size'),fp=('is_fp','sum')).reset_index();rule['rate']=rule.fp/rule.total
    top=rule.nlargest(15,'fp').sort_values('fp');fig=px.bar(top,x='fp',y='rule',orientation='h',hover_data={'total':True,'rate':':.1%'},labels={'fp':'FP-карточки','rule':'Правило / наименование','total':'Все карточки','rate':'Доля FP'},color_discrete_sequence=[BLUE]);fig.update_xaxes(rangemode='tozero');fig.update_layout(height=600);plot(fig)
    if rule.fp.sum():st.write(f'Топ-15 дают {top.fp.sum()/rule.fp.sum():.1%} всех FP выбранного среза.')
    why('2.1–2.3: ранжированные полосы сравнивают абсолютную нагрузку. Процент и число всех карточек доступны в подсказке: высокая доля на малом объёме не означает большую нагрузку. Наименование учитывается как значение поля целиком.')
    st.subheader('3. Когда поток создаёт наибольшую нагрузку?')
    dated=d.dropna(subset=['Создан']).copy();dated['day']=dated['Создан'].dt.dayofweek;dated['hour']=dated['Создан'].dt.hour
    heat=dated.groupby(['day','hour']).size().unstack(fill_value=0).reindex(index=range(7),columns=range(24),fill_value=0)
    fig=go.Figure(go.Heatmap(z=heat.values,x=list(range(24)),y=['Пн','Вт','Ср','Чт','Пт','Сб','Вс'],colorscale='Blues',colorbar=dict(title='Карточки'),hovertemplate='%{y}, %{x}:00 · %{z}<extra></extra>'));fig.update_yaxes(autorange='reversed');fig.update_xaxes(title='Час создания (UTC в источнике)',dtick=1);plot(fig)
    why('2.3: тепловая карта компактно показывает 168 сочетаний. Цвет передаёт объём приблизительно, точное число — в подсказке. Это суммарные карточки, а не интенсивность на одну смену; короткие/неравные периоды требуют нормирования по календарю.')
    st.subheader('4. Где высокая критичность сочетается с большим шумом?')
    cr=d.assign(criticality=d['Критичность'].fillna('Нет значения')).groupby('criticality').agg(total=('EntityId','size'),fp=('is_fp','sum')).reset_index();cr['rate']=cr.fp/cr.total
    fig=px.bar(cr.sort_values('rate'),x='rate',y='criticality',orientation='h',text_auto='.1%',hover_data=['total','fp'],labels={'rate':'Доля FP среди всех карточек категории','criticality':'Критичность'},color_discrete_sequence=[BLUE]);fig.update_xaxes(range=[0,1],tickformat='.0%');plot(fig)
    why('2.1 / 2.3: общая шкала 0–100% сравнивает доли независимо от размера категории. Малые категории и неуказанные вердикты требуют отдельной проверки; доля FP не является FPR модели.')
    st.subheader('5. Каков срок от создания до фактического закрытия?')
    good=d.hours.dropna()
    if len(good):
        vals=np.sort(good.to_numpy());fig=go.Figure(go.Scatter(x=np.log10(1+vals),customdata=vals,y=np.arange(1,len(vals)+1)/len(vals),mode='lines',line=dict(color=BLUE),line_shape='hv',hovertemplate='%{customdata:.1f} ч · %{y:.1%}<extra></extra>'));ticks=[0,1,6,24,168,720,8760,87600,876000];ticks=[v for v in ticks if v<=max(float(vals.max()),1)];fig.update_xaxes(title='Длительность, часы (логарифмическая шкала 1+t)',tickvals=np.log10(1+np.array(ticks)),ticktext=[str(v) for v in ticks],range=[0,max(float(np.log10(1+vals.max())),.1)]);fig.update_yaxes(title='Доля карточек с длительностью не больше X',tickformat='.0%',range=[0,1]);plot(fig)
        st.write(f'Медиана: {good.median()*60:.1f} мин; p90: {good.quantile(.9):.2f} ч; закрыто за 24 ч: {(good<=24).mean():.1%}. Валидных пар дат: {count(len(good))}; без пары дат: {count(t.isna().sum())}; закрытие раньше создания: {count(t.lt(0).sum())}.')
        st.write(f'Аудит исходного поля «Время решения»: медиана {raw.median():.1f} ч, p90 {raw.quantile(.9):.1f} ч, максимум {raw.max():,.0f} ч, отрицательных значений {count(raw.lt(0).sum())}. Поле не используем в основном KPI без уточнения семантики.')
        why('2.3 / EDA 2.4: накопленная доля непосредственно отвечает на вопрос о сроках и сохраняет длинный хвост. Логарифмическое преобразование 1+t сохраняет нулевые значения и делает длинный хвост читаемым. Измеряем календарное время между двумя фактическими отметками; исключаем отсутствующие и отрицательные пары. Это не время активной работы аналитика и не заменяет без проверки другую метрику «Время решения».')
    else:st.info('Нет валидных длительностей.')


def page2():
    st.header('02 · Доверие к модели wlarf-dec-jun-v3')
    st.caption('Модель-советчик. Метрики — только по бинарно размеченным наблюдениям; рабочий порог курса 0,18.')
    d=read('MODEL_PREDICTIONS_target.parquet',['pred_id','incident_id','Дата','y','y_pred','y_pred_proba','risk_level','latency_s','inference_s','transformation_s','construction_s'])
    cards=read('iavd_incidents_raw3_target.parquet',['incident_id','Критичность'])
    d=d.merge(cards,on='incident_id',how='left',validate='many_to_one');d['Критичность']=d['Критичность'].fillna('Нет карточки / значения')
    d=date_filter(d,'Дата');d=select_filter(d,'Критичность','Критичность');threshold=st.sidebar.slider('Порог тревоги',0.,1.,.18,.01)
    if d.empty:st.warning('Нет прогонов');return
    valid=valid_predictions(d);m=metrics(d,threshold);a,b,c,e=st.columns(4);a.metric('Пропущенные инциденты',count(m['FN']));b.metric('Доля пропусков FN/(TP+FN)',pct(m['miss_rate']));c.metric('Полнота',pct(m['recall']));e.metric('Точность тревог',pct(m['precision']))
    st.write(f'Все прогоны: {count(len(d))}; в метриках: {count(len(valid))}; исключено (нет бинарной метки / некорректный скор): {count(len(d)-len(valid))}.')
    if valid.empty:st.info('Нет бинарно размеченных прогонов');return
    st.subheader('1. Сколько инцидентов найдено и пропущено?')
    mat=np.array([[m['TN'],m['FP']],[m['FN'],m['TP']]],dtype=float);den=mat.sum(axis=1,keepdims=True);norm=np.divide(mat,den,out=np.full_like(mat,np.nan),where=den!=0);labels=[[f'{int(mat[i,j]):,}<br>{norm[i,j]:.1%}' if np.isfinite(norm[i,j]) else '—' for j in range(2)] for i in range(2)];fig=go.Figure(go.Heatmap(z=norm,text=labels,texttemplate='%{text}',x=['Молчание','Тревога'],y=['Легитимно','Инцидент'],colorscale='Blues',zmin=0,zmax=1,colorbar=dict(tickformat='.0%'),hovertemplate='Доля внутри факта: %{z:.1%}<extra></extra>'));fig.update_yaxes(autorange='reversed',title='Факт');fig.update_xaxes(title='Предсказание');plot(fig)
    why('3.2: строки — факт, столбцы — предсказание; доли нормированы внутри фактического класса, число в каждой клетке сохраняет масштаб. Цвет отражает долю, а не стоимость ошибки.')
    st.subheader('2. Насколько хорошо модель ранжирует карточки?')
    sweep=threshold_sweep(valid,np.sort(valid.y_pred_proba.unique())[::-1]);fig=go.Figure(go.Scatter(x=sweep.recall,y=sweep.precision,mode='lines',line_shape='hv',name='Precision–Recall',line=dict(color=BLUE)));fig.add_hline(y=valid.y.mean(),line_dash='dash',annotation_text='Доля инцидентов');fig.add_trace(go.Scatter(x=[m['recall']],y=[m['precision']],mode='markers',marker=dict(color=RED,size=12),name='Выбранный порог'));fig.update_xaxes(title='Полнота',tickformat='.0%',range=[0,1]);fig.update_yaxes(title='Точность тревог',tickformat='.0%',range=[0,1]);plot(fig)
    why('3.1–3.2: PR показывает цену ложных тревог при дисбалансе классов; ROC сама по себе недостаточна. Кривая не выбирает рабочий порог.')
    st.subheader('3. Как порог меняет риск и нагрузку?')
    sw=threshold_sweep(valid,np.unique(np.r_[np.linspace(0,1,201),threshold]));fig=go.Figure();fig.add_trace(go.Scatter(x=sw.threshold,y=sw.miss_rate,name='Пропуски среди инцидентов',line=dict(color=RED),customdata=sw.FN,hovertemplate='%{x:.3f}: %{y:.1%}, FN=%{customdata}<extra></extra>'));fig.add_trace(go.Scatter(x=sw.threshold,y=sw.review_rate,name='Доля отмеченных карточек',line=dict(color=BLUE),customdata=sw.TP+sw.FP,hovertemplate='%{x:.3f}: %{y:.1%}, тревог=%{customdata}<extra></extra>'));fig.add_vline(x=threshold,line_dash='dash');fig.update_xaxes(title='Порог');fig.update_yaxes(tickformat='.0%',range=[0,1]);plot(fig)
    st.write(f'При пороге {threshold:.2f}: {count(m["TP"]+m["FP"])} тревог из {count(len(valid))} размеченных, {count(m["FN"])} пропусков. Доля правильных ответов: {pct(m["accuracy"])}; «всегда молчать»: {pct(1-valid.y.mean())}.')
    why('3.1–3.2: сравнение режимов одной модели. Обе кривые — доли, но знаменатели различны и указаны. Отмеченные карточки — потенциальная очередь на проверку, не измеренная экономия труда.')
    st.subheader('4. На каких уровнях критичности модель чаще пропускает инциденты?')
    cd=confusion(valid,threshold);g=cd[cd.y.eq(1)].groupby('Критичность').agg(n=('pred_id','size'),fn=('outcome',lambda x:x.eq('FN').sum())).reset_index();g['rate']=g.fn/g.n;g['support']=np.where(g.n<20,'Менее 20 инцидентов','20+ инцидентов')
    if len(g):
        fig=px.bar(g.sort_values('rate'),x='rate',y='Критичность',orientation='h',color='support',color_discrete_map={'Менее 20 инцидентов':GRAY,'20+ инцидентов':BLUE},hover_data=['n','fn'],labels={'rate':'Доля пропусков внутри инцидентов'},text_auto='.1%');fig.update_xaxes(range=[0,1],tickformat='.0%');plot(fig)
    why('3.2: разрез ошибок по фактическим инцидентам. Группы с малым support помечены, систематичность не доказывается одним срезом; для решения проверяйте повторяемость на другом периоде.')
    st.subheader('5. Где возникает задержка обслуживания модели?')
    latency=d[['latency_s','inference_s','transformation_s','construction_s']].apply(pd.to_numeric,errors='coerce');latency=latency.where(latency.ge(0)&np.isfinite(latency));q=latency.quantile([.5,.9]).T.rename(columns={.5:'p50',.9:'p90'}).reset_index(names='Стадия');q['Стадия']=q['Стадия'].map({'latency_s':'Полный запрос','inference_s':'Инференс','transformation_s':'Преобразование','construction_s':'Сборка'});fig=px.bar(q,x='Стадия',y=['p50','p90'],barmode='group',labels={'value':'Секунды'},color_discrete_sequence=[BLUE,GRAY]);fig.update_yaxes(rangemode='tozero');plot(fig)
    why('2.3 / 3.2: p50 и p90 сравнивают типичную задержку и длинный хвост. Квантили стадий не складываются; производительность рассчитана по всем прогонам с валидной длительностью, включая неразмеченные.')


def page3():
    st.header('03 · Объяснения модели lgbm_gate1__v001')
    st.caption('Отдельная модель из практики 3.7. Порог 0,019259. Шкала вкладов — логарифм шансов.')
    cards=read('dim_cards.parquet',['EntityId','rule','criticality','y','verdict','len_cmdline','len_commands','len_playbook','len_description','len_comment','len_object_links','sample_set']);features=read('dim_features.parquet',['source_column','card_field','kind','group']);s=read('fact_shap.parquet');scores=read('fact_score.parquet',['entity_id','model','split','score','y_pred']);sample=st.sidebar.selectbox('Срез SHAP',sorted(s.split.unique()),index=sorted(s.split.unique()).index('productive_20584') if 'productive_20584' in s.split.unique() else 0);s=s[s.split.eq(sample)].copy();model=st.sidebar.selectbox('Модель',sorted(s.model.unique()));s=s[s.model.eq(model)].copy();s['shap']=s.shap.astype('float64')
    if sample.startswith('productive'): scores=scores[scores.split.eq('productive')]
    elif sample.startswith('test'): scores=scores[scores.split.eq('test')]
    summary=card_level_shap(s,cards,scores);ok=summary[summary.valid_shap];st.write(f'Карточек: {count(len(summary))}; прошли проверку 73 вкладов и аддитивности: {count(len(ok))}; не прошли: {count(len(summary)-len(ok))}.')
    if ok.empty:st.warning('Нет проверенных объяснений');return
    s=s.merge(ok[['entity_id','model','outcome']],on=['entity_id','model'],how='inner',validate='many_to_one');f=s.assign(abs_shap=s.shap.abs()).groupby('source_column').abs_shap.mean().nlargest(15).sort_values();st.subheader('1. Какие признаки модель использует в среднем?');fig=px.bar(f.reset_index(name='mean_abs'),x='mean_abs',y='source_column',orientation='h',labels={'mean_abs':'Средний |SHAP|, логарифм шансов','source_column':'Признак'},color_discrete_sequence=[BLUE]);fig.update_xaxes(rangemode='tozero');fig.update_layout(height=600);plot(fig)
    why('3.3–3.4: средний модуль вклада отражает величину влияния, но скрывает знак. Нельзя трактовать как причину инцидента или объяснение любой отдельной карточки.')
    st.subheader('2. Чем отличаются объяснения правильных решений и ошибок?')
    group=s[s.source_column.isin(f.index)&s.outcome.isin(['TP','FN','FP','TN'])].groupby(['source_column','outcome']).shap.mean().unstack().reindex(index=f.index[::-1],columns=['TP','FN','FP','TN']);fig=go.Figure(go.Heatmap(z=group.values,x=group.columns,y=group.index,colorscale='RdBu_r',zmid=0,colorbar=dict(title='Средний SHAP'),hovertemplate='%{y} · %{x} · %{z:.3f}<extra></extra>'));fig.update_yaxes(autorange='reversed');fig.update_layout(height=620);plot(fig);st.write('Число карточек по исходам:',ok.outcome.value_counts().to_dict());why('3.4: знак средней величины показывает направление в группе; противоположные вклады могут взаимно компенсироваться. Группы различаются составом и размером, поэтому это диагностика, а не причинность.')
    st.subheader('3. Какие объяснения согласуются с фактами, а какие требуют проверки?')
    candidates=rule_evidence(s,ok,features,min_support=20)
    if len(candidates):st.dataframe(candidates[['case','entity_id','rule','criticality','score','outcome','rule_shap','other_n','other_rate','baseline']],hide_index=True,use_container_width=True,column_config={'other_rate':st.column_config.NumberColumn('Доля инцидентов у других похожих карточек',format='%.3f'),'baseline':st.column_config.NumberColumn('Базовая доля',format='%.3f')})
    else:st.info('Автоматический критерий не нашёл кандидатов. Выберите карточки и проверьте объяснения вручную; отсутствие кандидата не означает, что модель безошибочна.')
    if len(candidates)<2:st.caption('Один или оба типа примеров могут отсутствовать в выбранном срезе. Не выдаём неподтверждённый случай за найденный.')
    why('Критерий автора: сравнить сумму вкладов Наименование и freq_Наименование (идентичность и частотное кодирование правила) с другими размеченными карточками того же правила и критичности (минимум 20 без текущей карточки). TP с положительным вкладом и повышенной долей инцидентов (или TN с отрицательным вкладом и пониженной долей) — согласуется с наблюдениями. FN с отрицательным вкладом при повышенной доле (или FP с положительным при пониженной доле) — повод для проверки. Это не доказательство причинности; нужен контекст карточки.')
    st.subheader('4. Почему модель оценила конкретную карточку именно так?')
    options=ok.entity_id.astype(str).tolist();default=options.index(str(candidates.entity_id.iloc[0])) if len(candidates) and str(candidates.entity_id.iloc[0]) in options else 0;entity=st.selectbox('ID карточки',options,index=default);r=ok[ok.entity_id.astype(str).eq(entity)].iloc[0];rows=s[s.entity_id.astype(str).eq(entity)];head,base,total,p=local_shap(rows);fig=go.Figure(go.Waterfall(x=['База']+head.index.tolist()+['Итог'],y=[base]+head.tolist()+[0],measure=['absolute']+['relative']*len(head)+['total'],increasing=dict(marker=dict(color=RED)),decreasing=dict(marker=dict(color=BLUE)),totals=dict(marker=dict(color=GRAY)),hovertemplate='%{x}: %{y:.4f}<extra></extra>'));fig.update_xaxes(tickangle=-35);fig.update_yaxes(title='Логарифм шансов');plot(fig);a,b,c=st.columns(3);a.metric('Вероятность модели',pct(r.score));b.metric('После суммирования',pct(p));c.metric('Абсолютная невязка',f'{abs(p-r.score):.2e}');st.dataframe(pd.DataFrame([r[['rule','criticality','verdict','outcome','len_cmdline','len_commands','len_description']]]),hide_index=True,use_container_width=True);why('3.4: водопад начинается с базы, показывает 10 вкладов и подписанный остаток. Сигмоида применяется один раз к полной сумме, а не к отдельным вкладам. Красный увеличивает скор, синий уменьшает; это не цвет вердикта.')

st.sidebar.title('SOC · Учебный проект')
page=st.sidebar.radio('Задание',['1. Карточки SOC','2. Инференс','3. SHAP'])
st.sidebar.caption(f'Данные: {ROOT}')
try:
    {'1. Карточки SOC':page1,'2. Инференс':page2,'3. SHAP':page3}[page]()
except (FileNotFoundError,ValueError,KeyError,ImportError) as e:
    st.error(f'Не удалось построить дашборд: {e}')
    st.caption('Проверьте исходные файлы и зависимости. Не подставляйте вымышленные значения вместо данных.')
