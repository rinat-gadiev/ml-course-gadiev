# -*- coding: utf-8 -*-
# Основные библиотеки для воспроизводимого анализа.
from pathlib import Path
import json, time, hashlib, platform
# Подключаю numpy для используемых ниже операций.
import numpy as np
import pandas as pd
# Подключаю matplotlib.pyplot для используемых ниже операций.
import matplotlib.pyplot as plt
import seaborn as sns
# Подключаю joblib для используемых ниже операций.
import joblib
from IPython.display import display, Markdown
# Все преобразования обучаются внутри Pipeline на обучающей части.
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
# Подключаю sklearn.impute для используемых ниже операций.
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# Подключаю sklearn.model_selection для используемых ниже операций.
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score, GridSearchCV
from sklearn.base import clone
# Подключаю sklearn.metrics для используемых ниже операций.
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, mean_absolute_error, mean_squared_error, r2_score
# Фиксируем случайность и создаём каталоги результатов.
SEED = 42
np.random.seed(SEED)
# Последовательно обрабатываю элементы ['models', 'examples'].
for folder in ['models', 'examples']: Path(folder).mkdir(exist_ok=True)
sns.set_theme(style='whitegrid', font='DejaVu Sans')
# Оформляю график с подписями для анализа рассчитанных данных.
plt.rcParams.update({'figure.figsize': (9, 5), 'font.size': 11})

def show_plot(name):
    # Сохраняем ту же иллюстрацию, которая выводится в блокноте.
    plt.tight_layout()
    plt.savefig('examples/' + name + '.png', dpi=150, bbox_inches='tight')
    # Оформляю график с подписями для анализа рассчитанных данных.
    plt.show()

def preprocess(frame):
    # Типы столбцов определяем по обучающей выборке.
    num = frame.select_dtypes(include='number').columns.tolist()
    cat = [c for c in frame.columns if c not in num]
    # Медианы и категории не вычисляются по контрольной выборке.
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)), ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                            ('encode', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))])
    # Возвращаю рассчитанный результат функции.
    return ColumnTransformer([('num', numeric, num), ('cat', categorical, cat)], verbose_feature_names_out=False)

def classify_metrics(y, prob):
    # Порог фиксирован заранее; ROC-AUC рассчитывается по вероятностям.
    pred = (prob >= 0.5).astype(int)
    return dict(Accuracy=accuracy_score(y,pred), Precision=precision_score(y,pred,zero_division=0),
                Recall=recall_score(y,pred), F1=f1_score(y,pred), ROC_AUC=roc_auc_score(y,prob))

# Сохраняю результаты в читаемом формате JSON.
def save_json(name, value):
    # UTF-8 сохраняет русские подписи без потери символов.
    Path(name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

df=pd.read_csv('data/telco_churn.csv')
# Нечисловые значения TotalCharges явно преобразуем в пропуски.
df['TotalCharges']=pd.to_numeric(df.TotalCharges,errors='coerce')
df['Churn']=df.Churn.map({'No':0,'Yes':1})
# Печатаю промежуточный результат для контроля выполнения.
print('Размер:',df.shape,'Дубликаты:',df.duplicated().sum())
display(df.head());df.info();display(df.describe());display(df.isna().sum())
# Вывожу рассчитанную таблицу для проверки результатов.
display(df.Churn.value_counts(normalize=True).rename('Доля'))
train_raw,hold_raw=train_test_split(df,test_size=.2,stratify=df.Churn,random_state=SEED)

# Создаю сетку осей для подписанных графиков EDA.
fig,ax=plt.subplots(2,3,figsize=(16,9))
sns.countplot(data=train_raw,x='Churn',ax=ax[0,0]);ax[0,0].set(title='Баланс классов',xlabel='Отток',ylabel='Клиенты')
# Оформляю график с подписями для анализа рассчитанных данных.
sns.histplot(data=train_raw,x='tenure',hue='Churn',bins=25,ax=ax[0,1]);ax[0,1].set(title='Стаж обслуживания',xlabel='Месяцы',ylabel='Клиенты')
# Категориальные сравнения показывают наблюдаемые частоты оттока.
sns.barplot(data=train_raw,x='Contract',y='Churn',errorbar=None,ax=ax[0,2]);ax[0,2].set(title='Договор и отток',xlabel='Договор',ylabel='Доля ухода')
sns.boxplot(data=train_raw,x='Churn',y='MonthlyCharges',ax=ax[1,0]);ax[1,0].set(title='Ежемесячный платёж',xlabel='Отток',ylabel='Платёж')
# Оформляю график с подписями для анализа рассчитанных данных.
sns.barplot(data=train_raw,x='InternetService',y='Churn',errorbar=None,ax=ax[1,1]);ax[1,1].set(title='Интернет и отток',xlabel='Услуга',ylabel='Доля ухода')
sns.heatmap(train_raw[['tenure','MonthlyCharges','TotalCharges','SeniorCitizen','Churn']].corr(),annot=True,fmt='.2f',ax=ax[1,2],cmap='coolwarm');ax[1,2].set_title('Корреляции')
# Оформляю график с подписями для анализа рассчитанных данных.
show_plot('eda_plots')
display(train_raw.groupby('Contract').Churn.agg(['count','mean']))
# Формулирую вывод и ограничения интерпретации полученного результата.
display(Markdown('Дисбаланс классов делает Accuracy недостаточной метрикой. Стаж и тип договора связаны с оттоком; платёж может отражать состав услуг. Связи не переносятся автоматически на другой бизнес. Пропуски TotalCharges заменяются медианой только внутри обучающей части.'))

def prepare_clients(raw):
    # Идентификатор клиента не должен служить признаком модели.
    x=raw.drop(columns=['customerID','Churn'],errors='ignore').copy()
    x['TotalCharges']=pd.to_numeric(x.TotalCharges,errors='coerce')
    # Рассчитываю или преобразую признак 'NewCustomer' по исходным полям объекта.
    x['NewCustomer']=(x.tenure<=6).astype(int)
    # Число дополнительных услуг вычисляется без целевой переменной.
    services=['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    x['ServiceCount']=(x[services]=='Yes').sum(axis=1)
    # Рассчитываю или преобразую признак 'AverageCharge' по исходным полям объекта.
    x['AverageCharge']=x.TotalCharges/(x.tenure.replace(0,np.nan))
    return x

# Формирую признаки и целевую переменную обучающей части.
X_train=prepare_clients(train_raw);y_train=train_raw.Churn
X_hold=prepare_clients(hold_raw);y_hold=hold_raw.Churn
# Создаю преобразования; их параметры будут обучаться внутри Pipeline.
prep=preprocess(X_train)

from sklearn.ensemble import RandomForestClassifier
# Подключаю xgboost для используемых ниже операций.
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
# Подключаю catboost для используемых ниже операций.
from catboost import CatBoostClassifier
# Общие разбиения и веса классов делают сравнение воспроизводимым.
ratio=float((y_train==0).sum()/(y_train==1).sum())
estimators={'rf':RandomForestClassifier(n_estimators=250,max_depth=10,min_samples_leaf=5,class_weight='balanced',n_jobs=2,random_state=SEED),
 'xgb':XGBClassifier(n_estimators=250,max_depth=3,learning_rate=.05,scale_pos_weight=ratio,n_jobs=2,random_state=SEED,eval_metric='logloss'),
 'lgbm':LGBMClassifier(n_estimators=200,num_leaves=15,learning_rate=.05,class_weight='balanced',n_jobs=2,verbosity=-1,random_state=SEED),
 'cat':CatBoostClassifier(iterations=250,depth=5,learning_rate=.05,auto_class_weights='Balanced',thread_count=2,random_seed=SEED,verbose=False,allow_writing_files=False)}
# Задаю пять воспроизводимых разбиений для кросс-валидации.
cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
fitted={};results={}
# Последовательно обрабатываю элементы estimators.items().
for name,est in estimators.items():
    # Обработчик пропусков и кодировщик переобучаются на каждом фолде.
    model=Pipeline([('prep',clone(prep)),('model',est)])
    scores=cross_val_score(model,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
    # Фиксирую время начала обучения для измерения длительности.
    started=time.perf_counter();model.fit(X_train,y_train)
    results[name]={'CV_ROC_AUC':float(scores.mean()),'CV_std':float(scores.std()),'fit_seconds':time.perf_counter()-started}
    # Храню обученные модели отдельно от таблицы результатов.
    fitted[name]=model
display(pd.DataFrame(results).T)

# Создаю несколько областей рисунка для сопоставления результатов.
fig,axes=plt.subplots(2,2,figsize=(10,9))
for ax,(name,model) in zip(axes.flat,fitted.items()):
    # Для ROC-AUC использую вероятность положительного класса.
    prob=model.predict_proba(X_hold)[:,1]
    results[name].update(classify_metrics(y_hold,prob))
    # Оформляю график с подписями для анализа рассчитанных данных.
    ConfusionMatrixDisplay.from_predictions(y_hold,prob>=.5,ax=ax,colorbar=False);ax.set_title(name)
show_plot('confusion_matrices')
# Оформляю график с подписями для анализа рассчитанных данных.
plt.figure()
for name,model in fitted.items():RocCurveDisplay.from_estimator(model,X_hold,y_hold,ax=plt.gca(),name=name)
# Оформляю график с подписями для анализа рассчитанных данных.
plt.title('ROC-кривые ансамблей');show_plot('roc_curves')
display(pd.DataFrame(results).T.round(4))
# Формулирую вывод и ограничения интерпретации полученного результата.
display(Markdown('Контрольные метрики представлены для заранее заданных моделей. Дальнейшая настройка LightGBM использует только CV обучающей части; параметры не выбираются по этим контрольным значениям.'))

# Важность бустинга оценивает использование признаков моделью, а не причинный эффект.
names=fitted['lgbm'].named_steps['prep'].get_feature_names_out()
importance=pd.Series(fitted['lgbm'].named_steps['model'].feature_importances_,index=names)
# Оформляю график с подписями для анализа рассчитанных данных.
importance.nlargest(15).sort_values().plot.barh();plt.xlabel('Важность');plt.title('LightGBM: важность признаков');show_plot('feature_importance')
display(train_raw.groupby('NewCustomer').Churn.mean() if 'NewCustomer' in train_raw else train_raw.assign(NewCustomer=train_raw.tenure<=6).groupby('NewCustomer').Churn.agg(['count','mean']))
# Формулирую вывод и ограничения интерпретации полученного результата.
display(Markdown('Гипотезы удержания: проверить качество адаптации новых клиентов и причины отказа клиентов с помесячным договором. Для проверки нужен A/B-тест; без стоимости контакта, маржи и эффекта удержания денежную экономию вычислить нельзя. Ошибочно положительный прогноз вызывает лишний контакт, ошибочно отрицательный — пропуск клиента с риском ухода.'))

import optuna
# Оставляю предупреждения Optuna, убирая подробный журнал испытаний.
optuna.logging.set_verbosity(optuna.logging.WARNING)
def objective(trial):
    # Пространство параметров зафиксировано до запуска оптимизации.
    params={'n_estimators':trial.suggest_int('n_estimators',100,500,step=50),
            'num_leaves':trial.suggest_int('num_leaves',10,50,step=5),'max_depth':trial.suggest_int('max_depth',3,10),
            'learning_rate':trial.suggest_float('learning_rate',.01,.2,log=True),
            'subsample':trial.suggest_float('subsample',.6,1.0),'colsample_bytree':trial.suggest_float('colsample_bytree',.6,1.0),
            'min_child_samples':trial.suggest_int('min_child_samples',10,50),
            'reg_alpha':trial.suggest_float('reg_alpha',.001,10,log=True),'reg_lambda':trial.suggest_float('reg_lambda',.001,10,log=True)}
    # subsample_freq включает реальное подвыборочное обучение LightGBM.
    est=LGBMClassifier(**params,subsample_freq=1,class_weight='balanced',random_state=SEED,n_jobs=2,verbosity=-1)
    pipe=Pipeline([('prep',clone(prep)),('model',est)])
    # Возвращаю рассчитанный результат функции.
    return float(cross_val_score(pipe,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1).mean())

study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED))
# Выполняю 30 испытаний Optuna по заданной схеме CV.
study.optimize(objective,n_trials=30)
print('Лучшая CV ROC-AUC:',study.best_value);print(study.best_params)
# Фиксирую время начала обучения для измерения длительности.
started=time.perf_counter()
tuned=Pipeline([('prep',clone(prep)),('model',LGBMClassifier(**study.best_params,subsample_freq=1,class_weight='balanced',random_state=SEED,n_jobs=2,verbosity=-1))])
# Обучаю конвейер на обучающей части; контрольные объекты не передаю.
tuned.fit(X_train,y_train);fitted['lgbm_optuna']=tuned
results['lgbm_optuna']={'CV_ROC_AUC':study.best_value,'fit_seconds':time.perf_counter()-started,**classify_metrics(y_hold,tuned.predict_proba(X_hold)[:,1])}
# Итоговая модель выбирается по CV, а не по максимальному значению на контроле.
best_name=max(results,key=lambda n:results[n]['CV_ROC_AUC']);best_model=fitted[best_name]
study.trials_dataframe().to_csv('examples/optuna_trials.csv',index=False)
# Записываю результат в JSON для повторной проверки.
save_json('models/optuna_best_params.json',study.best_params)
display(pd.DataFrame(results).T.round(4))
# Вычисляю изменение контрольной метрики после настройки.
delta=results['lgbm_optuna']['ROC_AUC']-results['lgbm']['ROC_AUC']
display(Markdown(f"Выполнено **{len(study.trials)} испытаний**. Изменение контрольной ROC-AUC LightGBM: **{delta:+.4f}**. Улучшение не предполагается заранее. Итоговый выбор по CV: **{best_name}**. Лучшее CV после многократного поиска может быть оптимистичным; независимый контроль остаётся основным внешним ориентиром."))

# Подключаю shap для используемых ниже операций.
import shap
# SHAP рассчитывается на первых 200 контрольных клиентах для наглядности и скорости.
encoded=tuned.named_steps['prep'].transform(X_hold.iloc[:200])
names=tuned.named_steps['prep'].get_feature_names_out()
# Преобразую контрольные объекты в пространство входов модели.
encoded=pd.DataFrame(encoded,columns=names,index=X_hold.iloc[:200].index)
explainer=shap.TreeExplainer(tuned.named_steps['model'])
# Вычисляю вклады признаков SHAP для контрольных объектов.
explanation=explainer(encoded)
# Поддерживаем формат с отдельным измерением классов.
if explanation.values.ndim==3:explanation=explanation[:,:,1]
shap.summary_plot(explanation.values,encoded,show=False,max_display=15)
# Оформляю график с подписями для анализа рассчитанных данных.
plt.title('SHAP: распределение вкладов');show_plot('shap_summary')
shap.plots.waterfall(explanation[0],show=False,max_display=12)
# Оформляю график с подписями для анализа рассчитанных данных.
plt.title('SHAP: один контрольный клиент');show_plot('shap_waterfall')
top_index=int(np.abs(explanation.values).mean(axis=0).argmax())
# Строю график вкладов SHAP, сохраняя различие вкладов и вероятностей.
shap.dependence_plot(top_index,explanation.values,encoded,interaction_index=None,show=False)
plt.title('SHAP: зависимость вклада от значения');show_plot('shap_dependence')
# Формулирую вывод и ограничения интерпретации полученного результата.
display(Markdown('SHAP в данном TreeExplainer выражен в шкале сырого выхода модели (логарифм шансов), а не в процентных пунктах вероятности. Положительные вклады повышают оценку оттока. Признаки после One-Hot и стандартизации отличаются от исходных полей; интерпретировать числовые значения нужно с учётом преобразований. Связанные признаки могут делить вклад между собой.'))

# Сохраняем обученные конвейеры, включая кодирование и заполнение пропусков.
for name, model in fitted.items(): joblib.dump(model, 'models/'+name+'_model.pkl', compress=3)
joblib.dump(best_model, 'models/best_model.pkl', compress=3)
# Записываю результат в JSON для повторной проверки.
save_json('models/feature_cols.json', X_train.columns.tolist())
save_json('models/metrics.json', results)
# Записываем версии среды и идентификаторы разбиения для повторной проверки.
import importlib.metadata as metadata
packages=['numpy','pandas','scikit-learn','matplotlib','seaborn','joblib','nbformat','nbconvert','ipykernel','lightgbm','xgboost','catboost','optuna','shap','tabulate']
# Читаю фактические версии установленных пакетов.
versions={p:metadata.version(p) for p in packages}
Path('requirements.txt').write_text('\n'.join(p+'=='+v for p,v in versions.items())+'\n',encoding='utf-8')
# Записываю результат в JSON для повторной проверки.
save_json('models/environment.json', {'python':platform.python_version(),'packages':versions,'seed':SEED})
save_json('models/split.json', {'train_index':X_train.index.tolist(),'holdout_index':X_hold.index.tolist()})
# Печатаю промежуточный результат для контроля выполнения.
print('Сохранены модели, признаки, метрики, версии и разбиение.')

# Сравниваем вероятности или прогнозы до и после сериализации.
loaded = joblib.load('models/best_model.pkl')
sample = X_hold.iloc[:5]
# Вычисляю эталонные прогнозы исходного конвейера.
before = best_model.predict(sample)
after = loaded.predict(sample)
# Проверяю численное совпадение прогнозов; расхождение вызовет ошибку.
np.testing.assert_allclose(before, after)
print('Локальная повторная загрузка: прогнозы совпали на пяти объектах.')

# Проверяю совпадение прогнозов после скачивания модели с GitHub.
def verify_github_model():
    # Загружать pickle следует только из собственного доверенного репозитория.
    from urllib.request import urlopen
    from io import BytesIO
    # Задаю публичную raw-ссылку на собственную сохранённую модель.
    url = 'https://raw.githubusercontent.com/rinat-gadiev/ml-course-gadiev/main/module-3-churn/models/best_model.pkl'
    remote = joblib.load(BytesIO(urlopen(url,timeout=30).read()))
    # Проверяю численное совпадение прогнозов; расхождение вызовет ошибку.
    np.testing.assert_allclose(before, remote.predict(sample))
    return 'GitHub: прогнозы совпали на пяти объектах.'

# Печатаю промежуточный результат для контроля выполнения.
print(verify_github_model())
