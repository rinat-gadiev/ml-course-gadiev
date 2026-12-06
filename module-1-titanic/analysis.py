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

df = pd.read_csv('data/train.csv')
# Внешний тест храню отдельно: его ответы не используются при обучении.
test_df = pd.read_csv('data/test.csv')
# Печатаем фактическую структуру, пропуски и баланс классов.
print('Обучающий и внешний тестовый наборы:', df.shape, test_df.shape)
display(df.head()); df.info(); display(df.describe())
# Вывожу рассчитанную таблицу для проверки результатов.
display(df.isna().sum().sort_values(ascending=False)); display(df.Survived.value_counts())
# Контрольную часть отделяем до исследования связей с целевым признаком.
train_raw, hold_raw = train_test_split(df,test_size=0.2,stratify=df.Survived,random_state=SEED)
print('Дубликаты:',df.duplicated().sum(), 'Выжившие, %:',round(100*df.Survived.mean(),2))

# Графики строятся по обучающей части, чтобы не подбирать признаки по контролю.
fig, ax = plt.subplots(2,3,figsize=(15,9))
sns.countplot(data=train_raw,x='Survived',ax=ax[0,0]); ax[0,0].set(title='Баланс классов',xlabel='Выжил',ylabel='Пассажиры')
# Оформляю график с подписями для анализа рассчитанных данных.
sns.histplot(data=train_raw,x='Age',hue='Survived',bins=25,ax=ax[0,1]); ax[0,1].set(title='Возраст и исход',xlabel='Возраст, лет',ylabel='Пассажиры')
# Оцениваем наблюдаемые частоты, а не причинные эффекты.
sns.barplot(data=train_raw,x='Sex',y='Survived',errorbar=None,ax=ax[0,2]); ax[0,2].set(title='Выживаемость по полу',xlabel='Пол',ylabel='Доля выживших')
sns.barplot(data=train_raw,x='Pclass',y='Survived',errorbar=None,ax=ax[1,0]); ax[1,0].set(title='Класс билета',xlabel='Класс',ylabel='Доля выживших')
# Оформляю график с подписями для анализа рассчитанных данных.
sns.boxplot(data=train_raw,x='Survived',y='Fare',ax=ax[1,1]); ax[1,1].set(title='Стоимость билета',xlabel='Выжил',ylabel='Fare')
train_raw.isna().mean().sort_values().tail(6).plot.barh(ax=ax[1,2]); ax[1,2].set(title='Доля пропусков',xlabel='Доля',ylabel='Признак')
# Оформляю график с подписями для анализа рассчитанных данных.
show_plot('eda_plots')
display(Markdown('В обучающей части наблюдается связь выживания с полом и классом билета. Большая доля пропусков Cabin не позволяет использовать номер каюты напрямую; сохранён индикатор её известности. Разброс Fare требует устойчивого масштабирования и проверки ошибок.'))

# Определяю функцию prepare_passengers для повторного применения одинаковых правил.
def prepare_passengers(raw):
    # Признаки рассчитываются для каждой строки без использования Survived.
    x=raw[['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']].copy()
    x['FamilySize']=raw.SibSp+raw.Parch+1
    # Рассчитываю или преобразую признак 'IsAlone' по исходным полям объекта.
    x['IsAlone']=(x.FamilySize==1).astype(int)
    # Титул извлекается по фиксированному правилу; редкие категории объединяются.
    title=raw.Name.str.extract(r',\s*([^.]*)\.',expand=False).str.strip()
    x['Title']=title.where(title.isin(['Mr','Mrs','Miss','Master']),'Rare')
    # Рассчитываю или преобразую признак 'HasCabin' по исходным полям объекта.
    x['HasCabin']=raw.Cabin.notna().astype(int)
    return x

# Формирую признаки и целевую переменную обучающей части.
X_train=prepare_passengers(train_raw); y_train=train_raw.Survived
X_hold=prepare_passengers(hold_raw); y_hold=hold_raw.Survived
# Создаю преобразования; их параметры будут обучаться внутри Pipeline.
prep=preprocess(X_train)

from sklearn.linear_model import LogisticRegression
# Подключаю sklearn.tree для используемых ниже операций.
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
# Сравниваем модели при одном разбиении и одной схеме преобразований.
estimators={'lr':LogisticRegression(max_iter=2000,random_state=SEED),
            'dt':DecisionTreeClassifier(max_depth=5,min_samples_leaf=8,random_state=SEED),
            'rf':RandomForestClassifier(n_estimators=250,max_depth=7,min_samples_leaf=3,random_state=SEED,n_jobs=2)}
# Задаю пять воспроизводимых разбиений для кросс-валидации.
cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
fitted={}; results={}
# Последовательно обрабатываю элементы estimators.items().
for name, estimator in estimators.items():
    # В каждом блоке CV заново обучаются медианы, категории и сама модель.
    model=Pipeline([('prep',clone(prep)),('model',estimator)])
    scores=cross_val_score(model,X_train,y_train,cv=cv,scoring='roc_auc',n_jobs=1)
    # Фиксирую время начала обучения для измерения длительности.
    started=time.perf_counter(); model.fit(X_train,y_train)
    results[name]={'CV_ROC_AUC':float(scores.mean()),'CV_std':float(scores.std()),'fit_seconds':time.perf_counter()-started}
    # Храню обученные модели отдельно от таблицы результатов.
    fitted[name]=model
best_name=max(results,key=lambda k:results[k]['CV_ROC_AUC'])
# Сохраняю ссылку на выбранный обученный конвейер.
best_model=fitted[best_name]
print('Выбор по CV:',best_name); display(pd.DataFrame(results).T)

# Создаю несколько областей рисунка для сопоставления результатов.
fig,axes=plt.subplots(1,3,figsize=(15,4))
for ax,(name,model) in zip(axes,fitted.items()):
    # Контрольная выборка используется только после обучения и выбора параметров.
    prob=model.predict_proba(X_hold)[:,1]
    results[name].update(classify_metrics(y_hold,prob))
    # Оформляю график с подписями для анализа рассчитанных данных.
    ConfusionMatrixDisplay.from_predictions(y_hold,prob>=0.5,ax=ax,colorbar=False)
    ax.set_title(name)
# Оформляю график с подписями для анализа рассчитанных данных.
show_plot('confusion_matrices')
plt.figure()
# Последовательно обрабатываю элементы fitted.items().
for name,model in fitted.items(): RocCurveDisplay.from_estimator(model,X_hold,y_hold,ax=plt.gca(),name=name)
plt.title('ROC-кривые на отложенной выборке'); show_plot('roc_curves')
# Вывожу рассчитанную таблицу для проверки результатов.
display(pd.DataFrame(results).T.round(4))
display(Markdown(f"Выбрана модель **{best_name}** по CV. На контроле ROC-AUC = **{results[best_name]['ROC_AUC']:.4f}**, F1 = **{results[best_name]['F1']:.4f}**. Различия на одном разбиении не доказывают устойчивого превосходства."))

# Коэффициенты относятся к стандартизованным числовым признакам и фиктивным категориям.
names=fitted['lr'].named_steps['prep'].get_feature_names_out()
coef=pd.Series(fitted['lr'].named_steps['model'].coef_[0],index=names)
# Вывожу рассчитанную таблицу для проверки результатов.
display(coef.reindex(coef.abs().sort_values(ascending=False).index).head(12))
importance=pd.Series(fitted['dt'].named_steps['model'].feature_importances_,index=names)
# Оформляю график с подписями для анализа рассчитанных данных.
importance.nlargest(12).sort_values().plot.barh(); plt.xlabel('Важность дерева'); plt.title('Признаки дерева решений'); show_plot('feature_importance')
display(Markdown('Коэффициенты описывают условную связь при фиксированных остальных признаках. Положительный коэффициент повышает логарифм шансов выживания; знак зависит от базовой категории. Важность дерева может распределяться между связанными признаками. Историческую модель нельзя использовать для решений о безопасности современных пассажиров.'))

# Определяю функцию predict_passenger для повторного применения одинаковых правил.
def predict_passenger(passenger):
    # На вход подаётся словарь с исходными полями; применяется тот же порядок обработки.
    row=pd.DataFrame([passenger])
    probability=float(best_model.predict_proba(prepare_passengers(row))[:,1][0])
    # Возвращаю рассчитанный результат функции.
    return {'вероятность_выживания':round(probability,4),'прогноз':int(probability>=0.5)}
# Пять реальных контрольных примеров с известным исходом для разбора ошибок.
demo=[]
for _,row in hold_raw.head(5).iterrows():
    # Добавляю в демонстрационную таблицу известный исход и прогноз модели.
    demo.append({'PassengerId':int(row.PassengerId),'факт':int(row.Survived),**predict_passenger(row.to_dict())})
display(pd.DataFrame(demo))
# Рассчитываю прогнозы внешнего теста без оценки неизвестных ответов.
external=best_model.predict(prepare_passengers(test_df))
pd.DataFrame({'PassengerId':test_df.PassengerId,'Survived':external}).to_csv('examples/submission.csv',index=False)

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
    url = 'https://raw.githubusercontent.com/rinat-gadiev/ml-course-gadiev/main/module-1-titanic/models/best_model.pkl'
    remote = joblib.load(BytesIO(urlopen(url,timeout=30).read()))
    # Проверяю численное совпадение прогнозов; расхождение вызовет ошибку.
    np.testing.assert_allclose(before, remote.predict(sample))
    return 'GitHub: прогнозы совпали на пяти объектах.'

# Печатаю промежуточный результат для контроля выполнения.
print(verify_github_model())
