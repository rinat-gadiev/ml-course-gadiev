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
# Неизвестные категории обрабатываются handle_unknown; повторяющиеся уведомления исключены.
import warnings
warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning, module="sklearn.preprocessing._encoders")

# Читаю исходную обучающую таблицу из локального CSV.
df=pd.read_csv('data/train.csv'); test_df=pd.read_csv('data/test.csv')
# Проверяем размерность и распределение непрерывной целевой переменной.
print('Train и внешний test:',df.shape,test_df.shape)
display(df.head()); df.info(); display(df.describe())
# Печатаю промежуточный результат для контроля выполнения.
print('Асимметрия:',df.SalePrice.skew(),'Эксцесс:',df.SalePrice.kurtosis(),'Дубликаты:',df.duplicated().sum())
train_raw,hold_raw=train_test_split(df,test_size=0.2,random_state=SEED)

# Создаю сетку осей для подписанных графиков EDA.
fig,ax=plt.subplots(2,3,figsize=(16,9))
sns.histplot(train_raw.SalePrice,ax=ax[0,0]);ax[0,0].set(title='Цена продажи',xlabel='Цена, USD',ylabel='Дома')
# Оформляю график с подписями для анализа рассчитанных данных.
sns.histplot(np.log1p(train_raw.SalePrice),ax=ax[0,1]);ax[0,1].set(title='Логарифм цены',xlabel='log(1 + цена)',ylabel='Дома')
# Отдельно показываем пропуски, выбросы и зависимости признаков.
sns.scatterplot(data=train_raw,x='GrLivArea',y='SalePrice',ax=ax[0,2]);ax[0,2].set(title='Площадь и цена',xlabel='Площадь, кв. футы',ylabel='Цена, USD')
sns.boxplot(data=train_raw,x='OverallQual',y='GrLivArea',ax=ax[1,0]);ax[1,0].set(title='Площадь по качеству',xlabel='Качество',ylabel='Площадь, кв. футы')
# Оформляю график с подписями для анализа рассчитанных данных.
train_raw.isna().mean().nlargest(8).sort_values().plot.barh(ax=ax[1,1]);ax[1,1].set(title='Пропуски',xlabel='Доля',ylabel='Признак')
cols=['SalePrice','GrLivArea','OverallQual','YearBuilt','TotalBsmtSF','GarageArea']
# Оформляю график с подписями для анализа рассчитанных данных.
sns.heatmap(train_raw[cols].corr(),annot=True,fmt='.2f',ax=ax[1,2],cmap='coolwarm');ax[1,2].set_title('Корреляции')
show_plot('eda_plots')
# Выбросы не удаляются из контрольной части: качество проверяется и на сложных объектах.
q1,q3=train_raw.GrLivArea.quantile([.25,.75]);iqr=q3-q1
print('Выбросы площади по IQR:',int(((train_raw.GrLivArea<q1-1.5*iqr)|(train_raw.GrLivArea>q3+1.5*iqr)).sum()))
# Отмечаю редкие дома с большой площадью и аномально низкой ценой.
outlier=(train_raw.GrLivArea>4000)&(train_raw.SalePrice<300000)
print('Исключено обучающих объектов по правилу задания:',int(outlier.sum()))
# Исключаю отмеченные выбросы только из обучения; контроль оставляю неизменным.
train_raw=train_raw.loc[~outlier].copy()
display(Markdown('Цена имеет правый хвост; log1p уменьшает асимметрию. Качество и площадь связаны с ценой, но корреляция не является причинным эффектом. Пропуски характеристик бассейна, гаража и подвала часто означают отсутствие объекта. IQR используется как диагностический признак, а не автоматическое основание удалить все большие дома.'))

# Определяю функцию prepare_houses для повторного применения одинаковых правил.
def prepare_houses(raw):
    # Детерминированные признаки не используют цену и не обучаются по всему набору.
    x=raw.drop(columns=['Id','SalePrice'],errors='ignore').copy()
    x['MSSubClass']=x.MSSubClass.astype(str)
    # Рассчитываю или преобразую признак 'TotalSF' по исходным полям объекта.
    x['TotalSF']=x.TotalBsmtSF.fillna(0)+x['1stFlrSF']+x['2ndFlrSF']
    x['TotalBath']=x.FullBath+.5*x.HalfBath+x.BsmtFullBath.fillna(0)+.5*x.BsmtHalfBath.fillna(0)
    # Рассчитываю или преобразую признак 'TotalPorch' по исходным полям объекта.
    x['TotalPorch']=x[['OpenPorchSF','EnclosedPorch','3SsnPorch','ScreenPorch','WoodDeckSF']].sum(axis=1)
    # Возраст вычисляется на момент сделки, не относительно текущего года.
    x['HouseAge']=x.YrSold-x.YearBuilt; x['RemodAge']=x.YrSold-x.YearRemodAdd
    for col,new in [('PoolArea','HasPool'),('GarageArea','HasGarage'),('2ndFlrSF','Has2ndFloor'),('Fireplaces','HasFireplace')]:x[new]=(x[col].fillna(0)>0).astype(int)
    # Рассчитываю или преобразую признак 'OverallQual_TotalSF' по исходным полям объекта.
    x['OverallQual_TotalSF']=x.OverallQual*x.TotalSF
    # Отсутствие сооружения — осмысленная отдельная категория.
    for col in ['PoolQC','MiscFeature','Alley','Fence','FireplaceQu','GarageType','GarageFinish','GarageQual','GarageCond','BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2']:
        x[col]=x[col].astype(object).fillna('None')
    # Задаю предметный порядок категорий качества.
    order={'None':0,'Po':1,'Fa':2,'TA':3,'Gd':4,'Ex':5}
    for col in ['ExterQual','ExterCond','BsmtQual','BsmtCond','HeatingQC','KitchenQual','FireplaceQu','GarageQual','GarageCond','PoolQC']:x[col]=x[col].map(order)
    # Возвращаю рассчитанный результат функции.
    return x

X_train=prepare_houses(train_raw);y_train=np.log1p(train_raw.SalePrice)
# К контрольной части применяю те же правила построения признаков.
X_hold=prepare_houses(hold_raw);y_hold=np.log1p(hold_raw.SalePrice)
# Групповые медианы LotFrontage обучаются внутри каждого фолда CV.
# Для неизвестного района используется общая медиана обучающей части.
prep=preprocess(X_train)

from sklearn.linear_model import LinearRegression,Ridge,Lasso,ElasticNet
# Подключаю feature_transformers для используемых ниже операций.
from feature_transformers import NeighborhoodMedianImputer
# Сетки ограничены заранее; контрольная часть не используется в поиске.
estimators={'lr':(LinearRegression(),{}),'ridge':(Ridge(),{'model__alpha':[1,10,50,100]}),
            'lasso':(Lasso(max_iter=30000),{'model__alpha':[.0005,.001,.005,.01]}),
            'enet':(ElasticNet(max_iter=30000),{'model__alpha':[.001,.005,.01],'model__l1_ratio':[.2,.5,.8]})}
# Задаю пять воспроизводимых разбиений для кросс-валидации.
cv=KFold(5,shuffle=True,random_state=SEED)
fitted={};results={}
# Последовательно обрабатываю элементы estimators.items().
for name,(estimator,grid) in estimators.items():
    # Поиск включает весь конвейер: преобразования заново обучаются на каждом фолде.
    pipe=Pipeline([('frontage',NeighborhoodMedianImputer()),('prep',clone(prep)),('model',estimator)])
    search=GridSearchCV(pipe,grid,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
    # Фиксирую время начала обучения для измерения длительности.
    started=time.perf_counter();search.fit(X_train,y_train)
    fitted[name]=search.best_estimator_
    # Записываю рассчитанные метрики и длительность обучения.
    results[name]={'CV_log_RMSE':-float(search.best_score_),'search_seconds':time.perf_counter()-started,'params':search.best_params_}
best_name=min(results,key=lambda k:results[k]['CV_log_RMSE']);best_model=fitted[best_name]
# Печатаю промежуточный результат для контроля выполнения.
print('Выбор по CV:',best_name);display(pd.DataFrame(results).T)

for name,model in fitted.items():
    # Метрики в долларах рассчитываются после обратного преобразования.
    pred_log=model.predict(X_hold);pred=np.expm1(pred_log);truth=np.expm1(y_hold)
    results[name].update({'RMSE_USD':float(np.sqrt(mean_squared_error(truth,pred))),'MAE_USD':mean_absolute_error(truth,pred),
                         'R2':r2_score(truth,pred),'log_RMSE':float(np.sqrt(mean_squared_error(y_hold,pred_log)))})
# Вывожу рассчитанную таблицу для проверки результатов.
display(pd.DataFrame(results).T)
pred=np.expm1(best_model.predict(X_hold));truth=np.expm1(y_hold)
# Создаю несколько областей рисунка для сопоставления результатов.
fig,axes=plt.subplots(1,2,figsize=(13,5))
axes[0].scatter(truth,pred,alpha=.6);axes[0].plot([truth.min(),truth.max()],[truth.min(),truth.max()],'r--')
# Подписываю оси фактической и прогнозной цены в долларах.
axes[0].set(title='Факт и прогноз',xlabel='Факт, USD',ylabel='Прогноз, USD')
axes[1].scatter(pred,truth-pred,alpha=.6);axes[1].axhline(0,color='r')
# Оформляю график с подписями для анализа рассчитанных данных.
axes[1].set(title='Остатки модели',xlabel='Прогноз, USD',ylabel='Факт минус прогноз, USD');show_plot('predictions_residuals')
display(Markdown(f"Выбрана **{best_name}**. Контроль: RMSE **{results[best_name]['RMSE_USD']:,.0f} USD**, MAE **{results[best_name]['MAE_USD']:,.0f} USD**, R² **{results[best_name]['R2']:.3f}**. Высокая ошибка дорогих домов показывает границы применимости линейной зависимости."))

# В модели логарифма цены коэффициенты описывают изменение log(1 + цена).
names=best_model.named_steps['prep'].get_feature_names_out()
coef=pd.Series(best_model.named_steps['model'].coef_,index=names)
# Выбираю 15 коэффициентов с наибольшими абсолютными значениями.
top=coef.reindex(coef.abs().nlargest(15).index).sort_values()
top.plot.barh();plt.title('Коэффициенты выбранной модели');plt.xlabel('Коэффициент');show_plot('coefficients')
# Печатаю промежуточный результат для контроля выполнения.
print('Ненулевые коэффициенты:',int((coef.abs()>1e-10).sum()),'из',len(coef))
display(Markdown('У числовых переменных коэффициент относится к изменению на одно стандартное отклонение. При корреляции TotalSF и исходных площадей отдельный коэффициент не следует трактовать как самостоятельную рыночную надбавку. Регуляризация уменьшает нестабильность, но не устраняет смещения исходной выборки.'))

# Определяю функцию predict_price для повторного применения одинаковых правил.
def predict_price(house):
    # Функция принимает исходные поля дома, включая поля для расчёта новых признаков.
    frame=prepare_houses(pd.DataFrame([house]))
    return float(np.expm1(best_model.predict(frame)[0]))
# Создаю таблицу контрольных примеров для разбора прогнозов.
demo=[]
for _,row in hold_raw.head(5).iterrows():
    # Получаю прогноз цены для контрольного примера.
    forecast=predict_price(row.to_dict())
    demo.append({'Id':int(row.Id),'факт_USD':row.SalePrice,'прогноз_USD':round(forecast,2),'ошибка_USD':round(forecast-row.SalePrice,2)})
# Вывожу рассчитанную таблицу для проверки результатов.
display(pd.DataFrame(demo))
# Прогноз внешнего теста не сопровождается метриками: правильные ответы неизвестны.
pd.DataFrame({'Id':test_df.Id,'SalePrice':np.expm1(best_model.predict(prepare_houses(test_df)))}).to_csv('examples/submission.csv',index=False)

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
    url = 'https://raw.githubusercontent.com/rinat-gadiev/ml-course-gadiev/main/module-2-house-prices/models/best_model.pkl'
    remote = joblib.load(BytesIO(urlopen(url,timeout=30).read()))
    # Проверяю численное совпадение прогнозов; расхождение вызовет ошибку.
    np.testing.assert_allclose(before, remote.predict(sample))
    return 'GitHub: прогнозы совпали на пяти объектах.'

# Печатаю промежуточный результат для контроля выполнения.
print(verify_github_model())
