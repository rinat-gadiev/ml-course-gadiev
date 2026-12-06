"""Преобразования House Prices, обучаемые только на обучающей части."""
import pandas as pd
# Подключаю sklearn.base для используемых ниже операций.
from sklearn.base import BaseEstimator, TransformerMixin

class NeighborhoodMedianImputer(TransformerMixin, BaseEstimator):
    """Медиана LotFrontage по району с общей медианой для неизвестных районов."""
    def fit(self, X, y=None):
        # Групповые статистики вычисляются только при fit, в том числе внутри CV.
        self.medians_ = X.groupby('Neighborhood')['LotFrontage'].median()
        self.fallback_ = float(X['LotFrontage'].median())
        # Возвращаю рассчитанный результат функции.
        return self

    def transform(self, X):
        # В transform не пересчитываем статистики по новым объектам.
        result = X.copy()
        fill = result['Neighborhood'].map(self.medians_).fillna(self.fallback_)
        # Заполняю пропуски площади фасада обученными медианами районов.
        result['LotFrontage'] = result['LotFrontage'].fillna(fill)
        return result
