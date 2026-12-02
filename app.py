import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV


@st.cache_resource
def load_model():
    with open('linear_model.pkl', 'rb') as pickle_file:
        data = pickle.load(pickle_file)
    return data

data = load_model()

st.title('Домашняя задание №1 (base)')

#Блок с гистрограммами
st.header('Распределение основых числовых величин')
X_train = data['data_train']
feature = st.selectbox('Выберите признак из выпадающего списка', list(X_train.columns))
fig, axs = plt.subplots()

axs.hist(X_train[feature])
axs.set_xlabel(f'Значение признака {feature}')
axs.set_ylabel(f'Количество объектов')
axs.set_title(f'Распределение признака {feature}')
st.pyplot(fig)


#Блок с пользовательским вводом
st.header('Предсказание цены автомобиля')
st.write('Введите Ваши данные, чтобы предсказать цену автомобиля')
columns = st.columns(6)
scaler = data['scaler']
model = data['model']
feature_names = data['data_train'].columns


for i, col in enumerate(columns):
    col.number_input(
        feature_names[i], key=feature_names[i], value=None,
        format='%.0f' if feature_names[i] not in ['mileage', 'max_power'] else '%.1f'
    )

butt = st.button('Предсказать')

if butt:
    if None in st.session_state.values() or min(st.session_state.values()) < 0:
        st.error('Неверный формат ввода данных (введены отрицательные значения и(или) данные не введены)')
    else:
        X = pd.DataFrame([{key: st.session_state[key] for key in feature_names}])
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        st.success(f'Предполагаемая цена: {prediction:.0f}')

#Блок с весами модели
st.header('Коэффициенты модели')
st.write('В таблице указаны веса лучшей модели, найденной при помощи регуляризации ElasticNet')
weights_model = pd.DataFrame(data={'Веса числовых признаков': data['model'].coef_}, index=data['data_train'].columns)
st.write(weights_model)
