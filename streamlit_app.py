import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний аренды жилья")
st.write("Сравнение распределений предсказанных цен на базовой и новой выборках Airbnb London")

st.subheader('Загрузка данных')

ref_file = st.file_uploader('Загрузите CSV с предсказаниями базовой выборки', type=['csv'], key='reference')
current_file = st.file_uploader('Загрузите CSV с предсказаниями новой выборки', type=['csv'], key='current')

if ref_file is None or current_file is None:
    st.info('Загрузите оба CSV-файла')
    st.stop()

ref_df = pd.read_csv(ref_file)
current_df = pd.read_csv(current_file)

st.subheader('Количество объектов')

col1, col2 = st.columns(2)

with col1:
    st.metric('Базовая выборка ', len(ref_df))
with col2:
    st.metric('Новая выборка ', len(current_df))

st.subheader('Описательные статистики предсказаний')

statistics = pd.DataFrame({
    'Базовая выборка': ref_df['prediction'].describe(),
    'Новая выборка': current_df['prediction'].describe()
})

st.dataframe(statistics.round(2))

st.subheader('Cравнение распределений предсказаний')

bins = [0, 100, 200, 300, 400, 500, np.inf]

hist = pd.DataFrame({
    'Базовая выборка': pd.cut(ref_df["prediction"], bins).value_counts(normalize=True, sort=False),
    'Новая выборка': pd.cut(current_df["prediction"], bins).value_counts(normalize=True, sort=False)
})

hist.index = ['0–100', '100–200', '200–300', '300–400', '400–500', '500+']
st.bar_chart(hist, stack=False, x_label='Предсказанная цена', y_label='Доля объектов')

st.subheader('Сравнение средних и медианных цен')

comparison = pd.DataFrame({
    'Базовая выборка': [ref_df['prediction'].mean(), ref_df['prediction'].median()],
    'Новая выборка': [current_df['prediction'].mean(), current_df['prediction'].median()]
}, index=['Среднее', 'Медиана'])

st.bar_chart(comparison, stack=False, y_label='Предсказанная цена')
