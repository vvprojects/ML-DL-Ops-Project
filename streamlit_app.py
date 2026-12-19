from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Цены аренды · Лондон", layout="wide")
st.title("Прогнозы аренды в Лондоне")
st.caption("Сравните цены двух выборок. Для каждого объявления нужна одна строка с числом в колонке prediction.")


def read_prices(source):
    data = pd.read_csv(source)
    if "prediction" not in data:
        raise ValueError("Добавьте колонку prediction.")
    values = pd.to_numeric(data["prediction"], errors="coerce")
    if values.empty or not values.abs().lt(float("inf")).all():
        raise ValueError("В prediction нужны конечные числа без пропусков и хотя бы одна строка.")
    return values


base, current = st.columns(2)
uploads = [
    base.file_uploader("Базовая выборка", type="csv"),
    current.file_uploader("Новая выборка", type="csv"),
]
labels = ["Базовая", "Новая"]
if all(item is None for item in uploads):
    st.info("Пример на прогнозах модели с 12 листьями. Базовая выборка — июнь, новая — сентябрь 2026.")
    uploads = [Path(__file__).parent / "examples" / name for name in ("june.csv", "september.csv")]

frames = []
for source, label, panel in zip(uploads, labels, (base, current)):
    if source is None:
        continue
    try:
        prices = read_prices(source)
    except (ValueError, pd.errors.ParserError) as error:
        panel.error(str(error))
        continue
    frames.append(pd.DataFrame({"Цена": prices, "Выборка": label}))
    for col, title, value in zip(panel.columns(3), ["Объявлений", "Медиана", "Средняя"],
                                 [len(prices), f"{prices.median():.2f}", f"{prices.mean():.2f}"]):
        col.metric(title, value)
if not frames:
    st.stop()

data = pd.concat(frames, ignore_index=True)
data["Доля"] = 1 / data.groupby("Выборка")["Цена"].transform("size")
color = alt.Color("Выборка:N", scale=alt.Scale(domain=labels, range=["#18786a", "#cf602e"]))
st.subheader("Распределение прогнозов")
st.caption("Высота столбца показывает долю объявлений внутри своей выборки.")
hist = alt.Chart(data).mark_bar(opacity=0.6).encode(
    x=alt.X("Цена:Q", bin=alt.Bin(maxbins=40)),
    y=alt.Y("sum(Доля):Q", stack=None, axis=alt.Axis(format=".0%"), title="Доля объявлений"),
    color=color, tooltip=["Выборка:N", alt.Tooltip("sum(Доля):Q", format=".1%")],
)
st.altair_chart(hist, use_container_width=True)
st.subheader("Медиана, разброс и выбросы")
boxes = alt.Chart(data).mark_boxplot(size=35).encode(
    x=alt.X("Цена:Q", scale=alt.Scale(zero=False)), y="Выборка:N", color=color,
).properties(height=165)
st.altair_chart(boxes, use_container_width=True)
