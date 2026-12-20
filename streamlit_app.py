"""Анализ прогнозов цены за ночь. Запуск из корня: streamlit run streamlit_app.py"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Лондон · Анализ аренды", page_icon="🇬🇧", layout="wide")
EXAMPLES = Path(__file__).parent / "examples"
GROUPS = {"neighbourhood_cleansed": "Район", "room_type": "Тип комнаты",
          "accommodates": "Гостей", "property_type": "Тип жилья"}
TEAL, PLUM = "#008579", "#9652B0"


def money(value):
    sign = "−" if value < 0 else ""
    return f"{sign}£{abs(value):,.2f}".replace(",", " ")


def number(value):
    return f"{value:,}".replace(",", " ")


def read_csv(source):
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()
    if "prediction" not in df and "predicted_price" in df:
        df = df.rename(columns={"predicted_price": "prediction"})
    if "prediction" not in df or df.empty:
        raise ValueError("Нужна хотя бы одна строка и столбец prediction или predicted_price.")
    for col in ["prediction", "price"]:
        if col not in df:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        invalid = ~np.isfinite(values)
        if col == "price":
            invalid = df[col].notna() & (invalid | (values <= 0))
        if invalid.any():
            raise ValueError(f"Проверьте {col}. Некорректных значений: {invalid.sum()}. "
                             "Прогноз должен быть числом, фактическая цена — положительным числом или пустой.")
        df[col] = values
    for col in GROUPS.keys() & set(df):
        df[col] = df[col].astype("string").fillna("Не указано")
    return df


def chart(fig, height=315, key=None):
    fig = fig.properties(height=height).configure_view(stroke=None).configure_axis(
        gridColor="#E3E9F0", domain=False, ticks=False, labelPadding=7, titlePadding=12
    ).configure_legend(orient="top", title=None, symbolType="circle", labelFontSize=13)
    st.altair_chart(fig, width="stretch", key=key)


def summary(df):
    p = df.prediction
    return {"Объявления": len(p), "Медиана": p.median(), "Средняя цена": p.mean(),
            "90-й процентиль": p.quantile(.9)}


def histogram(samples, bins):
    prices = pd.concat([d.prediction for d in samples.values()])
    low, high = float(prices.min()), float(prices.max())
    if low == high:
        low, high = low - 1, high + 1
    edges = np.linspace(low, high, bins + 1)
    rows = []
    for label, df in samples.items():
        counts, _ = np.histogram(df.prediction, bins=edges)
        for i, n in enumerate(counts):
            rows.append({"Выборка": label, "От": edges[i], "До": edges[i + 1],
                         "Объектов": n, "Доля": n / len(df)})
    chart(alt.Chart(pd.DataFrame(rows)).mark_bar(opacity=.68, stroke="white", strokeWidth=.6).encode(
        x=alt.X("От:Q", title="Прогноз за ночь, £", scale=alt.Scale(zero=False)),
        x2="До:Q", color=color, y=alt.Y("Доля:Q", stack=None, axis=alt.Axis(format=".0%")),
        tooltip=["Выборка:N", alt.Tooltip("От:Q", format=".2f"), alt.Tooltip("До:Q", format=".2f"),
                 "Объектов:Q", alt.Tooltip("Доля:Q", format=".1%")]))


def segments(samples, field):
    tables = []
    for name, df in samples.items():
        stats = df.groupby(field).prediction.agg(["size", "median"])
        stats.columns = [f"N · {name}", f"Медиана £ · {name}"]
        stats[f"Доля % · {name}"] = stats[f"N · {name}"] / len(df) * 100
        if "price" in df:
            error = (df.prediction - df.price).abs()
            stats[f"MAE £ · {name}"] = error.groupby(df[field]).mean()
            stats[f"С ценой · {name}"] = error.groupby(df[field]).count()
        tables.append(stats)
    table = pd.concat(tables, axis=1)
    if len(samples) == 2:
        a, b = samples
        table["Изменение, £"] = table[f"Медиана £ · {b}"] - table[f"Медиана £ · {a}"]
        table["Доля, изменение в п. п."] = table[f"Доля % · {b}"] - table[f"Доля % · {a}"]
        table = table.sort_values("Изменение, £", key=lambda x: x.abs(), ascending=False)
    return table.rename_axis(GROUPS[field]).reset_index()


def affordable(df, limit):
    return df.prediction.between(0, limit, inclusive="right")


def budget_chart(samples, limit):
    # Для каждого лимита считаем долю от всей выборки, включая ошибочные прогнозы.
    step = max(1, round(limit / 8))
    limits = [limit + i * step for i in range(-2, 3) if limit + i * step > 0]
    data = []
    for name, df in samples.items():
        for value in limits:
            count = int(affordable(df, value).sum())
            data.append({"Лимит": f"£{value}", "Выборка": name, "Объявления": count,
                         "Доля": count / len(df), "Выбран": value == limit})
    chart(alt.Chart(pd.DataFrame(data)).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Доля:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%"), title=None),
        y=alt.Y("Лимит:N", sort=[f"£{v}" for v in limits], title=None),
        yOffset=alt.YOffset("Выборка:N", sort=list(samples)),
        opacity=alt.condition(alt.datum["Выбран"], alt.value(1), alt.value(.48)),
        color=color, tooltip=["Выборка:N", "Лимит:N", "Объявления:Q", alt.Tooltip("Доля:Q", format=".1%")]
    ), 270)


def budget_check(name, df, limit):
    selected = df.loc[affordable(df, limit)]
    with st.container(border=True):
        st.markdown(f"**{name}** · в подборке {number(len(selected))}")
        if selected.empty:
            st.caption("Нет вариантов в пределах бюджета. Попробуйте повысить лимит.")
            return
        if "price" not in df or not selected.price.notna().any():
            st.caption("Для проверки бюджета нужна фактическая цена price у отобранных объявлений.")
            return
        known = selected.price.dropna()
        over = known[known > limit] - limit
        share = 1 - len(over) / len(known)
        st.progress(share, text=f"В пределах бюджета по факту · {share:.1%}")
        st.write(f"Выше лимита **{number(len(over))} из {number(len(known))}** с известной ценой.")
        if len(over):
            st.caption(f"Медиана превышения среди этих вариантов — {money(over.median())} за ночь.")
        if len(known) < len(selected):
            st.caption(f"Без цены и вне расчёта: {len(selected) - len(known)}.")


st.markdown("""
<style>
.block-container {max-width:1400px; padding-top:3.8rem}
.banner {background:#102D35; color:white; padding:25px 30px; border-radius:18px;
 background-image:radial-gradient(circle at 95% 0%,#255856 0,transparent 46%)}
.banner small {color:#95dfd3;letter-spacing:2px;font-weight:650}
.banner h1 {color:white;font-size:clamp(24px,3vw,37px);padding:6px 0 4px}
.banner span {color:#d7e4f3;font-size:15px}
[data-testid="stMetric"] {border:1px solid #8395ab45;border-radius:14px;padding:14px 17px}
[data-testid="stMetricValue"] {font-size:clamp(22px,2.2vw,31px)}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Выборки")
    mode = st.radio("Источник", ["Пример из проекта", "Загрузить CSV"])
    if mode == "Пример из проекта":
        sources = {"Июнь": EXAMPLES / "june.csv", "Сентябрь": EXAMPLES / "september.csv"}
        st.caption("2026 год · Модель с 12 листьями обучена на мартовских данных. "
                   "В июне и сентябре разные объявления.")
    else:
        sources = {name: st.file_uploader(name, type="csv") for name in ["Базовая", "Новая"]}
        st.caption("UTF-8, разделитель — запятая. Нужен prediction или predicted_price. "
                   "Для оценки ошибок добавьте price. Для срезов — room_type или neighbourhood_cleansed.")
        st.download_button("Скачать образец", (EXAMPLES / "june.csv").read_bytes(), "sample.csv", "text/csv")

samples = {}
for name, src in sources.items():
    if src is not None:
        try:
            samples[name] = read_csv(src)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            st.error(f"{name} · {exc}")
            st.stop()
if not samples:
    st.info("Загрузите один CSV для анализа или два для сравнения в боковой панели.")
    st.stop()

fields = [k for k in GROUPS if all(k in df for df in samples.values())]
with st.sidebar:
    if fields:
        st.divider()
        st.subheader("Фильтры")
        for field in fields:
            options = sorted(set().union(*(df[field].unique() for df in samples.values())))
            selected = st.multiselect(GROUPS[field], options, placeholder="Все", key=field)
            if selected:
                samples = {n: df.loc[df[field].isin(selected)] for n, df in samples.items()}
    st.divider()
    budget = st.number_input("Бюджет за ночь, £", min_value=1, value=200, step=25)
    st.caption("Фильтры действуют на все вкладки. Меняйте бюджет, чтобы проверить подборку и найти превышения лимита.")

for name in list(samples):
    if samples[name].empty:
        st.warning(f"{name} · По выбранным фильтрам нет объявлений. Сравнение недоступно.")
        del samples[name]
if not samples:
    st.stop()

labels = list(samples)
pair = len(labels) == 2
color = alt.Color("Выборка:N", scale=alt.Scale(domain=labels, range=[TEAL, PLUM][:len(labels)]))
first, last = labels[0], labels[-1]
base, current = summary(samples[first]), summary(samples[last])
subtitle = f"{last} · изменения относительно выборки «{first}»" if pair else last
st.markdown(f"""<div class="banner"><small>ЛОНДОН &nbsp; / &nbsp; AIRBNB</small>
<h1>Лондон за £{budget} в сутки</h1><span>Прогнозы модели · {subtitle}</span></div>""",
            unsafe_allow_html=True)
st.write("")
for panel, (key, value) in zip(st.columns(4), current.items()):
    fmt = number if key == "Объявления" else money
    delta = value - base[key]
    sign = "+" if delta > 0 else "−" if delta < 0 else ""
    panel.metric(key, fmt(value), f"{sign}{fmt(abs(delta))} от {fmt(base[key])}" if pair else None,
                 delta_color="off")

invalid = sum(int((d.prediction <= 0).sum()) for d in samples.values())
if invalid:
    st.warning(f"Прогнозов ≤ £0: {invalid}. Они учтены в статистике и ошибках. "
               "В подборку по бюджету попадают только положительные цены. См. таблицу внизу страницы.")

budget_tab, overview, groups, quality = st.tabs(
    ["Подбор по бюджету", "Диапазон цен", "Районы и жильё", "Ошибки модели"]
)
with budget_tab:
    left, right = st.columns([2, 1], gap="large")
    with left:
        st.subheader("Что даст изменение бюджета?")
        st.caption("Доля всех объявлений с положительным прогнозом до указанной суммы. Яркие полосы — ваш лимит.")
        budget_chart(samples, budget)
    with right:
        st.subheader(f"До £{budget} за ночь")
        shares = []
        for name, df in samples.items():
            n = int(affordable(df, budget).sum())
            shares.append(n / len(df))
            st.metric(name, f"{shares[-1]:.1%}")
            st.caption(f"{number(n)} из {number(len(df))} объявлений")
        if pair:
            st.write(f"Изменение доли **{100*(shares[1]-shares[0]):+.1f} п. п.**")
    st.subheader("Какие варианты действительно уложились в бюджет?")
    for panel, (name, df) in zip(st.columns(len(samples)), samples.items()):
        with panel:
            budget_check(name, df, budget)
    if any("price" in df for df in samples.values()):
        st.caption("Для просмотра отдельных случаев выберите «Фактическая цена выше бюджета» в таблице ниже.")

with overview:
    st.subheader("Распределение прогнозов")
    st.caption("Доля от всех объявлений своей выборки. Границы интервалов одинаковы.")
    bins = st.slider("Число интервалов", 10, 100, 50, 5)
    histogram(samples, bins)
    st.subheader("Как меняются цены от дешёвых вариантов к дорогим")
    st.caption("На уровне 50% видна медиана. На уровне 90% — цена, ниже которой лежат 90% прогнозов.")
    q = np.arange(1, 100) / 100
    quantiles = pd.concat([pd.DataFrame({"Выборка": name, "Доля": q,
                                         "Цена": df.prediction.quantile(q).to_numpy()})
                           for name, df in samples.items()], ignore_index=True)
    chart(alt.Chart(quantiles).mark_line(strokeWidth=3, point=True).encode(
        x=alt.X("Доля:Q", axis=alt.Axis(format=".0%"), title="Процентиль"),
        y=alt.Y("Цена:Q", title="Прогноз за ночь, £"), color=color,
        tooltip=["Выборка:N", alt.Tooltip("Доля:Q", format=".0%"), alt.Tooltip("Цена:Q", format=".2f")]), 245)
    with st.expander("Сводная статистика по обеим выборкам" if pair else "Сводная статистика"):
        stats = []
        for name, df in samples.items():
            p = df.prediction
            stats.append({"Выборка": name, "N": len(p), "Минимум": p.min(), "P25": p.quantile(.25),
                          "Медиана": p.median(), "P75": p.quantile(.75), "Максимум": p.max(),
                          "Средняя": p.mean(), "Прогноз ≤ £0": int((p <= 0).sum())})
        st.dataframe(pd.DataFrame(stats).round(2), hide_index=True, width="stretch")
    if pair and "room_type" in fields:
        entire = [df.room_type.eq("Entire home/apt").mean() for df in samples.values()]
        if any(entire):
            st.info(f"Доля объявлений о сдаче жилья целиком изменилась с {entire[0]:.1%} до {entire[1]:.1%}. "
                    "Выберите «Тип комнаты» в разделе «Районы и жильё», чтобы сравнить медианы внутри каждой группы.")
    if pair:
        st.caption("Разница медиан может зависеть от состава выборок. По ней нельзя судить об изменении цены одной квартиры.")

with groups:
    if not fields:
        st.info("Для срезов добавьте в каждую выборку район, тип комнаты, тип жилья или вместимость.")
    else:
        st.subheader("В каких группах различаются прогнозы")
        field = st.selectbox("Группировать по", fields, format_func=GROUPS.get)
        table = segments(samples, field)
        minimum = st.number_input("Минимум объявлений в каждой выборке", 0, value=10 if mode == "Пример из проекта" else 0,
                                  help="При нуле показаны и группы, которые есть только в одной выборке.")
        if minimum:
            table = table[table.filter(like="N ·").fillna(0).min(axis=1) >= minimum]
        if table.empty:
            st.info("Уменьшите минимальный размер группы.")
        else:
            if pair:
                diff = table.dropna(subset=["Изменение, £"]).head(10)
                if not diff.empty:
                    st.caption(f"Самые большие изменения медианы в фунтах · {last} минус {first}")
                    chart(alt.Chart(diff.round(2)).mark_bar(cornerRadius=3).encode(
                        y=alt.Y(GROUPS[field]+":N", sort="-x", title=None, axis=alt.Axis(labelLimit=230)),
                        x=alt.X("Изменение, £:Q"), color=alt.condition(alt.datum["Изменение, £"] >= 0,
                        alt.value(PLUM), alt.value(TEAL)), tooltip=list(diff.round(2).columns)
                        ), max(115, 31 * len(diff)))
            st.caption("N — число объявлений. Маленькие группы чувствительны к отдельным ценам. "
                       "MAE — средняя абсолютная ошибка по строкам с фактической ценой.")
            st.dataframe(table.round(2), hide_index=True, width="stretch")
            st.download_button("Скачать сравнение CSV", table.to_csv(index=False).encode("utf-8-sig"),
                               "segments.csv", "text/csv")

with quality:
    st.subheader("Насколько модель ошибается")
    st.caption("MAE показывает средний размер ошибки в фунтах. RMSE сильнее реагирует на крупные ошибки. "
               "Положительное смещение означает, что модель в среднем завышает цену.")
    for name, df in samples.items():
        if "price" not in df or not df.price.notna().any():
            st.info(f"{name} · Добавьте фактическую цену price, чтобы рассчитать ошибки.")
            continue
        known = df.dropna(subset=["price"])
        error = known.prediction - known.price
        st.markdown(f"**{name}** · известна цена у {len(known)} из {len(df)}")
        a, b, c = st.columns(3)
        a.metric("MAE", money(error.abs().mean()))
        b.metric("RMSE", money(np.sqrt((error**2).mean())))
        c.metric("Смещение", money(error.mean()))
        st.caption("Чем дальше точка от диагонали, тем больше ошибка. Выше линии — завышение цены.")
        points = known[["price", "prediction"]].sample(min(len(known), 3000), random_state=42)
        if len(known) > 3000:
            st.caption("Для графика отобраны 3 000 строк. Метрики рассчитаны по всем известным ценам.")
        x, y = alt.X("price:Q", title="Фактическая цена, £"), alt.Y("prediction:Q", title="Прогноз, £")
        ends = [points.min().min(), points.max().max()]
        line = alt.Chart(pd.DataFrame({"price": ends, "prediction": ends})).mark_line(
            color=PLUM, strokeDash=[5, 4]).encode(x=x, y=y)
        dots = alt.Chart(points).mark_circle(color=TEAL, size=35, opacity=.45).encode(
            x=x, y=y, tooltip=["price", "prediction"])
        chart(dots + line, key=f"scatter_{name}")

st.divider()
with st.container():
    st.subheader("Проверка отдельных прогнозов")
    name = st.radio("Выборка", labels, horizontal=True)
    rows = samples[name].copy()
    rows["Строка CSV"] = rows.index + 2
    choices = ["Все", "В пределах бюджета", "Прогноз ≤ £0"]
    if "price" in rows:
        rows["Ошибка, £"] = (rows.prediction - rows.price).abs()
        choices.extend(["Самые большие ошибки", "Фактическая цена выше бюджета"])
    choice = st.selectbox("Какие строки показать", choices)
    if choice == choices[1]:
        rows = rows[affordable(rows, budget)]
    elif choice == choices[2]:
        rows = rows[rows.prediction <= 0]
    elif choice == "Фактическая цена выше бюджета":
        rows = rows.loc[affordable(rows, budget) & (rows.price > budget)].copy()
        rows["Превышение, £"] = rows.price - budget
        rows = rows.sort_values("Превышение, £", ascending=False)
    elif choice == "Самые большие ошибки":
        rows = rows.dropna(subset=["Ошибка, £"]).sort_values("Ошибка, £", ascending=False)
    st.caption(f"Строк в таблице: {len(rows)}")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button("Скачать таблицу CSV", rows.to_csv(index=False).encode("utf-8-sig"),
                       "listings_filtered.csv", "text/csv")
