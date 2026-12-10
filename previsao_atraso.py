from datetime import date, timedelta

import pandas as pd
import psycopg
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


COLUNAS_CATEGORICAS = ["uf", "mes_pedido", "dia_semana"]
COLUNAS_NUMERICAS = ["prazo_prometido_dias"]


def criar_variaveis(pedidos):
    data_pedido = pd.to_datetime(pedidos["data_pedido"])
    data_prevista = pd.to_datetime(pedidos["data_prevista"])

    return pd.DataFrame({
        "uf": pedidos["uf"].fillna("Sem UF").astype(str),
        "mes_pedido": data_pedido.dt.month.astype(str),
        "dia_semana": data_pedido.dt.dayofweek.astype(str),
        "prazo_prometido_dias": (data_prevista - data_pedido).dt.days,
    }, index=pedidos.index)


@st.cache_resource(ttl=3600)
def treinar_modelo():
    consulta = """
        SELECT uf, data_pedido, data_prevista, data_entrega
        FROM olist.pedidos
        WHERE data_pedido IS NOT NULL
          AND data_prevista >= data_pedido
          AND data_entrega >= data_pedido
        ORDER BY data_pedido, pedido
    """

    with psycopg.connect(
        st.secrets["DATABASE_URL"], connect_timeout=15
    ) as conexao:
        linhas = conexao.execute(consulta).fetchall()

    historico = pd.DataFrame(
        linhas,
        columns=["uf", "data_pedido", "data_prevista", "data_entrega"],
    )

    if len(historico) < 100:
        raise ValueError(
            "São necessários pelo menos 100 pedidos com datas válidas.")

    for coluna in ["data_pedido", "data_prevista", "data_entrega"]:
        historico[coluna] = pd.to_datetime(historico[coluna])

    historico["atrasou"] = (
        historico["data_entrega"] > historico["data_prevista"]
    ).astype(int)

    # O corte usa a data do pedido. Pedidos do mesmo dia ficam juntos.
    corte = historico["data_pedido"].iloc[int(
        len(historico) * 0.80)].normalize()

    # No dia do corte, só usamos resultados de entregas já conhecidos.
    treino = historico.loc[
        (historico["data_pedido"] < corte)
        & (historico["data_entrega"] < corte)
    ]
    teste = historico.loc[historico["data_pedido"] >= corte]

    if treino["atrasou"].nunique() < 2 or teste["atrasou"].nunique() < 2:
        raise ValueError(
            "Treino e teste precisam conter entregas no prazo e atrasadas.")

    x_treino = criar_variaveis(treino)
    x_teste = criar_variaveis(teste)
    y_treino = treino["atrasou"]
    y_teste = teste["atrasou"]

    preprocessamento = ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore"), COLUNAS_CATEGORICAS),
        ("numericas", Pipeline([
            ("preencher", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), COLUNAS_NUMERICAS),
    ])

    modelo = Pipeline([
        ("preprocessamento", preprocessamento),
        ("classificador", LogisticRegression(max_iter=1000)),
    ])
    modelo.fit(x_treino, y_treino)

    risco_teste = modelo.predict_proba(x_teste)[:, 1]

    # Referência simples que atribui a todos a taxa de atraso do treino.
    risco_referencia = [float(y_treino.mean())] * len(y_teste)

    treino_atrasados = y_treino.eq(1)
    teste_atrasados = y_teste.eq(1)
    dias_treino = (
        treino["data_entrega"] - treino["data_prevista"]
    ).dt.total_seconds().div(86400)
    dias_teste = (
        teste["data_entrega"] - teste["data_prevista"]
    ).dt.total_seconds().div(86400)
    severidade = Pipeline([
        ("preprocessamento", clone(preprocessamento)),
        ("regressor", RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=42,
        )),
    ])
    severidade.fit(x_treino.loc[treino_atrasados],
                   dias_treino.loc[treino_atrasados])
    dias_previstos = severidade.predict(x_teste.loc[teste_atrasados])

    return {
        "modelo": modelo,
        "severidade": severidade,
        "mae_dias": mean_absolute_error(dias_teste.loc[teste_atrasados], dias_previstos),
        "teste_atrasados": int(teste_atrasados.sum()),
        "corte": corte,
        "treino": len(treino),
        "teste": len(teste),
        "taxa_atraso_teste": y_teste.mean(),
        "average_precision": average_precision_score(y_teste, risco_teste),
        "brier_modelo": brier_score_loss(y_teste, risco_teste),
        "brier_referencia": brier_score_loss(y_teste, risco_referencia),
        "ufs": sorted(treino["uf"].dropna().unique().tolist()),
        "prazo_min": int(x_treino["prazo_prometido_dias"].min()),
        "prazo_max": int(x_treino["prazo_prometido_dias"].max()),
    }


def formatar(valor, casas=3):
    return f"{valor:.{casas}f}".replace(".", ",")


def mostrar_simulador_atraso():
    st.subheader("Previsão de risco de atraso")
    st.caption(
        "Simulação com pedidos históricos da Olist. "
        "A previsão usa a UF de destino e as datas do pedido e do prazo prometido. "
        "O treinamento usa a base histórica completa, independentemente dos filtros do painel."
    )

    try:
        resultado = treinar_modelo()
    except (psycopg.Error, KeyError, FileNotFoundError):
        st.error("Não foi possível consultar os dados de treinamento no Neon.")
        return
    except ValueError as erro:
        st.error(str(erro))
        return

    with st.expander("Ver desempenho no teste"):
        st.write(
            f"Teste com pedidos a partir de {resultado['corte']:%d/%m/%Y}. "
            f"O treino usou {resultado['treino']} pedidos e o teste, "
            f"{resultado['teste']} pedidos."
        )

        ap, referencia, brier = st.columns(3)
        ap.metric("Precisão média (AP)", formatar(
            resultado["average_precision"]))
        referencia.metric(
            "Taxa de atraso no teste",
            f"{formatar(100 * resultado['taxa_atraso_teste'], 1)}%",
        )
        brier.metric("Brier do modelo", formatar(resultado["brier_modelo"]))
        st.caption(
            "Para AP, quanto maior, melhor. Use a taxa de atraso no teste como "
            "referência. Para Brier, quanto menor, melhor. "
            f"Brier da referência simples: {formatar(resultado['brier_referencia'])}."
        )

        st.metric("MAE da duração do atraso",
                  f"{formatar(resultado['mae_dias'], 1)} dias")
        st.caption(
            f"Erro médio avaliado em {resultado['teste_atrasados']} pedidos "
            "que efetivamente atrasaram no teste."
        )

    with st.form("simulador_atraso"):
        uf = st.selectbox("UF de destino", resultado["ufs"], index=None)
        data_pedido = st.date_input("Data do pedido", value=date.today())
        data_prevista = st.date_input(
            "Data prometida para entrega",
            value=date.today() + timedelta(days=15),
        )
        calcular = st.form_submit_button("Estimar risco e dias de atraso")

    if not calcular:
        return

    if uf is None:
        st.warning("Selecione uma UF.")
        return

    prazo = (data_prevista - data_pedido).days
    if prazo < 0:
        st.warning(
            "A data prometida precisa ser igual ou posterior à data do pedido.")
        return

    if not resultado["prazo_min"] <= prazo <= resultado["prazo_max"]:
        st.warning(
            "O prazo informado está fora da faixa observada no treinamento.")
        return

    pedido = pd.DataFrame([{
        "uf": uf,
        "data_pedido": data_pedido,
        "data_prevista": data_prevista,
    }])

    variaveis = criar_variaveis(pedido)
    risco = resultado["modelo"].predict_proba(variaveis)[0, 1]
    dias = resultado["severidade"].predict(variaveis)[0]
    st.metric("Dias estimados se a entrega atrasar",
              f"{formatar(dias, 1)} dias")
    st.metric("Probabilidade estimada de atraso",
              f"{formatar(100 * risco, 1)}%")
    st.caption(f"Destino {uf} · prazo prometido de {prazo} dias corridos")


def variaveis_volume(serie):
    return pd.DataFrame({
        "dia_semana": serie.index.dayofweek,
        "mes": serie.index.month,
        "pedidos_ontem": serie.shift(1),
        "pedidos_7_dias_atras": serie.shift(7),
        "pedidos_14_dias_atras": serie.shift(14),
        "media_7_dias": serie.shift(1).rolling(7).mean(),
    }, index=serie.index)


def ajustar_volume(serie):
    x = variaveis_volume(serie).dropna()
    return HistGradientBoostingRegressor(loss="poisson", random_state=42).fit(
        x, serie.loc[x.index],
    )


def projetar_volume(modelo, serie, dias):
    historico = serie.astype(float).copy()
    datas = pd.date_range(
        historico.index[-1] + pd.Timedelta(days=1), periods=dias)
    for dia in datas:
        historico.loc[dia] = float("nan")
        x = variaveis_volume(historico.iloc[-15:]).tail(1)
        historico.loc[dia] = max(0, modelo.predict(x)[0])
    return historico.loc[datas].round().astype(int).rename("Pedidos previstos")


@st.cache_resource(ttl=3600)
def carregar_volume():
    consulta = """
        SELECT CAST(data_pedido AS date) AS dia, COUNT(DISTINCT pedido) AS total
        FROM olist.pedidos
        WHERE data_pedido IS NOT NULL AND pedido IS NOT NULL
        GROUP BY 1
        ORDER BY 1
    """
    with psycopg.connect(st.secrets["DATABASE_URL"], connect_timeout=15) as conexao:
        linhas = conexao.execute(consulta).fetchall()

    serie = pd.DataFrame(linhas, columns=["dia", "total"])
    serie["dia"] = pd.to_datetime(serie["dia"])
    if serie.empty:
        raise ValueError("Não há pedidos para treinar a previsão de volume.")
    # As datas nas extremidades da extração podem estar incompletas.
    total = serie.set_index("dia")["total"].asfreq(
        "D", fill_value=0).iloc[1:-1]
    if len(total) < 90:
        raise ValueError(
            "A previsão de volume precisa de pelo menos 90 dias completos.")

    return total, int(serie["total"].sum())


def sugerir_corte_volume(total):
    """Sinaliza uma cauda com pelo menos 14 dias de volume muito baixo."""
    recente = total.tail(120)
    referencia = recente.rolling(28).median().max()
    if referencia <= 0:
        return total.index[-1]
    limite = 0.20 * referencia
    dias_normais = recente[recente.gt(limite)]
    if not dias_normais.empty:
        corte = dias_normais.index[-1]
        if (total.index[-1] - corte).days >= 14 and len(total.loc[:corte]) >= 90:
            return corte
    return total.index[-1]


@st.cache_resource(ttl=3600, max_entries=8)
def treinar_volume(data_corte):
    volume, _ = carregar_volume()
    total = volume.loc[:pd.Timestamp(data_corte)]
    if len(total) < 90:
        raise ValueError(
            "Escolha um corte com pelo menos 90 dias de histórico.")
    treino, teste = total.iloc[:-30], total.iloc[-30:]
    if treino.sum() == 0:
        raise ValueError("O período de treino não contém pedidos.")
    previsto = projetar_volume(ajustar_volume(treino), treino, len(teste))
    referencia = [treino.iloc[-7 + dia % 7] for dia in range(len(teste))]
    return {
        "historico": total,
        "modelo": ajustar_volume(total),
        "mae": mean_absolute_error(teste, previsto),
        "mae_referencia": mean_absolute_error(teste, referencia),
        "inicio_teste": teste.index[0],
        "fim_teste": teste.index[-1],
    }


def mostrar_volume():
    st.subheader("Previsão do total de pedidos")
    try:
        volume, total_base = carregar_volume()
        sugerido = sugerir_corte_volume(volume)
        if sugerido < volume.index[-1]:
            st.info(
                f"O fim da série tem volume muito abaixo das semanas anteriores. "
                f"O corte sugerido é {sugerido:%d/%m/%Y}. "
                "Você pode ajustar a data abaixo."
            )
        data_corte = st.date_input(
            "Último dia do histórico usado na previsão",
            value=sugerido.date(),
            min_value=volume.index[89].date(),
            max_value=volume.index[-1].date(),
            key="data_corte_volume_olist",
        )
        resultado = treinar_volume(data_corte)
    except (psycopg.Error, KeyError, FileNotFoundError):
        st.error("Não foi possível consultar o volume de pedidos no Neon.")
        return
    except ValueError as erro:
        st.error(str(erro))
        return

    dias = st.slider("Horizonte da previsão (dias)", 7, 30, 30)
    historico = resultado["historico"]
    futuro = projetar_volume(resultado["modelo"], historico, dias)
    observados = historico.tail(dias)
    total_base_br = f"{total_base:,}".replace(",", ".")
    st.caption(
        f"Projeção histórica de {futuro.index[0]:%d/%m/%Y} "
        f"a {futuro.index[-1]:%d/%m/%Y}. "
        f"Total acumulado na base geral: {total_base_br} pedidos."
    )
    previsto_card, observado_card = st.columns(2)
    previsto_card.metric("Total previsto no período",
                         f"{futuro.sum():,}".replace(",", "."))
    observado_card.metric(
        f"Total observado nos {dias} dias anteriores ao início da projeção",
        f"{observados.sum():,}".replace(",", "."),
    )
    painel = pd.concat([historico.tail(30).rename(
        "Pedidos observados"), futuro], axis=1)
    st.line_chart(painel)
    with st.expander("Ver desempenho da previsão de pedidos"):
        st.write(
            f"Teste de {resultado['inicio_teste']:%d/%m/%Y} a "
            f"{resultado['fim_teste']:%d/%m/%Y}. "
            f"MAE do modelo: {formatar(resultado['mae'], 1)} pedidos/dia. "
            f"MAE ao repetir a última semana: "
            f"{formatar(resultado['mae_referencia'], 1)} pedidos/dia."
        )


def mostrar_previsao():
    aba_pedidos, aba_atraso = st.tabs(
        ["Total de pedidos", "Risco e prazo de atraso"])
    with aba_pedidos:
        mostrar_volume()
    with aba_atraso:
        mostrar_simulador_atraso()


if __name__ == "__main__":
    mostrar_previsao()
