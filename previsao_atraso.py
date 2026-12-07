from datetime import date, timedelta

import pandas as pd
import psycopg
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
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
        raise ValueError("São necessários pelo menos 100 pedidos com datas válidas.")

    for coluna in ["data_pedido", "data_prevista", "data_entrega"]:
        historico[coluna] = pd.to_datetime(historico[coluna])

    historico["atrasou"] = (
        historico["data_entrega"] > historico["data_prevista"]
    ).astype(int)

    # O corte usa a data do pedido. Pedidos do mesmo dia ficam juntos.
    corte = historico["data_pedido"].iloc[int(len(historico) * 0.80)]

    # No dia do corte, só usamos resultados de entregas já conhecidos.
    treino = historico.loc[
        (historico["data_pedido"] < corte)
        & (historico["data_entrega"] < corte)
    ]
    teste = historico.loc[historico["data_pedido"] >= corte]

    if treino["atrasou"].nunique() < 2 or teste["atrasou"].nunique() < 2:
        raise ValueError("Treino e teste precisam conter entregas no prazo e atrasadas.")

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

    return {
        "modelo": modelo,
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


def mostrar_previsao():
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
        ap.metric("Precisão média (AP)", formatar(resultado["average_precision"]))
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

    with st.form("simulador_atraso"):
        uf = st.selectbox("UF de destino", resultado["ufs"], index=None)
        data_pedido = st.date_input("Data do pedido", value=date.today())
        data_prevista = st.date_input(
            "Data prometida para entrega",
            value=date.today() + timedelta(days=15),
        )
        calcular = st.form_submit_button("Estimar risco")

    if not calcular:
        return

    if uf is None:
        st.warning("Selecione uma UF.")
        return

    prazo = (data_prevista - data_pedido).days
    if prazo < 0:
        st.warning("A data prometida precisa ser igual ou posterior à data do pedido.")
        return

    if not resultado["prazo_min"] <= prazo <= resultado["prazo_max"]:
        st.warning("O prazo informado está fora da faixa observada no treinamento.")
        return

    pedido = pd.DataFrame([{
        "uf": uf,
        "data_pedido": data_pedido,
        "data_prevista": data_prevista,
    }])

    risco = resultado["modelo"].predict_proba(criar_variaveis(pedido))[0, 1]
    st.metric("Probabilidade estimada de atraso", f"{formatar(100 * risco, 1)}%")
    st.caption(f"Destino {uf} · prazo prometido de {prazo} dias corridos")