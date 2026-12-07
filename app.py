import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st
# Fazendo a conexão com previsão de atraso
from previsao_atraso import mostrar_previsao

# Agora o mdelo esta conectado com a previsão 


st.set_page_config(page_title="Logística Olist", layout="wide")
st.title("Logística de entregas da Olist")
st.caption("Pedidos históricos do comércio eletrônico brasileiro")


def conectar():
    return psycopg.connect(st.secrets["DATABASE_URL"], connect_timeout=15)


@st.cache_data(ttl=300)
def carregar_filtros():
    with conectar() as conexao:
        inicio, fim = conexao.execute("""
            SELECT MIN(data_pedido), MAX(data_pedido)
            FROM olist.pedidos
        """).fetchone()
        ufs = conexao.execute("""
            SELECT DISTINCT COALESCE(uf, 'Sem UF')
            FROM olist.pedidos
            ORDER BY 1
        """).fetchall()

    return inicio, fim, [linha[0] for linha in ufs]


@st.cache_data(ttl=300)
def agregar_pedidos(inicio, fim, ufs):
    sql = """
        SELECT
            DATE_TRUNC('month', data_pedido)::date AS mes,
            COALESCE(uf, 'Sem UF') AS uf,
            COUNT(*) AS pedidos,
            COUNT(*) FILTER (
                WHERE data_entrega IS NOT NULL AND data_prevista IS NOT NULL
            ) AS entregas_avaliadas,
            COUNT(*) FILTER (
                WHERE data_entrega <= data_prevista
            ) AS no_prazo,
            COUNT(*) FILTER (
                WHERE data_entrega > data_prevista
            ) AS atrasadas,
            COALESCE(SUM(data_entrega - data_prevista) FILTER (
                WHERE data_entrega > data_prevista
            ), 0) AS dias_atraso,
            COALESCE(SUM(custo_frete), 0) AS frete_total,
            COUNT(custo_frete) AS pedidos_com_frete
        FROM olist.pedidos
        WHERE data_pedido BETWEEN %s AND %s
          AND COALESCE(uf, 'Sem UF') = ANY(%s)
        GROUP BY 1, 2
        ORDER BY 1, 2
    """

    with conectar() as conexao:
        cursor = conexao.execute(sql, (inicio, fim, list(ufs)))
        nomes = [coluna.name for coluna in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=nomes)


def numero_br(valor, casas=1):
    return f"{valor:,.{casas}f}".translate(str.maketrans(",.", ".,"))


try:
    inicio_base, fim_base, estados = carregar_filtros()
except (psycopg.Error, KeyError, FileNotFoundError):
    st.error("Confira DATABASE_URL e verifique se a tabela olist.pedidos foi carregada.")
    st.stop()

if inicio_base is None:
    st.info("A tabela ainda está vazia. Execute carregar_olist.py.")
    st.stop()

periodo = st.sidebar.date_input(
    "Período do pedido",
    value=(inicio_base, fim_base),
    min_value=inicio_base,
    max_value=fim_base,
)
ufs = st.sidebar.multiselect("UF de destino", estados, default=estados)

if len(periodo) != 2 or not ufs:
    st.info("Selecione as duas datas e pelo menos uma UF.")
    st.stop()

try:
    dados = agregar_pedidos(periodo[0], periodo[1], tuple(ufs))
except psycopg.Error:
    st.error("Não foi possível consultar o PostgreSQL.")
    st.stop()

if dados.empty:
    st.info("Nenhum pedido encontrado para os filtros.")
    st.stop()

dados["frete_total"] = dados["frete_total"].astype(float)

total = dados["pedidos"].sum()
avaliadas = dados["entregas_avaliadas"].sum()
atrasadas = dados["atrasadas"].sum()
com_frete = dados["pedidos_com_frete"].sum()

pontualidade = (
    f"{numero_br(100 * dados['no_prazo'].sum() / avaliadas)}%"
    if avaliadas else "—"
)
atraso_medio = (
    f"{numero_br(dados['dias_atraso'].sum() / atrasadas)} dias"
    if atrasadas else "—"
)
frete_medio = (
    f"R$ {numero_br(dados['frete_total'].sum() / com_frete, 2)}"
    if com_frete else "—"
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Pedidos", numero_br(total, 0))
kpi2.metric("Entregas no prazo", pontualidade)
kpi3.metric("Atraso médio das entregas atrasadas", atraso_medio)
kpi4.metric("Frete médio por pedido", frete_medio)

mensal = dados.groupby("mes", as_index=False)["pedidos"].sum()
st.plotly_chart(px.bar(
    mensal,
    x="mes",
    y="pedidos",
    title="Volume mensal de pedidos",
    labels={"mes": "Mês do pedido", "pedidos": "Pedidos"},
))

por_uf = dados.groupby("uf", as_index=False).sum(numeric_only=True)
prazo_uf = por_uf.loc[por_uf["entregas_avaliadas"] > 0].copy()

if not prazo_uf.empty:
    prazo_uf["percentual"] = (
        100 * prazo_uf["no_prazo"] / prazo_uf["entregas_avaliadas"]
    )
    prazo_uf["rotulo"] = prazo_uf["percentual"].map(
        lambda valor: f"{numero_br(valor)}%"
    )
    fig = px.bar(
        prazo_uf.sort_values("percentual"),
        x="percentual",
        y="uf",
        orientation="h",
        text="rotulo",
        title="Entregas no prazo por UF",
        labels={"uf": "UF"},
        height=max(350, 26 * len(prazo_uf) + 100),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(visible=False, range=[0, 110])
    st.plotly_chart(fig)

st.caption("Pontualidade calculada sobre pedidos com data prevista e data de entrega.")

frete_uf = por_uf.loc[por_uf["pedidos_com_frete"] > 0].copy()
if not frete_uf.empty:
    frete_uf["frete_medio"] = (
        frete_uf["frete_total"] / frete_uf["pedidos_com_frete"]
    )
    st.plotly_chart(px.bar(
        frete_uf.sort_values("frete_medio"),
        x="frete_medio",
        y="uf",
        orientation="h",
        title="Frete médio por UF",
        labels={"uf": "UF", "frete_medio": "Frete médio (R$)"},
    ))

st.download_button(
    "Baixar indicadores por UF",
    data=por_uf.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
    file_name="indicadores_logistica_olist.csv",
    mime="text/csv",
)
###########################################################################################################################
#                            Vamos Registrar as métricas de desempenho do modelo                                          #
###########################################################################################################################
st.subheader("Desempenho logístico por UF")

def dividir_seguro(numerador, denominador):
    return numerador.div(denominador.where(denominador.gt(0)))


total_pedidos = int(dados["pedidos"].sum())
total_avaliadas = int(dados["entregas_avaliadas"].sum())
total_atrasadas = int(dados["atrasadas"].sum())
total_com_frete = int(dados["pedidos_com_frete"].sum())

taxa_atraso = (
    f"{numero_br(100 * total_atrasadas / total_avaliadas)}%"
    if total_avaliadas else "—"
)
cobertura = f"{numero_br(100 * total_avaliadas / total_pedidos)}%"
frete_total = (
    f"R$ {numero_br(dados['frete_total'].sum(), 2)}"
    if total_com_frete else "—"
)

card1, card2, card3 = st.columns(3)
card1.metric("Entregas com atraso", taxa_atraso)
card2.metric("Pedidos com as duas datas de entrega", cobertura)
card3.metric("Frete total informado", frete_total)

desempenho = por_uf.assign(
    prazo_pct=100 * dividir_seguro(por_uf["no_prazo"], por_uf["entregas_avaliadas"]),
    atraso_pct=100 * dividir_seguro(por_uf["atrasadas"], por_uf["entregas_avaliadas"]),
    atraso_medio=dividir_seguro(por_uf["dias_atraso"], por_uf["atrasadas"]),
    frete_medio=dividir_seguro(por_uf["frete_total"], por_uf["pedidos_com_frete"]),
).sort_values("pedidos", ascending=False)
#  Acrescentando as previsões
st.divider()
mostrar_previsao()
# Fechou as previsões
tabela = desempenho[[
    "uf", "pedidos", "entregas_avaliadas", "atrasadas",
    "prazo_pct", "atraso_pct", "atraso_medio", "frete_medio",
]].rename(columns={
    "uf": "UF",
    "pedidos": "Pedidos",
    "entregas_avaliadas": "Entregas avaliadas",
    "atrasadas": "Entregas atrasadas",
    "prazo_pct": "No prazo (%)",
    "atraso_pct": "Com atraso (%)",
    "atraso_medio": "Atraso médio (dias)",
    "frete_medio": "Frete médio (R$)",
})

st.dataframe(tabela.round(2), hide_index=True)
st.caption(
    "A taxa de atraso usa as entregas avaliadas. "
    "O atraso médio considera apenas as entregas atrasadas."
)