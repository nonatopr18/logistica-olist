import tomllib
from pathlib import Path

import pandas as pd
import psycopg


RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / "dados"

COLUNAS = [
    "pedido", "status", "uf", "data_pedido",
    "data_prevista", "data_entrega", "custo_frete",
]


def preparar_pedidos():
    pedidos = pd.read_csv(
        DADOS / "olist_orders_dataset.csv",
        usecols=[
            "order_id", "customer_id", "order_status",
            "order_purchase_timestamp", "order_estimated_delivery_date",
            "order_delivered_customer_date",
        ],
    )
    clientes = pd.read_csv(
        DADOS / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_state"],
    )
    itens = pd.read_csv(
        DADOS / "olist_order_items_dataset.csv",
        usecols=["order_id", "freight_value"],
    )
    fretes = (
        itens.groupby("order_id", as_index=False)["freight_value"]
        .sum(min_count=1)
    )

    base = (
        pedidos
        .merge(clientes, on="customer_id", how="left", validate="many_to_one")
        .merge(fretes, on="order_id", how="left", validate="one_to_one")
        .rename(columns={
            "order_id": "pedido",
            "order_status": "status",
            "customer_state": "uf",
            "order_purchase_timestamp": "data_pedido",
            "order_estimated_delivery_date": "data_prevista",
            "order_delivered_customer_date": "data_entrega",
            "freight_value": "custo_frete",
        })
    )[COLUNAS]

    if base.empty or base["pedido"].isna().any():
        raise ValueError("A origem precisa conter pedidos com identificador.")

    for coluna in ["data_pedido", "data_prevista", "data_entrega"]:
        base[coluna] = pd.to_datetime(
            base[coluna], format="%Y-%m-%d %H:%M:%S", errors="raise"
        ).dt.date

    if base["data_pedido"].isna().any():
        raise ValueError("Existem pedidos sem data de compra.")

    return base


def carregar():
    base = preparar_pedidos()
    linhas = base.astype(object).where(base.notna(), None)

    with (RAIZ / ".streamlit" / "secrets.toml").open("rb") as arquivo:
        url = tomllib.load(arquivo)["DATABASE_URL"]

    with psycopg.connect(url, connect_timeout=15) as conexao:
        with conexao.cursor() as cursor:
            cursor.execute("CREATE SCHEMA IF NOT EXISTS olist")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS olist.pedidos (
                    pedido text PRIMARY KEY,
                    status text,
                    uf text,
                    data_pedido date NOT NULL,
                    data_prevista date,
                    data_entrega date,
                    custo_frete numeric(12, 2)
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS pedidos_data_uf_idx
                ON olist.pedidos (data_pedido, uf)
            """)
            cursor.execute("""
                CREATE TEMP TABLE carga_pedidos
                (LIKE olist.pedidos INCLUDING DEFAULTS) ON COMMIT DROP
            """)

            with cursor.copy("""
                COPY carga_pedidos (
                    pedido, status, uf, data_pedido,
                    data_prevista, data_entrega, custo_frete
                ) FROM STDIN
            """) as copia:
                for linha in linhas.itertuples(index=False, name=None):
                    copia.write_row(linha)

            cursor.execute("""
                INSERT INTO olist.pedidos (
                    pedido, status, uf, data_pedido,
                    data_prevista, data_entrega, custo_frete
                )
                SELECT pedido, status, uf, data_pedido,
                       data_prevista, data_entrega, custo_frete
                FROM carga_pedidos
                ON CONFLICT (pedido) DO UPDATE SET
                    status = EXCLUDED.status,
                    uf = EXCLUDED.uf,
                    data_pedido = EXCLUDED.data_pedido,
                    data_prevista = EXCLUDED.data_prevista,
                    data_entrega = EXCLUDED.data_entrega,
                    custo_frete = EXCLUDED.custo_frete
            """)
            cursor.execute("SELECT COUNT(*) FROM olist.pedidos")
            total = cursor.fetchone()[0]

    print(f"Carga concluída. Origem: {len(base)} pedidos | PostgreSQL: {total} pedidos")


if __name__ == "__main__":
    carregar()