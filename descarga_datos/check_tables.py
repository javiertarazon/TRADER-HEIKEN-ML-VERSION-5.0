import sqlite3
import pandas as pd

conn = sqlite3.connect("data/data.db")
cur = conn.cursor()

# Listar tablas
cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = [r[0] for r in cur.fetchall()]
print("Tablas disponibles:", tables)

# Verificar rango de fechas en cada tabla
for table in tables:
    try:
        df = pd.read_sql(f"SELECT COUNT(*) as cnt, MIN(timestamp) as min_ts, MAX(timestamp) as max_ts FROM {table}", conn)
        print(f"\n{table}:")
        print(f"  Registros: {df['cnt'].iloc[0]}")
        if df['min_ts'].iloc[0]:
            min_dt = pd.to_datetime(df['min_ts'].iloc[0], unit='s')
            max_dt = pd.to_datetime(df['max_ts'].iloc[0], unit='s')
            print(f"  Rango: {min_dt} a {max_dt}")
    except Exception as e:
        print(f"{table}: Error - {e}")

conn.close()
