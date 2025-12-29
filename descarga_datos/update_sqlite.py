import sqlite3
import pandas as pd

conn = sqlite3.connect('data/data.db')

# Copiar datos de ohlcv a EURUSD_M15
df = pd.read_sql('SELECT * FROM ohlcv', conn)
print(f'Copiando {len(df)} registros a EURUSD_M15...')

# Eliminar tabla antigua y crear nueva
conn.execute('DROP TABLE IF EXISTS EURUSD_M15')
df.to_sql('EURUSD_M15', conn, if_exists='replace', index=False)
print('Tabla EURUSD_M15 actualizada')

# Verificar
c = conn.cursor()
c.execute('SELECT COUNT(*) FROM EURUSD_M15')
print(f'EURUSD_M15 ahora tiene: {c.fetchone()[0]} registros')

# Verificar rango de fechas
df_check = pd.read_sql('SELECT MIN(timestamp) as min_ts, MAX(timestamp) as max_ts FROM EURUSD_M15', conn)
min_ts = pd.to_datetime(df_check['min_ts'][0], unit='s')
max_ts = pd.to_datetime(df_check['max_ts'][0], unit='s')
print(f'Rango: {min_ts} -> {max_ts}')

conn.close()
print('✅ Completado')
