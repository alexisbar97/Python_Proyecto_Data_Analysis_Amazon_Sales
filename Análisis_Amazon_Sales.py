# URL DEL ARCHIVO CSV: https://www.kaggle.com/datasets/aliiihussain/amazon-sales-dataset

# INSTALACIÓN DE PAQUETES REQUERIDOS

# Ejecutar en CMD: pip install kagglehub

# IMPORTACIÓN DE LIBRERÍAS

import pandas as pd
import numpy as np
import kagglehub
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# RUTA DEL ARCHIVO CSV

# local_file_path = ''
online_file_path = kagglehub.dataset_download("aliiihussain/amazon-sales-dataset")

# CARGA DEL DATAFRAME

# df = pd.read_csv(local_file_path)
df = pd.read_csv(f"{online_file_path}/amazon_sales_dataset.csv")

# CONFIGURACIÓN DE VISUALIZACIÓN

pd.set_option('display.max_columns', None)
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.width', None)

# SEPARADOR DE SECCIONES

def print_separator():
    print('\n#-------------------------------------#\n')

# TEXTO EN COLOR NEGRO

def print_black(text):
    print("\033[1m" + text + "\033[0m")

# TEXTO EN COLOR MORADO

def print_purple(text):
    print("\033[95m" + text + "\033[0m")

# EXPLORACIÓN INICIAL DEL DATAFRAME

print_separator()
print_black('EXPLORACIÓN INICIAL DEL DATAFRAME')
print_separator()

print_purple('df.columns: Columnas Del DataFrame.\n')
print(list(df.columns))

print_purple('\ndf.head(): Primeras 5 Filas Del DataFrame.\n') 
print(df.head())                                         

print_purple('\ndf.tail(): Últimas 5 Filas Del DataFrame.\n')
print(df.tail())                                        

print_purple('\ndf.sample(5): 5 Filas Aleatorias Del DataFrame.\n')
print(df.sample(5))                                                                                       

print_purple('\ndf.shape: Dimensión Del DataFrame (Filas, Columnas).\n')
print(df.shape)

print_purple('\ndf.info(): Información General Del DataFrame.\n')
df.info()

# LIMPIEZA Y MANIPULACIÓN DE DATOS

print_separator()
print_black('LIMPIEZA Y MANIPULACIÓN DE DATOS')

# LIMPIEZA DE DATOS - DETECCIÓN DE VALORES FALTANTES

# Contexto: Lo siguiente no es realmente necesario, ya que el dataset no tiene valores faltantes lo que fue confirmado por df.info(), pero se incluye para mostrar cómo se haría la detección de valores faltantes en caso de que existieran.

# VALORES FALTANTES POR COLUMNA

print_separator()
print_purple('Valores Faltantes Por Columna.\n')
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0],'\n')

# PORCENTAJE DE VALORES FALTANTES POR COLUMNA

print_purple('Porcentaje De Valores Faltantes Por Columna.\n')                                                                               
missing_percentage = (df.isnull().sum() / len(df)) * 100                                                            
print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))

# LIMPIEZA DE DATOS - GESTIÓN DE VALORES DUPLICADOS

# NÚMERO DE FILAS DUPLICADAS

num_duplicates = df.duplicated().sum()

print_purple('\nNúmero De Filas Duplicadas\n')                                                                                                                
print(f"Filas Duplicadas Encontradas: {num_duplicates}.")

# LIMPIEZA DE DATOS - CORRECCIÓN DE TIPOS DE DATOS

# TIPOS DE DATOS ORIGINALES

print_purple('\nTipos De Datos Originales:\n')
print(df.dtypes,'\n')

df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')

# TIPOS DE DATOS CORREGIDOS

print_purple('Tipos De Datos Corregidos:\n')
print(df.dtypes)

# MANIPULACIÓN DE DATOS: CREACIÓN DE COLUMNA AÑO, MES Y DÍA DE LA SEMANA

df['year'] = df['order_date'].dt.year
df['month'] = df['order_date'].dt.month
df['day_of_week'] = df['order_date'].dt.dayofweek

# ANÁLISIS EXPLORATORIO DE DATOS (EDA)

print_separator()
print_black('ANÁLISIS EXPLORATORIO DE DATOS (EDA)')
print_separator()

# PREGUNTA 1: Rendimiento general: ¿Cuál es el ingreso total (total_revenue) generado y la cantidad total de artículos vendidos (quantity_sold) en todo el dataset?

print_purple('Pregunta 1: Rendimiento General: ¿Cuál es el ingreso total (total_revenue) generado y la cantidad total de artículos vendidos (quantity_sold) en todo el dataset?\n')

total_revenue = df['total_revenue'].sum()
total_quantity_sold = df['quantity_sold'].sum()

print(f"Ingreso Total: ${total_revenue:.2f}")
print(f"\nCantidad Total de Artículos Vendidos: {total_quantity_sold}")

# PREGUNTA 2: Top Categorías: ¿Cuál es la categoría de producto (product_category) que genera mayores ingresos? ¿Es la misma que vende más unidades?

print_purple('\nPregunta 2: Top Categorías: ¿Cuál es la categoría de producto (product_category) que genera mayores ingresos? ¿Es la misma que vende más unidades?\n')

top_categories = df.groupby('product_category')['total_revenue'].sum().sort_values(ascending=False)

print('Top Categorías:\n')
print(top_categories)

# PREGUNTA 3: Top Productos: Encuentra los 10 productos (product_id) que más ingresos le han generado a Amazon en este dataset.

print_purple('\nPregunta 3: Top Productos: Encuentra los 10 productos (product_id) que más ingresos le han generado a Amazon en este dataset.\n')

top_products = df.groupby('product_id')['total_revenue'].sum().sort_values(ascending=False).head(10)

print('Top Productos:\n')
print(top_products)

# PREGUNTA 4: Análisis Geográfico: ¿Cuál región (customer_region) realiza la mayor cantidad de pedidos? ¿Cuál es el ticket promedio (gasto medio por orden) de cada región?

print_purple('\nPregunta 4: Análisis Geográfico: ¿Cuál región (customer_region) realiza la mayor cantidad de pedidos? ¿Cuál es el ticket promedio (gasto medio por orden) de cada región?\n')

region_orders = df.groupby('customer_region')['order_id'].count().sort_values(ascending=False)
region_average_order = df.groupby('customer_region')['total_revenue'].mean().sort_values(ascending=False)

print(f"Región Con Mayor Cantidad De Pedidos:\n\n{region_orders}\n")
print(f"Ticket Promedio Por Región:\n\n{region_average_order}")

# PREGUNTA 5: Métodos de pago: ¿Cuál es el método de pago (payment_method) más utilizado en general? ¿Cambia el método de pago favorito dependiendo de la región del cliente?

print_purple('\nPregunta 5: Métodos De Pago: ¿Cuál es el método de pago (payment_method) más utilizado en general? ¿Cambia el método de pago favorito dependiendo de la región del cliente?\n')

payment_methods = df.groupby('payment_method')['order_id'].count().sort_values(ascending=False)
payment_methods_by_region = df.groupby(['customer_region', 'payment_method'])['order_id'].count().unstack().fillna(0)

print(f"Método De Pago Más Utilizado:\n\n{payment_methods}\n")
print(f"Métodos De Pago Por Región:\n\n{payment_methods_by_region}")

# PREGUNTA 6: Días rentables: Usando la columna day_of_week que creaste anteriormente, determina qué día de la semana se registran las mayores ventas.

print_purple('\nPregunta 6: Días Rentables: Usando la columna day_of_week creada anteriormente, determina qué día de la semana se registran las mayores ventas.\n')

day_of_week_orders = df.groupby('day_of_week')['order_id'].count().sort_values(ascending=False)

print('Días Rentables:\n')
print(day_of_week_orders)

# PREGUNTA 7: Tendencia temporal: Crea un gráfico de líneas que muestre cómo han evolucionado los ingresos totales mes a mes. ¿Hay meses con picos de ventas?

monthly_revenue = df.groupby(df['order_date'].dt.to_period('M'))['total_revenue'].sum()
months_labels = monthly_revenue.index.strftime('%b %Y')
values = monthly_revenue.values

plt.style.use('seaborn-v0_8-whitegrid') 

fig, ax = plt.subplots(figsize=(12, 6), dpi=100)

ax.plot(
    months_labels, 
    values, 
    marker='o', 
    markersize=8, 
    linewidth=3, 
    color='#1A5276',
    label='Ingresos'
)

ax.fill_between(
    months_labels,
    values,
    color='#AED6F1',
    alpha=0.3
)

ax.set_title(
    'TENDENCIA TEMPORAL: INGRESOS TOTALES POR MES',
    fontsize=22,
    fontweight='heavy',
    pad=20,
    color='#2C3E50',
    loc='center'
)

ax.set_xlabel(
    'MES',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.set_ylabel(
    'INGRESOS TOTALES ($)',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.set_ylim(1200000, 1500000)

formatter = ticker.StrMethodFormatter('${x:,.0f}')
ax.yaxis.set_major_formatter(formatter)

ax.yaxis.set_major_locator(ticker.MultipleLocator(100000))

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', visible=False)

max_val = values.max()
max_idx = list(values).index(max_val)

ax.annotate(
    f'Peak: ${max_val:,.0f}', 
    xy=(max_idx, max_val), 
    xytext=(0, 15), 
    textcoords='offset points',
    ha='center',
    fontsize=15,
    color='#E74C3C',
    fontweight='bold',
)

plt.xticks(
    fontsize=12,
    rotation=45
)

plt.yticks(
    fontsize=12
)

plt.tight_layout()
plt.show()

# PREGUNTA 8: Tendencia temporal: Crea un gráfico de líneas que muestre cómo han evolucionado los ingresos totales mes a mes. ¿Hay meses con picos de ventas?

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

monthly_quantity_sold = df.groupby(df['order_date'].dt.to_period('M'))['quantity_sold'].sum()
months_labels = monthly_quantity_sold.index.strftime('%b %Y')
values = monthly_quantity_sold.values

plt.style.use('seaborn-v0_8-whitegrid') 

fig, ax = plt.subplots(figsize=(12, 6), dpi=100)

ax.plot(
    months_labels, 
    values, 
    marker='o', 
    markersize=8, 
    linewidth=3, 
    color='#D35400', 
    label='Cantidad Vendida'
)

ax.fill_between(
    months_labels,
    values,
    color='#F5B041',
    alpha=0.3
)

ax.set_title(
    'TENDENCIA TEMPORAL: CANTIDAD DE ARTÍCULOS VENDIDOS POR MES',
    fontsize=22,
    fontweight='heavy',
    pad=40,
    color='#2C3E50',
    loc='center'
)

ax.set_xlabel(
    'MES',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.set_ylabel(
    'CANTIDAD VENDIDA (UNIDADES)',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.set_ylim(5000, 7000)

formatter = ticker.StrMethodFormatter('{x:,.0f}')
ax.yaxis.set_major_formatter(formatter)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', visible=False)

max_val = values.max()
max_idx = list(values).index(max_val)

ax.annotate(
    f'Peak: {max_val:,.0f} Unidades', 
    xy=(max_idx, max_val), 
    xytext=(0, 15), 
    textcoords='offset points',
    ha='center',
    fontsize=15,
    color='#C0392B',
    fontweight='bold',
)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# PREGUNTA 9: Distribución de métodos de pago: Dibuja un gráfico circular (pie chart) o un gráfico de barras (count plot) que ilustre la proporción de cada método de pago.

payment_counts = df['payment_method'].value_counts()
labels = payment_counts.index.str.upper()
sizes = payment_counts.values

colors = ['#1A5276', '#E67E22', '#27AE60', '#9B59B6', '#F1C40F'] 

fig, ax = plt.subplots(figsize=(10, 8), dpi=100)

wedges, texts, autotexts = ax.pie(
    sizes, 
    labels=labels, 
    autopct='%1.1f%%', 
    startangle=140, 
    colors=colors,
    shadow=False, 
    wedgeprops={'edgecolor': 'white', 'linewidth': 2},
    textprops={'fontsize': 14, 'color': '#2C3E50', 'fontweight': 'bold'}
)

for autotext in autotexts:
    autotext.set_color('white') 
    autotext.set_fontsize(13)
    autotext.set_fontweight('bold')

ax.set_title(
    'DISTRIBUCIÓN DE MÉTODOS DE PAGO',
    fontsize=22,
    fontweight='heavy',
    pad=30,
    color='#2C3E50',
    loc='center'
)

ax.axis('equal')  

plt.tight_layout()
plt.show()

# PREGUNTA 10: Distribución de calificaciones: Crea un histograma de la columna rating para ver cómo los clientes califican habitualmente los productos.

plt.style.use('seaborn-v0_8-whitegrid') 

fig, ax = plt.subplots(figsize=(14, 6), dpi=100)

bordes_exactos = np.arange(0.95, 5.15, 0.1)

sns.histplot(
    data=df, 
    x='rating', 
    bins=bordes_exactos, 
    kde=True,           
    color='#1ABC9C',  
    edgecolor='white',  
    linewidth=1.5,      
    alpha=0.6,           
    ax=ax
)

if ax.lines:
    ax.lines[0].set_color("#3C78E7")
    ax.lines[0].set_linewidth(3)

valores_x = np.arange(1.0, 5.1, 0.1)
ax.set_xticks(valores_x)

ax.set_xticklabels(
    [f'{x:.1f}' for x in valores_x], 
    rotation=45, 
    ha='right',  
    fontsize=10
)

ax.set_title(
    'DISTRIBUCIÓN DE CALIFICACIONES',
    fontsize=22,
    fontweight='heavy',
    pad=20,
    color='#2C3E50',
    loc='center'
)

ax.set_xlabel(
    'CALIFICACIÓN',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.set_ylabel(
    'CANTIDAD DE CALIFICACIONES',
    fontsize=18,
    labelpad=10,
    color='#566573',
    fontweight='heavy'
)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', visible=False)

plt.tight_layout()
plt.show()

# PREGUNTA 11: Crea la matriz de correlación entre las variables numéricas del dataset (price, discount_percent, quantity_sold, total_revenue, rating, review_count) e interpreta los resultados.

# FILTRADO

columnas_numericas = ['price', 'discount_percent', 'quantity_sold', 'total_revenue', 'rating', 'review_count']

# MATRIZ DE CORRELACIÓN

correlation_matrix = df[columnas_numericas].corr()

# GRÁFICO

sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 8), dpi=100)

mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)

ax = sns.heatmap(
    correlation_matrix,
    mask=mask,
    cmap='coolwarm',             
    annot=True, 
    fmt=".5f",                   
    linewidths=1,                
    cbar_kws={'ticks': [-1, -0.5, 0, 0.5, 1], 'label': 'CORRELACIÓN'},
    vmin=-1, vmax=1,
    annot_kws={"size": 11, "weight": "bold"}
)

ax.set_title(
    'MATRIZ DE CORRELACIÓN ENTRE VARIABLES NUMÉRICAS',
    fontsize=22,
    fontweight='heavy',
    pad=30,
    color='#2C3E50'              
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    fontsize=12,
    fontweight='heavy',
    rotation=45,
    ha='right',                  
    color='#566573'
)

ax.set_yticklabels(
    ax.get_yticklabels(),
    fontsize=12,
    fontweight='heavy',
    rotation=0,
    color='#566573'
)

sns.despine(
    left=True,
    bottom=True
)

plt.tight_layout()
plt.show()
