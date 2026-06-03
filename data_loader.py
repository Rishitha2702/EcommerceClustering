# data_loader.py
import pandas as pd
import numpy as np
import os
import datetime

# Optional MySQL loader. Edit these credentials to match your MySQL Workbench.
db_config = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': 'Rishi@9*9*999',  # CHANGE THIS to your MySQL password
    'database': 'ecommerce_db'
}

def load_from_db():
    """Try to load aggregated user behavior from MySQL orders table.
    Expects an 'orders' table with columns: user_id, order_id, total_amount, order_date.
    Returns a pandas DataFrame with columns ['user_id','freq','avg_amt','recency_days'].
    """
    import mysql.connector
    conn = mysql.connector.connect(
        host=db_config['host'],
        port=db_config['port'],
        user=db_config['user'],
        password=db_config['password'],
        database=db_config['database']
    )
    query = ("""
        SELECT user_id,
               COUNT(order_id) AS freq,
               AVG(total_amount) AS avg_amt,
               MAX(order_date) AS last_purchase
        FROM orders
        GROUP BY user_id
    """)
    df = pd.read_sql(query, conn)
    conn.close()

    now = pd.Timestamp.now()
    df['last_purchase'] = pd.to_datetime(df['last_purchase'])
    df['recency_days'] = (now - df['last_purchase']).dt.total_seconds() / (3600*24)
    return df[['user_id','freq','avg_amt','recency_days']]

def generate_sample_data(n=300, seed=42):
    """Generate synthetic sample user-behavior data for testing / demo."""
    np.random.seed(seed)
    freq = np.concatenate([np.random.poisson(20, n//3),
                           np.random.poisson(3, n//3),
                           np.random.poisson(8, n - 2*(n//3))])
    avg_amt = np.concatenate([np.random.normal(120,30,n//3),
                              np.random.normal(25,8,n//3),
                              np.random.normal(60,20, n - 2*(n//3))])
    recency = np.concatenate([np.random.exponential(10,n//3),
                              np.random.exponential(90,n//3),
                              np.random.exponential(30, n - 2*(n//3))])
    df = pd.DataFrame({'user_id': range(1, n+1), 'freq': freq, 'avg_amt': avg_amt, 'recency_days': recency})
    return df

def load_data(fallback=True):
    """Main entrypoint: attempts DB load; falls back to generated sample data."""
    try:
        df = load_from_db()
        print('Loaded data from MySQL database.')
    except Exception as e:
        print('Could not load from DB (reason: {}). Using generated sample data.'.format(str(e)))
        df = generate_sample_data()
        # save sample for inspection
        data_dir = os.path.join(os.path.dirname(__file__), 'data')
        os.makedirs(data_dir, exist_ok=True)
        df.to_csv(os.path.join(data_dir,'sample_data.csv'), index=False)
    return df
