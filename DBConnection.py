import mysql.connector

def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",        # your MySQL username
        password="Rishi@9*9*999",  # your MySQL password
        database="ecommerce_db"
    )
