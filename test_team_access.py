import os
import ssl
from pathlib import Path

import pymysql
from dotenv import load_dotenv

root = Path(__file__).resolve().parent
load_dotenv(root / ".env")
tls_context = ssl.create_default_context(
    cafile=str(root / "certs" / "global-bundle.pem")
)

connection = pymysql.connect(
    host=os.environ["DB_HOST"],
    port=int(os.getenv("DB_PORT", "3306")),
    user=os.environ["DB_USER"],
    password=os.environ["DB_PASSWORD"],
    database=os.environ["DB_NAME"],
    ssl=tls_context,
    connect_timeout=10,
)

try:
    with connection.cursor() as cursor:
        cursor.execute("SELECT CURRENT_USER()")
        print("Connected as:", cursor.fetchone()[0])

        cursor.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
        tls_status = cursor.fetchone()
        if not tls_status or not tls_status[1]:
            raise RuntimeError("The connection is not using TLS.")
        print("TLS:", tls_status[1])

        for table in ("customers", "orders", "labels"):
            cursor.execute(f"SELECT COUNT(*) FROM `{table}`")
            print(f"{table}: {cursor.fetchone()[0]:,} rows")

        print("SUCCESS: Database access works!")
finally:
    connection.close()