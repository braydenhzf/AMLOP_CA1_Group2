import subprocess
import sys

customers_url = input("Customers CSV URL: ").strip()
orders_url = input("Orders CSV URL: ").strip()
labels_url = input("Labels CSV URL: ").strip()

print("Customers:", customers_url)
print("Orders:", orders_url)
print("Labels:", labels_url)

command = [
    sys.executable, "run_pipeline.py",
    "--customers-url", customers_url,
    "--orders-url", orders_url,
    "--labels-url", labels_url,
    "--use-rds", "--write-rds", "--history-cache",
    "--split-manifest", "reports/pipeline/reference_splits.csv",
    "--train-local", "--threshold", "0.5",
    "--rf-jobs", "8", "--xgb-jobs", "8",
    "--model-workers", "1",
    "--models", "vivian_rf_v2", "isabelle_xgb_v2",
    "--rds-batch-size", "100000",
    "--rds-transfer", "compressed",
    "--log-mlflow",
]

print("Prepared command:")
print(subprocess.list2cmdline(command))

if "--run" in sys.argv:
    result = subprocess.run(command)
    sys.exit(result.returncode)
else:
    print("Preview only. Add --run to execute the pipeline.")