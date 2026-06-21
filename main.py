import subprocess
import sys
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

def run_script(command):
    print(f"\nRunning: {command}")

    result = subprocess.run(command, shell=True)

    if result.returncode != 0:
        print(f"\nError running: {command}")
        sys.exit(1)

def main():
    print("\nRunning: main.py")

    run_script("python tratamento_dados.py")

    #descomentar quando implementar
    #run_script("python models/logistic_regression.py")
    #run_script("python models/random_forest.py")
    run_script("python models/xgb.py")

    print(f"\nAll done")

    run_script("python -m mlflow ui")

if __name__ == "__main__":
    main()