import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["transfer"]:
        from src.transfer import run_transfer

        run_transfer(sys.argv[2:])
    else:
        from src.train import run

        run("local")
