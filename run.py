import os
import uvicorn


def main():
    os.environ.setdefault("PYTHONPATH", os.getcwd())
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
