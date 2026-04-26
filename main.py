from logger import get_logger
from inference import run_inference


def main():
    logger = get_logger()
    logger.info("Starting posture detection")
    try:
        run_inference()
    except Exception as exc:
        logger.exception("Run failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
