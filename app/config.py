from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    REDIS_URL: str = "redis://localhost:6379/0"
    ONNX_MODEL_PATH: str = "models/yolov8n_fp16.onnx"
    CONFIDENCE_THRESHOLD: float = 0.35
    VLM_BASE_URL: str = "http://localhost:11434/v1"
    VLM_API_KEY: str = "demo"
    VLM_MODEL_NAME: str = "llama3.2-vision"

    class Config:
        env_file = ".env"

settings = Settings()
