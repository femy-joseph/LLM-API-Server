# LLM API Server

LLM API Server is a FastAPI-based application that provides an API for text generation using Hugging Face's Transformers library. It supports running language models like GPT-2 or DistilGPT-2 and can be deployed locally or in a Dockerized environment.

## Features

- **Text Generation API**: Generate text based on a given prompt.
- **Health Check Endpoint**: Verify the server and model status.
- **Hot Reloading**: Simplifies development with live updates.
- **Docker Support**: Easily deployable using Docker and Docker Compose.

## Requirements

- Python 3.11
- Docker (optional for containerized deployment)
- NVIDIA GPU with CUDA (optional for GPU acceleration)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd LLM-API-Server
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements-api.txt
   ```

3. Set the `MODEL_NAME` environment variable (default: `gpt2`):
   ```bash
   export MODEL_NAME=distilgpt2
   ```

4. Run the server:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8080 --reload
   ```

## API Endpoints

### Health Check

- **GET** `/health`
- **Response**:
  ```json
  {
    "status": "ok",
    "model": "distilgpt2",
    "device": "cpu"
  }
  ```

### Text Generation

- **POST** `/generate`
- **Request Body**:
  ```json
  {
    "prompt": "Write a short poem about moonlight:",
    "max_new_tokens": 40,
    "temperature": 0.7,
    "top_k": 50,
    "top_p": 0.95,
    "do_sample": true,
    "num_return_sequences": 1
  }
  ```
- **Response**:
  ```json
  {
    "generated_texts": [
      "A serene glow dances across the midnight sky..."
    ]
  }
  ```

## Docker Deployment

1. Build and run the Docker container:
   ```bash
   docker-compose up --build
   ```

2. Access the API at `http://localhost:8080`.

## Debugging

For debugging the model loading process, use the `debug_model.py` script:
```bash
python debug_model.py
```

## Development

- Hot reloading is enabled by mounting `main.py` in the Docker container:
  ```yml
  volumes:
    - ./main.py:/app/main.py
  ```

## Notes

- The `MODEL_NAME` environment variable specifies the Hugging Face model to use (e.g., `gpt2`, `distilgpt2`).
- GPU acceleration is automatically enabled if CUDA is available.

## License

This project is licensed under the MIT License.