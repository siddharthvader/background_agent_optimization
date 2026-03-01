"""
Modal deployment for vLLM inference server.

Deploy with:
    modal deploy modal_vllm.py

Run locally (dev mode):
    modal serve modal_vllm.py

This creates an OpenAI-compatible endpoint that you can point your proxy at.
"""
import os
import modal

# Modal app configuration
app = modal.App("vllm-inference-server")

# Model configuration
MODEL_NAME = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
GPU_CONFIG = os.environ.get("VLLM_GPU", "A10G")  # A10G, A100, H100

# Build the vLLM image with the model baked in
vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.4.0",
        "transformers",
        "torch",
        "fastapi",
        "uvicorn",
    )
    .env({"HF_HOME": "/cache/huggingface"})
)


# Volume for model cache (persists between runs)
model_cache = modal.Volume.from_name("vllm-model-cache", create_if_missing=True)


@app.cls(
    image=vllm_image,
    gpu=GPU_CONFIG,
    volumes={"/cache": model_cache},
    timeout=3600,  # 1 hour max
    container_idle_timeout=300,  # Keep warm for 5 min
    allow_concurrent_inputs=64,  # Handle many concurrent requests
)
class VLLMServer:
    """vLLM inference server running on Modal."""

    @modal.enter()
    def start_engine(self):
        """Initialize vLLM engine on container start."""
        from vllm import AsyncLLMEngine
        from vllm.engine.arg_utils import AsyncEngineArgs

        print(f"🚀 Starting vLLM with model: {MODEL_NAME}")

        engine_args = AsyncEngineArgs(
            model=MODEL_NAME,
            max_num_seqs=64,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.90,
            max_model_len=8192,
            trust_remote_code=True,
            download_dir="/cache/huggingface",
        )

        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        print("✅ vLLM engine ready")

    @modal.method()
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate completion for a prompt."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 2048),
            top_p=kwargs.get("top_p", 0.95),
        )

        results = []
        async for output in self.engine.generate(prompt, sampling_params, request_id=str(id(prompt))):
            results.append(output)

        if results:
            return results[-1].outputs[0].text
        return ""

    @modal.web_endpoint(method="POST")
    async def v1_chat_completions(self, request: dict):
        """OpenAI-compatible chat completions endpoint."""
        from vllm import SamplingParams
        import time
        import uuid

        messages = request.get("messages", [])
        model = request.get("model", MODEL_NAME)

        # Build prompt from messages
        prompt = self._format_messages(messages)

        # Sampling parameters
        sampling_params = SamplingParams(
            temperature=request.get("temperature", 0.7),
            max_tokens=request.get("max_tokens", 2048),
            top_p=request.get("top_p", 0.95),
            stop=request.get("stop"),
        )

        request_id = str(uuid.uuid4())

        # Generate
        results = []
        async for output in self.engine.generate(prompt, sampling_params, request_id=request_id):
            results.append(output)

        if not results:
            return {"error": "No output generated"}

        final_output = results[-1]
        completion_text = final_output.outputs[0].text

        # Calculate usage
        prompt_tokens = len(final_output.prompt_token_ids)
        completion_tokens = len(final_output.outputs[0].token_ids)

        return {
            "id": f"chatcmpl-{request_id[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": completion_text,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    @modal.web_endpoint(method="GET")
    async def v1_models(self):
        """List available models."""
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_NAME,
                    "object": "model",
                    "owned_by": "vllm",
                }
            ],
        }

    @modal.web_endpoint(method="GET")
    async def health(self):
        """Health check endpoint."""
        return {"status": "healthy", "model": MODEL_NAME}

    def _format_messages(self, messages: list) -> str:
        """Format chat messages into a prompt string."""
        # Simple Qwen chat format
        formatted = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                formatted += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                formatted += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                formatted += f"<|im_start|>assistant\n{content}<|im_end|>\n"

        formatted += "<|im_start|>assistant\n"
        return formatted


# Alternative: Simple FastAPI wrapper using vLLM's built-in server
@app.function(
    image=vllm_image,
    gpu=GPU_CONFIG,
    volumes={"/cache": model_cache},
    timeout=3600,
    container_idle_timeout=300,
)
@modal.web_server(port=8000, startup_timeout=300)
def vllm_openai_server():
    """
    Run vLLM's built-in OpenAI-compatible server.

    This is simpler and more feature-complete than the custom endpoint.
    """
    import subprocess

    cmd = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL_NAME,
        "--max-num-seqs", "64",
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.90",
        "--max-model-len", "8192",
        "--trust-remote-code",
        "--download-dir", "/cache/huggingface",
        "--host", "0.0.0.0",
        "--port", "8000",
    ]

    print(f"🚀 Starting vLLM OpenAI server: {' '.join(cmd)}")
    subprocess.Popen(cmd)


# Simple test function
@app.local_entrypoint()
def main():
    """Test the deployment locally."""
    print("Testing vLLM deployment...")
    print(f"Model: {MODEL_NAME}")
    print(f"GPU: {GPU_CONFIG}")
    print("\nTo deploy: modal deploy modal_vllm.py")
    print("To test locally: modal serve modal_vllm.py")
